"""Export ORIGINAL author checkpoints and frozen inputs without retraining.

Both bundles use the train-mode runs: models fitted on train, and features whose
label statistics only use train labels.  Labels of val and test never feed
features; the split only chooses which rows are scored.

This is an offline competition bundle, not a feature service for new events.
Derived input features are private dataset material: do not upload them to Git.
"""
import argparse
import dataclasses
import shutil
import sys
import tempfile
from importlib.metadata import version
from pathlib import Path

import numpy as np
import polars as pl

from ctr.config import PathsConfig, ModelConfig
from ctr.experiments import EXPERIMENTS
from ctr.data.tables import load_tables
from ctr.features.assemble import MODES, load_matrix, row_mask
from ctr.models.base import ModelData
from ctr.submit import family_blend, _logit, _calibrate
from ctr.models.loading import load_model
from ctr.artifacts import digest_file, digest_json, read_json, write_json, check_reference

MODEL_FILES = {'xgboost': ('model.xgb.json', 'categories.npz'),
               'neural': ('model.pt',), 'logreg': ('model.joblib',),
               'column': ('model.column.json',), 'lightgbm': ('model.lgb.txt',),
               'catboost': ('model.cbm',)}


MODE = 'train'
REFERENCES = {'val': 'val_predictions.csv', 'test': 'sample_submission.csv'}


def export_bundle(paths, runs, split, calibration, out, device='cpu'):
    if split not in REFERENCES:
        raise ValueError('Bundle split must be val or test')
    mode = MODE
    if not runs or len(set(runs)) != len(runs):
        raise ValueError('Runs must be nonempty and unique')
    if out.exists():
        raise FileExistsError(f'{out} already exists; choose a new bundle directory')
    report = read_json(calibration)
    # Platt is fitted on the val blend and applied to the test blend of the same members.
    if not report or not set(report.get('val_runs', [])) == set(report.get(f'{split}_runs', [])) == set(runs):
        raise ValueError('Calibration must come from the same ensemble members')
    pred_name = f'{split}_pred.npy'
    out.parent.mkdir(parents=True, exist_ok=True)
    raw_ids = pl.concat([pl.read_parquet(paths.data_dir / (x + '.parquet'), columns=['row_id']) for x in ('train', 'val', 'test')])['row_id']
    cached_ids = pl.read_parquet(paths.cache_dir / 'impressions.parquet', columns=['row_id'])['row_id']
    if not raw_ids.equals(cached_ids) or raw_ids.n_unique() != len(raw_ids):
        raise ValueError('Original cache row IDs/order differ from raw files')
    # Never leave a partial directory looking like a ready model bundle.
    with tempfile.TemporaryDirectory(prefix='bundle-', dir=out.parent) as temp:
        dest = Path(temp) / 'ready'
        dest.mkdir()
        members, matrices, restored = [], {}, {}
        expected_ids = None
        tables = None
        for run in runs:
            if Path(run).name != run or run in ('.', '..'):
                raise ValueError('Run name must be a directory basename')
            source = paths.run_dir / mode / run
            result = read_json(source / 'result.json')
            if not result or result.get('feature_signature'):
                raise ValueError(f'{run}: provide original runs, not corrected retraining runs')
            if result.get('mode') != mode:
                raise ValueError(f'{run}: expected a {mode}-mode run, got {result.get("mode")!r}')
            if result['model'] not in ('xgboost', 'neural'):
                raise ValueError('This delivery supports the original XGBoost/TabM/DCN ensemble')
            cfg = EXPERIMENTS.get(result['experiment'])
            result['drop'] = list(cfg.drop) if cfg else result.get('drop', [])
            result['model_config'] = dataclasses.asdict(ModelConfig(
                result['model'], result['params'], seed=result['seed']))
            for block in result['blocks']:
                for suffix in ('.parquet', '.json'):
                    if not (paths.feature_dir / mode / (block + suffix)).is_file():
                        raise FileNotFoundError(f'Missing original feature cache {mode}/{block}{suffix}; see docs/AUTHOR_HANDOFF.md')
            matrix_key = digest_json([result['blocks'], result.get('drop', [])])
            if matrix_key not in matrices:
                matrices[matrix_key] = load_matrix(paths, mode, result['blocks'], tuple(result.get('drop', [])))
            matrix = matrices[matrix_key]
            # The manifest states that feature labels come from train rows only.
            labelled = matrix.meta.filter(pl.Series(row_mask(matrix.meta, MODES[mode].labelled)))
            if labelled['split'].unique().to_list() != ['train']:
                raise ValueError(f'Mode {mode} must take label statistics from train rows only')
            mask = (matrix.meta['split'] == split).to_numpy()
            ids = matrix.meta.filter(pl.Series(mask))['row_id']
            if expected_ids is not None and not ids.equals(expected_ids):
                raise ValueError('Members have different row order')
            expected_ids = ids
            member_dir = dest / 'models' / run
            member_dir.mkdir(parents=True)
            for name in MODEL_FILES[result['model']]:
                shutil.copy2(source / name, member_dir / name)
            shutil.copy2(source / 'result.json', member_dir / 'original_result.json')
            write_json(member_dir / 'result.json', result)
            X = matrix.X.loc[mask].reset_index(drop=True)
            # Restore on the device type that produced the saved predictions.
            model = load_model(member_dir, result, device)
            entry = {'run': run, 'model': result['model'], 'categorical': matrix.categorical,
                     'columns': list(X.columns)}
            if result['model'] == 'neural':
                from ctr.models.neural.data import ItemStore
                tables = tables or load_tables(paths)
                data = ModelData(X, None, matrix.categorical, np.flatnonzero(mask), tables)
                model.store = ItemStore.build(data, model.device)
                batch = model.preprocessor.transform(data, model.device)
                batch_path = member_dir / 'batch.npz'
                np.savez_compressed(batch_path, **{n: getattr(batch, n).cpu().numpy()
                                    for n in batch.__dataclass_fields__})
                store_path = dest / 'item_store.npz'
                if not store_path.exists():
                    np.savez_compressed(store_path, **{n: getattr(model.store, n).cpu().numpy()
                                        for n in model.store.__dataclass_fields__})
                values = model._predict_batch(batch)
                entry['batch'] = str(batch_path.relative_to(dest))
            else:
                feature_path = dest / 'features' / f'{matrix_key}.parquet'
                feature_path.parent.mkdir(exist_ok=True)
                if not feature_path.exists():
                    pl.from_pandas(X).write_parquet(feature_path)
                values = model.predict(ModelData(X, None, matrix.categorical, np.flatnonzero(mask)))
                entry['features'] = str(feature_path.relative_to(dest))
            original = np.load(source / pred_name, allow_pickle=False)
            if values.shape != original.shape:
                raise ValueError(f'{run}: restored prediction shape mismatch')
            error = float(np.max(np.abs(values - original)))
            tolerance = 2e-6 if result['model'] == 'neural' else 1e-7
            if values.shape != original.shape or not np.isfinite(values).all() or error > tolerance:
                raise ValueError(f'{run}: restored predictions differ (max abs error {error})')
            restored[run] = _logit(values)
            entry['restore_max_abs_error'] = error
            members.append(entry)
        verification = check_reference(expected_ids, _calibrate(family_blend(restored), *report['platt']), calibration.parent / REFERENCES[split])
        pl.DataFrame({'row_id': expected_ids}).write_parquet(dest / 'rows.parquet')
        manifest = {'format_version': 1, 'source_commit': '5a29cb01156035084985e066046279a17dbab8ce',
                    'scope': 'frozen_official_dataset_scoring_inputs', 'split': split,
                    'models_fitted_on': 'train', 'feature_labels_from': 'train',
                    'rows': len(expected_ids), 'verification': verification, 'members': members, 'platt': report['platt'],
                    'source_raw_sha256': {n: digest_file(paths.data_dir / n) for n in ('train.parquet', 'val.parquet', 'test.parquet', 'item_embeddings.parquet')},
                    'source_cache_sha256': {str(p.relative_to(paths.work_dir)): digest_file(p) for p in paths.cache_dir.glob('*.parquet')},
                    'runtime': {p: version(p) for p in ('numpy', 'pandas', 'polars', 'scikit-learn', 'xgboost', 'torch')},
                    'python': sys.version, 'calibration_report': report,
                    'files': {str(p.relative_to(dest)): digest_file(p) for p in dest.rglob('*') if p.is_file()}}
        write_json(dest / 'manifest.json', manifest)
        shutil.move(str(dest), str(out))
    return manifest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir', type=Path, required=True)
    p.add_argument('--work-dir', type=Path, default=Path('work'))
    p.add_argument('--runs', nargs='+', required=True)
    p.add_argument('--split', choices=sorted(REFERENCES), required=True)
    p.add_argument('--device', choices=['cpu', 'cuda'], required=True,
                   help='cuda for the GPU-trained XGBoost members: only there they match their saved predictions within 1e-7')
    p.add_argument('--calibration', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    export_bundle(PathsConfig(a.data_dir, a.work_dir), a.runs, a.split, a.calibration, a.out,
                  a.device)


if __name__ == '__main__':
    main()
