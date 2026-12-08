"""Predictions from the task's parquet files and the published weights, without training.

python -m ctr.infer --data-dir <folder with train/val/test/item_embeddings.parquet> --out <folder>

1. Compact tables are written to a fresh working folder (a temporary one by default).
2. The blocks of the final feature set are computed for the scored rows: label
   statistics use train labels only, catalogue statistics the listings known before
   each time block, and the context encoders are fitted on the train rows.
3. The nine models in ``weights/`` score the rows; categorical codes are first put in
   the numbering the models were trained with (``categories.npz``).
4. Seeds are averaged in logit space, the three models get equal weights, and Platt
   scaling from ``submission/submission.json`` gives probabilities in the order of
   the task's templates: ``val_predictions.csv`` and ``sample_submission.csv``.

Labels of val rows are blanked before any feature is computed, so no block can use
them; when ``val.parquet`` has them, they serve only for the AUC in ``infer.json``.
"""

import argparse
import dataclasses
import json
import logging
import os
import platform
import sys
import tempfile
import time
from importlib.metadata import version
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import polars as pl

from ctr.artifacts import digest_file, write_json, write_submission
from ctr.config import TARGET, PathsConfig
from ctr.data.prepare import build_tables
from ctr.data.tables import Tables, load_tables
from ctr.evaluation import auc
from ctr.experiments import FINAL_BLOCKS
from ctr.features import (context, exposure, history, labels, sequences,  # noqa: F401
                          similarity)
from ctr.features.assemble import MODES, row_mask
from ctr.features.fitted import ContextEncoders
from ctr.features.registry import BLOCKS, BuildContext, time_blocks
from ctr.models.base import ModelData
from ctr.models.loading import load_model
from ctr.submit import _calibrate, _logit, family_blend

__all__ = ["original_codes", "build_features", "predict_members", "main"]

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[1]
TEMPLATES = {"val": "val_predictions.csv", "test": "sample_submission.csv"}


def original_codes(codes: np.ndarray, known: np.ndarray, vocabulary_size: int) -> np.ndarray:
    """Vocabulary positions -> the codes the published models were trained with.

    ``known`` (``categories.npz``) lists those codes of the train values in sorted
    order, preceded by -1 when train has nulls.  Null (-1) stays -1; a value absent
    from train keeps a code outside ``known``, which every model treats as unseen.
    """
    offset = int(known.size > 0 and known[0] == -1)
    if known.size - offset != vocabulary_size:
        raise ValueError("the weights were fitted on different train values than these rows")
    mapped = np.asarray(codes, dtype=np.int64).copy()
    seen = mapped >= 0
    mapped[seen] = known[mapped[seen] + offset]
    return mapped


def build_features(tables: Tables, rows: np.ndarray, names: Sequence[str] = FINAL_BLOCKS
                   ) -> Tuple[pd.DataFrame, List[str], ContextEncoders]:
    """Feature columns of ``rows`` in block order, as in training mode ``train``."""
    labelled = row_mask(tables.impressions, MODES["train"].labelled)
    encoders = ContextEncoders.fit(tables.impressions, labelled)
    build_context = BuildContext(tables=tables, labelled=labelled, blocks=time_blocks(tables),
                                 focus=rows, encoders=encoders)
    columns: Dict[str, np.ndarray] = {}
    categorical: List[str] = []
    for name in names:
        started = time.time()
        block = BLOCKS[name](build_context)
        overlap = set(columns) & set(block.columns)
        if overlap:
            raise ValueError(f"block {name} repeats columns {sorted(overlap)[:3]}")
        columns.update({c: np.asarray(v)[rows] for c, v in block.columns.items()})
        categorical += block.categorical
        logger.info("block %s: %d columns in %.1fs", name, len(block.columns), time.time() - started)
    return pd.DataFrame(columns), categorical, encoders


def _model_columns(model, result: dict) -> List[str]:
    if result["model"] == "xgboost":
        return list(model.booster.feature_names)
    pre = model.preprocessor
    return list(pre.numeric_columns) + list(pre.categorical_columns)


def predict_members(frame: pd.DataFrame, categorical: Sequence[str], encoders: ContextEncoders,
                    tables: Tables, rows: np.ndarray, weights: Path, runs: Sequence[str],
                    device: str = "cpu") -> Dict[str, np.ndarray]:
    """Probabilities of every run in ``weights`` for the rows of ``frame``."""
    xgb_runs = [r for r in runs if (weights / r / "categories.npz").is_file()]
    if not xgb_runs:
        raise ValueError("no XGBoost member: categories.npz holds the original numbering")
    known: Dict[str, np.ndarray] = {}
    for run in xgb_runs:
        with np.load(weights / run / "categories.npz", allow_pickle=False) as archive:
            current = {c: archive[c] for c in archive.files}
        if known and any(not np.array_equal(known[c], current[c]) for c in known):
            raise ValueError(f"{run}: categories.npz differs from {xgb_runs[0]}")
        known = current
    translated = frame.copy()
    for name in categorical:
        translated[name] = original_codes(frame[name].to_numpy(), known[name],
                                          len(encoders.vocabulary[name]))
    output: Dict[str, np.ndarray] = {}
    store = None
    for run in runs:
        started = time.time()
        result = json.loads((weights / run / "result.json").read_text())
        model = load_model(weights / run, result, device)
        names = _model_columns(model, result)
        missing = sorted(set(names) - set(translated.columns))
        if missing:
            raise ValueError(f"{run}: features missing from the computed set: {missing[:5]}")
        data = ModelData(translated[names], None, [c for c in names if c in categorical], rows,
                         tables)
        if result["model"] == "neural":
            from ctr.models.neural.data import ItemStore

            store = store or ItemStore.build(data, model.device)
            model.store = store
        values = np.asarray(model.predict(data), dtype=np.float64)
        if values.shape != (len(rows),) or not np.isfinite(values).all():
            raise ValueError(f"{run}: invalid probabilities")
        output[run] = values
        logger.info("member %s: %d rows in %.1fs", run, len(rows), time.time() - started)
    return output


def _checksums(weights: Path, runs: Sequence[str]) -> Dict[str, object]:
    """Check ``SHA256SUMS``; every file of every member must be listed and match."""
    listed = weights / "SHA256SUMS"
    if not listed.is_file():
        raise FileNotFoundError(f"{listed} is missing: the weights cannot be verified")
    digests: Dict[str, str] = {}
    for line in listed.read_text().splitlines():
        if line.strip():
            digest, name = line.split(maxsplit=1)
            digests[name.lstrip("*")] = digest
    for run_name in runs:
        if not (weights / run_name / "result.json").is_file():
            raise FileNotFoundError(f"{weights / run_name} has no result.json")
    unlisted = [f"{r}/{p.name}" for r in runs for p in sorted((weights / r).iterdir())
                if p.is_file() and f"{r}/{p.name}" not in digests]
    if unlisted:
        raise ValueError(f"files of the members are not in SHA256SUMS: {unlisted[:5]}")
    bad = [name for name, digest in digests.items() if digest_file(weights / name) != digest]
    if bad:
        raise ValueError(f"weights do not match SHA256SUMS: {bad}")
    return {"SHA256SUMS": digest_file(listed), "files_checked": len(digests)}


def _blank_labels(tables: Tables) -> Tuple[Tables, np.ndarray]:
    """Tables with labels on train rows only, and the labels of all rows set aside."""
    truth = tables.impressions[TARGET].to_numpy()
    train_only = pl.when(pl.col("split") == "train").then(pl.col(TARGET)).alias(TARGET)
    return dataclasses.replace(tables, impressions=tables.impressions.with_columns(train_only)), truth


def _peak_memory_bytes() -> Optional[int]:
    try:
        import resource
    except ImportError:  # not available on Windows
        return None
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(peak if sys.platform == "darwin" else peak * 1024)


def run(data_dir: Path, out: Path, weights: Path, calibration: Path, splits: Sequence[str],
        work_dir: Optional[Path] = None, device: str = "cpu") -> dict:
    started = time.time()
    report = json.loads(calibration.read_text())
    runs = list(report["test_runs"])
    if list(report["val_runs"]) != runs:
        raise ValueError("val and test must use the same members")
    slope, intercept = report["platt"]
    missing = [TEMPLATES[name] for name in splits if not (data_dir / TEMPLATES[name]).is_file()]
    if missing:
        raise FileNotFoundError(f"{data_dir} lacks the task templates {missing}: they fix the row order")
    if out.exists() and not out.is_dir():
        raise NotADirectoryError(f"{out} is a file")
    if device == "cuda":
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("--device cuda: no CUDA device is available")
    integrity = _checksums(weights, runs)
    seconds: Dict[str, float] = {}
    with tempfile.TemporaryDirectory(prefix="ctr-infer-") as temporary:
        work = work_dir or Path(temporary)
        if work.exists() and any(work.iterdir()):
            raise FileExistsError(f"{work} is not empty: the command builds everything anew")
        paths = PathsConfig(data_dir=data_dir, work_dir=work)
        clock = time.time()
        build_tables(paths)
        tables, truth = _blank_labels(load_tables(paths))
        seconds["tables"] = round(time.time() - clock, 1)
        split = tables.impressions["split"].to_numpy()
        rows = np.flatnonzero(np.isin(split, list(splits)))
        clock = time.time()
        features_device = similarity.device().type
        frame, categorical, encoders = build_features(tables, rows)
        seconds["features"] = round(time.time() - clock, 1)
        if work_dir is not None:
            features = work / "features" / "infer.parquet"
            features.parent.mkdir(parents=True, exist_ok=True)
            pl.from_pandas(frame).with_columns(
                pl.Series("row_id", tables.impressions["row_id"].to_numpy()[rows])
            ).write_parquet(features)
        clock = time.time()
        probabilities = predict_members(frame, categorical, encoders, tables, rows, weights,
                                        runs, device)
        seconds["models"] = round(time.time() - clock, 1)
        logits = {run_name: _logit(values) for run_name, values in probabilities.items()}
        blended = _calibrate(family_blend(logits), slope, intercept)
        out.mkdir(parents=True, exist_ok=True)
        reports: Dict[str, Dict[str, object]] = {}
        summary: Dict[str, object] = {"members": runs, "platt": [slope, intercept],
                                      "weights": integrity, "splits": reports}
        for name in splits:
            mask = split[rows] == name
            ids = tables.impressions["row_id"].to_numpy()[rows][mask].tolist()
            template = data_dir / TEMPLATES[name]
            target = out / TEMPLATES[name]
            write_submission(template, ids, blended[mask], target)
            entry: Dict[str, object] = {"rows": int(mask.sum()), "csv": target.name,
                                        "mean_probability": float(blended[mask].mean())}
            labels_part = truth[rows][mask]
            if name == "val" and not pd.isna(labels_part).any():
                y = labels_part.astype(np.int8)
                entry["auc"] = auc(y, blended[mask])
                entry["member_auc"] = {r: auc(y, v[mask]) for r, v in probabilities.items()}
            reports[name] = entry
    summary.update({
        "device": device, "features_device": features_device,
        "inputs_sha256": {n: digest_file(data_dir / n) for n in (
            "train.parquet", "val.parquet", "test.parquet", "item_embeddings.parquet")},
        "templates_sha256": {TEMPLATES[n]: digest_file(data_dir / TEMPLATES[n]) for n in splits},
        "calibration_sha256": digest_file(calibration),
        "runtime": {p: version(p) for p in (
            "numpy", "pandas", "polars", "pyarrow", "scikit-learn", "xgboost", "torch")},
        "python": sys.version.split()[0],
        "machine": {"platform": platform.platform(), "cpu_count": os.cpu_count()},
    })
    # From the start of run() to here: Python start-up and imports are not included.
    summary["seconds"] = round(time.time() - started, 1)
    summary["stage_seconds"] = seconds
    summary["peak_memory_bytes"] = _peak_memory_bytes()
    write_json(out / "infer.json", summary)
    return summary


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--weights", type=Path, default=ROOT / "weights")
    parser.add_argument("--calibration", type=Path, default=ROOT / "submission" / "submission.json")
    parser.add_argument("--splits", nargs="+", choices=sorted(TEMPLATES), default=["val", "test"])
    parser.add_argument("--work-dir", type=Path,
                        help="keep the tables and features here (must be empty or absent)")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    summary = run(args.data_dir, args.out, args.weights, args.calibration, args.splits,
                  args.work_dir, args.device)
    for name, entry in summary["splits"].items():
        logger.info("%s: %d rows -> %s%s", name, entry["rows"], args.out / entry["csv"],
                    f", AUC {entry['auc']:.6f}" if "auc" in entry else "")
    logger.info("done in %.0fs", summary["seconds"])


if __name__ == "__main__":
    main()
