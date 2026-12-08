"""End-to-end check of ``ctr.infer`` on synthetic data: parquet -> features -> weights -> CSV.

Tiny XGBoost, TabM and DCN models are trained on the final feature set and copied in
the layout of ``weights/``.  The command, started in an empty folder, must reproduce
the predictions the models gave right after training, and write nothing else.
"""

import dataclasses
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas.testing as pd_testing
import polars as pl

from ctr.artifacts import digest_file
from ctr.config import TARGET, ExperimentConfig, ModelConfig
from ctr.experiments import FINAL_BLOCKS

ROOT = Path(__file__).resolve().parents[1]
_NEURAL = {"batch_size": 32, "epochs": 1, "bins": 4, "min_count": 1, "id_min_count": 1,
           "hidden": [16, 8], "members": 2, "emb_dim": 2, "ple_width": 2, "content_dim": 4,
           "cross_layers": 1, "cross_rank": 4, "evals_per_epoch": 1, "use_id": False}


def _publish(paths, config: ExperimentConfig, weights: Path) -> None:
    """Copy a trained run in the layout of ``weights/`` (as ``ctr.package_original`` does)."""
    source = paths.run_dir / "train" / config.name
    target = weights / config.name
    target.mkdir(parents=True)
    for name in ("model.xgb.json", "categories.npz", "model.pt"):
        if (source / name).is_file():
            shutil.copy2(source / name, target / name)
    result = json.loads((source / "result.json").read_text())
    result["model_config"] = dataclasses.asdict(
        ModelConfig(result["model"], result["params"], seed=result["seed"]))
    (target / "result.json").write_text(json.dumps(result))


def _write_checksums(weights: Path) -> None:
    files = sorted(p for p in weights.rglob("*") if p.is_file() and p.name != "SHA256SUMS")
    (weights / "SHA256SUMS").write_text(
        "".join(f"{digest_file(p)}  {p.relative_to(weights).as_posix()}\n" for p in files))


def test_infer_reproduces_training_predictions(tmp_path: Path) -> None:
    from ctr.submit import _calibrate, _logit, family_blend
    from ctr.train import run_experiment
    from tests.synthetic import write_dataset

    paths = write_dataset(tmp_path / "raw")
    configs = [ExperimentConfig("x_xgb", ModelConfig(
        "xgboost", {"device": "cpu", "nthread": 2, "min_child_weight": 1, "max_depth": 3},
        num_rounds=6, early_stopping=3), FINAL_BLOCKS)]
    configs += [ExperimentConfig(f"x_{arch}", ModelConfig("neural", {"arch": arch, **_NEURAL}),
                                 FINAL_BLOCKS) for arch in ("tabm", "dcn")]
    weights = tmp_path / "weights"
    for config in configs:
        run_experiment(paths, config, "train", rounds=4)
        _publish(paths, config, weights)
    _write_checksums(weights)
    runs = [config.name for config in configs]
    calibration = tmp_path / "submission.json"
    calibration.write_text(json.dumps({"val_runs": runs, "test_runs": runs, "platt": [1.1, -0.2]}))

    empty, out = tmp_path / "empty", tmp_path / "out"
    empty.mkdir()
    env = {**os.environ, "PYTHONPATH": str(ROOT)}
    subprocess.run([sys.executable, "-m", "ctr.infer", "--data-dir", str(paths.data_dir),
                    "--weights", str(weights), "--calibration", str(calibration),
                    "--out", str(out)], cwd=empty, env=env, check=True)
    assert not any(empty.iterdir())
    assert sorted(p.name for p in out.iterdir()) == [
        "infer.json", "sample_submission.csv", "val_predictions.csv"]

    meta = pl.read_parquet(paths.cache_dir / "impressions.parquet", columns=["row_id", "split"])
    for split, template, saved in (("val", "val_predictions.csv", "val_pred.npy"),
                                   ("test", "sample_submission.csv", "test_pred.npy")):
        ids = meta.filter(pl.col("split") == split)["row_id"].to_list()
        logits = {run: _logit(np.load(paths.run_dir / "train" / run / saved)) for run in runs}
        expected = _calibrate(family_blend(logits), 1.1, -0.2)
        written = pl.read_csv(out / template)
        assert written["row_id"].to_list() == pl.read_csv(paths.data_dir / template)["row_id"].to_list()
        lookup = dict(zip(written["row_id"].to_list(), written["click_probability"].to_list(),
                          strict=True))
        np.testing.assert_allclose([lookup[i] for i in ids], expected, atol=2e-6, rtol=0)
    summary = json.loads((out / "infer.json").read_text())
    assert set(summary["splits"]) == {"val", "test"} and "auc" in summary["splits"]["val"]

    # Scoring test alone: the features of its rows are the same values, so the file
    # differs only by float32 rounding of the TabM forward pass, whose batches change
    # shape with the scored rows (about one unit in the last place, ~6e-8).
    from ctr.data.tables import load_tables
    from ctr.infer import build_features

    tables = load_tables(paths)
    split = tables.impressions["split"].to_numpy()
    both, test = np.flatnonzero(split != "train"), np.flatnonzero(split == "test")
    together = build_features(tables, both)[0].iloc[np.isin(both, test)].reset_index(drop=True)
    pd_testing.assert_frame_equal(together, build_features(tables, test)[0], check_exact=True)

    alone = tmp_path / "test_only"
    subprocess.run([sys.executable, "-m", "ctr.infer", "--data-dir", str(paths.data_dir),
                    "--weights", str(weights), "--calibration", str(calibration),
                    "--out", str(alone), "--splits", "test"], cwd=empty, env=env, check=True)
    assert sorted(p.name for p in alone.iterdir()) == ["infer.json", "sample_submission.csv"]
    first, second = (pl.read_csv(d / "sample_submission.csv") for d in (out, alone))
    assert first["row_id"].to_list() == second["row_id"].to_list()
    np.testing.assert_allclose(second["click_probability"], first["click_probability"],
                               atol=1e-7, rtol=0)

    # Without val labels the command gives the same bytes and reports no AUC: the
    # labels of val rows are blanked before the features in every run.
    from ctr.infer import run

    unlabelled = tmp_path / "raw_unlabelled"
    unlabelled.mkdir()
    for source in paths.data_dir.iterdir():
        if source.suffix in (".parquet", ".csv"):
            shutil.copy2(source, unlabelled / source.name)
    pl.read_parquet(unlabelled / "val.parquet").drop(TARGET).write_parquet(unlabelled / "val.parquet")
    blind = run(unlabelled, tmp_path / "out_unlabelled", weights, calibration, ["val", "test"])
    assert "auc" not in blind["splits"]["val"]
    for template in ("val_predictions.csv", "sample_submission.csv"):
        assert (tmp_path / "out_unlabelled" / template).read_bytes() == (out / template).read_bytes()

    # Weights that do not match SHA256SUMS, or have none, are refused before any work.
    tampered, unchecked = tmp_path / "weights_tampered", tmp_path / "weights_unchecked"
    shutil.copytree(weights, tampered)
    shutil.copytree(weights, unchecked)
    with (tampered / "x_dcn" / "result.json").open("a") as stream:
        stream.write(" ")
    (unchecked / "SHA256SUMS").unlink()
    for broken, error in ((tampered, ValueError), (unchecked, FileNotFoundError)):
        try:
            run(paths.data_dir, tmp_path / "out_refused", broken, calibration, ["val", "test"])
        except error:
            pass
        else:
            raise AssertionError(f"{broken.name} was accepted")
    assert not (tmp_path / "out_refused").exists()


def test_infer_needs_templates_before_any_work(tmp_path: Path) -> None:
    from ctr.infer import run

    calibration = tmp_path / "submission.json"
    calibration.write_text(json.dumps({"val_runs": ["a"], "test_runs": ["a"], "platt": [1.0, 0.0]}))
    try:
        run(tmp_path, tmp_path / "out", tmp_path / "weights", calibration, ["val", "test"])
    except FileNotFoundError as error:
        assert "val_predictions.csv" in str(error) and "sample_submission.csv" in str(error)
    else:
        raise AssertionError("missing templates were not reported")
    assert not (tmp_path / "out").exists()
