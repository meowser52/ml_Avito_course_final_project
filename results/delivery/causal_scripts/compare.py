"""Old (all-split catalogue) vs new (as-of) features and predictions of the published weights.

Usage: python compare.py SOLUTION RAW AUTHOR_WORK INFER_WORK INFER_OUT REPORT_JSON
AUTHOR_WORK: the author's work/ with cache/ and features/train/ of the old computation;
INFER_WORK / INFER_OUT: --work-dir and --out of a ctr.infer run on RAW.
"""
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl
from scipy.stats import spearmanr

SOL, RAW, AUTHOR, WORK, OUT, REPORT = map(Path, sys.argv[1:7])
sys.path.insert(0, str(SOL))
from ctr.config import CATEGORICAL_ATTRIBUTES, PathsConfig  # noqa: E402
from ctr.data.tables import load_tables  # noqa: E402
from ctr.evaluation import auc  # noqa: E402
from ctr.experiments import FINAL_BLOCKS  # noqa: E402
from ctr.features.fitted import ContextEncoders  # noqa: E402
from ctr.features.assemble import MODES, row_mask  # noqa: E402
from ctr.infer import predict_members  # noqa: E402
from ctr.submit import _calibrate, _logit, family_blend  # noqa: E402

report = {}
new = pl.read_parquet(WORK / "features" / "infer.parquet")
meta = pl.read_parquet(AUTHOR / "cache" / "impressions.parquet", columns=["row_id", "split"])
position = {r: i for i, r in enumerate(meta["row_id"].to_list())}
rows = np.array([position[r] for r in new["row_id"].to_list()])
split = meta["split"].to_numpy()[rows]
old_blocks = {b: pl.read_parquet(AUTHOR / "features" / "train" / f"{b}.parquet") for b in FINAL_BLOCKS}
old = pl.concat([old_blocks[b] for b in FINAL_BLOCKS], how="horizontal")[rows]
assert sorted(old.columns) == sorted(c for c in new.columns if c != "row_id"), "column sets differ"

known = dict(np.load(SOL / "weights" / "x_xgb" / "categories.npz"))
weights = SOL / "weights"
calibration = json.loads((SOL / "submission" / "submission.json").read_text())
runs = calibration["test_runs"]

# 1. Feature differences on the scored rows.
diffs = {}
for block in FINAL_BLOCKS:
    for column in old_blocks[block].columns:
        a = old[column].to_numpy().astype(np.float64)
        b = new[column].to_numpy().astype(np.float64)
        if column in CATEGORICAL_ATTRIBUTES:
            offset = int(known[column][0] == -1)
            b = np.where(b >= 0, known[column][np.maximum(b, 0).astype(np.int64) + offset], b)
            b = np.where(b == -2, -999, b)          # unseen in train: outside known
            a = np.where(np.isin(a, known[column]) | (a == -1), a, -999)
        for name in ("val", "test"):
            m = split == name
            x, y = a[m], b[m]
            both_nan = np.isnan(x) & np.isnan(y)
            close = both_nan | np.isclose(x, y, rtol=1e-5, atol=1e-6)
            delta = np.abs(np.where(both_nan, 0.0, x - y))
            entry = diffs.setdefault(block, {}).setdefault(name, {"columns": 0, "changed_columns": [],
                                                                  "max_abs": 0.0})
            entry["columns"] += 1
            if not close.all():
                entry["changed_columns"].append({"column": column, "rows_changed": int((~close).sum()),
                                                 "share": round(float((~close).mean()), 5),
                                                 "max_abs": float(np.nanmax(delta)),
                                                 "mean_abs": float(np.nanmean(delta))})
                entry["max_abs"] = max(entry["max_abs"], float(np.nanmax(delta)))
report["feature_differences"] = diffs

# 2. Control: the inference path on the OLD features must reproduce the old CSVs.
paths = PathsConfig(data_dir=RAW, work_dir=WORK)
tables = load_tables(paths)
labelled = row_mask(tables.impressions, MODES["train"].labelled)
encoders = ContextEncoders.fit(tables.impressions, labelled)
assert (tables.impressions["row_id"].to_numpy()[rows] == new["row_id"].to_numpy()).all()
old_as_positions = old.to_pandas()
for column in CATEGORICAL_ATTRIBUTES:
    k = known[column]
    offset = int(k[0] == -1)
    values = old_as_positions[column].to_numpy().astype(np.int64)
    inside = np.isin(values, k) & (values != -1)
    out = np.where(values == -1, -1, -2)
    out[inside] = np.searchsorted(k, values[inside]) - offset
    old_as_positions[column] = out
categorical = list(CATEGORICAL_ATTRIBUTES)
old_members = predict_members(old_as_positions, categorical, encoders, tables, rows, weights, runs)
slope, intercept = calibration["platt"]
old_blend = _calibrate(family_blend({r: _logit(v) for r, v in old_members.items()}), slope, intercept)

labels = pl.read_parquet(RAW / "val.parquet", columns=["row_id", "clicked"])
y_lookup = dict(zip(labels["row_id"].to_list(), labels["clicked"].to_list()))
ids = new["row_id"].to_list()
val_mask = split == "val"
y = np.array([y_lookup[i] for i, v in zip(ids, val_mask) if v], dtype=np.int8)


def csv_values(path: Path, wanted) -> np.ndarray:
    frame = pl.read_csv(path)
    lookup = dict(zip(frame["row_id"].to_list(), frame["click_probability"].to_list()))
    return np.array([lookup[i] for i in wanted])


val_ids = [i for i, v in zip(ids, val_mask) if v]
test_ids = [i for i, v in zip(ids, val_mask) if not v]
committed = {"val": csv_values(SOL / "submission" / "val_predictions.csv", val_ids),
             "test": csv_values(SOL / "submission" / "sample_submission.csv", test_ids)}
report["control_old_features_through_infer"] = {
    "val_max_abs_vs_committed_csv": float(np.max(np.abs(old_blend[val_mask] - committed["val"]))),
    "test_max_abs_vs_committed_csv": float(np.max(np.abs(old_blend[~val_mask] - committed["test"]))),
    "val_auc": auc(y, old_blend[val_mask]),
}

# 3. New features: what the command wrote.
summary = json.loads((OUT / "infer.json").read_text())
fresh = {"val": csv_values(OUT / "val_predictions.csv", val_ids),
         "test": csv_values(OUT / "sample_submission.csv", test_ids)}
member_old = {r: auc(y, v[val_mask]) for r, v in old_members.items()}
report["val_auc"] = {"committed_csv": auc(y, committed["val"]), "causal_features": auc(y, fresh["val"]),
                     "members_old_features": member_old,
                     "members_causal_features": summary["splits"]["val"]["member_auc"],
                     "result_json": {r: json.loads((weights / r / "result.json").read_text())["val_auc"]
                                     for r in runs}}
report["prediction_change"] = {
    name: {"max_abs": float(np.max(np.abs(fresh[name] - committed[name]))),
           "mean_abs": float(np.mean(np.abs(fresh[name] - committed[name]))),
           "spearman": float(spearmanr(fresh[name], committed[name]).statistic),
           "mean_committed": float(committed[name].mean()), "mean_causal": float(fresh[name].mean())}
    for name in ("val", "test")}
REPORT.write_text(json.dumps(report, indent=2))
print(json.dumps({k: v for k, v in report.items() if k != "feature_differences"}, indent=2))
for block, parts in diffs.items():
    for name, entry in parts.items():
        changed = entry["changed_columns"]
        print(f"{block:10s} {name:4s} {entry['columns']:3d} cols, changed {len(changed):3d}, max_abs {entry['max_abs']:.3g}: "
              + ", ".join(f"{c['column']}({c['share']:.3f}, mean {c['mean_abs']:.2g})" for c in changed[:6]))
