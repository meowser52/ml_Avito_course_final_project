"""How much the causal fix changes the TRAIN features the published weights were fitted on.

Usage: python train_shift.py SOLUTION RAW AUTHOR_WORK INFER_WORK REPORT_JSON
(AUTHOR_WORK and INFER_WORK as in compare.py.)
knn is compared on a sample of train hours only (its per-hour neighbour search is slow on CPU).
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

SOL, RAW, AUTHOR, WORK, REPORT = map(Path, sys.argv[1:6])
sys.path.insert(0, str(SOL))
from ctr.config import CATEGORICAL_ATTRIBUTES, PathsConfig  # noqa: E402
from ctr.data.tables import load_tables  # noqa: E402
from ctr.features import context, sequences, similarity  # noqa: E402,F401
from ctr.features.assemble import MODES, row_mask  # noqa: E402
from ctr.features.fitted import ContextEncoders  # noqa: E402
from ctr.features.registry import BLOCKS, BuildContext, time_blocks  # noqa: E402

tables = load_tables(PathsConfig(data_dir=RAW, work_dir=WORK))
old_ids = pl.read_parquet(AUTHOR / "cache" / "impressions.parquet", columns=["row_id"])["row_id"]
assert old_ids.equals(tables.impressions["row_id"]), "row order differs from the author cache"
labelled = row_mask(tables.impressions, MODES["train"].labelled)
encoders = ContextEncoders.fit(tables.impressions, labelled)
blocks = time_blocks(tables)
train = np.flatnonzero(labelled)
hours = tables.impressions["ts"].to_numpy() // 60
sample_hours = [3, 12, 23, 30, 40, 47]
knn_rows = np.flatnonzero(np.isin(hours, sample_hours))
known = dict(np.load(SOL / "weights" / "x_xgb" / "categories.npz"))

report = {"rows": {"train": int(train.size), "knn_sample_hours": sample_hours,
                   "knn_rows": int(knn_rows.size)}, "blocks": {}}
for name, rows in (("context", train), ("similarity", train), ("past_sim", train), ("knn", knn_rows)):
    started = time.time()
    build = BuildContext(tables=tables, labelled=labelled, blocks=blocks, focus=rows, encoders=encoders)
    new = BLOCKS[name](build).columns
    old = pl.read_parquet(AUTHOR / "features" / "train" / f"{name}.parquet")
    entry = {}
    for column, values in new.items():
        a = old[column].to_numpy()[rows].astype(np.float64)
        b = np.asarray(values)[rows].astype(np.float64)
        if column in CATEGORICAL_ATTRIBUTES:
            offset = int(known[column][0] == -1)
            b = np.where(b >= 0, known[column][np.maximum(b, 0).astype(np.int64) + offset], b)
        both = np.isnan(a) & np.isnan(b)
        close = both | np.isclose(a, b, rtol=1e-5, atol=1e-6)
        if close.all():
            continue
        valid = ~np.isnan(a) & ~np.isnan(b)
        delta = np.abs(a - b)[valid]
        entry[column] = {"share_changed": round(float((~close).mean()), 4),
                         "mean_abs": float(delta.mean()) if delta.size else None,
                         "p99_abs": float(np.quantile(delta, 0.99)) if delta.size else None,
                         "corr": float(np.corrcoef(a[valid], b[valid])[0, 1]) if valid.sum() > 2 else None,
                         "std_old": float(np.nanstd(a))}
    report["blocks"][name] = {"changed_columns": entry, "columns": len(new),
                              "seconds": round(time.time() - started, 1)}
    print(name, len(new), "columns,", len(entry), "changed", f"{time.time() - started:.0f}s", flush=True)
    for column, stats in list(entry.items())[:12]:
        print("   ", column, stats, flush=True)
REPORT.write_text(json.dumps(report, indent=2))
