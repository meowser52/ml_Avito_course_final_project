"""Same centred vectors: old per-category neighbour search vs the new full-pool chunked one.

Usage: python neighbours_check.py SOLUTION RAW INFER_WORK OLD_SRC
OLD_SRC: the code before the fix, e.g. mkdir old && git archive 1a72f09 | tar -x -C old
"""
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np
import torch

SOL, RAW, WORK, OLD = map(Path, sys.argv[1:5])
sys.path.insert(0, str(SOL))
from ctr.config import PathsConfig  # noqa: E402
from ctr.data.tables import load_tables  # noqa: E402
from ctr.features.context import encode_codes  # noqa: E402
from ctr.features.assemble import MODES, row_mask  # noqa: E402
from ctr.features.reference import centred_vectors, first_known_block  # noqa: E402
from ctr.features.registry import time_blocks  # noqa: E402
from ctr.features.similarity import _neighbours as new_neighbours  # noqa: E402

spec = importlib.util.spec_from_file_location("old_similarity", OLD / "ctr" / "features" / "similarity.py")
old = importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)

tables = load_tables(PathsConfig(data_dir=RAW, work_dir=WORK))
labelled = row_mask(tables.impressions, MODES["train"].labelled)
categories = encode_codes(tables.items["category"])
first = first_known_block(tables, time_blocks(tables))
pool = np.zeros(tables.items.height, dtype=bool)
pool[tables.row_item_index[labelled]] = True
val_items = np.unique(tables.row_item_index[(tables.impressions["split"] == "val").to_numpy()])
print("items", tables.items.height, "pool", pool.sum(), "val candidates", val_items.size)
for prefix, matrix, k in (("text", tables.text, 200), ("image", tables.image, 100)):
    vectors = centred_vectors(matrix, categories, first < 2, torch.device("cpu"))
    started = time.time()
    a, a_near = old._neighbours(vectors, categories, pool, np.arange(tables.items.height), k)
    t_old = time.time() - started
    started = time.time()
    b, b_near = new_neighbours(vectors, categories, pool, k)
    t_new = time.time() - started
    a, b = a.numpy()[val_items], b.numpy()[val_items]
    same_rows = (a == b).all(axis=1)
    same_sets = np.array([set(x) == set(y) for x, y in zip(a, b)])
    print(f"{prefix}: old {t_old:.0f}s new {t_new:.0f}s; val candidates with identical neighbour lists "
          f"{same_rows.mean():.5f}, identical sets {same_sets.mean():.5f}; top1 sim max diff "
          f"{np.nanmax(np.abs(a_near[val_items] - b_near[val_items])):.2e}")
