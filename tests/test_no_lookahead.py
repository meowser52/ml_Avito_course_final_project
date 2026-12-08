"""Look-ahead checks for every block of the final feature set.

1. Delete every row after minute ``T`` and two thirds of the rows of minute ``T``,
   rebuild the catalogue of listings from what is left and the view history, and
   recompute every block for the rows of minute ``T`` that are kept: no value may
   change.  The context encoders are fitted once on the labelled rows and frozen,
   as model state; everything else is recomputed from the remaining rows.
2. Shuffle the labels of the current and all later hours: label features of the
   current hour must not change.

Run on a machine with the prepared tables: ``python -m tests.test_no_lookahead
--data-dir data --work-dir work``.  ``tests/test_units.py`` runs the same checks on
a small synthetic dataset.
"""

import argparse
import dataclasses
import logging
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import polars as pl

from ctr.config import TARGET, PathsConfig
from ctr.data.tables import Tables, load_tables, restrict_rows
from ctr.experiments import FINAL_BLOCKS
from ctr.features import (context, exposure, history, labels, sequences,  # noqa: F401
                          similarity)
from ctr.features.fitted import ContextEncoders
from ctr.features.registry import BLOCKS, BuildContext, time_blocks

logger = logging.getLogger(__name__)

_LABEL_DEPENDENT = ("labels", "past_sim", "knn")


def _build(tables: Tables, name: str, labelled_splits: Sequence[str], focus: np.ndarray,
           encoders: Optional[ContextEncoders] = None) -> dict:
    labelled = tables.impressions["split"].is_in(list(labelled_splits)).to_numpy()
    build_context = BuildContext(tables=tables, labelled=labelled, blocks=time_blocks(tables),
                                 focus=focus, encoders=encoders)
    return BLOCKS[name](build_context).columns


def _assert_equal(full: dict, partial: dict, rows_full: np.ndarray, rows_part: np.ndarray,
                  name: str) -> None:
    if list(full) != list(partial):
        raise AssertionError(f"{name}: columns differ")
    for column, values in full.items():
        left = np.asarray(values)[rows_full].astype(np.float64)
        right = np.asarray(partial[column])[rows_part].astype(np.float64)
        same = np.isclose(left, right, equal_nan=True, rtol=1e-5, atol=1e-6)
        if not same.all():
            raise AssertionError(f"{name}.{column}: {(~same).sum()} of {same.size} rows differ")


def check_future_rows_are_invisible(tables: Tables, cut: int, mode: Sequence[str],
                                    names: Sequence[str] = FINAL_BLOCKS) -> int:
    """Compare every block in ``names`` with and without the rows after minute ``cut``."""
    stamps = tables.impressions["ts"].to_numpy()
    scored = np.flatnonzero(stamps == cut)
    if scored.size == 0:
        raise ValueError(f"no rows at minute {cut}")
    # Keep a third of the same-minute rows, so same-minute twins disappear too.
    same_minute = scored[::3]
    keep = stamps < cut
    keep[same_minute] = True
    subset = restrict_rows(tables, keep)
    positions = np.cumsum(keep) - 1
    labelled = tables.impressions["split"].is_in(list(mode)).to_numpy()
    encoders = ContextEncoders.fit(tables.impressions, labelled)
    for name in names:
        _assert_equal(_build(tables, name, mode, same_minute, encoders),
                      _build(subset, name, mode, positions[same_minute], encoders),
                      same_minute, positions[same_minute], name)
        logger.info("cut=%d: %s ok", cut, name)
    logger.info("cut=%d: %d rows unchanged without any later row (%d of %d rows kept, "
                "catalogue rebuilt)", cut, same_minute.size, keep.sum(), keep.size)
    return int(same_minute.size)


def check_later_labels_are_invisible(tables: Tables, cut_hour: int, mode: Sequence[str]) -> int:
    """Shuffle labels of the current and later hours: rows of that hour must not move."""
    hours = tables.impressions["ts"].to_numpy().astype(np.int64) // 60
    values = tables.impressions[TARGET].cast(pl.Float64).to_numpy().copy()
    later = np.flatnonzero((hours >= cut_hour) & ~np.isnan(values))
    shuffled = values.copy()
    shuffled[later] = np.random.default_rng(cut_hour).permutation(values[later])
    column = pl.Series(TARGET, shuffled).fill_nan(None).cast(pl.UInt8)
    changed = dataclasses.replace(tables, impressions=tables.impressions.with_columns(column))
    rows = np.flatnonzero(hours == cut_hour)
    names = list(_LABEL_DEPENDENT)
    if cut_hour % 24 == 0:
        names.append("labels_day")
    for name in names:
        _assert_equal(_build(tables, name, mode, rows), _build(changed, name, mode, rows),
                      rows, rows, name)
    logger.info("hour=%d: %s unchanged after shuffling current and later labels", cut_hour, names)
    return int(rows.size)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, default=Path("work"))
    parser.add_argument("--cuts", type=int, nargs="*",
                        default=[9 * 60 + 41, 1440 + 12 * 60, 2 * 1440 + 9 * 60 + 7,
                                 2 * 1440 + 20 * 60 + 31],
                        help="minutes after which all rows are removed")
    parser.add_argument("--hours", type=int, nargs="*", default=[24, 38, 48],
                        help="hours from which labels are shuffled")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    tables = load_tables(PathsConfig(data_dir=args.data_dir, work_dir=args.work_dir))
    # Val counts as labelled here on purpose: label paths are then exercised across val
    # hours, a stricter look-ahead check.  The real modes label train rows only
    # (tests/test_units.py: test_no_mode_takes_labels_from_val_or_test).
    mode = ("train", "val")
    for cut in args.cuts:
        check_future_rows_are_invisible(tables, cut, mode)
    for cut_hour in args.hours:
        check_later_labels_are_invisible(tables, cut_hour, mode)
    logger.info("no look-ahead detected")


if __name__ == "__main__":
    main()
