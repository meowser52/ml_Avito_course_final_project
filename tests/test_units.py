"""Fast CPU checks of the logic that decides what goes into the submission.

Run: ``python -m tests.test_units`` (or pytest).  Checks that need torch are
skipped when it is not installed.
"""

import dataclasses
import functools
import importlib.util
import logging
import tempfile
import unittest
from pathlib import Path
from typing import Tuple

import numpy as np
import polars as pl
from sklearn.metrics import roc_auc_score

from ctr.evaluation import _SortedScores
from ctr.features.assemble import MODES, row_mask
from ctr.features.encodings import minutes_since_previous, past_counts, past_label_stats
from ctr.features.fitted import MISSING, UNSEEN, ContextEncoders, categorical_text
from ctr.features.reference import NEVER, relative_price
from ctr.models.gbdt import categorical_frame
from ctr.submit import family_blend, write_submission

logger = logging.getLogger(__name__)

_HAS_TORCH = importlib.util.find_spec("torch") is not None


def _random_log(n: int = 1500, seed: int = 0):
    rng = np.random.default_rng(seed)
    frame = pl.DataFrame({"k": rng.integers(0, 30, n).astype(str),
                          "j": rng.integers(0, 3, n).astype(str),
                          "ts": rng.integers(0, 600, n), "clicked": rng.integers(0, 2, n)})
    labelled = rng.random(n) < 0.7
    return frame, labelled


def test_past_features_match_brute_force() -> None:
    frame, labelled = _random_log()
    k, j = frame["k"].to_numpy(), frame["j"].to_numpy()
    ts, y = frame["ts"].to_numpy(), frame["clicked"].to_numpy()
    hours = ts // 60
    stats = past_label_stats(frame, ["k", "j"], labelled, hours)
    counts = past_counts(frame, ["k", "j"])
    gaps = minutes_since_previous(frame, ["k", "j"])
    for i in range(len(ts)):
        same = (k == k[i]) & (j == j[i])
        earlier_labels = same & (hours < hours[i]) & labelled
        assert stats[i, 0] == earlier_labels.sum() and stats[i, 1] == y[earlier_labels].sum()
        earlier = same & (ts < ts[i])
        assert counts[i] == earlier.sum()
        expected = ts[i] - ts[earlier].max() if earlier.any() else np.nan
        assert np.isclose(gaps[i], expected, equal_nan=True)


def test_fast_weighted_auc_matches_sklearn() -> None:
    rng = np.random.default_rng(1)
    y = (rng.random(5000) < 0.2).astype(np.int8)
    score = np.round(rng.random(5000) + 0.3 * y, 2)
    weights = rng.poisson(1.0, 5000).astype(float)
    assert abs(_SortedScores(y, score)(weights)
               - roc_auc_score(y, score, sample_weight=weights)) < 1e-12


def test_family_blend_gives_every_model_one_vote() -> None:
    logits = {"a": np.array([1.0]), "a_seed1": np.array([3.0]), "a_seed2": np.array([2.0]),
              "b": np.array([6.0])}
    assert np.isclose(family_blend(logits)[0], 4.0)


def test_submission_keeps_template_order_and_rejects_gaps() -> None:
    with tempfile.TemporaryDirectory() as folder:
        template = Path(folder) / "template.csv"
        pl.DataFrame({"row_id": ["c", "a", "b"], "click_probability": [0.5] * 3}).write_csv(template)
        target = Path(folder) / "out.csv"
        write_submission(template, ["a", "b", "c"], np.array([0.1, 0.2, 0.3]), target)
        written = pl.read_csv(target)
        assert written["row_id"].to_list() == ["c", "a", "b"]
        assert np.allclose(written["click_probability"].to_numpy(), [0.3, 0.1, 0.2])
        try:
            write_submission(template, ["a", "b", "d"], np.zeros(3), target)
        except ValueError:
            return
        raise AssertionError("a missing row_id must be rejected")


def test_no_mode_takes_labels_from_val_or_test() -> None:
    """The teachers' rule: ``clicked`` of val and test never feeds features."""
    meta = pl.DataFrame({"split": ["train"] * 4 + ["val"] * 2 + ["test"] * 2,
                         "ts": [10, 1500, 2300, 2870, 2900, 3700, 3900, 4300]})
    for name, mode in MODES.items():
        labelled = meta.filter(pl.Series(row_mask(meta, mode.labelled)))
        assert labelled.height and set(labelled["split"]) == {"train"}, name


def test_unseen_categories_become_the_first_training_category() -> None:
    import pandas as pd

    X = pd.DataFrame({"brand": np.array([-1, 3, 7, 3], dtype=np.int32),
                      "category": np.array([0, 2, 5, 1], dtype=np.int32),
                      "price": [1.0, 2.0, 3.0, 4.0]})
    known = {"brand": np.array([-1, 3], dtype=np.int32),
             "category": np.array([0, 1, 2], dtype=np.int32)}
    frame = categorical_frame(X, ["brand", "category"], known)
    assert frame["brand"].tolist() == [-1, 3, -1, 3]
    assert frame["category"].tolist() == [0, 2, 0, 1]
    # No missing codes: a booster loaded from file would send those down the missing branch.
    assert all((frame[c].cat.codes >= 0).all() for c in ["brand", "category"])
    assert X["brand"].tolist() == [-1, 3, 7, 3] and frame["price"].tolist() == X["price"].tolist()


def test_neighbour_ties_are_ordered_by_position() -> None:
    if not _HAS_TORCH:
        raise unittest.SkipTest("needs torch")
    import torch

    from ctr.features.similarity import _deterministic_top

    scores = torch.tensor([[0.5] * 6 + [0.9, 0.1]])
    positions, values = _deterministic_top(scores, 4)
    assert positions.tolist() == [[6, 0, 1, 2]]
    assert torch.allclose(values, torch.tensor([[0.9, 0.5, 0.5, 0.5]]))


def test_relative_price_matches_brute_force() -> None:
    """Median gap and rank share over listings known before the block plus the row's own."""
    from scipy.stats import rankdata

    rng = np.random.default_rng(3)
    n_items, n_rows = 80, 300
    items = pl.DataFrame({
        "price": rng.integers(0, 40, n_items) * 100,
        "subcategory": rng.choice(["a", "b", "c"], n_items),
        "brand": [None if v < 0.2 else ("x" if v < 0.6 else "y") for v in rng.random(n_items)],
        "condition": [None if v < 0.5 else "new" for v in rng.random(n_items)],
        "condition_furniture": [None if v < 0.5 else "used" for v in rng.random(n_items)],
    })
    first = rng.choice([-1, 0, 1, 2, 3, NEVER], size=n_items).astype(np.int64)
    candidate = rng.integers(0, n_items, n_rows)
    candidate = candidate[first[candidate] != NEVER]
    blocks = np.array([rng.integers(max(first[c], 0), 4) for c in candidate])
    rows = items[candidate]
    out = relative_price(items, rows, candidate, blocks, first)
    log_price = np.log1p(items["price"].to_numpy().astype(np.float64))
    keys = {"subcat": [("subcategory",)], "brand": [("subcategory",), ("brand",)],
            "condition": [("subcategory",), ("condition", "condition_furniture")]}

    def key(index: int, parts) -> tuple:
        row = items.row(index, named=True)
        return tuple(next((row[c] for c in names if row[c] is not None), None) for names in parts)

    for name, parts in keys.items():
        for i, (c, block) in enumerate(zip(candidate, blocks, strict=True)):
            members = sorted(set(np.flatnonzero(first < block)) | {int(c)})
            group = [j for j in members if key(j, parts) == key(int(c), parts)]
            values = log_price[group]
            assert np.isclose(out[f"price_gap_{name}"][i], log_price[c] - np.median(values),
                              atol=1e-5), (name, i)
            if name == "subcat":
                rank = rankdata(values)[group.index(int(c))] / len(values)
                assert np.isclose(out["price_rank_subcat"][i], rank, atol=1e-6), i


def test_context_encoders_use_fitted_rows_only() -> None:
    tables = _synthetic_tables()
    frame = tables.impressions
    train = (frame["split"] == "train").to_numpy()
    encoders = ContextEncoders.fit(frame, train)
    # Changing every val and test value leaves the fitted state unchanged.
    scrambled = frame.with_columns(pl.when(pl.Series(train)).then(pl.col("brand"))
                                   .otherwise(pl.lit("zzz")).alias("brand"))
    assert ContextEncoders.fit(scrambled, train) == encoders
    for name in ("brand", "condition_clothing", "subcategory"):
        text = categorical_text(frame, name).to_list()
        vocabulary = sorted({v for v, t in zip(text, train, strict=True) if t and v is not None})
        expected = [MISSING if v is None else vocabulary.index(v) if v in vocabulary else UNSEEN
                    for v in text]
        assert encoders.codes(frame, name).tolist() == expected, name
    assert encoders.codes(scrambled, "brand")[~train].tolist() == [UNSEEN] * int((~train).sum())
    counts = {}
    for value, fitted in zip(frame["materials"].to_list(), train, strict=True):
        for element in (value or "").strip("[]").split(","):
            if fitted and element:
                counts[element] = counts.get(element, 0) + 1
    ranked = sorted(counts, key=lambda e: (-counts[e], e))[:20]
    assert list(encoders.elements["materials"]) == ranked and len(counts) > 20


def test_label_prior_comes_from_earlier_labels_only() -> None:
    """Top of the CTR hierarchy: (clicks + 1) / (shows + 2) over labelled rows of earlier
    hours outside the row's session, so the first hour gets 1/2, not a train statistic."""
    from ctr.features import labels  # noqa: F401  (registers the block)
    from ctr.features.registry import BLOCKS, BuildContext, time_blocks

    tables = _synthetic_tables()
    frame = tables.impressions
    labelled = row_mask(frame, MODES["train"].labelled)
    context = BuildContext(tables=tables, labelled=labelled, blocks=time_blocks(tables))
    user_ctr = np.asarray(BLOCKS["labels"](context).columns["user_ctr"], dtype=np.float64)
    hours = frame["ts"].to_numpy() // 60
    clicks = frame["clicked"].fill_null(0).to_numpy().astype(np.int64)
    sessions, users = frame["session_id"].to_numpy(), frame["user_id"].to_numpy()
    first_hour = 0
    for row in range(frame.height):
        earlier = labelled & (hours < hours[row]) & (sessions != sessions[row])
        prior = (clicks[earlier].sum() + 1) / (earlier.sum() + 2)
        own = earlier & (users == users[row])     # user_ctr shrinks to the prior, strength 10
        expected = (clicks[own].sum() + 10 * prior) / (own.sum() + 10)
        assert abs(user_ctr[row] - expected) < 1e-6, (row, user_ctr[row], expected)
        first_hour += int(not earlier.any())
    assert first_hour > 0 and np.allclose(user_ctr[hours == hours[labelled].min()], 0.5)


@functools.lru_cache(maxsize=1)
def _synthetic() -> Tuple[object, tempfile.TemporaryDirectory]:
    from ctr.data.tables import load_tables
    from tests.synthetic import write_dataset

    folder = tempfile.TemporaryDirectory()
    return load_tables(write_dataset(Path(folder.name) / "raw")), folder


def _synthetic_tables():
    return _synthetic()[0]


def _busiest_minutes(tables) -> list:
    """For every time block, the minute with the most rows."""
    frame = tables.impressions.with_columns(
        pl.when(pl.col("split") == "train").then(pl.col("day_index"))
        .otherwise(pl.when(pl.col("split") == "val").then(2).otherwise(3)).alias("block"))
    counts = frame.group_by(["block", "ts"]).len().sort(["block", "len", "ts"],
                                                         descending=[False, True, False])
    return counts.group_by("block", maintain_order=True).first()["ts"].to_list()


def test_final_blocks_ignore_later_rows() -> None:
    """Every final block, on synthetic data: no later row and no later label is used."""
    if not _HAS_TORCH:
        raise unittest.SkipTest("needs torch")
    from tests.test_no_lookahead import (check_future_rows_are_invisible,
                                         check_later_labels_are_invisible)

    tables = _synthetic_tables()
    cuts = _busiest_minutes(tables)
    assert len(cuts) == 4
    for mode in (("train",), ("train", "val")):
        scored = [check_future_rows_are_invisible(tables, cut, mode) for cut in cuts]
        assert min(scored) >= 1
        for hour in sorted({cut // 60 for cut in cuts}):
            check_later_labels_are_invisible(tables, hour, mode)


def test_val_labels_reach_no_feature() -> None:
    """Blanking the val labels leaves every final feature of val and test rows bit-identical."""
    if not _HAS_TORCH:
        raise unittest.SkipTest("needs torch")
    from ctr.config import TARGET
    from ctr.experiments import FINAL_BLOCKS
    from tests.test_no_lookahead import _build

    tables = _synthetic_tables()
    frame = tables.impressions
    assert frame.filter(pl.col("split") == "val")[TARGET].null_count() == 0
    train_only = pl.when(pl.col("split") == "train").then(pl.col(TARGET)).alias(TARGET)
    blanked = dataclasses.replace(tables, impressions=frame.with_columns(train_only))
    rows = np.flatnonzero(frame["split"].to_numpy() != "train")
    encoders = ContextEncoders.fit(frame, row_mask(frame, MODES["train"].labelled))
    for name in FINAL_BLOCKS:
        seen = _build(tables, name, ("train",), rows, encoders)
        blind = _build(blanked, name, ("train",), rows, encoders)
        assert list(seen) == list(blind), name
        for column, values in seen.items():
            np.testing.assert_array_equal(np.asarray(values)[rows], np.asarray(blind[column])[rows],
                                          err_msg=f"{name}.{column}")


def test_lookahead_check_catches_catalogue_statistics() -> None:
    """Negative control: relative price over the whole catalogue fails the look-ahead check."""
    if not _HAS_TORCH:
        raise unittest.SkipTest("needs torch")
    from unittest import mock

    from ctr.features import context as context_block
    from tests.test_no_lookahead import check_future_rows_are_invisible

    def whole_catalogue(items, rows, candidate, blocks, first):
        # The former statistic: every listing of the catalogue is known to every row.
        return relative_price(items, rows, candidate, blocks, np.full_like(first, -1))

    tables = _synthetic_tables()
    caught = 0
    with mock.patch.object(context_block, "relative_price", whole_catalogue):
        for cut in _busiest_minutes(tables):
            try:
                check_future_rows_are_invisible(tables, cut, ("train",), names=("context",))
            except AssertionError:
                caught += 1
    assert caught > 0


def test_original_codes_translate_the_train_vocabulary() -> None:
    """Positions in the train vocabulary -> codes of the published models; -1/-2 stay."""
    if not _HAS_TORCH:
        raise unittest.SkipTest("needs torch")
    from ctr.infer import original_codes

    known = np.array([-1, 0, 2, 5])  # categories.npz: train nulls, then codes with gaps
    codes = np.array([0, 1, 2, MISSING, UNSEEN])
    assert original_codes(codes, known, 3).tolist() == [0, 2, 5, MISSING, UNSEEN]
    assert original_codes(np.array([1, 0]), np.array([3, 7]), 2).tolist() == [7, 3]
    try:
        original_codes(codes, known, 4)
    except ValueError:
        pass
    else:
        raise AssertionError("a vocabulary of another size was accepted")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    for name, check in sorted(globals().items()):
        if name.startswith("test_") and callable(check):
            try:
                check()
            except unittest.SkipTest as reason:
                logger.info("skip %s (%s)", name, reason)
                continue
            logger.info("ok %s", name)


if __name__ == "__main__":
    main()
