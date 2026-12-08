"""A small raw dataset with the task's schema for fast checks without the real data.

Listings appear over time: some only in the view history, others first in day 0,
day 1, val or test, so catalogue statistics computed over all splits would differ
from those over the past.  Several rows share a minute, as in the real data.
"""

from pathlib import Path
from typing import Dict, List

import numpy as np
import polars as pl

from ctr.config import CATEGORICAL_ATTRIBUTES, PathsConfig

__all__ = ["write_dataset"]

_CATEGORIES = ("bags", "chairs", "lighting", "sneakers")
# First block in which a listing is shown: -1 = only known from the view history.
_INTRO = [-1] * 20 + [0] * 15 + [1] * 10 + [2] * 8 + [3] * 7
_BLOCK_MINUTES = {0: (0, 1440), 1: (1440, 2880), 2: (2880, 3840), 3: (3840, 4320)}
_SPLIT = {0: "train", 1: "train", 2: "val", 3: "test"}


def _listing(rng: np.random.Generator, index: int) -> Dict[str, object]:
    category = _CATEGORIES[index % 4]
    attrs: Dict[str, object] = {
        name: None if rng.random() < 0.2 else f"v{rng.integers(0, 4)}"
        for name in CATEGORICAL_ATTRIBUTES}
    elements = sorted({str(e) for e in rng.integers(1, 30, size=int(rng.integers(0, 5)))})
    attrs.update(
        category=category, subcategory=f"{category}_{rng.integers(0, 2)}",
        brand=None if rng.random() < 0.15 else f"b{rng.integers(0, 4)}",
        condition=None if rng.random() < 0.3 else f"c{rng.integers(0, 3)}",
        condition_clothing=None if rng.random() < 0.5 else ('"new"' if rng.random() < 0.5 else "used"),
        materials="[" + ",".join(elements) + "]", season=f"[s{rng.integers(0, 3)}]",
        price=int(rng.integers(50, 5000)), image_count=int(rng.integers(0, 5)),
        delivery_available=bool(rng.random() < 0.5), seller_rating=float(rng.choice([4.0, 4.5, 5.0])),
        seller_reviews=int(rng.integers(0, 40)), seller_is_pro=bool(rng.random() < 0.3),
        has_image=bool(rng.random() < 0.85))
    return attrs


def write_dataset(root: Path, seed: int = 0) -> PathsConfig:
    """Write train/val/test/item_embeddings parquet files under ``root`` and prepare them."""
    from ctr.data.prepare import build_tables

    rng = np.random.default_rng(seed)
    root.mkdir(parents=True, exist_ok=True)
    listings = [_listing(rng, i) for i in range(len(_INTRO))]
    histories: List[list] = []
    for user in range(30):
        viewed: List[int] = []
        if user < 20:
            viewed = [user] + [int(i) for i in rng.integers(0, 20, size=int(rng.integers(0, 5)))]
        histories.append([dict(recency_rank=rank + 1, hours_before_training=int(rng.integers(0, 100)),
                               item_id=f"i{item}", **listings[item])
                          for rank, item in enumerate(viewed)])

    shows = [(block, item) for item, block in enumerate(_INTRO) if block >= 0]
    for block in _BLOCK_MINUTES:
        shown = [i for i, intro in enumerate(_INTRO) if intro <= block]
        shows += [(block, int(rng.choice(shown))) for _ in range({0: 110, 1: 110, 2: 70, 3: 70}[block])]
    rows: Dict[str, list] = {split: [] for split in ("train", "val", "test")}
    for number, (block, item) in enumerate(shows):
        lo, hi = _BLOCK_MINUTES[block]
        ts = int(lo + rng.integers(0, (hi - lo) // 9) * 9)   # minutes shared by several rows
        user = int(rng.integers(0, 30))
        row = dict(row_id=f"r{number}", user_id=f"u{user}", request_id=f"q{number}",
                   session_id=f"s{user}-{block}-{ts // 120}", item_id=f"i{item}",
                   day_index=ts // 1440, hour=ts % 1440 // 60, minute=ts % 60,
                   history_count=len(histories[user]), **listings[item],
                   history=histories[user])
        if block < 3:
            row["clicked"] = int(rng.random() < 0.25)
        rows[_SPLIT[block]].append(row)
    for split, records in rows.items():
        frame = pl.DataFrame(records, infer_schema_length=None)
        if split != "test":
            frame = frame.with_columns(pl.col("clicked").cast(pl.UInt8))
        frame.write_parquet(root / f"{split}.parquet")
        template = {"val": "val_predictions.csv", "test": "sample_submission.csv"}.get(split)
        if template:
            frame.select("row_id").with_columns(pl.lit(0.0).alias("click_probability")).write_csv(
                root / template)

    def vectors(width: int, empty: np.ndarray) -> list:
        values = rng.normal(size=(len(_INTRO), width)).astype(np.float32)
        values /= np.linalg.norm(values, axis=1, keepdims=True)
        values[empty] = 0.0
        return values.tolist()

    no_image = np.array([not listing["has_image"] for listing in listings])
    pl.DataFrame({"item_id": [f"i{i}" for i in range(len(_INTRO))],
                  "text_embedding": vectors(384, np.zeros(len(_INTRO), dtype=bool)),
                  "image_embedding": vectors(512, no_image)}).write_parquet(
        root / "item_embeddings.parquet")
    paths = PathsConfig(data_dir=root, work_dir=root / "work")
    build_tables(paths)
    return paths
