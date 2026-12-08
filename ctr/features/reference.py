"""Listings known before a time block: the reference set of catalogue statistics.

The rows of a block (0 and 1 for the train days, 2 for val, 3 for test) are only
compared with listings already known when the block starts: those in the view
history, all viewed before the train period, and those shown in rows of earlier
blocks.  Relative prices are computed over this set plus the scored listing; the
per-category means that centre the embeddings over this set only.  So no statistic
looks at a later row.  Reference listings use their catalogue snapshot; it agrees with every
row and history event that shows the listing (``ctr.data.prepare`` logs any
disagreement), while the scored listing uses its own row.
"""

from typing import Dict, Sequence, Tuple

import numpy as np
import polars as pl
import torch

from ctr.data.tables import Tables

__all__ = ["NEVER", "first_known_block", "centred_vectors", "relative_price"]

NEVER = 1 << 40
_NULL_KEY = "__none__"
PRICE_GROUPS: Dict[str, Tuple[str, ...]] = {
    "subcat": ("subcategory",),
    "brand": ("subcategory", "brand"),
    "condition": ("subcategory", "__condition"),
}


def first_known_block(tables: Tables, blocks: np.ndarray) -> np.ndarray:
    """Per listing: -1 if it is in the view history, else the first block whose rows
    show it, ``NEVER`` if no row shows it."""
    first = np.full(tables.items.height, NEVER, dtype=np.int64)
    np.minimum.at(first, tables.row_item_index, blocks.astype(np.int64))
    viewed = tables.history_items
    first[viewed[viewed >= 0]] = -1
    return first


def centred_vectors(matrix: np.ndarray, categories: np.ndarray, known: np.ndarray,
                    target: torch.device) -> torch.Tensor:
    """Vectors minus the mean of the known listings of their category, L2-normalised.

    A category without known listings is left uncentred.
    """
    values = torch.from_numpy(np.array(matrix, dtype=np.float32)).to(target)
    codes = torch.from_numpy(categories.astype(np.int64)).to(target)
    reference = torch.from_numpy(np.asarray(known, dtype=bool)).to(target)
    for code in torch.unique(codes):
        members = codes == code
        basis = members & reference
        if bool(basis.any()):
            values[members] = values[members] - values[basis].mean(dim=0)
    return values / values.norm(dim=-1, keepdim=True).clamp_min(1e-8)


def _with_condition(frame: pl.DataFrame) -> pl.DataFrame:
    return frame.with_columns(pl.coalesce("condition", "condition_furniture").alias("__condition"))


def _log_price(frame: pl.DataFrame) -> np.ndarray:
    return frame.select(pl.col("price").cast(pl.Float64).clip(lower_bound=0).log1p()
                        ).to_series().to_numpy()


def _group_ids(left: pl.DataFrame, right: pl.DataFrame,
               keys: Sequence[str]) -> Tuple[np.ndarray, np.ndarray]:
    """Shared integer ids of the key combinations of two frames (null is a value)."""
    def clean(frame: pl.DataFrame) -> pl.DataFrame:
        return frame.select([pl.col(k).cast(pl.String).fill_null(_NULL_KEY) for k in keys])

    both = pl.concat([clean(left), clean(right)])
    ids = both.select(pl.struct(list(keys)).rank(method="dense")).to_series().to_numpy()
    ids = ids.astype(np.int64)
    return ids[:left.height], ids[left.height:]


def _position(reference_group: np.ndarray, reference_value: np.ndarray, group: np.ndarray,
              value: np.ndarray, inside: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Gap to the group median and average rank share of ``value``.

    The group is the reference listings with the row's key plus the scored listing
    itself when it is not among them yet (``inside`` False), as in a catalogue that
    contains it.
    """
    order = np.lexsort((reference_value, reference_group))
    sorted_group, sorted_value = reference_group[order], reference_value[order]
    levels = np.unique(np.concatenate([sorted_value, value]))
    width = levels.size + 1
    sorted_key = sorted_group * width + np.searchsorted(levels, sorted_value)
    key = group * width + np.searchsorted(levels, value)
    start = np.searchsorted(sorted_group, group, side="left")
    end = np.searchsorted(sorted_group, group, side="right")
    less = np.searchsorted(sorted_key, key, side="left") - start
    equal = np.searchsorted(sorted_key, key, side="right") - start - less
    # An empty reference group cannot hold the scored listing, whatever ``inside`` says.
    extra = ((~inside) | (end == start)).astype(np.int64)
    size = end - start + extra
    padded = np.append(sorted_value, np.nan)

    def merged(j: np.ndarray) -> np.ndarray:
        """Value at position ``j`` of the group with the scored value inserted."""
        shifted = np.where((extra == 1) & (j > less), j - 1, j)
        stored = padded[np.minimum(start + shifted, sorted_value.size)]
        return np.where((extra == 1) & (j == less), value, stored)

    median = (merged((size - 1) // 2) + merged(size // 2)) / 2.0
    rank = (less + (equal + extra + 1) / 2.0) / size
    return value - median, rank


def relative_price(items: pl.DataFrame, rows: pl.DataFrame, candidate: np.ndarray,
                   blocks: np.ndarray, first: np.ndarray) -> Dict[str, np.ndarray]:
    """Log price of each row minus the median of its group, and its rank share.

    Groups are subcategory, subcategory and brand, subcategory and condition.  For a
    row of block ``b`` the group holds the listings known before ``b`` and the scored
    listing; the row's own price and keys describe the scored listing.
    """
    items, rows = _with_condition(items), _with_condition(rows)
    item_value, row_value = _log_price(items), _log_price(rows)
    # The scored listing is already in its group only if the group could take it: known
    # before the row's block and with a price.
    inside_all = (first[candidate] < blocks) & ~np.isnan(item_value[candidate])
    columns: Dict[str, np.ndarray] = {}
    for name, keys in PRICE_GROUPS.items():
        item_group, row_group = _group_ids(items, rows, keys)
        gap = np.full(rows.height, np.nan, dtype=np.float32)
        rank = np.full(rows.height, np.nan, dtype=np.float32)
        for block in np.unique(blocks):
            scored = np.flatnonzero(blocks == block)
            # A listing without a price takes no place in the group, as in a null-aware median.
            known = np.flatnonzero((first < block) & ~np.isnan(item_value))
            g, r = _position(item_group[known], item_value[known], row_group[scored],
                             row_value[scored], inside_all[scored])
            gap[scored], rank[scored] = g, r
        rank[np.isnan(row_value)] = np.nan
        columns[f"price_gap_{name}"] = gap
        if name == "subcat":
            columns["price_rank_subcat"] = rank
    return columns
