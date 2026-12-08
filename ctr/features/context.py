"""Attributes of the shown listing itself (available without any history)."""

from typing import Dict, List

import numpy as np
import polars as pl

from ctr.config import CATEGORICAL_ATTRIBUTES
from ctr.features.fitted import LIST_COLUMNS, ContextEncoders
from ctr.features.reference import first_known_block, relative_price
from ctr.features.registry import BuildContext, FeatureBlock, register_block

__all__ = ["encode_codes", "context_block"]


def encode_codes(values: pl.Series) -> np.ndarray:
    """Dense integer codes for equality tests between listings; nulls become -1.

    Callers only compare two codes of the same column, so the numbering itself never
    reaches a feature value.  Codes fed to the models come from ``ContextEncoders``.
    """
    text = values.cast(pl.String)
    codes = text.rank(method="dense").cast(pl.Int64) - 1
    return codes.fill_null(-1).to_numpy().astype(np.int32)


def _relative_price(context: BuildContext) -> Dict[str, np.ndarray]:
    """Price position among listings known before the row's time block."""
    tables = context.tables
    first = first_known_block(tables, context.blocks)
    return relative_price(tables.items, tables.impressions, tables.row_item_index,
                          context.blocks, first)


@register_block("context")
def context_block(context: BuildContext) -> FeatureBlock:
    frame = context.tables.impressions
    encoders = context.encoders or ContextEncoders.fit(frame, context.labelled)
    columns: Dict[str, np.ndarray] = {}
    categorical: List[str] = []

    clothing = frame["condition_clothing"]
    columns["condition_quoted"] = clothing.fill_null("").str.starts_with('"').to_numpy().astype(
        np.int8)
    for name in CATEGORICAL_ATTRIBUTES:
        columns[name] = encoders.codes(frame, name)
        categorical.append(name)
    for name in LIST_COLUMNS:
        columns.update(encoders.indicators(frame, name))

    columns["price"] = frame["price"].to_numpy().astype(np.float32)
    columns["log_price"] = np.log1p(np.maximum(columns["price"], 0.0))
    columns.update(_relative_price(context))
    for name in ("image_count", "seller_rating", "seller_reviews", "history_count"):
        columns[name] = frame[name].cast(pl.Float32).fill_null(float("nan")).to_numpy()
    for name in ("delivery_available", "seller_is_pro", "has_image"):
        columns[name] = frame[name].cast(pl.Int8).fill_null(-1).to_numpy()
    return FeatureBlock(columns=columns, categorical=categorical)
