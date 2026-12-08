"""Encoders of the context block: fitted on the training rows, then frozen.

Categorical values become positions in a sorted vocabulary, and the list columns
become indicators of their most frequent elements.  Both are fitted on the rows
whose labels the mode may use (the train rows for the final models) and applied
unchanged to every row, as a deployed model would be.  A row of val or test is
therefore encoded from its own values and the train rows before it only.
"""

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
import polars as pl

from ctr.config import CATEGORICAL_ATTRIBUTES

__all__ = ["MISSING", "UNSEEN", "LIST_COLUMNS", "ContextEncoders", "categorical_text",
           "list_elements"]

MISSING = -1
UNSEEN = -2
MAX_ELEMENTS = 20
LIST_COLUMNS: Tuple[str, ...] = ("materials", "season")


def categorical_text(frame: pl.DataFrame, name: str) -> pl.Series:
    """The value of a categorical column as text (quotes of clothing condition removed)."""
    values = frame[name]
    if name == "condition_clothing":
        values = values.str.strip_chars('"')
    return values.cast(pl.String)


def list_elements(values: pl.Series) -> pl.Series:
    """Elements of a ``[a,b]`` string as a list column."""
    return (values.fill_null("").str.strip_chars("[]").str.split(",")
            .list.eval(pl.element().filter(pl.element() != "")))


@dataclass(frozen=True)
class ContextEncoders:
    """Sorted vocabulary per categorical column and kept elements per list column."""

    vocabulary: Dict[str, Tuple[str, ...]]
    elements: Dict[str, Tuple[str, ...]]

    @classmethod
    def fit(cls, frame: pl.DataFrame, rows: np.ndarray) -> "ContextEncoders":
        """Fit on the rows of ``frame`` where ``rows`` is True."""
        fitted = frame.filter(pl.Series(np.asarray(rows, dtype=bool)))
        vocabulary = {name: tuple(categorical_text(fitted, name).drop_nulls().unique()
                                  .sort().to_list())
                      for name in CATEGORICAL_ATTRIBUTES}
        elements = {}
        for name in LIST_COLUMNS:
            exploded = list_elements(fitted[name]).explode().drop_nulls().alias("element")
            counts = exploded.value_counts(name="count")
            top = counts.sort(["count", "element"], descending=[True, False]).head(MAX_ELEMENTS)
            elements[name] = tuple(top["element"].to_list())
        return cls(vocabulary=vocabulary, elements=elements)

    def codes(self, frame: pl.DataFrame, name: str) -> np.ndarray:
        """Vocabulary position; ``MISSING`` for null, ``UNSEEN`` for a value not fitted."""
        text = categorical_text(frame, name)
        lookup = pl.DataFrame({"__value": list(self.vocabulary[name])},
                              schema={"__value": pl.String}).with_row_index("__code")
        joined = (pl.DataFrame({"__value": text}).with_row_index("__row")
                  .join(lookup, on="__value", how="left").sort("__row"))
        codes = joined["__code"].cast(pl.Int64).fill_null(UNSEEN).to_numpy().copy()
        codes[text.is_null().to_numpy()] = MISSING
        return codes.astype(np.int32)

    def indicators(self, frame: pl.DataFrame, name: str) -> Dict[str, np.ndarray]:
        """One int8 column per kept element of list column ``name``."""
        parts = list_elements(frame[name])
        return {f"{name}_has_{element}": parts.list.contains(element).to_numpy().astype(np.int8)
                for element in self.elements[name]}
