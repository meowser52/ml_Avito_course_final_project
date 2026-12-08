"""Embedding features: similarity to history, content PCA and neighbour click rates."""

import logging
from typing import Dict, Tuple

import numpy as np
import polars as pl
import torch

from ctr.config import TARGET
from ctr.data.tables import Tables
from ctr.features.context import encode_codes
from ctr.features.reference import centred_vectors, first_known_block
from ctr.features.registry import BuildContext, FeatureBlock, register_block

__all__ = ["similarity_block", "content_block", "knn_block", "device"]

logger = logging.getLogger(__name__)

_BATCH = 4096
_QUERY_BATCH = 1024
_SIMILARITY_NAMES = ("max", "mean", "last", "top3", "centroid", "cat_max", "cat_mean")


def device(min_free_gb: float = 4.0) -> torch.device:
    """CUDA when the card has room (the server is shared), otherwise CPU."""
    if torch.cuda.is_available():
        free, _ = torch.cuda.mem_get_info()
        if free >= min_free_gb * 2**30:
            return torch.device("cuda")
        logger.warning("only %.1f GiB free on GPU, building features on CPU", free / 2**30)
    return torch.device("cpu")


def _normalise(matrix: torch.Tensor) -> torch.Tensor:
    return matrix / matrix.norm(dim=-1, keepdim=True).clamp_min(1e-8)


def _history_similarity(tables: Tables, vectors: torch.Tensor, prefix: str, rows: np.ndarray,
                        out: Dict[str, np.ndarray]) -> None:
    """Fill ``out[prefix_*]`` at ``rows`` with candidate-to-history similarity summaries."""
    history_row = tables.row_history_index
    has = rows[history_row[rows] >= 0]
    where = vectors.device
    history = torch.from_numpy(tables.history_items[history_row[has]]).to(where)
    candidate = torch.from_numpy(tables.row_item_index[has]).to(where)
    category = torch.from_numpy(
        encode_codes(tables.items["category"]).astype(np.int64)).to(where)
    usable = vectors.abs().sum(dim=1) > 0
    for start in range(0, has.size, _BATCH):
        index = history[start:start + _BATCH]
        target = candidate[start:start + _BATCH]
        safe = index.clamp_min(0)
        mask = (index >= 0) & usable[safe] & usable[target][:, None]
        query = vectors[target]
        keys = vectors[safe]
        cos = torch.einsum("bd,bkd->bk", query, keys)
        count = mask.sum(dim=1)
        filled = cos.masked_fill(~mask, -2.0)
        top = filled.topk(3, dim=1).values
        top_mask = top > -1.5
        centroid = _normalise((keys * mask[:, :, None]).sum(dim=1))
        same = mask & (category[safe] == category[target][:, None])
        same_count = same.sum(dim=1)
        batch = {
            "max": filled.max(dim=1).values,
            "mean": (cos * mask).sum(dim=1) / count.clamp_min(1),
            "last": filled[:, 0],
            "top3": (top * top_mask).sum(dim=1) / top_mask.sum(dim=1).clamp_min(1),
            "centroid": (centroid * query).sum(dim=1),
            "cat_max": cos.masked_fill(~same, -2.0).max(dim=1).values,
            "cat_mean": (cos * same).sum(dim=1) / same_count.clamp_min(1),
        }
        invalid = {"cat_max": same_count == 0, "cat_mean": same_count == 0,
                   "last": ~mask[:, 0]}
        for name, values in batch.items():
            values = values.masked_fill(invalid.get(name, count == 0), float("nan"))
            out[f"{prefix}_{name}"][has[start:start + _BATCH]] = values.cpu().numpy()


def _scored_rows(context: BuildContext) -> np.ndarray:
    size = context.tables.impressions.height
    return np.arange(size) if context.focus is None else np.unique(context.focus)


@register_block("similarity")
def similarity_block(context: BuildContext) -> FeatureBlock:
    """Similarity of the candidate to the device's view history.

    ``text_sim``/``image_sim`` use the raw vectors.  ``textc_sim``/``imagec_sim`` first
    subtract the category mean of the listings known before the row's time block.
    """
    tables = context.tables
    categories = encode_codes(tables.items["category"])
    first = first_known_block(tables, context.blocks)
    rows = _scored_rows(context)
    # One device for the whole block: free memory on the shared card can change between calls.
    where = device()
    text = torch.from_numpy(tables.text.copy()).to(where)
    image = torch.from_numpy(tables.image.copy()).to(where)
    no_image = image.abs().sum(dim=1) == 0
    columns: Dict[str, np.ndarray] = {
        f"{prefix}_{name}": np.full(tables.impressions.height, np.nan, dtype=np.float32)
        for prefix in ("text_sim", "image_sim", "textc_sim", "imagec_sim")
        for name in _SIMILARITY_NAMES}
    _history_similarity(tables, text, "text_sim", rows, columns)
    _history_similarity(tables, image, "image_sim", rows, columns)
    for block in np.unique(context.blocks[rows]):
        part = rows[context.blocks[rows] == block]
        known = first < block
        _history_similarity(tables, centred_vectors(tables.text, categories, known, where),
                            "textc_sim", part, columns)
        centred = centred_vectors(tables.image, categories, known, where)
        centred[no_image] = 0.0
        _history_similarity(tables, centred, "imagec_sim", part, columns)
    return FeatureBlock(columns=columns)


def _pca(matrix: np.ndarray, components: int) -> np.ndarray:
    values = torch.from_numpy(matrix.copy()).to(device())
    values = values - values.mean(dim=0)
    covariance = values.T @ values / (values.shape[0] - 1)
    _, vectors = torch.linalg.eigh(covariance.double())
    basis = vectors[:, -components:].flip(1).float()
    return (values @ basis).cpu().numpy()


@register_block("content")
def content_block(context: BuildContext) -> FeatureBlock:
    tables = context.tables
    candidate = tables.row_item_index
    columns: Dict[str, np.ndarray] = {}
    for prefix, matrix in (("text", tables.text), ("image", tables.image)):
        reduced = _pca(matrix, 32)[candidate]
        for i in range(reduced.shape[1]):
            columns[f"{prefix}_pc{i:02d}"] = reduced[:, i].astype(np.float32)
    return FeatureBlock(columns=columns)


def _deterministic_top(scores: torch.Tensor, k: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Top-k of scores rounded to 1e-5, ties broken by pool position.

    About 3% of listings share an identical text vector, and listings without a
    photo all get the same centred image vector (hundreds of ties), so plain
    ``topk`` picks arbitrarily.  Scores are rounded to 1e-5 and ties ordered by
    position over the whole pool, so repeated runs on one machine give the same
    neighbours.  Float32 dot products on CPU and GPU differ in the last bits, so a
    score next to a rounding step can land on its other side, and at the k-th place
    this changes a neighbour: on the task data the pooled neighbour statistics of
    8 to 72 of the 400 000 val and test rows, depending on the space and k, differ
    between features built on a GPU and on a CPU.
    """
    position = torch.arange(scores.shape[1], device=scores.device, dtype=torch.float64)
    key = torch.round(scores.double() * 1e5) * 1e7 - position
    top = key.topk(min(k, scores.shape[1]), dim=1).indices
    return top, scores.gather(1, top)


def _neighbours(vectors: torch.Tensor, categories: np.ndarray, pool_mask: np.ndarray,
                k: int) -> Tuple[torch.Tensor, np.ndarray]:
    """For every listing the ``k`` most similar pool listings of its category (not itself).

    Listings are queried in fixed chunks of the item order against the whole pool, and
    other categories are masked out.  The arithmetic for a listing is then the same
    whatever other listings exist or whatever category they have, so its neighbours
    are too.
    """
    where = vectors.device
    size = vectors.shape[0]
    result = torch.full((size, k), -1, dtype=torch.long, device=where)
    nearest = torch.full((size,), float("nan"), device=where)
    pool = torch.from_numpy(np.flatnonzero(pool_mask)).to(where)
    if pool.numel() == 0:
        return result, nearest.cpu().numpy()
    codes = torch.from_numpy(categories.astype(np.int64)).to(where)
    keys, pool_codes = vectors[pool], codes[pool]
    for start in range(0, size, _QUERY_BATCH):
        batch = torch.arange(start, min(start + _QUERY_BATCH, size), device=where)
        scores = vectors[batch] @ keys.T
        excluded = (codes[batch][:, None] != pool_codes[None, :]) | (batch[:, None] == pool[None, :])
        found, best = _deterministic_top(scores.masked_fill(excluded, -2.0), k)
        found = torch.where(best > -1.5, pool[found], -1)
        result[batch, :found.shape[1]] = found
        nearest[batch] = torch.where(best[:, 0] > -1.5, best[:, 0], float("nan"))
    return result, nearest.cpu().numpy()


def _counts_before_hour(context: BuildContext, hours: np.ndarray) -> np.ndarray:
    """``[item, hour, (shows, clicks)]`` over labelled rows of strictly earlier hours."""
    tables = context.tables
    n_hours = int(hours.max()) + 1
    use = context.labelled
    flat = tables.row_item_index[use] * n_hours + hours[use]
    clicks = tables.impressions[TARGET].to_numpy()[use].astype(np.float64)
    size = tables.items.height * n_hours
    counts = np.stack([np.bincount(flat, minlength=size),
                       np.bincount(flat, weights=clicks, minlength=size)], axis=1)
    counts = counts.reshape(tables.items.height, n_hours, 2).astype(np.float32)
    cumulative = counts.cumsum(axis=1)
    return np.concatenate([np.zeros_like(cumulative[:, :1]), cumulative[:, :-1]], axis=1)


def _own_session_labels(context: BuildContext,
                        hours: np.ndarray) -> Dict[int, Tuple[np.ndarray, ...]]:
    """Per hour: (row, item, click) of the row's session labelled in earlier hours."""
    tables = context.tables
    session = tables.impressions["session_id"].rank(method="dense").to_numpy()
    clicks = np.nan_to_num(tables.impressions[TARGET].cast(pl.Float64).to_numpy())
    use = context.labelled
    seen = pl.DataFrame({"session": session[use], "item": tables.row_item_index[use],
                         "seen_hour": hours[use], "click": clicks[use]})
    rows = pl.DataFrame({"session": session, "row": np.arange(session.size), "hour": hours})
    pairs = rows.join(seen, on="session").filter(pl.col("seen_hour") < pl.col("hour"))
    return {int(hour): (part["row"].to_numpy(), part["item"].to_numpy(),
                        part["click"].to_numpy())
            for (hour,), part in pairs.group_by(["hour"])}


def _session_share(neighbours: torch.Tensor, candidates: np.ndarray, rows: np.ndarray,
                   pairs: Tuple[np.ndarray, ...]) -> np.ndarray:
    """``[row, (shows, clicks)]`` that the own session added to the pooled counts."""
    out = np.zeros((rows.size, 2), dtype=np.float32)
    local = np.searchsorted(rows, pairs[0])
    near = neighbours[torch.from_numpy(candidates[local]).to(neighbours.device)]
    own_items = torch.from_numpy(pairs[1].copy()).to(neighbours.device)
    hit = (near == own_items[:, None]).any(dim=1)
    hit = hit.cpu().numpy()
    np.add.at(out[:, 0], local[hit], 1.0)
    np.add.at(out[:, 1], local[hit], pairs[2][hit].astype(np.float32))
    return out


@register_block("knn")
def knn_block(context: BuildContext) -> FeatureBlock:
    """Pooled click rate of the nearest listings over labelled rows of earlier hours.

    Neighbours are searched hour by hour among listings that already had labelled
    impressions then, so the neighbour set itself never looks into the future.  The
    vectors are centred on the category means of the listings known before the
    hour's time block.
    """
    tables = context.tables
    categories = encode_codes(tables.items["category"])
    candidate = tables.row_item_index
    hours = tables.impressions["ts"].to_numpy().astype(np.int64) // 60
    before = _counts_before_hour(context, hours)
    first = first_known_block(tables, context.blocks)
    hour_block = np.zeros(int(hours.max()) + 1, dtype=np.int64)
    hour_block[hours] = context.blocks
    if not np.array_equal(hour_block[hours], context.blocks):
        # The centring reference is looked up by hour: in an hour shared by two time
        # blocks, rows of one block would be centred with the other block's reference,
        # e.g. rows of the earlier block on listings first shown in their own block.
        raise ValueError("knn: an hour holds rows of two time blocks")
    spaces = (("text", tables.text, (50, 200)), ("image", tables.image, (100,)))
    where = device()
    columns: Dict[str, np.ndarray] = {}
    for prefix, _, sizes in spaces:
        columns[f"knn_{prefix}_top1_sim"] = np.full(candidate.size, np.nan, dtype=np.float32)
        for k in sizes:
            columns[f"knn_{prefix}{k}_ctr"] = np.full(candidate.size, np.nan, dtype=np.float32)
            columns[f"knn_{prefix}{k}_n"] = np.zeros(candidate.size, dtype=np.float32)
    own = _own_session_labels(context, hours)
    wanted = hours if context.focus is None else hours[context.focus]
    prepared_block, prepared = None, []
    found_before: Dict[str, Tuple[np.ndarray, torch.Tensor, np.ndarray]] = {}
    for hour in np.unique(wanted):
        counts = before[:, hour]
        total = counts.sum(axis=0)
        if total[0] == 0:
            continue
        if hour_block[hour] != prepared_block:
            prepared_block = hour_block[hour]
            known = first < prepared_block
            prepared = [(prefix, centred_vectors(matrix, categories, known, where), sizes)
                        for prefix, matrix, sizes in spaces]
            found_before = {}
        rows = np.flatnonzero(hours == hour)
        items = candidate[rows]
        prior = total[1] / total[0]
        pool_mask = counts[:, 0] > 0
        for prefix, vectors, sizes in prepared:
            # Every listing is queried, not only those of this hour, so the result does
            # not depend on which rows are present.  Val and test hours share one pool.
            cached = found_before.get(prefix)
            if cached is not None and np.array_equal(cached[0], pool_mask):
                neighbours, nearest = cached[1], cached[2]
            else:
                neighbours, nearest = _neighbours(vectors, categories, pool_mask, max(sizes))
                found_before[prefix] = (pool_mask, neighbours, nearest)
            columns[f"knn_{prefix}_top1_sim"][rows] = nearest[items]
            counts_t = torch.from_numpy(counts).to(neighbours.device)
            gathered = counts_t[neighbours.clamp_min(0)] * (neighbours >= 0)[:, :, None]
            for k in sizes:
                pooled = gathered[:, :k].sum(dim=1).cpu().numpy()[items]
                if hour in own:
                    pooled = pooled - _session_share(neighbours[:, :k], items, rows, own[hour])
                columns[f"knn_{prefix}{k}_ctr"][rows] = (
                    (pooled[:, 1] + 20.0 * prior) / (pooled[:, 0] + 20.0))
                columns[f"knn_{prefix}{k}_n"][rows] = np.log1p(pooled[:, 0])
    return FeatureBlock(columns=columns)
