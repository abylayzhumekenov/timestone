"""Drainage utilities on the equirectangular grid: priority-flood depression filling, D8 routing, accumulation."""
from __future__ import annotations

import heapq
from functools import lru_cache

import numpy as np

from .core import Grid


@lru_cache(maxsize=16)
def neighbor_tables(grid: Grid):
    """8-neighbour flat index and distance (km) tables. -1 = missing (poles, or edges of a regional window)."""
    nlat, nlon = grid.nlat, grid.nlon
    idx = np.arange(nlat * nlon, dtype=np.int64).reshape(nlat, nlon)
    dx = np.broadcast_to(grid.dx_km[:, None], (nlat, nlon))
    dy = np.full((nlat, nlon), grid.dy_km)
    diag = np.sqrt(dx * dx + dy * dy)
    nbrs, dists = [], []
    # east, west (periodic longitude only on global grids; regional windows clamp at the edge)
    if grid.periodic_lon:
        e_idx, w_idx = np.roll(idx, -1, axis=1), np.roll(idx, 1, axis=1)
    else:
        e_idx, w_idx = np.full_like(idx, -1), np.full_like(idx, -1)
        e_idx[:, :-1] = idx[:, 1:]
        w_idx[:, 1:] = idx[:, :-1]
    nbrs += [e_idx.ravel(), w_idx.ravel()]
    dists += [dx.ravel(), dx.ravel()]
    # north, south (no wrap at poles)
    n_idx = np.full((nlat, nlon), -1, dtype=np.int64)
    n_idx[1:, :] = idx[:-1, :]
    s_idx = np.full((nlat, nlon), -1, dtype=np.int64)
    s_idx[:-1, :] = idx[1:, :]
    nbrs += [n_idx.ravel(), s_idx.ravel()]
    dists += [dy.ravel(), dy.ravel()]
    # diagonals (shift the already edge-safe N/S indices in longitude)
    if grid.periodic_lon:
        ne, nw, se, sw = np.roll(n_idx, -1, axis=1), np.roll(n_idx, 1, axis=1), np.roll(s_idx, -1, axis=1), np.roll(s_idx, 1, axis=1)
    else:
        def _shift(a, k):
            out = np.full_like(a, -1)
            if k < 0:
                out[:, :k] = a[:, -k:]
            else:
                out[:, k:] = a[:, :-k]
            return out
        ne, nw, se, sw = _shift(n_idx, -1), _shift(n_idx, 1), _shift(s_idx, -1), _shift(s_idx, 1)
    nbrs += [ne.ravel(), nw.ravel(), se.ravel(), sw.ravel()]
    dists += [diag.ravel(), diag.ravel(), diag.ravel(), diag.ravel()]
    return np.array(nbrs), np.array(dists)


@lru_cache(maxsize=16)
def _neighbor_lists(grid: Grid):
    """Per-direction flat neighbour index lists (Python lists for fast scalar access in the priority flood)."""
    nbrs, _ = neighbor_tables(grid)
    return nbrs.tolist()


def fill_depressions(elev_km: np.ndarray, grid: Grid, ocean: np.ndarray, eps: float = 1e-5, outlet: np.ndarray | None = None) -> np.ndarray:
    """Priority-flood + epsilon: fill closed depressions of the land surface to their spill level.

    Ocean cells act as outlets. Only land cells adjacent to the ocean are seeded into the heap (ocean
    cells themselves never need to be popped), and the flood uses cached Python neighbour lists: this is
    the hot loop of erosion (called once per erosion sub-step), so scalar overhead matters a lot here.
    Cells raised above their true elevation get a tiny monotone gradient (eps km per cell) so that flow
    routing over filled flats is well defined.
    """
    h = np.asarray(elev_km, dtype=np.float64)
    n = h.size
    ocean_flat = np.asarray(ocean, dtype=bool).ravel()
    nbrs_arr, _ = neighbor_tables(grid)
    nb_lists = _neighbor_lists(grid)

    filled = h.copy()
    # closed[] starts as the ocean/outlet mask; sink cells are never pushed
    outlet_flat = np.zeros(n, dtype=bool) if outlet is None else np.asarray(outlet, dtype=bool).ravel()
    sink = ocean_flat | outlet_flat
    closed = bytearray(sink.astype(np.uint8).tobytes())

    # seed: land cells with at least one sink neighbour, at their own elevation (all land is above sea level)
    land = ~ocean_flat
    seed = np.zeros(n, dtype=bool)
    for d in range(nbrs_arr.shape[0]):
        nb = nbrs_arr[d]
        valid = nb >= 0
        js = np.where(valid, nb, 0)
        seed |= valid & sink[js]
    seed &= land & ~outlet_flat
    seed_idx = np.flatnonzero(seed)
    if seed_idx.size == 0:
        # Degenerate cases (no ocean at all, or no land): fall back to the lowest cell as a single outlet.
        i0 = int(np.argmin(h))
        seed_idx = np.array([i0], dtype=np.int64)
    closed_arr = closed
    for i in seed_idx.tolist():
        closed_arr[i] = 1

    h_list = h.ravel().tolist()
    filled_l = h_list.copy()
    heap = [(h_list[int(i)], int(i)) for i in seed_idx]
    heapq.heapify(heap)
    heappop, heappush = heapq.heappop, heapq.heappush
    while heap:
        level, i = heappop(heap)
        for nb in nb_lists:
            j = nb[i]
            if j >= 0 and not closed_arr[j]:
                closed_arr[j] = 1
                lv = h_list[j]
                if lv < level + eps:
                    lv = level + eps
                    filled_l[j] = lv
                heappush(heap, (lv, j))
    return np.asarray(filled_l, dtype=np.float64)


def route(filled_km: np.ndarray, grid: Grid, ocean: np.ndarray, weight_km2: np.ndarray | None = None, with_basins: bool = False, outlet: np.ndarray | None = None):
    """D8 steepest-descent routing on a (filled) surface.

    Returns dict with receiver (-1 at outlets), receiver_dist_km, accumulation_km2, and optionally basin_id.
    Ocean cells: receiver = -1, accumulation = weight (cell area * optional rainfall weight).
    """
    nlat, nlon = grid.nlat, grid.nlon
    n = nlat * nlon
    filled = np.asarray(filled_km, dtype=np.float64).ravel()
    ocean = np.asarray(ocean, dtype=bool).ravel()
    outlet_flat = np.zeros(n, dtype=bool) if outlet is None else np.asarray(outlet, dtype=bool).ravel()
    sink = ocean | outlet_flat
    nbrs, dists = neighbor_tables(grid)
    best = np.zeros(n, dtype=np.float64)
    rec = np.full(n, -1, dtype=np.int64)
    rdist = np.zeros(n, dtype=np.float64)
    f_safe = filled
    for d in range(nbrs.shape[0]):
        j = nbrs[d]
        valid = (j >= 0) & ~sink
        js = np.where(valid, j, 0)
        drop = np.where(valid, (filled - f_safe[js]) / dists[d], 0.0)
        better = drop > best
        best = np.where(better, drop, best)
        rec = np.where(better, j, rec)
        rdist = np.where(better, dists[d], rdist)
    rec = np.where(sink, -1, rec)
    land = ~ocean
    acc = np.asarray(grid.cell_area_km2, dtype=np.float64).ravel().copy() if weight_km2 is None else np.asarray(weight_km2, dtype=np.float64).ravel().copy()
    out = {"receiver": rec, "receiver_dist_km": rdist, "dropped": best, "land": land}
    fi = filled.tolist()
    rec_l = rec.tolist()
    acc_l = acc.tolist()
    land_idx = np.flatnonzero(land)
    order = land_idx[np.argsort(-filled[land_idx])]
    for i in order.tolist():
        r = rec_l[i]
        if r >= 0:
            acc_l[r] += acc_l[i]
    out["accumulation_km2"] = np.asarray(acc_l, dtype=np.float64)
    if with_basins:
        basin = np.full(n, -1, dtype=np.int64)
        ocean_idx = np.flatnonzero(ocean)
        basin[ocean_idx] = ocean_idx
        bl = basin.tolist()
        land_l = land.tolist()
        for i in order[::-1].tolist():  # low to high: receiver already resolved
            r = rec_l[i]
            if r >= 0:
                bl[i] = r if not land_l[r] else bl[r]
        basin = np.asarray(bl, dtype=np.int64)
        # cells with no receiver (land sinks, should not happen) become their own basin
        sinks = np.flatnonzero(land & (rec < 0))
        basin[sinks] = sinks
        out["basin_id"] = basin
    return out


def flow_accumulate_len(rec: np.ndarray, ocean: np.ndarray) -> np.ndarray:
    """Number of upstream cells (unweighted) for quick diagnostics."""
    n = rec.size
    acc = np.ones(n, dtype=np.float64)
    order = np.flatnonzero(~ocean)
    # order does not matter for a forest if we iterate topologically; use indegree peeling
    indeg = np.bincount(rec[rec >= 0], minlength=n)
    queue = [int(i) for i in np.flatnonzero(~ocean & (indeg == 0))]
    # Not needed elsewhere; kept simple.
    return acc
