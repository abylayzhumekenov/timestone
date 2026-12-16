"""Node: minerals. Timestone enrichment: primary (tectonic/hydrothermal) + placer (fluvial) deposits."""
from __future__ import annotations

import numpy as np
from scipy import ndimage

from ..core import Ctx, regrid, register
from ..noise import blob_noise as _blob_noise

DEFAULTS = {
    "primary_activity_boost": 1.35,
    "primary_noise": 0.11,
    "primary_boundary_boost": 0.25,
    "background_log": 0.30,
    "placer_strength": 1.25,
    "class_thresholds": [2.0, 12.0, 60.0],  # anomalous / subeconomic / ore-grade enrichment factors
    "seed_offset": 0,
}
_FLOATS = tuple(k for k, v in DEFAULTS.items() if isinstance(v, float))


def _primary_on(grid, p: dict, act: np.ndarray, conv: np.ndarray, rng) -> np.ndarray:
    xyz = grid.xyz.reshape(-1, 3)
    n_low = _blob_noise(rng, xyz, [(38.0, 12, 0.55), (16.0, 30, 0.30), (6.0, 70, 0.15)])
    n_mid = _blob_noise(rng, xyz, [(14.0, 30, 0.5), (6.0, 80, 0.3), (2.5, 180, 0.2)])
    n_hi = _blob_noise(rng, xyz, [(7.0, 60, 0.45), (3.0, 140, 0.33), (1.2, 300, 0.22)])
    index = np.clip((act - 0.5) / 0.9, 0.0, 1.5)
    logE = (
        p["background_log"] * 0.3
        + 0.10 * n_low
        + 0.10 * n_mid
        + (index ** 2.2) * (p["primary_activity_boost"] + 0.70 * n_hi + 0.45 * n_mid)
        + p["primary_boundary_boost"] * conv * index
    )
    logE = np.clip(logE, 0.0, 3.2)
    return (10.0 ** logE).reshape(grid.shape)


@register(
    "minerals",
    inputs=("lithosphere", "terrain", "hydrology"),
    gate=False,
    description="Timestone deposits: activity-driven primary enrichment plus placer concentration along rivers downstream.",
    defaults=DEFAULTS,
    floats=_FLOATS,
    ints=("seed_offset",),
)
def run(ctx: Ctx, p: dict, inputs: dict, out_dir) -> tuple[dict, dict]:
    g = ctx.grid
    nlat, nlon = g.nlat, g.nlon
    litho = inputs["lithosphere"]
    terrain = inputs["terrain"]
    hydro = inputs["hydrology"]
    lgrid = litho.grid
    tgrid = terrain.grid
    hgrid = hydro.grid

    def regrid_inputs(dst):
        same_t = tgrid.spec() == dst.spec()
        same_l = lgrid.spec() == dst.spec()
        elev_a = regrid(terrain.array("elevation_km").astype(np.float64), tgrid, dst) if not same_t else terrain.array("elevation_km").astype(np.float64)
        erosion_a = np.maximum(regrid(terrain.array("erosion_km").astype(np.float64), tgrid, dst) if not same_t else terrain.array("erosion_km").astype(np.float64), 0.0)
        act_a = np.clip(regrid(litho.array("tectonic_activity").astype(np.float64), lgrid, dst) if not same_l else litho.array("tectonic_activity").astype(np.float64), 0.0, 1.5).ravel()
        conv_a = ((regrid(litho.array("boundary_type"), lgrid, dst, nearest=True) if not same_l else litho.array("boundary_type")) == 1).astype(np.float64).ravel()
        return elev_a, erosion_a, act_a, conv_a

    elev, erosion, act, conv = regrid_inputs(g)
    land = (elev > 0).ravel()
    rng = ctx.rng("minerals", "timestone", int(p["seed_offset"]))
    primary = _primary_on(g, p, act, conv, rng)

    # Placer: routed on the hydrology grid's D8 network. If this node runs on a different grid, the
    # placer is computed on the hydrology grid from resampled elevation/erosion/activity and then
    # bilinearly resampled; receiver indices are never interpolated across grids.
    if hgrid.spec() == g.spec():
        h_elev, h_erosion, h_land = elev, erosion, land
        h_primary = primary.ravel()
        h_rng = ctx.rng("minerals", "placer", int(p["seed_offset"]))
    else:
        h_elev, h_erosion, h_act, h_conv = regrid_inputs(hgrid)
        h_land = (h_elev > 0).ravel()
        h_rng = ctx.rng("minerals", "timestone", "placer-grid", int(p["seed_offset"]), hgrid.spec())
        h_primary = _primary_on(hgrid, p, h_act, h_conv, h_rng).ravel()
    h_elev2d = h_elev.reshape(hgrid.shape)
    rec = hydro.array("receiver").astype(np.int64).ravel()
    filled = hydro.array("filled_elevation_km").astype(np.float64).ravel()
    cell_area = hgrid.cell_area_km2.ravel().astype(np.float64)
    src = np.where(h_land, np.maximum(h_primary - 1.0, 0.0) * (h_erosion.ravel() + 0.02) * cell_area, 0.0)
    flux = src.copy()
    land_idx = np.flatnonzero(h_land)
    order = land_idx[np.argsort(-filled[land_idx])]
    flux_l = flux.tolist()
    rec_l = rec.tolist()
    for i in order.tolist():
        r = rec_l[i]
        if r >= 0:
            flux_l[r] += flux_l[i]
    flux = np.asarray(flux_l, dtype=np.float64)
    flow_dist = hydro.array("receiver_dist_km").astype(np.float64).ravel()
    rec_safe = np.where(rec >= 0, rec, 0)
    drop = np.where(h_land, np.maximum(h_elev.ravel() - h_elev.ravel()[rec_safe], 0.0), 0.0)
    slope = drop / np.maximum(flow_dist, 1.0)
    trap = 1.0 / (1.0 + (slope / 0.012) ** 2)
    lake = hydro.array("lake_mask").astype(np.float64).ravel() > 0.5
    trap = np.where(lake, 1.6, trap)
    flux_land = flux[h_land]
    scale = float(np.percentile(flux_land, 99.5)) if flux_land.size and np.percentile(flux_land, 99.5) > 0 else 1.0
    log_placer = np.clip(flux / scale * trap * p["placer_strength"], 0.0, 1.5)
    log_placer = np.where(h_land, log_placer, 0.0)
    placer_h = (10.0 ** log_placer).reshape(hgrid.shape)
    if hgrid.spec() == g.spec():
        placer = placer_h
    else:
        placer = np.maximum(regrid(placer_h, hgrid, g), 1.0)
        placer = np.where(elev > 0.0, placer, 1.0)
    primary2d = primary.reshape(nlat, nlon)
    total2d = primary2d + (placer - 1.0)
    total = total2d.ravel()
    land = (elev > 0.0).ravel()

    # grade classes
    t1, t2, t3 = p["class_thresholds"]
    classes = np.zeros(g.shape, dtype=np.uint8)
    classes[total2d >= t1] = 1
    classes[total2d >= t2] = 2
    classes[total2d >= t3] = 3

    # metrics
    w = g.area_weights.ravel()
    lw = max(float(w[land].sum()), 1e-12)
    labeled, n_deposits = ndimage.label((classes >= 2) & (elev > 0.0))
    imax = int(np.argmax(total))
    lat_max = float(g.lat2d.ravel()[imax])
    lon_max = float(g.lon2d.ravel()[imax])
    metrics = {
        "timestone_background_enrichment": 1.0,
        "anomalous_land_fraction_gt_2x": float((w[land & (total >= t1)]).sum() / lw),
        "subeconomic_land_fraction_gt_threshold2": float((w[land & (total >= t2)]).sum() / lw),
        "ore_grade_land_fraction_gt_threshold3": float((w[land & (total >= t3)]).sum() / lw),
        "deposits_ge_subeconomic": int(n_deposits),
        "max_enrichment_factor": float(total.max()),
        "p99_9_enrichment_land": float(np.percentile(total[land], 99.9)) if land.any() else 0.0,
        "max_placer_enrichment_factor": float(placer.ravel()[land].max()) if land.any() else 0.0,
        "richest_cell_lat": lat_max,
        "richest_cell_lon": lon_max,
        "richest_cell_elevation_km": float(elev.ravel()[imax]),
        "richest_cell_primary_enrichment": float(primary.ravel()[imax]),
        "richest_cell_placer_enrichment": float(placer.ravel()[imax]),
        "placer_routed_on_grid": hgrid.spec(),
    }
    arrays = {
        "timestone_enrichment": total2d.astype(np.float32),
        "primary_enrichment": primary2d.astype(np.float32),
        "placer_enrichment": placer.astype(np.float32),
        "timestone_class": classes,
        "elevation_km": elev.astype(np.float32),
    }
    legend = {
        "timestone_enrichment": "Total timestone concentration factor over crustal background (1 = background). Placer + primary.",
        "timestone_class": "0 background, 1 anomalous (>=2x), 2 subeconomic deposit (>=12x), 3 ore-grade (>=60x).",
        "primary_enrichment": "Bedrock (hydrothermal/tectonic) component.",
        "placer_enrichment": "Fluvial placer component concentrated in low-energy reaches downstream of primary sources.",
    }
    notes = "Timestone is treated as an ordinary rare metal geochemistry during stage 1; its time-bending effects are not part of the geography simulation."
    return arrays, {"metrics": metrics, "legend": legend, "notes": notes}
