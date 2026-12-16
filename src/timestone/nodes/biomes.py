"""Node: biomes. Climate + terrain -> biome classes, aridity index, potential evapotranspiration."""
from __future__ import annotations

import numpy as np

from .. import palette
from ..core import Ctx, regrid, register

DEFAULTS = {
    # spatial smoothing of monthly climate drivers before classification (in cells at 192 rows; keeps
    # biome regions coherent instead of salt-and-pepper speckle where noisy fields cross rule thresholds)
    "climate_smoothing_sigma": 1.5,
    "alpine_elevation_km": 2.8,
    "alpine_max_warmest_c": 12.0,
}
_FLOATS = tuple(k for k, v in DEFAULTS.items() if isinstance(v, float))


def classify_biomes(g, p: dict, elev: np.ndarray, T, Pr, decl):
    """Shared biome classification (also used by regional refinement windows)."""
    ocean = elev <= 0.0

    t_ann = T.mean(axis=0)
    t_warm = T.max(axis=0)
    t_cold = T.min(axis=0)
    p_ann = Pr.mean(axis=0) * 365.0
    order = np.argsort(T, axis=0)
    pr_sorted = np.take_along_axis(Pr, order, axis=0)
    p_cold_daily = pr_sorted[:3].mean(axis=0)
    p_warm_daily = pr_sorted[-3:].mean(axis=0)
    wet_warm = p_warm_daily / np.maximum(p_cold_daily, 1e-6)  # high = rain in the warm season, low = dry summer
    # Thornthwaite PET: monthly demand from temperature, heat index and latitude/day length.
    days_m = np.array([31.0, 28.0, 31.0, 30.0, 31.0, 30.0, 31.0, 31.0, 30.0, 31.0, 30.0, 31.0])
    months = T.shape[0]
    tpos = np.maximum(T, 0.0)
    heat_index = np.sum((np.maximum(T, 0.0) / 5.0) ** 1.514, axis=0)  # (nlat, nlon)
    I = np.maximum(heat_index, 1e-6)
    a_exp = 6.75e-7 * I ** 3 - 7.71e-5 * I ** 2 + 1.792e-2 * I + 0.49239
    lat_r = np.deg2rad(g.lat2d)
    pet = np.zeros((g.nlat, g.nlon), dtype=np.float64)
    for m in range(months):
        cos_w = np.clip(-np.tan(lat_r) * np.tan(decl[m]), -1.0, 1.0)
        day_len = 24.0 * np.arccos(cos_w) / np.pi  # hours
        t_m = tpos[m]
        pm = 16.0 * (day_len / 12.0) * (days_m[m % 12] / 30.0) * (10.0 * t_m / I) ** a_exp
        pet += np.where(t_m > 0.0, np.clip(pm, 0.0, 1e4), 0.0)
    ai = p_ann / np.maximum(pet, 1.0)  # aridity index (P/PET); >1 humid, <0.2 arid
    warm_enough = t_warm >= 10.0  # PET/aridity is only meaningful outside ice/tundra regimes

    biome = np.zeros(g.shape, dtype=np.uint8)
    todo = ~ocean.copy()

    def assign(mask, code):
        nonlocal todo
        m = todo & mask
        biome[m] = code
        todo &= ~m

    # 1 ice sheet, 2 tundra, 13 alpine highland
    assign(t_warm < 0.0, 1)
    assign((elev > p["alpine_elevation_km"]) & (t_warm < p["alpine_max_warmest_c"]), 13)
    assign(t_warm < 10.0, 2)

    # tropical regimes: 12 rainforest, 11 seasonal forest, 10 savanna, 9 hot desert
    trop = t_cold >= 18.0
    assign(trop & (ai < 0.30), 9)
    assign(trop & (p_ann >= 2000.0) & (wet_warm > 0.55), 12)
    assign(trop & (p_ann >= 1400.0) & (wet_warm > 0.45), 11)
    assign(trop, 10)

    # boreal: 3 taiga, 8 cold semi-desert
    boreal = t_cold < -5.0
    assign(boreal & ((p_ann < 280.0) | (ai < 0.26)), 8)
    assign(boreal, 3)

    # temperate / subtropical
    assign((ai < 0.22) & (t_warm >= 20.0), 9)
    assign(ai < 0.38, 8)
    assign((wet_warm < 0.55) & (t_warm >= 20.0) & (t_cold > 2.0) & (ai >= 0.38) & (ai < 0.95), 6)
    assign((p_ann >= 2000.0) & (wet_warm >= 0.45), 5)
    assign((ai >= 0.65) & (p_ann >= 650.0), 4)
    assign(todo & ~ocean, 7)  # temperate grassland / steppe

    w = g.area_weights
    land = ~ocean
    land_w = w[land].sum()
    fractions = {}
    for i, name in enumerate(palette.BIOME_NAMES):
        if i == 0:
            continue
        fractions[name] = round(float((w[biome == i]).sum() / max(land_w, 1e-12)), 4)
    metrics = {
        "land_area_weighted_biome_fractions": fractions,
        "mean_aridity_index_warm_land": float((ai[land & warm_enough] * w[land & warm_enough]).sum() / max(w[land & warm_enough].sum(), 1e-12)),
        "hyperarid_fraction_of_warm_land": float((w[land & warm_enough & (ai < 0.05)]).sum() / max(w[land & warm_enough].sum(), 1e-12)),
        "arid_fraction_of_warm_land": float((w[land & warm_enough & (ai < 0.2)]).sum() / max(w[land & warm_enough].sum(), 1e-12)),
        "humid_fraction_of_warm_land": float((w[land & warm_enough & (ai >= 0.65)]).sum() / max(w[land & warm_enough].sum(), 1e-12)),
        "warm_land_fraction_of_land": float(w[land & warm_enough].sum() / max(land_w, 1e-12)),
        "largest_biome": max(fractions, key=fractions.get) if fractions else "",
    }
    arrays = {
        "biome": biome,
        "aridity_index": ai.astype(np.float32),
        "pet_annual_mm": pet.astype(np.float32),
        "elevation_km": elev.astype(np.float32),
    }
    return biome, ai.astype(np.float32), pet.astype(np.float32), metrics


@register(
    "biomes",
    inputs=("terrain", "climate", "system"),
    gate=False,
    description="Aridity, Thornthwaite potential evapotranspiration (with latitude/day length) and Whittaker/Koppen-style biome classification.",
    defaults=DEFAULTS,
    floats=_FLOATS,
)
def run(ctx: Ctx, p: dict, inputs: dict, out_dir) -> tuple[dict, dict]:
    g = ctx.grid
    dter = inputs["terrain"]
    elev = dter.array("elevation_km").astype(np.float64)
    if dter.grid.spec() != g.spec():
        elev = regrid(elev, dter.grid, g)
    dclim = inputs["climate"]
    clim = dclim.arrays(["temperature_c", "precip_mm_per_day"])
    T = clim["temperature_c"].astype(np.float64)
    Pr = clim["precip_mm_per_day"].astype(np.float64)
    if dclim.grid.spec() != g.spec():
        T = regrid(T, dclim.grid, g)
        Pr = regrid(Pr, dclim.grid, g)
    from scipy import ndimage as _ndi
    sig = float(p["climate_smoothing_sigma"]) * g.nlat / 192.0
    if sig > 0.0:
        mode = ("nearest", "nearest", "wrap") if g.periodic_lon else ("nearest", "nearest", "nearest")
        T = _ndi.gaussian_filter(T, sigma=(0.0, sig, sig), mode=mode)
        Pr = _ndi.gaussian_filter(Pr, sigma=(0.0, sig, sig), mode=mode)
    decl = inputs["system"].array("declination_rad").astype(np.float64)
    if decl.ndim != 1 or decl.shape[0] != T.shape[0]:
        decl = np.zeros(T.shape[0])
    biome, ai, pet, metrics = classify_biomes(g, p, elev, T, Pr, decl)
    arrays = {
        "biome": biome,
        "aridity_index": ai,
        "pet_annual_mm": pet,
        "elevation_km": elev.astype(np.float32),
    }
    legend = {str(i): name for i, name in enumerate(palette.BIOME_NAMES)}
    return arrays, {"metrics": metrics, "legend": legend}
