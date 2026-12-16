"""Node: hydrology. Snowpack + soil-bucket water balance, depression filling, D8 routing, basins, rivers and lakes."""
from __future__ import annotations

import numpy as np
from scipy import ndimage

from ..core import Ctx, regrid, register
from ..flow import fill_depressions, route

DEFAULTS = {
    "river_threshold_km2": 250000.0,  # runoff-equivalent upstream area above which a channel is drawn
    "lake_basin_min_depth_m": 5.0,  # depressions deeper than this are evaluated by the lake water balance
    # simple seasonal water balance before routing
    "snow_degree_day_mm_per_c_day": 3.0,  # degree-day melt factor
    "soil_capacity_mm": 150.0,
    "pet_coef_mm_per_c_month": 4.0,  # simple temperature-based PET demand for soil moisture
    "spinup_years": 2,
}
_FLOATS = tuple(k for k, v in DEFAULTS.items() if isinstance(v, float))
_INTS = ("spinup_years",)
_DAYS = np.array([31.0, 28.0, 31.0, 30.0, 31.0, 30.0, 31.0, 31.0, 30.0, 31.0, 30.0, 31.0])


@register(
    "hydrology",
    inputs=("terrain", "climate", "system"),
    gate=False,
    description="Snowpack + soil moisture water balance, filled DEM + D8 routing, and basin lake water balance (overflowing lakes, shrinking terminal lakes, dry depressions/playas).",
    defaults=DEFAULTS,
    floats=_FLOATS,
    ints=_INTS,
)
def run(ctx: Ctx, p: dict, inputs: dict, out_dir) -> tuple[dict, dict]:
    g = ctx.grid
    nlat, nlon = g.nlat, g.nlon
    dter = inputs["terrain"]
    elev = dter.array("elevation_km").astype(np.float64)
    if dter.grid.spec() != g.spec():
        elev = regrid(elev, dter.grid, g)
    dclim = inputs["climate"]
    T = dclim.array("temperature_c").astype(np.float64)  # (12, nlat, nlon) deg C
    P = dclim.array("precip_mm_per_day").astype(np.float64)  # (12, nlat, nlon) mm/day
    if dclim.grid.spec() != g.spec():
        T = regrid(T, dclim.grid, g)
        P = regrid(P, dclim.grid, g)
    decl = inputs["system"].array("declination_rad").astype(np.float64)
    if decl.ndim != 1 or decl.shape[0] != T.shape[0]:
        decl = np.zeros(T.shape[0])
    months = T.shape[0]
    ocean = elev <= 0.0
    land = ~ocean
    w = g.area_weights
    land_wsum = max(float(w[land].sum()), 1e-12)

    # ---- seasonal water balance: snow accumulation / degree-day melt + single-layer soil bucket.
    # Run (spinup_years + 1) annual cycles so snowpack and soil moisture are in periodic steady state;
    # the last year is routed. Fields stay 2D per month, so memory is O(nlat*nlon), not O(months*nlat*nlon).
    ddf = p["snow_degree_day_mm_per_c_day"]
    soil_cap = p["soil_capacity_mm"]
    pet_coef = p["pet_coef_mm_per_c_month"]
    n_years = int(p["spinup_years"]) + 1
    snow = np.zeros((nlat, nlon), dtype=np.float64)
    soil = np.zeros((nlat, nlon), dtype=np.float64)
    runoff_annual = np.zeros((nlat, nlon), dtype=np.float64)
    snowpack_max = np.zeros((nlat, nlon), dtype=np.float64)
    melt_land = 0.0
    snow_land = 0.0
    et_land = 0.0
    wl = w * land
    for yr in range(n_years):
        last = yr == n_years - 1
        pack_this_year = np.zeros((nlat, nlon), dtype=np.float64)
        runoff_year = np.zeros((nlat, nlon), dtype=np.float64) if last else None
        for m in range(months):
            days = _DAYS[m]
            p_mm = P[m] * days  # mm this month
            t_m = T[m]
            snowfall = np.where(t_m < 0.0, p_mm, 0.0)
            rainfall = p_mm - snowfall
            snow = snow + snowfall
            melt = np.minimum(snow, np.where(t_m > 0.0, ddf * t_m * days, 0.0))
            snow = snow - melt
            pack_this_year = np.maximum(pack_this_year, snow)
            water_in = rainfall + melt
            pet = pet_coef * np.maximum(t_m, 0.0) * (days / 30.0)
            avail = soil + water_in
            et = np.minimum(avail, pet)
            after_et = avail - et
            runoff = np.maximum(after_et - soil_cap, 0.0)
            soil = np.minimum(after_et, soil_cap)
            runoff = np.where(land, runoff, 0.0)
            if last:
                runoff_year += runoff
                melt_land += float((melt * wl).sum())
                snow_land += float((snowfall * wl).sum())
                et_land += float((et * wl).sum())
        if last:
            runoff_annual = runoff_year
            snowpack_max = pack_this_year
    runoff_annual = np.where(land, runoff_annual, 0.0)
    precip_annual = np.tensordot(_DAYS, P, axes=(0, 0))  # mm/yr (calendar-month sum)
    runoff_land_mean = float((runoff_annual[land] * w[land]).sum() / land_wsum)
    precip_land_mean = float((precip_annual[land] * w[land]).sum() / land_wsum)

    # ---- routing with physical runoff-volume weights: cell_area [km^2] * runoff [mm/yr]
    weight_vol = g.cell_area_km2 * runoff_annual  # km^2 * mm/yr
    filled = fill_depressions(elev, g, ocean)
    r = route(filled, g, ocean, weight_km2=weight_vol, with_basins=True)
    filled2d = filled.reshape(nlat, nlon)
    rec = r["receiver"].reshape(nlat, nlon)
    acc_vol = r["accumulation_km2"].reshape(nlat, nlon)  # km^2 * mm/yr (routed volume)
    basin = r["basin_id"].reshape(nlat, nlon)
    # 1 km^2 * 1 mm = 1e-6 km^3
    discharge = acc_vol * 1e-6
    # runoff-equivalent catchment area (km^2) for intuitive river thresholds
    acc_equiv = acc_vol / max(runoff_land_mean, 1.0)
    depth = filled2d - elev  # topographic depression depth below the spill level (km)
    river = land & (acc_equiv >= p["river_threshold_km2"])

    # ---- lake water balance on top of the depression map -------------------------------------------------
    # Open-water evaporation demand: Thornthwaite PET from monthly temperature, latitude day length and
    # declination (same formulation as the biomes node). A depression is a candidate basin if it is deeper
    # than lake_basin_min_depth_m. Its catchment inflow is the routed runoff at its outlet (max accumulation
    # inside the basin). If annual inflow + rain on the lake >= evaporation at spill level, the basin fills
    # to its spill level and overflows. Otherwise it is a terminal (endorheic) lake whose surface shrinks to
    # the area where inflow balances evaporation; cells of the depression above that level are dry (playa).
    lat_r = np.deg2rad(g.lat2d)
    tpos = np.maximum(T, 0.0)
    heat_index = np.sum((tpos / 5.0) ** 1.514, axis=0)
    I = np.maximum(heat_index, 1e-6)
    a_exp = 6.75e-7 * I ** 3 - 7.71e-5 * I ** 2 + 1.792e-2 * I + 0.49239
    pet_annual = np.zeros((nlat, nlon), dtype=np.float64)
    for m in range(months):
        cos_w = np.clip(-np.tan(lat_r) * np.tan(decl[m]), -1.0, 1.0)
        day_len = 24.0 * np.arccos(cos_w) / np.pi
        tm = tpos[m]
        pm = 16.0 * (day_len / 12.0) * (_DAYS[m % 12] / 30.0) * (10.0 * tm / I) ** a_exp
        pet_annual += np.where(tm > 0.0, np.clip(pm, 0.0, 1e4), 0.0)

    min_depth = p["lake_basin_min_depth_m"] / 1000.0
    cand = land & (depth > min_depth)
    struct = np.ones((3, 3), dtype=bool)
    comp, ncomp = ndimage.label(cand, structure=struct)
    lake = np.zeros((nlat, nlon), dtype=bool)
    dry_dep = np.zeros((nlat, nlon), dtype=bool)
    lake_depth_km = np.zeros((nlat, nlon), dtype=np.float64)
    cell_area = g.cell_area_km2
    n_overflow = n_terminal = 0
    if ncomp:
        objs = ndimage.find_objects(comp)
        for ci, sl in enumerate(objs, start=1):
            sub = comp[sl] == ci
            if sub.sum() < 1:
                continue
            rr, cc = np.nonzero(sub)
            r0, c0 = sl[0].start, sl[1].start
            cells = [(r0 + int(r), c0 + int(cc_)) for r, cc_ in zip(rr, cc)]
            idx_r = np.array([x[0] for x in cells]); idx_c = np.array([x[1] for x in cells])
            d_m = depth[idx_r, idx_c] * 1000.0  # m below spill
            a_cells = cell_area[idx_r, idx_c]
            a_spill = float(a_cells.sum())
            inflow_depth = float(acc_vol[idx_r, idx_c].max()) / max(a_spill, 1e-12)  # mm/yr over the basin
            p_lake = float((precip_annual[idx_r, idx_c] * a_cells).sum() / max(a_spill, 1e-12))
            e_lake = float((pet_annual[idx_r, idx_c] * a_cells).sum() / max(a_spill, 1e-12))
            excess = max(e_lake - p_lake, 0.0)
            if excess <= 1e-6 or inflow_depth >= excess:
                wet = np.ones(d_m.size, dtype=bool)
                d_surf = 0.0
                n_overflow += 1
            else:
                f = inflow_depth / excess  # required wetted area fraction of the depression
                order = np.argsort(-d_m)
                cum = np.cumsum(a_cells[order])
                take = cum <= f * a_spill
                k = int(take.sum())
                if k == 0:
                    wet = np.zeros(d_m.size, dtype=bool)
                    d_surf = float(d_m.max())
                else:
                    wet = np.zeros(d_m.size, dtype=bool)
                    wet[order[:k]] = True
                    # water surface lies between the deepest excluded cell and the shallowest included cell
                    d_surf = float(d_m[order[k - 1]]) if k >= d_m.size else 0.5 * (float(d_m[order[k - 1]]) + float(d_m[order[k]]))
                n_terminal += 1
            wl = idx_r[wet]; wc = idx_c[wet]
            lake[wl, wc] = True
            lake_depth_km[wl, wc] = np.maximum(d_m[wet] - d_surf, 0.0) / 1000.0
            dr = idx_r[~wet]; dc = idx_c[~wet]
            dry_dep[dr, dc] = True
    land_basins, counts = np.unique(basin[land], return_counts=True) if land.any() else (np.array([]), np.array([]))
    basin_cells = counts.sum() if counts.size else 1
    metrics = {
        "river_cells": int(river.sum()),
        "river_cell_fraction_of_land": float(river.sum() / max(land.sum(), 1)),
        "lake_cells": int(lake.sum()),
        "lake_cell_fraction_of_land": float(lake.sum() / max(land.sum(), 1)),
        "max_lake_depth_m": float(lake_depth_km[lake].max() * 1000.0) if lake.any() else 0.0,
        "lake_basins_total": int(ncomp),
        "lake_basins_overflowing": int(n_overflow),
        "lake_basins_terminal": int(n_terminal),
        "dry_depression_cells": int(dry_dep.sum()),
        "dry_depression_cell_fraction_of_land": float(dry_dep.sum() / max(land.sum(), 1)),
        "mean_open_water_evap_mm_per_yr_on_land": float((pet_annual[land] * w[land]).sum() / land_wsum),
        "drainage_basins": int(land_basins.size),
        "largest_basin_share_of_land_cells": float(counts.max() / max(basin_cells, 1)) if counts.size else 0.0,
        "max_accumulation_km2": float(acc_equiv[land].max()) if land.any() else 0.0,
        "max_discharge_km3_per_yr": float(discharge[land].max()) if land.any() else 0.0,
        "land_mean_precip_mm_per_yr": precip_land_mean,
        "land_mean_runoff_mm_per_yr": runoff_land_mean,
        "land_runoff_ratio": float(runoff_land_mean / max(precip_land_mean, 1e-9)),
        "land_mean_snowpack_max_mm": float((snowpack_max[land] * w[land]).sum() / land_wsum),
        "snowmelt_share_of_land_runoff": float(np.clip((melt_land / land_wsum) / max(runoff_land_mean, 1e-9), 0.0, 1.0)),
        "snow_precip_share_of_land_precip": float(np.clip((snow_land / land_wsum) / max(precip_land_mean, 1e-9), 0.0, 1.0)),
        "land_mean_actual_et_mm_per_yr": float(et_land / land_wsum),
    }
    arrays = {
        "base_elevation_km": elev.astype(np.float32),
        "filled_elevation_km": filled2d.astype(np.float32),
        "receiver": rec.astype(np.int32),
        "receiver_dist_km": r["receiver_dist_km"].reshape(nlat, nlon).astype(np.float32),
        "accumulation_km2": acc_equiv.astype(np.float32),
        "discharge_km3_per_yr": discharge.astype(np.float32),
        "basin_id": basin.astype(np.int32),
        "lake_mask": lake.astype(np.uint8),
        "lake_depth_km": lake_depth_km.astype(np.float32),
        "dry_depression_mask": dry_dep.astype(np.uint8),
        "river_mask": river.astype(np.uint8),
        "precip_annual_mm": precip_annual.astype(np.float32),
        "runoff_annual_mm": runoff_annual.astype(np.float32),
        "snowpack_max_mm": snowpack_max.astype(np.float32),
    }
    return arrays, {"metrics": metrics}
