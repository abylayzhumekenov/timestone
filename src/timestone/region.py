"""Regional refinement windows: a finer local sub-pipeline over a lat/lon window + halo.

A refinement re-runs the surface pipeline (relief detail -> erosion -> climate -> hydrology -> biomes ->
timestone -> regional tile export) on a fine local grid, using the coarse parent (a whole world or a
previous, coarser refinement) for boundary conditions:

* erosion / routing / lakes: the outer halo ring is an open boundary; land elevation is relaxed to the
  parent on that ring, and drainage leaves the window at its edges (non-periodic D8 grid).
* climate: parent temperature/wind are interpolated onto the local grid; temperature is corrected by the
  local lapse rate; a local moisture column is advected by the parent winds and relaxed to the parent
  humidity/precipitation on the halo (lateral moisture boundary condition).
* hydrology: parent discharge / upstream area enters through the window edge (inlet boundary condition)
  in addition to local runoff, so rivers are not restarted at the window edge.

The result is an ordinary content-addressed store artifact with a local ``Grid`` spec (bounds included),
NPZ arrays sufficient to refine again, and viewer-compatible layer PNGs + ``layers.json``. Refinement
records live in ``worlds/<namespace>/regions.jsonl``; nested refinements point at their parent region,
giving a tile hierarchy of arbitrary depth.
"""
from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from scipy import ndimage

from . import config, core, palette
from .core import Grid, regrid
from .flow import fill_depressions, route
from .noise import blob_noise
from .nodes.biomes import DEFAULTS as BIOME_DEFAULTS, classify_biomes
from .nodes.climate import DEFAULTS as CLIMATE_DEFAULTS, saturation_mm
from .nodes.export import _encode_png, _rgba, _rivers_overlay, _up_field
from .render import apply_shade, categories, cmap, hillshade, to_uint8

DEFAULTS: dict[str, Any] = {
    "halo_cells": 4,
    "export_width": 1024,
    "detail_amplitude_km": 0.18,
    "local_erosion_myr": 6.0,
    "erosion_erodibility": 0.018,
    "erosion_exponent_m": 0.5,
    "erosion_diffusion_km2_per_myr": 15.0,
    "erosion_max_steps": 18,
    "climate_iterations": 70,
    "climate_dt_days": 2.0,
    "moisture_lateral_relax": 0.08,
    "orographic_precip_factor": 14.0,
    "saturation_scale": CLIMATE_DEFAULTS["saturation_scale"],
    "lapse_rate_k_per_km": 6.5,
    "soil_capacity_mm": 150.0,
    "snow_degree_day_mm_per_c_day": 3.0,
    "river_threshold_km2": 250000.0,
    "lake_basin_min_depth_m": 5.0,
    "placer_trap_boost": 0.35,
    "placer_strength": 1.0,
    "primary_activity_boost": 1.35,
    "primary_noise": 0.11,
    "primary_boundary_boost": 0.25,
    "background_log": 0.30,
    "class_thresholds": [2.0, 12.0, 60.0],
}
_DAYS = np.array([31.0, 28.0, 31.0, 30.0, 31.0, 30.0, 31.0, 31.0, 30.0, 31.0, 30.0, 31.0])

REGION_ARRAYS = (
    "elevation_km", "erosion_km", "elevation_parent_km", "tectonic_activity", "plate_id", "boundary_type",
    "temperature_annual_c", "temperature_c", "precip_annual_mm", "precip_mm_per_day", "wind_u_annual",
    "wind_v_annual", "runoff_annual_mm", "snowpack_max_mm", "accumulation_km2", "discharge_km3_per_yr",
    "receiver", "receiver_dist_km", "filled_elevation_km", "lake_mask", "lake_depth_km",
    "dry_depression_mask", "river_mask", "biome", "timestone_enrichment", "primary_enrichment",
    "placer_enrichment", "timestone_class", "core_mask",
)


def _now() -> str:
    return core._now()


def regions_path(root: Path, world: str) -> Path:
    return root / "worlds" / world / "regions.jsonl"


def list_regions(root: Path, world: str) -> list[dict]:
    """Unique region records for a world namespace, oldest first."""
    seen: dict[str, dict] = {}
    for rec in core._read_jsonl(regions_path(Path(root), world)):
        seen[rec["id"]] = rec
    return list(seen.values())


def get_region(root: Path, world: str, rid: str) -> dict:
    for rec in list_regions(root, world):
        if rec["id"] == rid:
            return rec
    raise KeyError(f"region {rid!r} not found in world {world}")


def find_region_by_artifact(root: Path, world: str, aid: str) -> dict | None:
    for rec in list_regions(root, world):
        if rec.get("artifact") == aid:
            return rec
    return None


def region_code_version() -> str:
    pkg = Path(__file__).parent
    files = [pkg / "region.py", pkg / "flow.py", pkg / "nodes" / "biomes.py", pkg / "nodes" / "climate.py",
             pkg / "nodes" / "export.py", pkg / "render.py", pkg / "palette.py"]
    return core._fingerprint("timestone-region-v1|", files, pkg)


def _world_spec(root: Path, world: str) -> dict:
    spec = config.load_spec(root, world) if (root / "worlds" / world / "world.toml").exists() else None
    if spec is not None:
        return spec
    # candidate namespaces have no world.toml; rebuild the candidate spec
    from . import lab

    parsed = lab.parse_key(world)
    if parsed is not None:
        cand = lab.load_candidate(root, parsed[0], parsed[1])
        return lab.candidate_spec(root, parsed[0], cand)
    raise ValueError(f"cannot resolve world spec for {world!r}")


def _parse_window(window: dict[str, Any]) -> dict[str, float]:
    try:
        lon_min = float(window["lon_min"]); lon_max = float(window["lon_max"])
        lat_min = float(window["lat_min"]); lat_max = float(window["lat_max"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("window needs lon_min, lon_max, lat_min, lat_max in degrees") from exc
    if not (-180.0 <= lon_min < lon_max <= 180.0):
        raise ValueError("window longitude must satisfy -180 <= lon_min < lon_max <= 180")
    if not (-90.0 <= lat_min < lat_max <= 90.0):
        raise ValueError("window latitude must satisfy -90 <= lat_min < lat_max <= 90")
    if (lon_max - lon_min) < 1.0 or (lat_max - lat_min) < 1.0:
        raise ValueError("window must be at least 1 degree wide (regional refinement is not a point sample)")
    return {"lon_min": lon_min, "lon_max": lon_max, "lat_min": lat_min, "lat_max": lat_max}


def region_grid(window: dict[str, Any], resolution: str, halo_cells: int = 4) -> tuple[Grid, np.ndarray, dict[str, float]]:
    """Local Grid covering window + halo at the target grid spacing. Returns (grid, core_mask, bounds)."""
    w = _parse_window(window)
    res_name = config.canonical_resolution(resolution)
    rlon, rlat = (int(v) for v in res_name.split("x"))
    cell_lon, cell_lat = 360.0 / rlon, 180.0 / rlat
    halo = max(0, min(16, int(halo_cells)))
    west = max(-180.0, w["lon_min"] - halo * cell_lon)
    east = min(180.0, w["lon_max"] + halo * cell_lon)
    north = min(90.0, w["lat_max"] + halo * cell_lat)
    south = max(-90.0, w["lat_min"] - halo * cell_lat)
    nlon = max(4, int(round((east - west) / cell_lon)))
    nlat = max(4, int(round((north - south) / cell_lat)))
    if nlon % 2:
        nlon += 1
    if nlat % 2:
        nlat += 1
    g = Grid(nlon=nlon, nlat=nlat, west=west, north=north, span_lon=east - west, span_lat=north - south)
    core = (g.lon2d >= w["lon_min"]) & (g.lon2d <= w["lon_max"]) & (g.lat2d >= w["lat_min"]) & (g.lat2d <= w["lat_max"])
    if not core.any():
        raise ValueError("window does not contain any cell centres of the refined grid")
    bounds = {"west": g.west, "east": g.west + g.span_lon, "south": g.north - g.span_lat, "north": g.north}
    return g, core, bounds


# ----------------------------------------------------------------------------- parent fields


def _base_parent_fields(root: Path, world: str) -> tuple[dict[str, tuple[np.ndarray, Grid]], dict[str, Any]]:
    """Load the parent chain for a whole-world/candidate namespace through its latest export artifact."""
    exp = core.latest_run(root, world, "export", None)
    if exp is None:
        raise ValueError(f"world {world!r} has no export artifact yet; build it before refining a window")
    arts: dict[str, core.Artifact] = {}
    for dep, aid in (exp.meta.get("inputs") or {}).items():
        try:
            arts[dep] = core.artifact_from_id(root, aid)
        except FileNotFoundError:
            continue
    for node in ("lithosphere", "terrain", "climate", "hydrology", "biomes", "minerals", "system"):
        if node not in arts:
            a = core.latest_run(root, world, node, None)
            if a is not None:
                arts[node] = a
    missing = [n for n in ("lithosphere", "terrain", "climate", "hydrology", "biomes", "minerals") if n not in arts]
    if missing:
        raise ValueError(f"world {world!r} is missing parent artifacts {missing}; build the full chain first")

    def get(node: str, arr: str, nearest: bool = False):
        a = arts[node]
        return a.array(arr), a.grid

    fields: dict[str, tuple[np.ndarray, Grid]] = {
        "elevation_km": get("terrain", "elevation_km"),
        "erosion_km": get("terrain", "erosion_km"),
        "tectonic_activity": get("lithosphere", "tectonic_activity"),
        "plate_id": get("lithosphere", "plate_id"),
        "boundary_type": get("lithosphere", "boundary_type"),
        "temperature_annual_c": get("climate", "temperature_annual_c"),
        "temperature_c": get("climate", "temperature_c"),
        "precip_annual_mm": get("climate", "precip_annual_mm"),
        "precip_mm_per_day": get("climate", "precip_mm_per_day"),
        "wind_u_annual": get("climate", "wind_u_annual"),
        "wind_v_annual": get("climate", "wind_v_annual"),
        "runoff_annual_mm": get("hydrology", "runoff_annual_mm"),
        "accumulation_km2": get("hydrology", "accumulation_km2"),
        "discharge_km3_per_yr": get("hydrology", "discharge_km3_per_yr"),
        "receiver": get("hydrology", "receiver"),
        "receiver_dist_km": get("hydrology", "receiver_dist_km"),
        "filled_elevation_km": get("hydrology", "filled_elevation_km"),
        "lake_mask": get("hydrology", "lake_mask"),
        "lake_depth_km": get("hydrology", "lake_depth_km"),
        "dry_depression_mask": get("hydrology", "dry_depression_mask"),
        "river_mask": get("hydrology", "river_mask"),
        "snowpack_max_mm": get("hydrology", "snowpack_max_mm"),
        "biome": get("biomes", "biome"),
        "timestone_enrichment": get("minerals", "timestone_enrichment"),
        "primary_enrichment": get("minerals", "primary_enrichment"),
        "placer_enrichment": get("minerals", "placer_enrichment"),
        "timestone_class": get("minerals", "timestone_class"),
    }
    extra: dict[str, Any] = {"parent_export": exp.id, "parent_grid": exp.grid.spec()}
    if "system" in arts:
        decl = arts["system"].array("declination_rad")
        extra["declination_rad"] = decl
    return fields, extra


def _region_parent_fields(root: Path, world: str, parent_region: str) -> tuple[dict[str, tuple[np.ndarray, Grid]], dict[str, Any]]:
    rec = get_region(root, world, parent_region)
    art = core.artifact_from_id(root, rec["artifact"])
    arrays = art.load()
    return {k: (arrays[k], art.grid) for k in REGION_ARRAYS if k in arrays}, {
        "parent_export": rec["artifact"], "parent_grid": art.grid.spec(), "parent_region": parent_region,
        "parent_depth": int(rec.get("depth", 1)), "parent_chain": rec.get("parent_chain", parent_region),
    }


# ----------------------------------------------------------------------------- local physics helpers


def _edge_mask(g: Grid) -> np.ndarray:
    e = np.zeros(g.shape, dtype=bool)
    e[0, :] = e[-1, :] = True
    e[:, 0] = e[:, -1] = True
    return e


def _taper(g: Grid, halo_cells: int) -> np.ndarray:
    """1 in the interior, tapering linearly to 0 on the outer ring so detail joins the parent smoothly."""
    iy = np.arange(g.nlat)[:, None]
    ix = np.arange(g.nlon)[None, :]
    width = max(1, int(halo_cells))
    d = np.minimum.reduce([np.broadcast_to(iy, g.shape), np.broadcast_to(g.nlat - 1 - iy, g.shape),
                           np.broadcast_to(ix, g.shape), np.broadcast_to(g.nlon - 1 - ix, g.shape)])
    return np.clip(d / float(width), 0.0, 1.0)


def _advect_plan_local(u: np.ndarray, v: np.ndarray, dt_days: float, grid: Grid) -> tuple:
    """Semi-Lagrangian backtrace on a non-periodic regional grid (departure points clamp at edges)."""
    nlat, nlon = grid.nlat, grid.nlon
    sec = dt_days * 86400.0
    lat = grid.lat2d
    lon = grid.lon2d
    coslat = np.clip(np.cos(np.deg2rad(lat)), 0.12, 1.0)
    lat_d = lat - v * sec / 111195.0
    lon_d = lon - u * sec / (111195.0 * coslat)
    lat_d = np.clip(lat_d, grid.north - grid.span_lat + 1e-4, grid.north - 1e-4)
    lon_d = np.clip(lon_d, grid.west + 1e-4, grid.west + grid.span_lon - 1e-4)
    rf = np.clip((grid.north - lat_d) / grid.dlat - 0.5, 0.0, nlat - 1.0)
    cf = np.clip((lon_d - grid.west) / grid.dlon - 0.5, 0.0, nlon - 1.0)
    r0 = np.floor(rf).astype(np.int64).ravel(); c0 = np.floor(cf).astype(np.int64).ravel()
    wr = (rf.ravel() - r0); wc = (cf.ravel() - c0)
    r0i = np.clip(r0, 0, nlat - 1); r1i = np.clip(r0 + 1, 0, nlat - 1)
    c0i = np.clip(c0, 0, nlon - 1); c1i = np.clip(c0 + 1, 0, nlon - 1)
    i00 = (r0i * nlon + c0i).astype(np.int32); i01 = (r0i * nlon + c1i).astype(np.int32)
    i10 = (r1i * nlon + c0i).astype(np.int32); i11 = (r1i * nlon + c1i).astype(np.int32)
    return (i00, i01, i10, i11, (1 - wr) * (1 - wc), (1 - wr) * wc, wr * (1 - wc), wr * wc)


def _advect_apply_local(field: np.ndarray, plan: tuple) -> np.ndarray:
    i00, i01, i10, i11, w00, w01, w10, w11 = plan
    flat = field.ravel()
    return (flat[i00] * w00 + flat[i01] * w01 + flat[i10] * w10 + flat[i11] * w11).reshape(field.shape)


def _erode_local(g: Grid, p: dict, elev_parent: np.ndarray, elev: np.ndarray, activity: np.ndarray,
                 p_parent_ann: np.ndarray, edge: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Local stream-power erosion + hillslope diffusion with open boundary / fixed parent halo ring."""
    nlat, nlon = g.shape
    h = elev.copy()
    land0 = elev_parent > 0.0
    w = g.area_weights
    lw = float(w[land0].sum())
    p_land_mean = float((p_parent_ann[land0] * w[land0]).sum() / lw) if lw > 0 else 800.0
    precip = np.clip(p_parent_ann / max(p_land_mean, 1.0), 0.15, 3.0)
    rock = np.clip(1.0 + 0.6 * (activity - 0.2), 0.5, 2.0)
    erod_field = precip * rock
    K = float(p["erosion_erodibility"]); m = float(p["erosion_exponent_m"])
    D = float(p["erosion_diffusion_km2_per_myr"])
    ta = float(p["local_erosion_myr"])
    cell_area = g.cell_area_km2
    dx = np.broadcast_to(g.dx_km[:, None], g.shape)
    dy = g.dy_km
    max_steps = max(1, int(p["erosion_max_steps"]))
    t = 0.0
    for _ in range(max_steps):
        if t >= ta - 1e-9:
            break
        land = h > 0.0
        if not land.any():
            break
        ocean = ~land
        filled = fill_depressions(h, g, ocean, outlet=edge)
        r = route(filled, g, ocean, weight_km2=cell_area * erod_field, outlet=edge)
        rec = r["receiver"]; dist = r["receiver_dist_km"]; A = r["accumulation_km2"]
        hflat = h.ravel(); rec_safe = np.where(rec >= 0, rec, 0)
        slope = np.where((rec >= 0) & land.ravel() & ~edge.ravel(),
                         np.maximum(hflat - hflat[rec_safe], 0.0) / np.maximum(dist, 1.0), 0.0)
        coeff = (K * (np.maximum(A, 1.0) ** m)) / np.maximum(dist, 1.0) * erod_field.ravel()
        coeff = coeff * (~edge.ravel())
        cmax = float(coeff[land.ravel()].max()) if land.any() else 0.0
        dt = min(0.4 / max(cmax, 1e-12), ta - t, 2.0)
        dt = max(dt, 1e-4)
        ero = K * erod_field.ravel() * (np.minimum(A, 2.0e6) ** m) * slope * dt
        hf = np.where(land.ravel(), np.maximum(hflat - ero, 0.0), hflat).reshape(nlat, nlon)
        if D > 0.0:
            hm = (hf > 0.0) & ~edge
            hE = np.roll(hf, -1, axis=1); hW = np.roll(hf, 1, axis=1)
            hE = np.where(hm & np.roll(hm, -1, axis=1), hE, hf)
            hW = np.where(hm & np.roll(hm, 1, axis=1), hW, hf)
            hN = np.vstack([hf[:1], hf[:-1]]); hS = np.vstack([hf[1:], hf[-1:]])
            hN = np.where(hm & np.vstack([np.zeros((1, nlon), bool), hm[:-1]]), hN, hf)
            hS = np.where(hm & np.vstack([hm[1:], np.zeros((1, nlon), bool)]), hS, hf)
            ax = np.minimum(D * dt / (dx * dx), 0.2); ay = min(D * dt / (dy * dy), 0.2)
            hf = np.where(hm, np.maximum(hf + ax * (hE + hW - 2.0 * hf) + ay * (hN + hS - 2.0 * hf), 0.0), hf)
        h = hf
        h = np.where(edge, elev_parent, h)  # fixed-value lateral boundary on the outer halo ring
        t += dt
    return h, np.maximum(elev - h, 0.0)


def _refine_climate(g: Grid, p: dict, edge: np.ndarray, halo: np.ndarray, elev_parent: np.ndarray,
                    elev: np.ndarray, T_parent: np.ndarray, P_parent: np.ndarray, U: np.ndarray, V: np.ndarray,
                    T_month_parent: np.ndarray, P_month_parent: np.ndarray, decl: np.ndarray):
    """Local temperature + advected moisture with parent lateral boundary conditions."""
    nlat, nlon = g.shape
    # temperature: parent pattern + lapse-rate correction for the refined relief; BC on the outer ring
    T_local = T_parent + float(p["lapse_rate_k_per_km"]) * (elev_parent - elev)
    T_local = np.where(edge, T_parent, np.clip(T_local, -85.0, 65.0))

    # moisture column: advected by parent winds, relaxed toward parent humidity on the halo
    qsat = saturation_mm(T_local, float(p["saturation_scale"]))
    qsat_parent = saturation_mm(T_parent, float(p["saturation_scale"]))
    mean_p = float(np.maximum(P_parent, 0.0).mean())
    wet = np.clip(0.62 + 0.38 * P_parent / max(mean_p, 1.0), 0.45, 1.0)
    q_bc = qsat_parent * 0.72 * wet
    q = q_bc.copy()
    land = elev > 0.0
    ocean = ~land
    # terrain slope (km per km) x, y for orographic lift
    dhdx = np.gradient(elev, axis=1) / np.maximum(g.dx_km[:, None], 1e-6)
    dhdy = -np.gradient(elev, axis=0) / max(g.dy_km, 1e-6)
    upslope = np.clip(U * dhdx + V * dhdy, 0.0, 0.05)
    dt = float(p["climate_dt_days"])
    n_iter = max(8, int(p["climate_iterations"]))
    plan = _advect_plan_local(U, V, dt, g)
    relax = float(p["moisture_lateral_relax"])
    k_oro = float(p["orographic_precip_factor"])
    qsat_safe = np.maximum(qsat, 1e-6)
    P_acc = np.zeros(g.shape, dtype=np.float64)
    for _ in range(n_iter):
        q_adv = _advect_apply_local(q, plan)
        evap = np.where(ocean, 0.10, 0.035) * np.maximum(qsat - q_adv, 0.0) * dt
        q1 = np.maximum(q_adv + evap, 0.0)
        excess = np.maximum(q1 - 0.72 * qsat, 0.0)
        # orographic rainout on windward slopes + saturation-excess condensation
        frac = 1.0 - np.exp(-(1.0 * excess / qsat_safe + k_oro * upslope) * dt)
        precip = q1 * np.clip(frac, 0.0, 0.6)
        P_acc += precip
        q = q1 - precip
        q = np.where(halo, q * (1.0 - relax) + q_bc * relax, q)
        q = np.where(edge, q_bc, q)
    P_local = P_acc / (n_iter * dt) * 365.0
    # boundary condition on precipitation itself: relax the halo and pin the outer ring to the parent
    P_local = np.where(halo, 0.45 * P_local + 0.55 * P_parent, P_local)
    P_local = np.where(edge, P_parent, P_local)
    P_local = np.clip(P_local, 0.0, 12000.0)

    # monthly fields: shift temperature by the annual correction, scale precipitation by local/parent ratio
    T_month = T_month_parent + (T_local - T_parent)[None, :, :]
    T_month = np.where(edge[None, :, :], T_month_parent, T_month)
    ratio = np.clip(P_local / np.maximum(P_parent, 5.0), 0.15, 6.0)
    P_month = P_month_parent * ratio[None, :, :]
    P_month = np.where(edge[None, :, :], P_month_parent, np.maximum(P_month, 0.0))
    return T_local, P_local, T_month, P_month


def _hydrology_local(g: Grid, p: dict, edge: np.ndarray, elev: np.ndarray, T: np.ndarray, P: np.ndarray,
                     decl: np.ndarray, parent_discharge: np.ndarray):
    """Snow/soil water balance, open-boundary D8 routing with parent inlet discharge, basin lakes."""
    nlat, nlon = g.shape
    months = T.shape[0]
    ocean = elev <= 0.0
    land = ~ocean
    w = g.area_weights
    land_wsum = max(float(w[land].sum()), 1e-12)
    ddf = float(p["snow_degree_day_mm_per_c_day"]); soil_cap = float(p["soil_capacity_mm"]); pet_coef = 4.0
    snow = np.zeros(g.shape); soil = np.zeros(g.shape)
    runoff_annual = np.zeros(g.shape); snowpack_max = np.zeros(g.shape)
    for yr in range(3):
        last = yr == 2
        pack = np.zeros(g.shape); runoff_year = np.zeros(g.shape)
        for m in range(months):
            days = _DAYS[m % 12]
            p_mm = P[m] * days; t_m = T[m]
            snowfall = np.where(t_m < 0.0, p_mm, 0.0); rainfall = p_mm - snowfall
            snow = snow + snowfall
            melt = np.minimum(snow, np.where(t_m > 0.0, ddf * t_m * days, 0.0))
            snow = snow - melt
            pack = np.maximum(pack, snow)
            water_in = rainfall + melt
            pet = pet_coef * np.maximum(t_m, 0.0) * (days / 30.0)
            avail = soil + water_in
            et = np.minimum(avail, pet)
            after = avail - et
            runoff = np.where(land, np.maximum(after - soil_cap, 0.0), 0.0)
            soil = np.minimum(after, soil_cap)
            if last:
                runoff_year += runoff
        if last:
            runoff_annual = runoff_year; snowpack_max = pack
    runoff_annual = np.where(land, runoff_annual, 0.0)
    precip_annual = np.tensordot(_DAYS[:months], P, axes=(0, 0))
    runoff_land_mean = float((runoff_annual[land] * w[land]).sum() / land_wsum)
    precip_land_mean = float((precip_annual[land] * w[land]).sum() / land_wsum)

    weight_vol = g.cell_area_km2 * runoff_annual
    # inlet boundary condition: parent discharge (km^3/yr -> km^2*mm/yr) enters through the window edge
    inlet_vol = np.maximum(parent_discharge, 0.0) * 1e6
    weight_routing = np.where(edge, np.maximum(weight_vol, inlet_vol), weight_vol)
    filled = fill_depressions(elev, g, ocean, outlet=edge)
    r = route(filled, g, ocean, weight_km2=weight_routing, with_basins=True, outlet=edge)
    filled2d = filled.reshape(nlat, nlon)
    rec = r["receiver"].reshape(nlat, nlon)
    rdist = r["receiver_dist_km"].reshape(nlat, nlon)
    acc_vol = r["accumulation_km2"].reshape(nlat, nlon)
    discharge = acc_vol * 1e-6
    acc_equiv = acc_vol / max(runoff_land_mean, 1.0)
    river = land & (acc_equiv >= float(p["river_threshold_km2"]))
    depth = filled2d - elev

    # PET for lake balance (same Thornthwaite form as the hydrology node)
    lat_r = np.deg2rad(g.lat2d); tpos = np.maximum(T, 0.0)
    I = np.maximum(np.sum((tpos / 5.0) ** 1.514, axis=0), 1e-6)
    a_exp = 6.75e-7 * I ** 3 - 7.71e-5 * I ** 2 + 1.792e-2 * I + 0.49239
    pet_annual = np.zeros(g.shape)
    for m in range(months):
        cos_w = np.clip(-np.tan(lat_r) * np.tan(decl[m % len(decl)] if len(decl) else 0.0), -1.0, 1.0)
        day_len = 24.0 * np.arccos(cos_w) / np.pi
        tm = tpos[m]
        pm = 16.0 * (day_len / 12.0) * (_DAYS[m % 12] / 30.0) * (10.0 * tm / I) ** a_exp
        pet_annual += np.where(tm > 0.0, np.clip(pm, 0.0, 1e4), 0.0)

    min_depth = float(p["lake_basin_min_depth_m"]) / 1000.0
    cand = land & ~edge & (depth > min_depth)
    comp, ncomp = ndimage.label(cand, structure=np.ones((3, 3), dtype=bool))
    lake = np.zeros(g.shape, dtype=bool); dry_dep = np.zeros(g.shape, dtype=bool)
    lake_depth_km = np.zeros(g.shape)
    cell_area = g.cell_area_km2
    n_overflow = n_terminal = 0
    if ncomp:
        for ci, sl in enumerate(ndimage.find_objects(comp), start=1):
            sub = comp[sl] == ci
            rr, cc = np.nonzero(sub)
            if rr.size == 0:
                continue
            r0, c0 = sl[0].start, sl[1].start
            idx_r = r0 + rr; idx_c = c0 + cc
            d_m = depth[idx_r, idx_c] * 1000.0
            a_cells = cell_area[idx_r, idx_c]
            a_spill = float(a_cells.sum())
            inflow_depth = float(acc_vol[idx_r, idx_c].max()) / max(a_spill, 1e-12)
            p_lake = float((precip_annual[idx_r, idx_c] * a_cells).sum() / max(a_spill, 1e-12))
            e_lake = float((pet_annual[idx_r, idx_c] * a_cells).sum() / max(a_spill, 1e-12))
            excess = max(e_lake - p_lake, 0.0)
            if excess <= 1e-6 or inflow_depth >= excess:
                wet = np.ones(d_m.size, dtype=bool); d_surf = 0.0; n_overflow += 1
            else:
                f = inflow_depth / excess
                order = np.argsort(-d_m); cum = np.cumsum(a_cells[order])
                k = int((cum <= f * a_spill).sum())
                wet = np.zeros(d_m.size, dtype=bool)
                if k == 0:
                    d_surf = float(d_m.max())
                else:
                    wet[order[:k]] = True
                    d_surf = float(d_m[order[k - 1]]) if k >= d_m.size else 0.5 * (float(d_m[order[k - 1]]) + float(d_m[order[k]]))
                n_terminal += 1
            lake[idx_r[wet], idx_c[wet]] = True
            lake_depth_km[idx_r[wet], idx_c[wet]] = np.maximum(d_m[wet] - d_surf, 0.0) / 1000.0
            dry_dep[idx_r[~wet], idx_c[~wet]] = True
    metrics = {
        "land_mean_precip_mm_per_yr": precip_land_mean,
        "land_mean_runoff_mm_per_yr": runoff_land_mean,
        "land_runoff_ratio": float(runoff_land_mean / max(precip_land_mean, 1e-9)),
        "lake_basins_total": int(ncomp), "lake_basins_overflowing": int(n_overflow), "lake_basins_terminal": int(n_terminal),
        "river_cells": int(river.sum()), "lake_cells": int(lake.sum()), "dry_depression_cells": int(dry_dep.sum()),
        "max_discharge_km3_per_yr": float(discharge[land].max()) if land.any() else 0.0,
        "max_accumulation_km2": float(acc_equiv[land].max()) if land.any() else 0.0,
    }
    arrays = {
        "filled_elevation_km": filled2d, "receiver": rec, "receiver_dist_km": rdist,
        "accumulation_km2": acc_equiv, "discharge_km3_per_yr": discharge, "river_mask": river,
        "lake_mask": lake, "lake_depth_km": lake_depth_km, "dry_depression_mask": dry_dep,
        "runoff_annual_mm": runoff_annual, "snowpack_max_mm": snowpack_max,
    }
    return arrays, precip_annual, metrics


# ----------------------------------------------------------------------------- rendering


def _render_region(g: Grid, arrays: dict[str, np.ndarray], width: int, params: dict) -> tuple[dict, list[dict]]:
    nlat, nlon = g.shape
    height = max(2, int(round(nlat * width / nlon)))
    files: dict[str, bytes | str] = {}
    layers: list[dict] = []

    def add_layer(layer_id, name, group, arr, legend, default=False, description="", pre_upsampled=False):
        if not pre_upsampled:
            im = Image.fromarray(to_uint8(arr))
            nh = max(2, int(round(im.height * width / im.width)))
            arr = np.asarray(im.resize((width, nh), Image.BILINEAR))
        files[f"layers/{layer_id}.png"] = _encode_png(arr)
        layers.append({"id": layer_id, "name": name, "group": group, "image": f"layers/{layer_id}.png", "default": default,
                       "description": description, "legend": legend})

    elev = arrays["elevation_km"].astype(np.float64)
    elev_hi = _up_field(elev, height, width)
    hi_grid = Grid(nlon=width, nlat=height)
    shade_hi = hillshade(elev_hi, hi_grid, z_factor=2.2)
    relief_hi = apply_shade(cmap(elev_hi, palette.ELEVATION), shade_hi, strength=0.55)
    add_layer("relief", "Relief & bathymetry", "base", relief_hi, {"type": "gradient", "label": "Elevation (km)", "stops": palette.ELEVATION}, default=True, pre_upsampled=True)

    biome = arrays["biome"].astype(np.int32)
    land_w = _up_field((biome != 0).astype(np.float32), height, width).astype(np.float32)
    is_ocean = land_w < 0.5
    best = np.zeros((height, width), dtype=np.float32); bidx = np.zeros((height, width), dtype=np.uint8)
    for c in range(1, len(palette.BIOME_COLORS)):
        m = (biome == c).astype(np.float32)
        if not m.any():
            continue
        up = _up_field(m, height, width).astype(np.float32)
        better = up > best
        best[better] = up[better]; bidx[better] = c
    brgb = categories(bidx, palette.BIOME_COLORS)
    ocean_stops = [(-8.0, (8, 22, 44)), (-4.0, (18, 50, 88)), (-1.2, (36, 86, 128)), (-0.15, (72, 132, 168)), (0.0, (92, 150, 178))]
    ocean_rgb = cmap(np.minimum(elev_hi, 0.0), ocean_stops)
    brgb = np.where(is_ocean[..., None], ocean_rgb, brgb)
    brgb = apply_shade(brgb, shade_hi, strength=0.25, mask=(~is_ocean).astype(np.float64))
    add_layer("biomes", "Biomes", "base", brgb, {"type": "categorical", "items": [{"name": n, "color": palette.BIOME_COLORS[i]} for i, n in enumerate(palette.BIOME_NAMES) if i > 0]}, pre_upsampled=True)
    add_layer("temperature", "Temperature (annual mean)", "base", cmap(_up_field(arrays["temperature_annual_c"].astype(np.float64), height, width), palette.TEMPERATURE), {"type": "gradient", "label": "deg C", "stops": palette.TEMPERATURE}, pre_upsampled=True)
    add_layer("precipitation", "Precipitation (annual)", "base", cmap(_up_field(arrays["precip_annual_mm"].astype(np.float64), height, width), palette.PRECIPITATION), {"type": "gradient", "label": "mm / yr", "stops": palette.PRECIPITATION}, pre_upsampled=True)

    plate_id = arrays["plate_id"].astype(int); bt = arrays["boundary_type"].astype(int)
    plate_rgb = categories(plate_id % len(palette.PLATES), palette.PLATES)
    plate_rgb = plate_rgb * (0.72 + 0.28 * (elev > 0)[..., None])
    plate_rgb[bt == 1] = (1.0, 0.92, 0.45); plate_rgb[bt == -1] = (0.35, 0.95, 1.0)
    add_layer("plates", "Tectonic plates", "base", plate_rgb, {"type": "categorical", "items": [{"name": f"Plate {i}", "color": c} for i, c in enumerate(palette.PLATES)]}, description="Plate territories; yellow = convergent, cyan = divergent boundary cells.")

    riv = _rivers_overlay(width, height, arrays["river_mask"].astype(bool), arrays["lake_mask"].astype(bool), arrays["receiver"].astype(np.int64), g)
    add_layer("rivers", "Rivers & lakes", "overlay", riv, {"type": "categorical", "items": [{"name": "River", "color": (70, 140, 240)}, {"name": "Lake", "color": (86, 160, 240)}]}, pre_upsampled=True)
    enr = arrays["timestone_enrichment"].astype(np.float64)
    logv = np.log10(np.maximum(enr, 1e-3))
    trgb = cmap(np.clip(logv, 0.0, 3.2), palette.TIMESTONE)
    alpha = np.clip((logv - 0.35) / 1.5, 0.0, 0.88) * np.clip((enr - 1.0) / 1.0, 0.0, 1.0)
    add_layer("timestone", "Timestone enrichment", "overlay", _rgba(trgb, alpha), {"type": "gradient", "label": "log10 enrichment over background", "stops": palette.TIMESTONE}, description="Bedrock + placer timestone concentration (background = 1x).")
    ov = np.zeros((nlat, nlon, 4), dtype=np.uint8)
    ov[bt == 1] = (255, 214, 70, 235); ov[bt == -1] = (70, 220, 255, 235)
    add_layer("boundaries", "Plate boundaries", "overlay", ov, {"type": "categorical", "items": [{"name": "Convergent", "color": (255, 214, 70)}, {"name": "Divergent", "color": (70, 220, 255)}]})
    manifest = {"grid": g.spec(), "width": width, "height": height, "bounds": {"west": g.west, "east": g.west + g.span_lon, "south": g.north - g.span_lat, "north": g.north}, "layers": layers}
    return manifest, files, relief_hi


# ----------------------------------------------------------------------------- build


def refine_region(
    root: Path,
    world: str,
    window: dict[str, Any],
    resolution: str = "1536x768",
    parent_region: str | None = None,
    halo_cells: int | None = None,
    params: dict[str, Any] | None = None,
    label: str = "",
    log=None,
) -> dict:
    """Build (or reuse from cache) a regional refinement artifact and record it in the world namespace."""
    root = Path(root)
    rp = dict(DEFAULTS)
    for k, v in (params or {}).items():
        if k not in rp:
            raise ValueError(f"unknown region parameter {k!r}")
        rp[k] = v
    if halo_cells is not None:
        rp["halo_cells"] = int(halo_cells)
    rp["halo_cells"] = max(0, min(16, int(rp["halo_cells"])))
    res_name = config.canonical_resolution(resolution)
    w = _parse_window(window)
    g, core_mask, bounds = region_grid(w, res_name, rp["halo_cells"])
    halo = ~core_mask
    edge = _edge_mask(g)
    spec = _world_spec(root, world)
    root_seed = int(spec["seed"])

    if parent_region:
        fields, pinfo = _region_parent_fields(root, world, parent_region)
        chain_prefix = pinfo.get("parent_chain", parent_region)
    else:
        fields, pinfo = _base_parent_fields(root, world)
        chain_prefix = "world"
    pg = Grid.from_spec(pinfo["parent_grid"])
    # nested window must lie inside the parent's data bounds
    eps = 1e-6
    if not (bounds["west"] >= pg.west - eps and bounds["east"] <= pg.west + pg.span_lon + eps
            and bounds["south"] >= pg.north - pg.span_lat - eps and bounds["north"] <= pg.north + eps):
        raise ValueError(f"refined window+halo bounds {bounds} are not contained in parent bounds "
                         f"{ {'west': pg.west, 'east': pg.west + pg.span_lon, 'south': pg.north - pg.span_lat, 'north': pg.north} }; pick a window inside the parent region")

    key = {
        "node": "region", "parent_region": parent_region or "world", "parent_artifact": pinfo["parent_export"],
        "window": w, "resolution": res_name, "grid": g.spec(), "params": rp, "root_seed": root_seed,
        "code": region_code_version(), "deps": core.dependency_versions(),
    }
    aid = core.hash_obj(key)

    existing_region = None
    for rec in list_regions(root, world):
        if rec.get("artifact") == aid:
            existing_region = rec
            break
    if existing_region is not None and (root / "store" / aid / "meta.json").exists():
        if log:
            log(f"cached region {existing_region['id']} ({aid[:10]})")
        return existing_region

    def sample(name: str, nearest: bool = False) -> np.ndarray:
        arr, sg = fields[name]
        return regrid(arr, sg, g, nearest=nearest)

    if log:
        log(f"refining {world} window {w} at {res_name} -> local {g.nlon}x{g.nlat} (halo {rp['halo_cells']} cells)")

    elev_parent = sample("elevation_km").astype(np.float64)
    activity = np.clip(sample("tectonic_activity").astype(np.float64), 0.0, 1.5)
    plate_id = np.rint(sample("plate_id", nearest=True)).astype(np.int32)
    boundary_type = np.rint(sample("boundary_type", nearest=True)).astype(np.int32)
    P_parent_ann = np.maximum(sample("precip_annual_mm").astype(np.float64), 0.0)
    T_parent = sample("temperature_annual_c").astype(np.float64)
    U = sample("wind_u_annual").astype(np.float64)
    V = sample("wind_v_annual").astype(np.float64)
    T_month_parent = sample("temperature_c").astype(np.float64)
    P_month_parent = np.maximum(sample("precip_mm_per_day").astype(np.float64), 0.0)
    if T_month_parent.ndim != 3 or T_month_parent.shape[0] != 12:
        T_month_parent = np.repeat(T_parent[None, :, :], 12, axis=0)
        P_month_parent = np.repeat((P_parent_ann / 365.0)[None, :, :], 12, axis=0)
    decl = np.asarray(pinfo.get("declination_rad", _default_declination()), dtype=np.float64)
    if decl.ndim != 1 or decl.shape[0] != T_month_parent.shape[0]:
        decl = _default_declination()[: T_month_parent.shape[0]]

    # 1. relief: parent interpolated + tapered fractal detail, then local erosion with fixed parent halo ring
    taper = _taper(g, rp["halo_cells"])
    rng = core.make_rng(root_seed, "region", pinfo["parent_export"], w, res_name, "detail")
    detail = blob_noise(rng, g.xyz.reshape(-1, 3), [(2.4, 48, 0.5), (1.0, 120, 0.3), (0.42, 260, 0.2)]).reshape(g.shape)
    amp = np.where(elev_parent > 0.0, float(rp["detail_amplitude_km"]), float(rp["detail_amplitude_km"]) * 0.35)
    elev = elev_parent + amp * detail * taper
    elev = np.where(edge, elev_parent, elev)
    elev, erosion = _erode_local(g, rp, elev_parent, elev, activity, P_parent_ann, edge)
    if log:
        log("  relief/erosion done")

    # 2. climate: lapse-corrected temperature + local advected moisture with parent lateral BC
    T_local, P_local, T_month, P_month = _refine_climate(g, rp, edge, halo, elev_parent, elev, T_parent, P_parent_ann, U, V, T_month_parent, P_month_parent, decl)
    if log:
        log("  climate done")

    # 3. hydrology: snow/soil balance + open-boundary D8 routing with parent inlet discharge BC + lakes
    parent_discharge = sample("discharge_km3_per_yr").astype(np.float64)
    hydro_arrays, precip_annual, hydro_metrics = _hydrology_local(g, rp, edge, elev, T_month, P_month, decl, parent_discharge)
    if log:
        log("  hydrology done")

    # 4. biomes (shared classifier)
    bp = dict(BIOME_DEFAULTS)
    biome, ai, pet, biome_metrics = classify_biomes(g, bp, elev, T_month, P_month, decl)

    # 5. timestone: parent primary enrichment + local placer traps along the refined drainage network
    primary = np.maximum(sample("primary_enrichment").astype(np.float64), 1.0)
    placer = np.maximum(sample("placer_enrichment").astype(np.float64), 1.0)
    trap = np.ones(g.shape)
    trap = np.where(hydro_arrays["river_mask"], trap + float(rp["placer_trap_boost"]) * 0.5, trap)
    trap = np.where(hydro_arrays["lake_mask"], trap + float(rp["placer_trap_boost"]), trap)
    placer_local = 1.0 + (placer - 1.0) * trap * float(rp["placer_strength"])
    total = np.maximum(primary + (placer_local - 1.0), 0.5)
    thresholds = rp["class_thresholds"]
    classes = np.zeros(g.shape, dtype=np.uint8)
    classes[total >= thresholds[0]] = 1
    classes[total >= thresholds[1]] = 2
    classes[total >= thresholds[2]] = 3

    arrays: dict[str, np.ndarray] = {
        "elevation_km": elev.astype(np.float32), "elevation_parent_km": elev_parent.astype(np.float32),
        "erosion_km": erosion.astype(np.float32), "tectonic_activity": activity.astype(np.float32),
        "plate_id": plate_id, "boundary_type": boundary_type,
        "temperature_annual_c": T_local.astype(np.float32), "temperature_c": T_month.astype(np.float32),
        "precip_annual_mm": P_local.astype(np.float32), "precip_mm_per_day": P_month.astype(np.float32),
        "wind_u_annual": U.astype(np.float32), "wind_v_annual": V.astype(np.float32),
        "biome": biome.astype(np.uint8), "aridity_index": ai.astype(np.float32), "pet_annual_mm": pet.astype(np.float32),
        "timestone_enrichment": total.astype(np.float32), "primary_enrichment": primary.astype(np.float32),
        "placer_enrichment": placer_local.astype(np.float32), "timestone_class": classes,
        "core_mask": core_mask.astype(np.uint8),
    }
    for k, arr in hydro_arrays.items():
        arrays[k] = arr.astype(np.float32) if arr.dtype.kind == "f" else arr.astype(np.int32)

    # metrics over the core window (halo excluded)
    cw = g.area_weights * core_mask
    cws = max(float(cw.sum()), 1e-12)
    land_core = core_mask & (elev > 0.0)

    def cm(field, mask=None):
        m = cw * (core_mask if mask is None else mask)
        return float((field * m).sum() / max(float(m.sum()), 1e-12))

    metrics = {
        "land_fraction": g.weighted_fraction(land_core),
        "mean_land_elevation_km": cm(elev, land_core),
        "max_elevation_km": float(elev[core_mask].max()),
        "global_mean_temperature_c": cm(T_local),
        "land_mean_precip_mm_per_yr": cm(P_local, land_core),
        "land_mean_runoff_mm_per_yr": cm(hydro_arrays["runoff_annual_mm"], land_core),
        "mean_aridity_index_warm_land": biome_metrics["mean_aridity_index_warm_land"],
        "largest_biome": biome_metrics["largest_biome"],
        "timestone_background_enrichment": 1.0,
        "ore_grade_land_fraction_gt_threshold3": float((cw * land_core * (total >= thresholds[2])).sum() / max(float((cw * land_core).sum()), 1e-12)),
        "river_cells": int((hydro_arrays["river_mask"] & core_mask).sum()),
        "lake_cells": int((hydro_arrays["lake_mask"] & core_mask).sum()),
        "dry_depression_cells": int((hydro_arrays["dry_depression_mask"] & core_mask).sum()),
        "max_discharge_km3_per_yr": hydro_metrics["max_discharge_km3_per_yr"],
        "boundary_conditions": {
            "lateral_climate": "halo relaxation to parent humidity/precip + outer-ring Dirichlet; lapse-corrected temperature",
            "hydrology_inlet": "parent discharge / upstream area injected at window edge cells; open D8 outlet ring",
            "erosion": "fixed parent elevation on outer halo ring; open drainage boundary",
        },
    }

    width = int(rp["export_width"])
    manifest, files, relief_hi = _render_region(g, arrays, width, rp)
    depth = 1 if not parent_region else int(pinfo.get("parent_depth", 1)) + 1
    rid = "r" + aid[:10]
    parent_chain = f"{chain_prefix}/{rid}"
    manifest.update({
        "world": world, "artifact": aid, "region": rid, "tier": res_name, "grid": g.spec(),
        "parent": parent_region or "world", "parent_artifact": pinfo["parent_export"], "parent_chain": parent_chain,
        "depth": depth, "window": w, "bounds": bounds, "core_bounds": w, "halo_cells": rp["halo_cells"],
        "layer_source": "regional refinement",
        "provenance": {
            "kind": "regional refinement", "parent": parent_region or "world", "parent_artifact": pinfo["parent_export"],
            "parent_chain": parent_chain, "depth": depth, "window": w, "halo_cells": rp["halo_cells"],
            "resolution": res_name, "local_grid": g.spec(), "parent_grid": pinfo["parent_grid"],
            "arrays": sorted(arrays.keys()),
            "boundary_conditions": metrics["boundary_conditions"],
        },
    })
    files["layers.json"] = json.dumps(manifest, indent=1, sort_keys=True)
    # small review bundle for the region so it is inspectable like other artifacts
    buf = io.BytesIO()
    Image.fromarray(to_uint8(relief_hi)).resize((min(width, 768), max(2, int(min(width, 768) * g.nlat / g.nlon)))).save(buf, format="PNG")
    files["review/preview_relief.png"] = buf.getvalue()
    files["review/report.md"] = (
        f"# Regional refinement {rid}\n\n"
        f"- namespace: `{world}`\n- parent: `{parent_region or 'world'}` (artifact `{pinfo['parent_export']}`)\n"
        f"- window: lon {w['lon_min']}..{w['lon_max']}, lat {w['lat_min']}..{w['lat_max']} (halo {rp['halo_cells']} cells)\n"
        f"- local grid: {g.nlon} x {g.nlat} at target resolution {res_name}; bounds {bounds}\n"
        f"- depth: {depth}\n\n## Boundary conditions\n" +
        "".join(f"- **{k}**: {v}\n" for k, v in metrics["boundary_conditions"].items()) +
        "\n## Core-window metrics\n" +
        "".join(f"- {k}: {v}\n" for k, v in metrics.items() if k != "boundary_conditions")
    )
    meta = {
        "node": "region", "world": world, "tier": res_name, "grid": g.spec(), "root_seed": root_seed,
        "params": rp, "inputs": {"parent": pinfo["parent_export"]}, "key": key, "code": region_code_version(),
        "deps": core.dependency_versions(), "metrics": metrics, "parent": parent_region or "world",
        "parent_artifact": pinfo["parent_export"], "parent_chain": parent_chain, "depth": depth,
        "window": w, "bounds": bounds, "core_bounds": w, "halo_cells": rp["halo_cells"], "resolution": res_name,
        "region": rid,
    }
    core._write_artifact(root, aid, arrays, meta, files)
    rec = {
        "id": rid, "artifact": aid, "world": world, "parent": parent_region or "world",
        "parent_artifact": pinfo["parent_export"], "parent_chain": parent_chain, "depth": depth,
        "window": w, "bounds": bounds, "core_bounds": w, "halo_cells": rp["halo_cells"],
        "resolution": res_name, "grid": g.spec(), "label": label or f"window {w['lat_min']:.0f}..{w['lat_max']:.0f}, {w['lon_min']:.0f}..{w['lon_max']:.0f}",
        "created": _now(), "metrics": {k: v for k, v in metrics.items() if k != "boundary_conditions"},
    }
    core._append_jsonl(regions_path(root, world), rec)
    if log:
        log(f"built region {rid} ({aid}) depth {depth}")
    return rec


def _default_declination() -> np.ndarray:
    # approximate solar declination (radians) at mid-month; overwritten by the parent system artifact when present
    return np.deg2rad(np.array([-20.7, -12.6, -2.4, 9.4, 18.8, 23.1, 21.2, 13.5, 2.9, -8.9, -18.9, -23.0]))


def region_manifest(root: Path, world: str, artifact: str) -> dict:
    """Viewer manifest for a stored region artifact."""
    art = core.artifact_from_id(Path(root), artifact)
    if art.meta.get("node") != "region":
        raise ValueError("not a region artifact")
    manifest = json.loads((art.path / "layers.json").read_text())
    rec = find_region_by_artifact(Path(root), world, artifact)
    if rec is not None:
        manifest["region"] = rec["id"]
        manifest["label"] = rec.get("label", "")
    return manifest
