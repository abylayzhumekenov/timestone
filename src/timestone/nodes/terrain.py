"""Node: terrain. Fluvial erosion (stream power + hillslope diffusion) of the tectonic surface."""
from __future__ import annotations

import numpy as np

from ..core import Ctx, regrid, register
from ..flow import fill_depressions, route

DEFAULTS = {
    "erodibility": 0.018,  # K in E = K * precip * A^m * S  [km^(1-2m) Myr^-1]
    "exponent_m": 0.5,
    "erosion_myr": 25.0,
    "max_steps": 70,
    "cfl": 0.4,
    "diffusion_km2_per_myr": 15.0,
    "amax_erosion_km2": 2.0e6,
    # spatial rainfall weight for erosion: annual precipitation from the pre-erosion climate pass,
    # normalised by the land mean and clamped (1 = land-average rainfall)
    "precip_weight_min": 0.15,
    "precip_weight_max": 3.0,
    # rock erodibility: active tectonic belts / young orogens are softer than stable cratonic interiors
    "erodibility_activity_contrast": 0.6,
    # quasi-static tectonic uplift closure: restore eroded relief toward the supported tectonic surface
    # (lithosphere elevation) at uplift_rate * uplift_scale * (1 - h / h_tectonic) when uplift_scale > 0
    "uplift_scale": 0.45,
}
_FLOATS = tuple(k for k, v in DEFAULTS.items() if isinstance(v, float))
_INTS = ("max_steps",)


@register(
    "terrain",
    inputs=("lithosphere", "climate_pre"),
    gate=True,
    description="Stream-power erosion + hillslope diffusion of the tectonic surface, weighted by the pre-erosion climate pass precipitation -> final elevation, eroded rock column.",
    defaults=DEFAULTS,
    floats=_FLOATS,
    ints=_INTS,
)
def run(ctx: Ctx, p: dict, inputs: dict, out_dir) -> tuple[dict, dict]:
    g = ctx.grid
    nlat, nlon = g.nlat, g.nlon
    litho = inputs["lithosphere"]
    lgrid = litho.grid
    elev0 = regrid(litho.array("elevation_km").astype(np.float64), lgrid, g)
    activity = np.clip(regrid(litho.array("tectonic_activity").astype(np.float64), lgrid, g), 0.0, 1.5)
    uplift_rate = regrid(litho.array("uplift_rate_km_per_myr").astype(np.float64), lgrid, g) if "uplift_rate_km_per_myr" in litho.meta.get("arrays", {}) else np.zeros_like(elev0)
    uplift_rate = np.clip(uplift_rate, 0.0, 10.0)
    h = elev0.copy()
    uplift_total = np.zeros_like(h)
    K = p["erodibility"]
    m = p["exponent_m"]
    D = p["diffusion_km2_per_myr"]
    # Real rainfall spatial pattern from the pre-erosion climate pass (on the un-eroded relief):
    # annual precipitation normalised by the land mean so the average erosion budget stays calibrated.
    dc = inputs["climate_pre"]
    p_ann = regrid(dc.array("precip_annual_mm").astype(np.float64), dc.grid, g)
    land0 = elev0 > 0.0
    lw = g.area_weights[land0].sum() if land0.any() else 0.0
    p_land_mean = float((p_ann[land0] * g.area_weights[land0]).sum() / lw) if lw > 0 else 800.0
    precip = np.clip(p_ann / max(p_land_mean, 1.0), p["precip_weight_min"], p["precip_weight_max"])
    rock = np.clip(1.0 + p["erodibility_activity_contrast"] * (activity - 0.2), 0.5, 2.0)
    erod_field = precip * rock  # combined rainfall x rock-erodibility weight
    cell_area = g.cell_area_km2
    dx = np.broadcast_to(g.dx_km[:, None], (nlat, nlon))
    dy = g.dy_km

    # The explicit CFL time step shrinks with the cell size, so a fixed step cap would silently cut the
    # erosion time budget at finer grids. Allow proportionally more steps (reference: 192 rows = standard).
    max_steps_eff = int(round(p["max_steps"] * max(1.0, g.nlat / 192.0)))
    t = 0.0
    steps = 0
    for _ in range(max_steps_eff):
        if t >= p["erosion_myr"] - 1e-9:
            break
        land = h > 0.0
        if not land.any():
            break
        ocean = ~land
        filled = fill_depressions(h, g, ocean)
        r = route(filled, g, ocean, weight_km2=cell_area * erod_field)
        rec = r["receiver"]
        dist = r["receiver_dist_km"]
        A = r["accumulation_km2"]
        fflat = filled.ravel()
        hflat = h.ravel()
        rec_safe = np.where(rec >= 0, rec, 0)
        slope = np.where((rec >= 0) & land.ravel(), np.maximum(hflat - hflat[rec_safe], 0.0) / np.maximum(dist, 1.0), 0.0)
        # CFL: explicit stream-power stability
        coeff = (K * (np.maximum(A, 1.0) ** m)) / np.maximum(dist, 1.0) * erod_field.ravel()
        coeff = np.minimum(coeff, K * (p["amax_erosion_km2"] ** m) / np.maximum(dist, 1.0) * erod_field.ravel())
        cmax = float(coeff[land.ravel()].max()) if land.any() else 0.0
        dt = p["cfl"] / max(cmax, 1e-12)
        dt = min(dt, p["erosion_myr"] - t, 2.0)
        dt = max(dt, 1e-4)
        ero = K * erod_field.ravel() * (np.minimum(A, p["amax_erosion_km2"]) ** m) * slope * dt
        hf = np.where(land.ravel(), np.maximum(hflat - ero, 0.0), hflat).reshape(nlat, nlon)

        # quasi-static uplift closure: tectonic forcing from the fixed lithosphere state restores
        # eroded relief toward the supported tectonic elevation; rate vanishes as h -> elev0 and is
        # zero on ocean / inactive stable crust.
        if p["uplift_scale"] > 0.0 and np.any(uplift_rate > 0.0):
            up_room = np.clip(1.0 - hf / np.maximum(elev0, 1e-4), 0.0, 1.0)
            up = p["uplift_scale"] * uplift_rate * up_room * dt
            up = np.where((hf > 0.0) & (elev0 > 0.0), np.minimum(up, np.maximum(elev0 - hf, 0.0)), 0.0)
            hf = hf + up
            uplift_total += up

        # hillslope diffusion (land only, no-flux across coast)
        if D > 0.0:
            hm = hf > 0.0
            hE = np.roll(hf, -1, axis=1)
            hW = np.roll(hf, 1, axis=1)
            hE = np.where(hm & (np.roll(hm, -1, axis=1)), hE, hf)
            hW = np.where(hm & (np.roll(hm, 1, axis=1)), hW, hf)
            hN = np.empty_like(hf)
            hN[1:, :] = hf[:-1, :]
            hN[0, :] = hf[0, :]
            hN = np.where(hm & np.vstack([np.zeros((1, nlon), bool), hm[:-1, :]]), hN, hf)
            hS = np.empty_like(hf)
            hS[:-1, :] = hf[1:, :]
            hS[-1, :] = hf[-1, :]
            hS = np.where(hm & np.vstack([hm[1:, :], np.zeros((1, nlon), bool)]), hS, hf)
            # stability-limited explicit diffusion (cell width shrinks toward the poles)
            ax = np.minimum(D * dt / (dx * dx), 0.2)
            ay = min(D * dt / (dy * dy), 0.2)
            hf = np.where(hm, np.maximum(hf + ax * (hE + hW - 2.0 * hf) + ay * (hN + hS - 2.0 * hf), 0.0), hf)
        h = hf
        t += dt
        steps += 1

    eroded_net = elev0 - h
    eroded_gross = eroded_net + uplift_total
    eroded = eroded_gross
    land = h > 0.0
    ocean = ~land
    metrics = {
        "steps": steps,
        "max_steps_effective": max_steps_eff,
        "simulated_erosion_myr": float(t),
        "land_fraction": g.weighted_fraction(land),
        "mean_land_elevation_km": float((h[land] * g.area_weights[land]).sum() / max(g.area_weights[land].sum(), 1e-12)),
        "max_elevation_km": float(h.max()),
        "mean_denudation_on_land_km": float((np.maximum(eroded, 0.0)[land] * g.area_weights[land]).sum() / max(g.area_weights[land].sum(), 1e-12)),
        "max_denudation_km": float(eroded.max()),
        "mean_uplift_on_land_km": float((uplift_total[land] * g.area_weights[land]).sum() / max(g.area_weights[land].sum(), 1e-12)),
        "max_uplift_km": float(uplift_total.max()),
        "mean_net_erosion_on_land_km": float((eroded_net[land] * g.area_weights[land]).sum() / max(g.area_weights[land].sum(), 1e-12)),
        "eroded_cells_fraction": float(g.weighted_fraction(eroded > 0.1)),
        "mean_ocean_depth_km": float((h[ocean] * g.area_weights[ocean]).sum() / max(g.area_weights[ocean].sum(), 1e-12)),
        "precip_weight_land_mean_before_norm_mm_per_yr": p_land_mean,
        "precip_weight_land_mean": float((precip[land0] * g.area_weights[land0]).sum() / max(lw, 1e-12)) if land0.any() else 1.0,
        "precip_weight_max": float(precip.max()),
        "rock_erodibility_mean_on_land": float((rock[land0] * g.area_weights[land0]).sum() / max(lw, 1e-12)) if land0.any() else 1.0,
    }
    arrays = {
        "elevation_km": h.astype(np.float32),
        "elevation_tectonic_km": elev0.astype(np.float32),
        "erosion_km": eroded.astype(np.float32),
        "net_erosion_km": eroded_net.astype(np.float32),
        "uplift_km": uplift_total.astype(np.float32),
        "uplift_rate_km_per_myr": uplift_rate.astype(np.float32),
        "land_mask": land.astype(np.uint8),
    }
    return arrays, {"metrics": metrics}
