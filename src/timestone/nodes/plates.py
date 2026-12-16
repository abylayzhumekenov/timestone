"""Node: plates. Cheap initial conditions for tectonics: plate partition, Euler poles, initial continental crust, hotspots.

Splitting initial conditions from the 420-Myr simulation lets the lab reroll seeds and preview the starting
state in under a second, and only pay for the simulation (the `lithosphere` node) once a roll looks promising.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

from ..core import Ctx, register
from ..noise import blob_noise, norm

DEFAULTS = {
    "n_plates": 14,
    "mean_rotation_deg_per_myr": 0.42,
    "rotation_dispersion": 0.45,
    "plate_wiggle_deg": 6.0,
    "continent_scale_deg": 24.0,
    "continental_fraction": 0.37,
    "continent_seed": 0,
    "warp_amp_deg": 8.0,
    "shelf_thickness_km": 24.0,
    "interior_thickness_km": 41.0,
    "shelf_ramp_km": 260.0,
    "craton_variation_km": 2.4,
    "n_hotspots": 5,
    "hotspot_radius_deg": 7.0,
}
_FLOAT_KEYS = tuple(k for k, v in DEFAULTS.items() if isinstance(v, float))
_INT_KEYS = tuple(k for k, v in DEFAULTS.items() if isinstance(v, int))


def _init_plates(rng: np.random.Generator, xyz: np.ndarray, area: np.ndarray, k: int) -> np.ndarray:
    seeds = []
    for _ in range(k):
        if not seeds:
            seeds.append(norm(rng.normal(size=3)))
            continue
        cand = norm(rng.normal(size=(32, 3)))
        S = np.array(seeds)
        mx = (cand @ S.T).max(axis=1)
        seeds.append(cand[int(np.argmax(mx))])
    seeds = np.array(seeds)
    for _ in range(3):
        plate = np.argmax(xyz @ seeds.T, axis=1)
        ns = []
        for pid in range(k):
            m = plate == pid
            if not m.any():
                ns.append(seeds[pid])
                continue
            c = (xyz[m] * area[m, None]).sum(axis=0)
            ns.append(c / max(np.linalg.norm(c), 1e-9))
        seeds = np.array(ns)
    return seeds


def _init_euler(rng: np.random.Generator, xyz: np.ndarray, area: np.ndarray, seeds: np.ndarray, p: dict) -> np.ndarray:
    k = len(seeds)
    plate = np.argmax(xyz @ seeds.T, axis=1)
    plate_area = np.bincount(plate, weights=area, minlength=k)
    axes = norm(rng.normal(size=(k, 3)))
    mean = p["mean_rotation_deg_per_myr"]
    speeds = mean * np.exp(rng.normal(0.0, p["rotation_dispersion"], size=k))
    speeds = np.clip(speeds, 0.2 * mean, 2.2 * mean)
    omega = axes * np.deg2rad(speeds)[:, None]
    w_mean = (omega * plate_area[:, None]).sum(axis=0) / plate_area.sum()
    omega = omega - w_mean
    rms = np.sqrt((np.sum(omega * omega, axis=1) * plate_area).sum() / plate_area.sum())
    target = np.deg2rad(mean)
    if rms > 1e-9:
        omega *= target / rms
    return omega


def _sample_latlon(field2d: np.ndarray, lat_deg: np.ndarray, lon_deg: np.ndarray, grid) -> np.ndarray:
    nlat, nlon = grid.nlat, grid.nlon
    rf = (90.0 - lat_deg) / grid.dlat - 0.5
    cf = (lon_deg + 180.0) / grid.dlon - 0.5
    r0f = np.floor(rf)
    c0f = np.floor(cf)
    wr = rf - r0f
    wc = cf - c0f
    r0 = r0f.astype(np.int64)
    c0 = c0f.astype(np.int64)
    r0i = np.clip(r0, 0, nlat - 1)
    r1i = np.clip(r0 + 1, 0, nlat - 1)
    c0i = c0 % nlon
    c1i = (c0 + 1) % nlon
    return (
        field2d[r0i, c0i] * (1 - wr) * (1 - wc)
        + field2d[r0i, c1i] * (1 - wr) * wc
        + field2d[r1i, c0i] * wr * (1 - wc)
        + field2d[r1i, c1i] * wr * wc
    )


def _weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    order = np.argsort(values)
    v = values[order]
    w = weights[order]
    cw = np.cumsum(w) / w.sum()
    return float(np.interp(q, cw, v))


def _initial_crust(rng: np.random.Generator, grid, xyz: np.ndarray, area_w: np.ndarray, p: dict):
    """Domain-warped multi-octave continental potential -> ragged coverage mask, thickness with shelf ramp."""
    n = xyz.shape[0]
    nlat, nlon = grid.nlat, grid.nlon
    pot = np.zeros(n, dtype=np.float64)
    octaves = [(1.0, 0.42, 30), (0.48, 0.30, 70), (0.24, 0.18, 140), (0.11, 0.10, 240)]
    for rel, amp, count in octaves:
        centers = norm(rng.normal(size=(count, 3)))
        width = np.deg2rad(p["continent_scale_deg"] * rel) * np.exp(rng.normal(0.0, 0.28, size=count))
        a = rng.normal(0.0, 1.0, size=count)
        a = np.sign(a) * np.abs(a) ** 1.15
        for i in range(count):
            pot += amp * a[i] * np.exp(-(1.0 - xyz @ centers[i]) / (1.0 - np.cos(width[i])))
    pot = (pot - pot.mean()) / (pot.std() + 1e-9)
    pot2d = pot.reshape(nlat, nlon)
    warp_spec = [(p["continent_scale_deg"] * 0.9, 10, 0.55), (p["continent_scale_deg"] * 0.35, 28, 0.30), (p["continent_scale_deg"] * 0.14, 70, 0.15)]
    wlat = blob_noise(rng, xyz, warp_spec).reshape(nlat, nlon) * p["warp_amp_deg"]
    wlon = blob_noise(rng, xyz, [(s * 0.8, c, w) for s, c, w in warp_spec]).reshape(nlat, nlon) * p["warp_amp_deg"] * 1.15
    lat_w = np.clip(grid.lat2d + wlat, -90.0, 90.0)
    lon_w = grid.lon2d + wlon
    pot_w = _sample_latlon(pot2d, lat_w, lon_w, grid).ravel()
    thr = _weighted_quantile(pot_w, area_w, 1.0 - p["continental_fraction"])
    mask = (pot_w > thr).reshape(nlat, nlon)
    edt = ndimage.distance_transform_edt(mask, sampling=(grid.dy_km, float(np.mean(grid.dx_km)))).ravel()
    ramp = 1.0 - np.exp(-edt / p["shelf_ramp_km"])
    cvar = blob_noise(rng, xyz, [(20.0, 10, 0.6), (9.0, 30, 0.4)])
    thick = p["shelf_thickness_km"] + (p["interior_thickness_km"] - p["shelf_thickness_km"]) * ramp + p["craton_variation_km"] * cvar * ramp
    thick = np.clip(thick, 18.0, p["interior_thickness_km"] + p["craton_variation_km"])
    cont = mask.ravel().astype(np.float32)
    thick = np.where(cont > 0.5, thick, 0.0).astype(np.float32)
    return cont, thick


@register(
    "plates",
    inputs=("system",),
    gate=False,
    description="Starting conditions: plate partition, Euler poles, initial continental crust and hotspots (fast preview).",
    defaults=DEFAULTS,
    floats=_FLOAT_KEYS,
    ints=_INT_KEYS,
)
def run(ctx: Ctx, p: dict, inputs: dict, out_dir) -> tuple[dict, dict]:
    g = ctx.grid
    nlat, nlon = g.nlat, g.nlon
    xyz = g.xyz.reshape(-1, 3)
    area = g.cell_area_km2.ravel().astype(np.float64)
    area_w = g.area_weights.ravel().astype(np.float64)
    P = int(p["n_plates"])

    seeds = _init_plates(ctx.rng("plates", "plates"), xyz, area, P)
    omega = _init_euler(ctx.rng("plates", "euler"), xyz, area, seeds, p)
    # Wiggly plate boundaries: warp the point being classified by a smooth multi-octave angular displacement
    # field before taking the nearest seed. (Adding a common scalar noise to every plate's score would not
    # move boundaries at all; the displacement has to change which seed a point is closest to.)
    wig_spec = [(18.0, 10, 0.45), (9.0, 26, 0.35), (4.5, 60, 0.28), (2.5, 120, 0.22)]
    wA = blob_noise(ctx.rng("plates", "plate-wiggle"), xyz, wig_spec)
    wB = blob_noise(ctx.rng("plates", "plate-wiggle2"), xyz, wig_spec)
    t1 = np.cross(xyz, np.array([0.0, 0.0, 1.0]))
    n1 = np.linalg.norm(t1, axis=1, keepdims=True)
    polar = n1[:, 0] < 0.15
    if polar.any():
        t1[polar] = np.cross(xyz[polar], np.array([1.0, 0.0, 0.0]))
        n1 = np.linalg.norm(t1, axis=1, keepdims=True)
    t1 = t1 / np.maximum(n1, 1e-12)
    t2 = np.cross(xyz, t1)
    amp = np.deg2rad(p["plate_wiggle_deg"])
    warped = norm(xyz + (amp * wA)[:, None] * t1 + (amp * wB)[:, None] * t2)
    labels0 = np.argmax(warped @ seeds.T, axis=1).astype(np.int32)
    cont0, thick0 = _initial_crust(ctx.rng("plates", "continents", int(p["continent_seed"])), g, xyz, area_w, p)

    nh = int(p["n_hotspots"])
    hot = norm(ctx.rng("plates", "hotspots").normal(size=(nh, 3))) if nh > 0 else np.zeros((0, 3))
    hot_radii = p["hotspot_radius_deg"] * (0.8 + 0.4 * ctx.rng("plates", "hotspots2").random(nh)) if nh > 0 else np.zeros(0)

    # metrics
    beta = 1.0 - 2800.0 / 3300.0
    datum = 5.2
    tc = datum / beta
    land0 = (thick0 > tc) & (cont0 > 0.5)
    w = area_w
    plate_area = np.bincount(labels0, weights=w, minlength=P)
    seeds_deg = np.rad2deg(np.linalg.norm(omega, axis=1))
    metrics = {
        "n_plates": P,
        "initial_continental_coverage": float(w[cont0 > 0.5].sum()),
        "initial_land_fraction": float(w[land0].sum()),
        "initial_mean_continental_thickness_km": float((thick0[cont0 > 0.5] * w[cont0 > 0.5]).sum() / max(w[cont0 > 0.5].sum(), 1e-12)),
        "plate_area_fraction_min": float(plate_area.min() / w.sum()),
        "plate_area_fraction_max": float(plate_area.max() / w.sum()),
        "plate_speeds_deg_per_myr": [round(float(s), 3) for s in seeds_deg],
        "n_hotspots": nh,
    }
    arrays = {
        "plate_id0": labels0.reshape(nlat, nlon).astype(np.int16),
        "cont0": cont0.reshape(nlat, nlon).astype(np.float32),
        "thick0": thick0.reshape(nlat, nlon).astype(np.float32),
        "plate_seeds_t0": seeds.astype(np.float32),
        "euler_omega_rad_per_myr": omega.astype(np.float32),
        "hotspots": hot.astype(np.float32),
        "hotspot_radii_deg": hot_radii.astype(np.float32),
    }
    meta = {"metrics": metrics, "history_myr_per_step": None}
    return arrays, meta
