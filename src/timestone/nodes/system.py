"""Node: system. Star/planet geometry -> monthly top-of-atmosphere insolation."""
from __future__ import annotations

import numpy as np

from ..core import Ctx, register

DEFAULTS = {
    "solar_constant_w_m2": 1361.0,
    "luminosity": 1.0,
    "semimajor_axis_au": 1.0,
    "obliquity_deg": 23.44,
    "eccentricity": 0.0167,
    "perihelion_longitude_deg": 282.9,
    "months": 12,
}


@register(
    "system",
    inputs=(),
    gate=False,
    description="Orbital and rotational parameters -> monthly insolation by latitude/longitude.",
    defaults=DEFAULTS,
    floats=("solar_constant_w_m2", "luminosity", "semimajor_axis_au", "obliquity_deg", "eccentricity", "perihelion_longitude_deg"),
    ints=("months",),
)
def run(ctx: Ctx, p: dict, inputs: dict, out_dir) -> tuple[dict, dict]:
    g = ctx.grid
    months = p["months"]
    eps = np.deg2rad(p["obliquity_deg"])
    e = p["eccentricity"]
    varpi = np.deg2rad(p["perihelion_longitude_deg"])
    s0 = p["solar_constant_w_m2"] * p["luminosity"] / (p["semimajor_axis_au"] ** 2)
    lat = np.deg2rad(g.lat_deg)  # (nlat,)
    # Solar longitude L: 0 = northern spring equinox, advancing through the year.
    L = 2.0 * np.pi * np.arange(months) / months
    decl = np.arcsin(np.sin(eps) * np.sin(L))  # (months,)
    # inverse-square distance factor with perihelion at longitude varpi
    r_ratio = (1.0 - e * e) / (1.0 + e * np.cos(L - varpi))
    dist_factor = 1.0 / (r_ratio * r_ratio)

    # Insolation is longitude-uniform, so store it zonally as (months, nlat) instead of a 3D field.
    ins = np.zeros((months, g.nlat), dtype=np.float64)
    for m in range(months):
        d = decl[m]
        h0 = np.arccos(np.clip(-np.tan(lat) * np.tan(d), -1.0, 1.0))
        daily = (s0 * dist_factor[m] / np.pi) * (
            h0 * np.sin(lat) * np.sin(d) + np.cos(lat) * np.cos(d) * np.sin(h0)
        )
        ins[m] = np.clip(daily, 0.0, None)
    annual = ins.mean(axis=0)
    row_w = g.area_weights.sum(axis=1)
    row_w = row_w / row_w.sum()
    global_mean = float((annual * row_w).sum())
    metrics = {
        "months": months,
        "obliquity_deg": p["obliquity_deg"],
        "global_mean_insolation_w_m2": global_mean,
        "equator_annual_mean_w_m2": float(annual[g.nlat // 2]),
        "north_pole_winter_w_m2": float(ins[months // 2, 0]),
        "north_pole_summer_w_m2": float(ins[0, 0]),
    }
    arrays = {
        "insolation_zonal": ins.astype(np.float32),          # (months, nlat) W/m2
        "insolation_annual_zonal": annual.astype(np.float32),  # (nlat,)
        "declination_rad": decl.astype(np.float32),
    }
    return arrays, {"metrics": metrics}
