"""Node: climate. Seasonal energy-balance temperature, circulation-derived winds and moisture transport."""
from __future__ import annotations

import numpy as np
from scipy import ndimage, linalg

from ..core import R_EARTH_KM, Ctx, regrid, register

DEFAULTS = {
    # zonal energy balance model
    "olr_a_w_m2": 206.0,
    "olr_b_w_m2_k": 2.1,
    "transport_d_w_m2_k": 0.7,
    "albedo_ocean": 0.28,
    "albedo_land": 0.32,
    "albedo_ice": 0.58,
    "ice_temp_c": -4.0,
    "ice_transition_k": 3.0,
    "ocean_mixed_layer_m": 50.0,
    "land_heat_capacity_ratio": 0.3,
    "spinup_years": 14,
    "steps_per_month": 3,
    # spatial temperature
    "lapse_rate_k_per_km": 6.5,
    "continentality_land": 2.9,
    "continentality_ocean": 0.75,
    # winds
    "wind_trade_m_s": 6.0,
    "wind_westerlies_m_s": 9.0,
    "wind_polar_m_s": 4.0,
    "wind_itcz_factor": 0.55,
    "wind_itcz_v_m_s": 1.4,
    "wind_subtrop_v_m_s": 1.0,
    "wind_midlat_v_m_s": 2.0,
    "pressure_temp_coef_hpa_per_k": 0.9,
    "geostrophic_scale": 0.45,
    "geostrophic_max_m_s": 12.0,
    # moisture
    "saturation_scale": 1.8,
    "rh_condensation": 0.72,
    "k_cond_per_day": 1.0,
    "k_res_per_day": 0.05,
    "k_evap_per_day": 0.30,
    "evap_land_factor": 0.35,
    "recycle_fraction": 0.5,
    "moisture_iter": 80,
    "moisture_dt_days": 0.3,
    # idealized three-cell overturning: ascent enhances rain, subsidence dries the column
    "cell_ascent_rain_per_day": 0.026,
    "cell_subsidence_dry_per_day": 0.018,
    # idealized wind-driven surface currents + mixed-layer SST anomalies
    "surface_current_factor": 0.03,  # fraction of surface wind speed (plus Ekman-style rotation)
    "surface_current_rotation_deg": 22.0,
    "sst_relax_days": 260.0,
    "sst_cell_anomaly_amplitude_c": 3.0,  # subtropical subsidence warms / ascent + equatorial upwelling cools the mixed layer
    "sst_cycles": 2,
}
_FLOATS = tuple(k for k, v in DEFAULTS.items() if isinstance(v, float))
_INTS = ("spinup_years", "steps_per_month", "moisture_iter")


def saturation_mm(t_c: np.ndarray, scale: float) -> np.ndarray:
    """Column water vapour at saturation (mm) from surface temperature (deg C)."""
    tc = np.asarray(t_c, dtype=np.float64)
    es = 6.112 * np.exp(17.67 * tc / (tc + 243.5))  # hPa
    return scale * es


def _zonal_ebm(grid, insol_z: np.ndarray, land_fraction: np.ndarray, p: dict) -> np.ndarray:
    """Seasonal 1-D energy balance model. Returns monthly-mean zonal temperature (12, nlat) in deg C."""
    nlat = grid.nlat
    lat = np.deg2rad(grid.lat_deg)
    x = np.sin(lat)
    dphi = np.deg2rad(grid.dlat)
    # note row 0 is north (x decreasing with row index)
    x_top = np.sin(lat + dphi / 2.0)
    x_bot = np.sin(lat - dphi / 2.0)
    x_top = np.clip(x_top, -1.0, 1.0)
    x_bot = np.clip(x_bot, -1.0, 1.0)
    dx_cell = x_top - x_bot  # > 0, north edge minus south edge in x (x decreases southward)
    dx_top = np.empty(nlat)
    dx_top[1:] = x[:-1] - x[1:]
    dx_top[0] = 1.0
    dx_bot = np.empty(nlat)
    dx_bot[:-1] = x[:-1] - x[1:]
    dx_bot[-1] = 1.0
    D = p["transport_d_w_m2_k"]
    ct = 1.0 - x_top**2
    cb = 1.0 - x_bot**2
    up = np.zeros(nlat)  # coefficient on T[j-1]
    lo = np.zeros(nlat)  # coefficient on T[j+1]
    diagL = np.zeros(nlat)
    up[1:] = D * ct[1:] / dx_top[1:]
    lo[:-1] = D * cb[:-1] / dx_bot[:-1]
    diagL = -(up + lo) / dx_cell
    up = up / dx_cell
    lo = lo / dx_cell
    # operator L has diag diagL, upper (j-1) up, lower (j+1) lo.

    sec_per_year = 365.25 * 24 * 3600
    c_ocean = 1000.0 * 4200.0 * p["ocean_mixed_layer_m"] / sec_per_year  # W yr / m^2 / K
    c_land = c_ocean * p["land_heat_capacity_ratio"]
    C = c_ocean * (1.0 - land_fraction) + c_land * land_fraction
    dt = 1.0 / (12.0 * p["steps_per_month"])
    B = p["olr_b_w_m2_k"]
    A = p["olr_a_w_m2"]
    a_oc, a_la, a_ice = p["albedo_ocean"], p["albedo_land"], p["albedo_ice"]
    t_ice, w_ice = p["ice_temp_c"], p["ice_transition_k"]
    months = insol_z.shape[0]

    T = np.full(nlat, 15.0)
    ab = np.zeros((3, nlat))
    sumT = np.zeros((months, nlat))
    count = np.zeros(months)
    n_years = int(p["spinup_years"])
    spm = int(p["steps_per_month"])
    for year in range(n_years):
        last = year == n_years - 1
        for m in range(months):
            S = insol_z[m]
            for _ in range(spm):
                ice = 0.5 * (1.0 - np.tanh((T - t_ice) / w_ice))
                a_nf = a_oc * (1.0 - land_fraction) + a_la * land_fraction
                alb = a_nf + (a_ice - a_nf) * ice
                rhs = (C / dt) * T + S * (1.0 - alb) - A
                ab[0, 0] = 0.0
                ab[0, 1:] = -lo[:-1]  # upper diagonal: coefficient on T[j] in row j-1
                ab[1, :] = C / dt + B - diagL
                ab[2, :-1] = -up[1:]  # lower diagonal: coefficient on T[j] in row j+1
                ab[2, -1] = 0.0
                T = linalg.solve_banded((1, 1), ab, rhs)
                if last:
                    sumT[m] += T
                    count[m] += 1.0
    return sumT / np.maximum(count, 1.0)[:, None]


def _advect_plan(u: np.ndarray, v: np.ndarray, dt_days: float, grid) -> tuple:
    """Precompute backtrace sample indices/weights for semi-Lagrangian advection of a monthly wind field.

    The wind field is fixed across a month's moisture iterations, so the expensive geometry (lon/lat,
    backtraced departure points, bilinear indices and weights) is computed once per month instead of once
    per pseudo-time iteration.
    """
    nlat, nlon = grid.nlat, grid.nlon
    sec = dt_days * 86400.0
    lat = grid.lat2d
    lon = grid.lon2d
    coslat = np.clip(np.cos(np.deg2rad(lat)), 0.12, 1.0)
    dlat = v * sec / 111195.0
    dlon = u * sec / (111195.0 * coslat)
    lat_d = lat - dlat
    lon_d = lon - dlon
    over = lat_d > 90.0
    if over.any():
        lat_d = np.where(over, 180.0 - lat_d, lat_d)
        lon_d = np.where(over, lon_d + 180.0, lon_d)
    under = lat_d < -90.0
    if under.any():
        lat_d = np.where(under, -180.0 - lat_d, lat_d)
        lon_d = np.where(under, lon_d + 180.0, lon_d)
    lat_d = np.clip(lat_d, -89.999, 89.999)
    rf = (90.0 - lat_d) / grid.dlat - 0.5
    cf = (lon_d + 180.0) / grid.dlon - 0.5
    r0f = np.floor(rf)
    c0f = np.floor(cf)
    wr = (rf - r0f).ravel()
    wc = (cf - c0f).ravel()
    r0 = r0f.astype(np.int64).ravel()
    c0 = c0f.astype(np.int64).ravel()
    r0i = np.clip(r0, 0, nlat - 1)
    r1i = np.clip(r0 + 1, 0, nlat - 1)
    c0i = c0 % nlon
    c1i = (c0 + 1) % nlon
    i00 = (r0i * nlon + c0i).astype(np.int32)
    i01 = (r0i * nlon + c1i).astype(np.int32)
    i10 = (r1i * nlon + c0i).astype(np.int32)
    i11 = (r1i * nlon + c1i).astype(np.int32)
    w00 = (1.0 - wr) * (1.0 - wc)
    w01 = (1.0 - wr) * wc
    w10 = wr * (1.0 - wc)
    w11 = wr * wc
    return i00, i01, i10, i11, w00, w01, w10, w11


def _advect_apply(field: np.ndarray, plan: tuple) -> np.ndarray:
    i00, i01, i10, i11, w00, w01, w10, w11 = plan
    flat = field.ravel()
    return (flat[i00] * w00 + flat[i01] * w01 + flat[i10] * w10 + flat[i11] * w11).reshape(field.shape)


def _advect2d(field: np.ndarray, u: np.ndarray, v: np.ndarray, dt_days: float, grid) -> np.ndarray:
    """Convenience wrapper (one-shot advection) around plan + apply."""
    return _advect_apply(field, _advect_plan(u, v, dt_days, grid))


def _run_climate(ctx: Ctx, p: dict, sys_arrays: dict, elev: np.ndarray, out_dir) -> tuple[dict, dict]:
    """Shared climate model. `elev` is the surface relief the climate is computed on (tectonic for the
    pre-erosion pass, eroded terrain for the final pass)."""
    g = ctx.grid
    nlat, nlon = g.nlat, g.nlon
    elev = np.asarray(elev, dtype=np.float64)
    decl = np.rad2deg(sys_arrays["declination_rad"].astype(np.float64)) if "declination_rad" in sys_arrays else np.zeros(12)
    months = int(decl.shape[0])
    land = elev > 0.0
    w = g.area_weights

    # ---- 1. zonal seasonal EBM (system stores insolation zonally: (months, nlat))
    insol_z = sys_arrays["insolation_zonal"].astype(np.float64)
    if insol_z.shape[1] != nlat:  # coarse system grid -> destination latitude rows (linear interpolation, pole clamp)
        src_n = insol_z.shape[1]
        lat_src = (90.0 - (np.arange(src_n) + 0.5) * 180.0 / src_n)[::-1]
        insol_asc = insol_z[:, ::-1]
        lat_dst = g.lat_deg
        insol_z = np.stack([np.interp(lat_dst, lat_src, insol_asc[m]) for m in range(insol_z.shape[0])]).astype(np.float64)
    months = insol_z.shape[0]
    row_w = w.sum(axis=1)
    land_frac_row = ((land.astype(np.float64) * w).sum(axis=1)) / np.maximum(row_w, 1e-12)
    T_zonal = _zonal_ebm(g, insol_z, land_frac_row, p)  # (12, nlat)

    # ---- 2. spatial temperature: continentality + lapse rate
    T_ann_z = T_zonal.mean(axis=0)
    contrast = T_zonal - T_ann_z[None, :]
    # physical smoothing width (reference: 1.2 cells at 192 rows = standard tier)
    sig_cells = max(0.5, 1.2 * g.nlat / 192.0)
    smooth_land = ndimage.gaussian_filter(land.astype(np.float64), sigma=(sig_cells, sig_cells), mode=("nearest", "wrap"))
    amp = p["continentality_ocean"] + (p["continentality_land"] - p["continentality_ocean"]) * smooth_land
    T = T_ann_z[None, :, None] + amp[None, :, :] * contrast[:, :, None] - p["lapse_rate_k_per_km"] * np.maximum(elev, 0.0)[None, :, :]
    T = T.astype(np.float32)  # keep the 12-month field in float32 to bound memory at fine grids

    # ---- 3. winds: zonal belts shifted by the ITCZ + geostrophic response to land-sea thermal lows
    lat = g.lat_deg  # (nlat,)
    u_belt = np.zeros((months, nlat))
    v_belt = np.zeros((months, nlat))
    for m in range(months):
        itcz = p["wind_itcz_factor"] * decl[m]
        ph = lat - itcz
        aph = np.abs(ph)
        tr = p["wind_trade_m_s"] * np.exp(-(((aph - 12.0) / 12.0) ** 2))
        we = p["wind_westerlies_m_s"] * np.exp(-(((aph - 48.0) / 13.0) ** 2))
        po = p["wind_polar_m_s"] * np.exp(-(((aph - 80.0) / 11.0) ** 2))
        u_belt[m] = -tr + we - po
        conv_itcz = -np.sign(ph) * p["wind_itcz_v_m_s"] * np.exp(-((ph / 20.0) ** 2))
        conv_n = -np.sign(ph - 50.0) * p["wind_midlat_v_m_s"] * np.exp(-(((ph - 50.0) / 13.0) ** 2))
        conv_s = -np.sign(ph + 50.0) * p["wind_midlat_v_m_s"] * np.exp(-(((ph + 50.0) / 13.0) ** 2))
        divergence_sub = np.sign(ph) * p["wind_subtrop_v_m_s"] * np.exp(-(((np.abs(ph) - 26.0) / 11.0) ** 2))
        v_belt[m] = conv_itcz + conv_n + conv_s + divergence_sub
    U = np.broadcast_to(u_belt[:, :, None], (months, nlat, nlon)).copy()
    V = np.broadcast_to(v_belt[:, :, None], (months, nlat, nlon)).copy()

    T_zm = T.mean(axis=2, keepdims=True)
    p_anom = -p["pressure_temp_coef_hpa_per_k"] * (T - T_zm) * 100.0  # Pa; warm anomaly -> low pressure
    dlon_rad = np.deg2rad(g.dlon)
    dlat_rad = np.deg2rad(g.dlat)
    Rm = R_EARTH_KM * 1000.0
    cosphi = np.clip(np.cos(np.deg2rad(lat)), 0.15, 1.0)
    dx_m = Rm * cosphi[:, None] * dlon_rad
    dpdx = (np.roll(p_anom, -1, axis=2) - np.roll(p_anom, 1, axis=2)) / (2.0 * dx_m[None, :, :])
    dp_drow = np.gradient(p_anom, axis=1)
    dpdy = -dp_drow / (Rm * dlat_rad)
    fcor = 2.0 * 7.2921e-5 * np.sin(np.deg2rad(lat))
    fsign = np.where(fcor >= 0.0, 1.0, -1.0)
    feff = fsign * np.maximum(np.abs(fcor), 2.5e-5)
    rho = 1.2
    ug = -(1.0 / (rho * feff[None, :, None])) * dpdy * p["geostrophic_scale"]
    vg = (1.0 / (rho * feff[None, :, None])) * dpdx * p["geostrophic_scale"]
    gmag = np.sqrt(ug * ug + vg * vg)
    fac = np.minimum(1.0, p["geostrophic_max_m_s"] / np.maximum(gmag, 1e-9))
    U = U + ug * fac
    V = V + vg * fac
    # calm the immediate poles a little (geostrophic approximation degenerates there)
    calm = np.clip(np.cos(np.deg2rad(lat)) / 0.2, 0.25, 1.0)
    U *= calm[None, :, None]
    V *= calm[None, :, None]

    # ---- 3b. idealized overturning cells: vertical motion from meridional surface-wind convergence
    dlat_rad = np.deg2rad(g.dlat)
    w_cell = np.gradient(v_belt, axis=1) / dlat_rad / 10.0  # >0 ascent (ITCZ, storm tracks), <0 subsidence (subtropics, poles)
    w_cell = np.clip(w_cell, -1.0, 1.0)

    # ---- 3c. idealized wind-driven surface currents and mixed-layer SST anomalies
    # Surface current = drag fraction of the wind, rotated by an Ekman-like angle (right in NH, left in SH).
    # The monthly mixed-layer temperature anomaly is advected by those currents and relaxed back to the
    # zonal EBM temperature (semi-Lagrangian, periodic in month, spun up for sst_cycles years).
    rot = np.deg2rad(p["surface_current_rotation_deg"]) * np.sign(np.sin(np.deg2rad(lat)))[None, :, None]
    cr, sr = np.cos(rot), np.sin(rot)
    cfac = p["surface_current_factor"]
    CU = cfac * (U * cr + V * sr) * (~land)[None, :, :]
    CV = cfac * (V * cr - U * sr) * (~land)[None, :, :]
    sst_anom = np.zeros((nlat, nlon), dtype=np.float64)
    relax_dt = p["sst_relax_days"]
    sst_keep = float(np.exp(-30.4 / relax_dt))
    for _cycle in range(int(p["sst_cycles"])):
        for m in range(months):
            plan_o = _advect_plan(CU[m], CV[m], 30.4, g)
            adv = _advect_apply(sst_anom, plan_o)
            target = (-p["sst_cell_anomaly_amplitude_c"] * w_cell[m])[:, None] * np.ones((1, nlon))
            sst_anom = np.where(~land, adv + (target - adv) * (1.0 - sst_keep), adv * 0.25)
    T = (T.astype(np.float64) + sst_anom * (~land)).astype(np.float32)

    # ---- 4. moisture transport and precipitation
    # Only T (float32, 12 months) and P (float32, 12 months) are kept as full fields; qsat is computed on
    # the fly per month and evaporation/humidity are reduced to scalar metrics, so working memory stays
    # proportional to one/two monthly fields instead of ~9 float64 fields.
    ocean = ~land
    evap_rate = p["k_evap_per_day"]
    k_cond = p["k_cond_per_day"]
    k_res = p["k_res_per_day"]
    rh = p["rh_condensation"]
    dt = p["moisture_dt_days"]
    n_iter = int(p["moisture_iter"])
    P_out = np.zeros((months, nlat, nlon), dtype=np.float32)
    E_ocean_month = np.zeros(months)
    E_global_month = np.zeros(months)
    q = 0.6 * saturation_mm(T[0], p["saturation_scale"])
    ocean_w = w * ocean
    ocean_wsum = max(float(ocean_w.sum()), 1e-12)
    w_flat = w
    for m in range(months):
        qm = saturation_mm(T[m], p["saturation_scale"])
        u = U[m]
        v = V[m]
        adv_plan = _advect_plan(u, v, dt, g)  # fixed wind field for this month: precompute once
        Psum = np.zeros((nlat, nlon), dtype=np.float64)
        E_ocean_sum = 0.0
        E_global_sum = 0.0
        P_prev = np.zeros((nlat, nlon), dtype=np.float64)
        land_f = land
        for _ in range(n_iter):
            q_adv = _advect_apply(q, adv_plan)
            ev_pot_oc = evap_rate * np.maximum(qm - q_adv, 0.0) * ocean
            ev_pot_la = evap_rate * p["evap_land_factor"] * np.maximum(qm - q_adv, 0.0) * land_f
            ev_la = np.minimum(ev_pot_la * dt, p["recycle_fraction"] * P_prev * dt + 1e-6)
            evap = ev_pot_oc + ev_la / dt
            q1 = q_adv + evap * dt
            excess = np.maximum(q1 - rh * qm, 0.0)
            P_inst = k_cond * excess + k_res * q1 * np.clip(q1 / np.maximum(qm, 1e-6), 0.0, 1.0)
            # idealized overturning cells: ascent enhances rainout, subsidence dries the column
            asc = np.clip(w_cell[m], 0.0, 1.0)[:, None]
            des = np.clip(-w_cell[m], 0.0, 1.0)[:, None]
            P_inst = P_inst + p["cell_ascent_rain_per_day"] * asc * q1 * np.clip(q1 / np.maximum(qm, 1e-6), 0.0, 1.0)
            P_inst = np.minimum(P_inst, q1 / dt)  # cannot rain more than the column holds
            q = np.maximum(q1 - P_inst * dt, 0.0)
            q = q * (1.0 - np.clip(p["cell_subsidence_dry_per_day"] * des * dt, 0.0, 0.5))
            Psum += P_inst * dt
            E_ocean_sum += float((ev_pot_oc * ocean_w).sum()) * dt
            E_global_sum += float((evap * w_flat).sum()) * dt
            P_prev = P_inst
        total_days = n_iter * dt
        P_out[m] = (Psum / total_days).astype(np.float32)
        E_ocean_month[m] = E_ocean_sum / total_days / ocean_wsum
        E_global_month[m] = E_global_sum / total_days

    t_ann = T.mean(axis=0)
    p_ann = P_out.mean(axis=0) * 365.0
    land_ann = p_ann[land]
    tropical = np.abs(g.lat2d) < 10.0
    subtrop = (np.abs(g.lat2d) >= 18.0) & (np.abs(g.lat2d) <= 32.0)
    midlat = (np.abs(g.lat2d) >= 45.0) & (np.abs(g.lat2d) <= 60.0)
    weights = w

    def wmean(field, mask):
        m = weights * mask
        return float((field * m).sum() / max(m.sum(), 1e-12))

    metrics = {
        "global_mean_temperature_c": wmean(t_ann, np.ones_like(land)),
        "land_mean_temperature_c": wmean(t_ann, land),
        "ocean_mean_temperature_c": wmean(t_ann, ocean),
        "warmest_month_land_mean_c": wmean(T.max(axis=0), land),
        "coldest_month_land_mean_c": wmean(T.min(axis=0), land),
        "max_surface_temperature_c": float(T.max()),
        "min_surface_temperature_c": float(T.min()),
        "global_mean_precip_mm_per_yr": wmean(p_ann, np.ones_like(land)),
        "land_mean_precip_mm_per_yr": wmean(p_ann, land),
        "ocean_mean_precip_mm_per_yr": wmean(p_ann, ocean),
        "land_precip_tropics_mm_per_yr": wmean(p_ann, land & tropical),
        "land_precip_subtropics_mm_per_yr": wmean(p_ann, land & subtrop),
        "land_precip_midlat_mm_per_yr": wmean(p_ann, land & midlat),
        "land_arid_fraction_precip_lt_300": float((weights * land * (p_ann < 300.0)).sum() / max((weights * land).sum(), 1e-12)),
        "land_hyperarid_fraction_precip_lt_100": float((weights * land * (p_ann < 100.0)).sum() / max((weights * land).sum(), 1e-12)),
        "ocean_evap_minus_precip_mm_per_yr": float(E_ocean_month.mean() * 365.0 - wmean(p_ann, ocean)),
        "global_water_balance_evap_minus_precip_mm_per_yr": float(E_global_month.mean() * 365.0 - wmean(p_ann, np.ones_like(land))),
        "global_mean_evap_mm_per_yr": float(E_global_month.mean() * 365.0),
        "global_mean_wind_speed_m_s": wmean(np.sqrt((U ** 2 + V ** 2).mean(axis=0)), np.ones_like(land)),
        "land_ice_fraction_coldest_month_lt_m2": float((weights * land * (T.min(axis=0) < -2.0)).sum() / max((weights * land).sum(), 1e-12)),
        "ocean_sst_anomaly_mean_abs_c": wmean(np.abs(sst_anom), ocean),
        "ocean_sst_anomaly_min_c": float(sst_anom[ocean].min()) if ocean.any() else 0.0,
        "ocean_sst_anomaly_max_c": float(sst_anom[ocean].max()) if ocean.any() else 0.0,
        "ocean_current_mean_speed_m_s": wmean(np.sqrt(CU ** 2 + CV ** 2).mean(axis=0), ocean),
    }
    arrays = {
        "temperature_c": T,  # (months, nlat, nlon) deg C monthly mean, float32
        "temperature_annual_c": t_ann.astype(np.float32),
        "precip_mm_per_day": P_out,  # (months, nlat, nlon) monthly mean rate, mm/day
        "precip_annual_mm": p_ann.astype(np.float32),
        "wind_u_annual": U.mean(axis=0).astype(np.float32),  # m/s eastward (annual mean, for display)
        "wind_v_annual": V.mean(axis=0).astype(np.float32),  # m/s northward
        "current_u_annual": CU.mean(axis=0).astype(np.float32),  # surface current m/s eastward
        "current_v_annual": CV.mean(axis=0).astype(np.float32),
        "sst_anomaly_c": sst_anom.astype(np.float32),  # mixed-layer anomaly vs zonal EBM temperature
        "declination_deg": decl.astype(np.float32),
    }
    meta = {"metrics": metrics, "units": {"precip_mm_per_day": "mm/day monthly mean", "temperature_c": "deg C monthly mean", "wind_u_annual": "m/s eastward", "wind_v_annual": "m/s northward"}}
    return arrays, meta


@register(
    "climate_pre",
    inputs=("system", "lithosphere"),
    gate=False,
    description="Pre-erosion climate pass on the un-eroded tectonic relief: provides orographic precipitation weights for erosion (climate_pre -> terrain -> climate).",
    defaults=DEFAULTS,
    floats=_FLOATS,
    ints=_INTS,
)
def run_pre(ctx: Ctx, p: dict, inputs: dict, out_dir) -> tuple[dict, dict]:
    sys_arrays = inputs["system"].arrays(["insolation_zonal", "declination_rad"])
    da = inputs["lithosphere"]
    elev = regrid(da.array("elevation_km").astype(np.float64), da.grid, ctx.grid)
    arrays, meta = _run_climate(ctx, p, sys_arrays, elev, out_dir)
    meta["notes"] = ("Pre-erosion climate pass: computed on the un-eroded tectonic surface from the lithosphere node. "
                     "Its annual precipitation is used by the terrain node as the spatial erosion/runoff weight; "
                     "the final climate node then runs on the eroded relief (one Picard iteration of the climate-erosion loop).")
    meta["metrics"]["climate_pass"] = "pre-erosion (tectonic relief)"
    return arrays, meta


@register(
    "climate",
    inputs=("system", "terrain", "climate_pre"),
    gate=True,
    description="Final climate pass on the eroded terrain (EBM + lapse/continentality + winds + moisture) and residual change vs the pre-erosion pass.",
    defaults=DEFAULTS,
    floats=_FLOATS,
    ints=_INTS,
)
def run(ctx: Ctx, p: dict, inputs: dict, out_dir) -> tuple[dict, dict]:
    sys_arrays = inputs["system"].arrays(["insolation_zonal", "declination_rad"])
    dt = inputs["terrain"]
    elev = regrid(dt.array("elevation_km").astype(np.float64), dt.grid, ctx.grid)
    arrays, meta = _run_climate(ctx, p, sys_arrays, elev, out_dir)
    # residual between the two climate passes (how much erosion changed the climate forcing)
    dpre = inputs["climate_pre"]
    p_pre = regrid(dpre.array("precip_annual_mm").astype(np.float64), dpre.grid, ctx.grid)
    p_fin = arrays["precip_annual_mm"].astype(np.float64)
    land = elev > 0.0
    w = ctx.grid.area_weights
    eps = 1.0
    rel = np.abs(p_fin - p_pre) / np.maximum(p_pre, eps)
    lw = max(float(w[land].sum()), 1e-12)
    lp_pre = np.log1p(np.maximum(p_pre, 0.0)).ravel()
    lp_fin = np.log1p(np.maximum(p_fin, 0.0)).ravel()
    corr = float(np.corrcoef(lp_pre, lp_fin)[0, 1]) if np.std(lp_pre) > 0 and np.std(lp_fin) > 0 else 1.0
    meta["metrics"].update({
        "climate_pass": "final (eroded relief)",
        "precip_mean_abs_rel_change_vs_pre": float((rel[land] * w[land]).sum() / lw),
        "precip_p95_abs_rel_change_vs_pre": float(np.percentile(rel[land], 95)) if land.any() else 0.0,
        "precip_log_correlation_vs_pre": corr,
        "land_mean_precip_change_pct_vs_pre": float(100.0 * ((p_fin[land] * w[land]).sum() / lw - (p_pre[land] * w[land]).sum() / lw) / max((p_pre[land] * w[land]).sum() / lw, 1e-9)) if land.any() else 0.0,
    })
    meta["notes"] = ("Final climate pass on the eroded terrain. Residual metrics vs the pre-erosion climate pass quantify "
                     "the remaining loop mismatch after one climate -> erosion -> climate iteration.")
    return arrays, meta
