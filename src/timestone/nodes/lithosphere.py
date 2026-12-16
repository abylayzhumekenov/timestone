"""Node: lithosphere. Plates carry crust as material fields in their own reference frames.

State
-----
Each plate owns rasters expressed in *material coordinates*: coverage, continental fraction,
crust thickness, birth time, volcanic uplift and tectonic activity. Plate motion is an exact
rigid rotation, so a material point never gets resampled; the world map is a composite: every
world cell is rotated back into each plate's frame and the material fields are sampled there
(bilinear interpolation). Interactions are written back into the material rasters as additive
increments, so nothing blurs or fragments over the history.

Physics (reduced order, kinematic)
----------------------------------
* Overlapping plates (convergence): buoyancy contest -- continental beats oceanic, thicker
  continent beats thinner, younger oceanic lithosphere beats older. The loser's material is
  consumed (subduction). Continent-continent collisions pile the loser's thickness onto the
  winner and converging continental margins thicken into belts.
* Gaps (divergence): new material is accreted to an adjacent plate. Next to continental crust
  it starts as stretched, thinning continental crust until it drops below the breakup
  threshold, then it becomes age-0 oceanic crust: rifting, passive margins and sea-floor
  spreading without special cases.
* Island arcs grow on overriding oceanic margins at oceanic-oceanic convergent boundaries and
  are carried away as material; thick arcs cross into continental (arc) crust continuously.
* Hotspots add decaying volcanic uplift to the material currently above them, producing tracks.
* Sea-floor age is real: present time minus the birth time of the material cell.

The node outputs the same artifact fields as before (elevation, crust kind/thickness/age, plate
id, boundary type, tectonic activity) plus history curves and summary metrics.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

from ..core import R_EARTH_KM, Ctx, register
from ..flow import neighbor_tables

DEFAULTS = {
    # simulation
    "history_myr": 420.0,
    # step_myr is the time step at the reference grid (resolution_reference_nlat rows, standard tier = 192).
    # Coarser grids use proportionally larger steps and finer grids proportionally smaller ones (advection CFL).
    "step_myr": 6.0,
    "resolution_reference_nlat": 192,
    "max_crust_thickness_km": 78.0,
    "min_continental_thickness_km": 15.0,
    # convergence / belts
    "conv_ref_km_per_myr": 50.0,
    "conv_crit_km_per_myr": 4.0,
    "orogeny_km_per_myr": 0.26,
    "arc_cont_km_per_myr": 0.16,
    "belt_width_km": 200.0,
    "rift_width_km": 260.0,
    "rift_km_per_myr": 0.12,
    "collision_factor": 0.65,
    "activity_decay_myr": 150.0,
    # island arcs (oceanic overriding margins)
    "arc_km_per_myr": 0.20,
    "arc_convert_thickness_km": 27.0,
    "arc_max_thickness_km": 44.0,
    # rifting / breakup
    "rift_stretch_factor": 0.58,
    "rift_breakup_thickness_km": 20.0,
    # hotspots (uplift/decay; positions and radii come from the plates node)
    "hotspot_uplift_km": 4.8,
    "hotspot_decay_myr": 30.0,
    # ocean bathymetry and isostasy
    "ocean_ridge_depth_km": 2.6,
    "ocean_age_slope_km": 0.35,
    "ocean_age_cap_myr": 100.0,
    "ocean_old_slope_km_per_myr": 0.004,
    "continental_density": 2800.0,
    "mantle_density": 3300.0,
    "isostasy_datum_km": 5.2,
    "sea_level_km": 0.0,
    # quasi-static rock-uplift potential handed to the erosion stage (km/Myr in the most active belts);
    # terrain restores eroded relief toward this supported elevation at a fraction of this rate
    "uplift_rate_km_per_myr": 0.10,
}
_FLOAT_KEYS = tuple(k for k, v in DEFAULTS.items() if isinstance(v, float))
_INT_KEYS = tuple(k for k, v in DEFAULTS.items() if isinstance(v, int))

BETA = 1.0 - 2800.0 / 3300.0  # fixed for default densities; recomputed in run from params


# ----------------------------------------------------------------------------- geometry / sampling


def _norm(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def _rotate(pts: np.ndarray, axis: np.ndarray, angle_rad: float) -> np.ndarray:
    c, s = np.cos(angle_rad), np.sin(angle_rad)
    cross = np.cross(axis, pts)
    dot = pts @ axis
    return pts * c + cross * s + np.outer(dot, axis) * (1.0 - c)


def _ang_deg(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.degrees(np.arccos(np.clip(a @ b, -1.0, 1.0)))


def _weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    order = np.argsort(values)
    v = values[order]
    w = weights[order]
    cw = np.cumsum(w) / w.sum()
    return float(np.interp(q, cw, v))


def _rot_matrix(axis: np.ndarray, angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    x, y, z = float(axis[0]), float(axis[1]), float(axis[2])
    C = 1.0 - c
    return np.array(
        [
            [c + x * x * C, x * y * C - z * s, x * z * C + y * s],
            [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
            [z * x * C - y * s, z * y * C + x * s, c + z * z * C],
        ],
        dtype=np.float64,
    )


def _coords_m(xyz: np.ndarray, grid, R: np.ndarray | None):
    """Rotate world points into material coordinates with matrix R and return bilinear sampling indices + nearest material index."""
    m = xyz @ R.T if R is not None else xyz
    lat = np.arcsin(np.clip(m[:, 2], -1.0, 1.0))
    lon = np.arctan2(m[:, 1], m[:, 0])
    nlat, nlon = grid.nlat, grid.nlon
    dphi = np.pi / nlat
    dl = 2.0 * np.pi / nlon
    rf = (np.pi / 2.0 - lat) / dphi - 0.5
    cf = (lon + np.pi) / dl - 0.5
    r0f = np.floor(rf)
    c0f = np.floor(cf)
    wr = (rf - r0f).astype(np.float32)
    wc = (cf - c0f).astype(np.float32)
    r0 = r0f.astype(np.int32)
    c0 = c0f.astype(np.int32)
    r0i = np.clip(r0, 0, nlat - 1)
    r1i = np.clip(r0 + 1, 0, nlat - 1)
    c0i = c0 % nlon
    c1i = (c0 + 1) % nlon
    i00 = r0i * nlon + c0i
    i01 = r0i * nlon + c1i
    i10 = r1i * nlon + c0i
    i11 = r1i * nlon + c1i
    w00 = ((1.0 - wr) * (1.0 - wc)).astype(np.float32)
    w01 = ((1.0 - wr) * wc).astype(np.float32)
    w10 = (wr * (1.0 - wc)).astype(np.float32)
    w11 = (wr * wc).astype(np.float32)
    mrow = np.floor((np.pi / 2.0 - lat) / dphi).astype(np.int32)
    mcol = np.floor((lon + np.pi) / dl).astype(np.int32) % nlon
    midx = (np.clip(mrow, 0, nlat - 1) * nlon + mcol).astype(np.int32)
    return i00, i01, i10, i11, w00, w01, w10, w11, midx


def _coords(xyz: np.ndarray, grid, axis: np.ndarray, angle: float):
    """Back-rotate world points by -angle about axis (convenience wrapper around _coords_m)."""
    R = _rot_matrix(axis, -angle) if angle > 1e-12 else None
    return _coords_m(xyz, grid, R)


def _bilinear(flat_arr: np.ndarray, co, sel: np.ndarray | None = None) -> np.ndarray:
    i00, i01, i10, i11, w00, w01, w10, w11, _ = co
    if sel is None:
        return flat_arr[i00] * w00 + flat_arr[i01] * w01 + flat_arr[i10] * w10 + flat_arr[i11] * w11
    return (
        flat_arr[i00[sel]] * w00[sel]
        + flat_arr[i01[sel]] * w01[sel]
        + flat_arr[i10[sel]] * w10[sel]
        + flat_arr[i11[sel]] * w11[sel]
    )


def _scatter_add(arr2d: np.ndarray, midx: np.ndarray, values: np.ndarray) -> None:
    if values.size == 0:
        return
    flat = arr2d.ravel()
    np.add.at(flat, midx, values)


# ----------------------------------------------------------------------------- one composite step


@register(
    "lithosphere",
    inputs=("plates",),
    gate=True,
    description="Material-field plate tectonics over the initial conditions: collisions, rifts, arcs, hotspots, sea-floor age.",
    defaults=DEFAULTS,
    floats=_FLOAT_KEYS,
    ints=_INT_KEYS,
)
def run(ctx: Ctx, p: dict, inputs: dict, out_dir) -> tuple[dict, dict]:
    g = ctx.grid
    nlat, nlon = g.nlat, g.nlon
    n = nlat * nlon
    xyz = g.xyz.reshape(n, 3).astype(np.float64)
    area_w = g.area_weights.ravel().astype(np.float64)
    # Resolution scaling. Anchored at the reference grid (nlat = resolution_reference_nlat):
    #  * time step shrinks with cell size so plates never sweep more than the same number of cells per step
    #    (standard keeps step_myr; draft doubles it, final halves it -> 2x/4x the steps of draft);
    #  * additive boundary thickening rates (raw km added per boundary cell) scale inversely with cell
    #    size so the Gaussian-smoothed belt peak stays the same thickness increment per step. Because
    #    dt and the rate scale inversely, the per-step thickness increment is identical at every tier.
    res_scale = nlat / float(p["resolution_reference_nlat"])
    dt = p["step_myr"] / res_scale
    n_steps = max(1, int(round(p["history_myr"] / dt)))
    T = n_steps * dt
    rate_scale = res_scale
    beta = 1.0 - p["continental_density"] / p["mantle_density"]
    datum = p["isostasy_datum_km"]
    sea = p["sea_level_km"]
    conv_ref = p["conv_ref_km_per_myr"]
    crit = p["conv_crit_km_per_myr"] / conv_ref

    # ---- initial conditions from the plates node
    pl = inputs["plates"].load()
    seeds = pl["plate_seeds_t0"].astype(np.float64)
    omega = pl["euler_omega_rad_per_myr"].astype(np.float64)
    P = int(seeds.shape[0])
    labels0 = pl["plate_id0"].astype(np.int32).ravel()
    cont0_2d = pl["cont0"].astype(np.float32)
    thick0_2d = pl["thick0"].astype(np.float32)
    hot = pl["hotspots"].astype(np.float64) if pl["hotspots"].size else np.zeros((0, 3))
    hot_radii = pl["hotspot_radii_deg"].astype(np.float64)
    nh = int(hot.shape[0])
    om_mag = np.linalg.norm(omega, axis=1)
    om_axis = omega / np.maximum(om_mag[:, None], 1e-12)

    # ---- material rasters, one set per plate
    cover = [np.zeros((nlat, nlon), dtype=np.float32) for _ in range(P)]
    cont = [np.zeros((nlat, nlon), dtype=np.float32) for _ in range(P)]
    thick = [np.zeros((nlat, nlon), dtype=np.float32) for _ in range(P)]
    birth = [np.zeros((nlat, nlon), dtype=np.float32) for _ in range(P)]
    volc = [np.zeros((nlat, nlon), dtype=np.float32) for _ in range(P)]
    act = [np.zeros((nlat, nlon), dtype=np.float32) for _ in range(P)]
    for pid in range(P):
        dom = (labels0 == pid).reshape(nlat, nlon)
        cover[pid][dom] = 1.0
        cont[pid][dom] = cont0_2d[dom]
        thick[pid][dom] = np.where(cont0_2d[dom] >= 0.5, thick0_2d[dom], 7.0)

    nbrs, _ = neighbor_tables(g)
    nbrs = nbrs.astype(np.int64)
    i_arr = np.arange(n, dtype=np.float64)

    def sm(a2d: np.ndarray, width_km: float) -> np.ndarray:
        sig = (width_km / g.dy_km, width_km / float(np.mean(g.dx_km)))
        return ndimage.gaussian_filter(a2d, sigma=sig, mode=("nearest", "wrap"))

    def elevation_from(cont_w, thick_w, birth_w, volc_w, t_now):
        is_cont = cont_w >= 0.5
        age = np.where(is_cont, 0.0, np.maximum(t_now - birth_w, 0.0))
        cap = p["ocean_age_cap_myr"]
        depth = p["ocean_ridge_depth_km"] + p["ocean_age_slope_km"] * np.sqrt(np.minimum(age, cap)) + p["ocean_old_slope_km_per_myr"] * np.maximum(age - cap, 0.0)
        elev = np.where(is_cont, thick_w * beta - datum, -depth + np.maximum(thick_w - 7.0, 0.0) * beta)
        return elev + volc_w - sea

    decay_act = float(np.exp(-dt / p["activity_decay_myr"]))
    decay_volc = float(np.exp(-dt / p["hotspot_decay_myr"]))
    hist_cont, hist_land, hist_thick = [], [], []

    def composite(t_now: float, resolve: bool = False):
        """Sample all plates at time t_now. Returns world arrays and claim records."""
        win_prio = np.full(n, -np.inf, dtype=np.float32)
        win_plate = np.full(n, -1, dtype=np.int32)
        win_midx = np.full(n, -1, dtype=np.int32)
        w_cont = np.zeros(n, dtype=np.float32)
        w_thick = np.zeros(n, dtype=np.float32)
        w_birth = np.zeros(n, dtype=np.float32)
        w_volc = np.zeros(n, dtype=np.float32)
        w_act = np.zeros(n, dtype=np.float32)
        claims = []
        # Each plate only needs to be sampled inside the world-space bounding cap of its material coverage
        # (rotated by its Euler rotation). Summed cap areas are a small multiple of the sphere instead of
        # P times the sphere, which is the main cost saving in this hot loop.
        margin = 3.0 * np.pi / nlat
        for pid in range(P):
            cov_flat = cover[pid].ravel()
            m_idx = np.flatnonzero(cov_flat >= 0.5)
            if m_idx.size == 0:
                claims.append(None)
                continue
            ang = float(om_mag[pid] * t_now)
            # material bounding cap (centre, cos radius) of this plate's covered cells
            mc = xyz[m_idx].mean(axis=0)
            nrm = float(np.linalg.norm(mc))
            if nrm < 1e-9:
                mc = xyz[m_idx[0]]
                cos_r = -1.0
            else:
                mc = mc / nrm
                cos_r = float(np.min(xyz[m_idx] @ mc))
            cos_lim = float(np.cos(min(np.pi, np.arccos(np.clip(cos_r, -1.0, 1.0)) + margin)))
            cw = _rot_matrix(om_axis[pid], ang) @ mc  # cap centre in world coordinates
            cand = np.flatnonzero(xyz @ cw >= cos_lim)
            if cand.size == 0:
                claims.append(None)
                continue
            co = _coords_m(xyz[cand], g, _rot_matrix(om_axis[pid], -ang))
            cov = _bilinear(cov_flat, co)
            cl_local = np.flatnonzero(cov >= 0.5)
            if cl_local.size == 0:
                claims.append(None)
                continue
            cl = cand[cl_local]
            c_cont = np.clip(_bilinear(cont[pid].ravel(), co, cl_local), 0.0, 1.0)
            c_thick = _bilinear(thick[pid].ravel(), co, cl_local)
            c_birth = _bilinear(birth[pid].ravel(), co, cl_local)
            c_volc = _bilinear(volc[pid].ravel(), co, cl_local)
            c_act = _bilinear(act[pid].ravel(), co, cl_local)
            midx = co[-1][cl_local]
            age = np.maximum(t_now - c_birth, 0.0)
            is_cont = c_cont >= 0.5
            prio = np.where(is_cont, 2.0 + 1e-3 * c_thick, 1.0 - 1e-4 * age).astype(np.float32)
            better = prio > win_prio[cl]
            b = cl[better]
            win_prio[b] = prio[better]
            win_plate[b] = pid
            win_midx[b] = midx[better]
            w_cont[b] = c_cont[better]
            w_thick[b] = c_thick[better]
            w_birth[b] = c_birth[better]
            w_volc[b] = c_volc[better]
            w_act[b] = c_act[better]
            claims.append({"cells": cl, "midx": midx, "cont": c_cont, "thick": c_thick, "prio": prio})
        return win_prio, win_plate, win_midx, w_cont, w_thick, w_birth, w_volc, w_act, claims

    for step in range(n_steps):
        t_new = (step + 1) * dt
        win_prio, win_plate, win_midx, w_cont, w_thick, w_birth, w_volc, w_act, claims = composite(t_new)

        # ---- overlaps: oceanic crust is subducted (consumed); continental crust cannot subduct, so
        #      the loser's continental material stays in its plate (hidden under the winner until
        #      the plates separate) and no area is destroyed. Orogeny builds the belt thickness.
        for pid, rec in enumerate(claims):
            if rec is None:
                continue
            lost_local = np.flatnonzero(win_plate[rec["cells"]] != pid)
            if lost_local.size == 0:
                continue
            oceanic_loser = rec["cont"][lost_local] < 0.5
            if oceanic_loser.any():
                cover[pid].ravel()[rec["midx"][lost_local[oceanic_loser]]] = 0.0
            # continental losers keep their cover: hidden under the winner until the plates separate

        # ---- gaps: accrete new material (stretched continental crust or fresh ocean crust)
        gap = np.flatnonzero(win_plate < 0)
        if gap.size:
            best_score = np.full(gap.size, -np.inf)
            best_plate = np.full(gap.size, -1, dtype=np.int32)
            best_cont = np.zeros(gap.size, dtype=bool)
            best_thick = np.zeros(gap.size, dtype=np.float32)
            for d in range(nbrs.shape[0]):
                j = nbrs[d][gap]
                valid = j >= 0
                js = np.where(valid, j, 0)
                claimed = valid & (win_plate[js] >= 0)
                if not claimed.any():
                    continue
                cont_n = w_cont[js] >= 0.5
                score = np.where(claimed, np.where(cont_n, 100.0 + w_thick[js], 1.0 + 1e-9 * win_prio[js]), -np.inf)
                take = score > best_score
                best_score = np.where(take, score, best_score)
                best_plate = np.where(take, win_plate[js], best_plate)
                best_cont = np.where(take, cont_n, best_cont)
                best_thick = np.where(take, w_thick[js], best_thick)
            if (best_plate < 0).any():
                best_plate[best_plate < 0] = 0
            for pid in np.unique(best_plate):
                m = best_plate == pid
                gc = gap[m]
                co = _coords(xyz[gc], g, om_axis[pid], float(om_mag[pid] * t_new))
                midx = co[-1]
                stretched = best_cont[m] & (best_thick[m] * p["rift_stretch_factor"] >= p["rift_breakup_thickness_km"])
                new_cont = stretched.astype(np.float32)
                new_thick = np.where(stretched, best_thick[m] * p["rift_stretch_factor"], 7.0).astype(np.float32)
                new_birth = np.where(stretched, 0.0, t_new).astype(np.float32)
                for arr, val in ((cover[pid], 1.0), (cont[pid], new_cont), (thick[pid], new_thick), (birth[pid], new_birth), (volc[pid], 0.0), (act[pid], 0.0)):
                    arr.ravel()[midx] = val
                win_plate[gc] = pid
                win_midx[gc] = midx
                w_cont[gc] = new_cont
                w_thick[gc] = new_thick
                w_birth[gc] = new_birth
                w_volc[gc] = 0.0
                w_act[gc] = 0.0

        # ---- boundary deformation (world grid), written back into material rasters
        vel = np.cross(omega[win_plate], xyz) * R_EARTH_KM
        orog_raw = np.zeros(n, dtype=np.float64)
        arc_raw = np.zeros(n, dtype=np.float64)
        rift_raw = np.zeros(n, dtype=np.float64)
        act_add = np.zeros(n, dtype=np.float64)
        is_cont = w_cont >= 0.5
        age_w = np.maximum(t_new - w_birth, 0.0)
        for d in range(nbrs.shape[0]):
            j = nbrs[d]
            valid = j >= 0
            js = np.where(valid, j, 0)
            diff = valid & (win_plate[js] >= 0) & (win_plate[js] != win_plate)
            if not diff.any():
                continue
            edge = xyz[js] - xyz
            edge = edge - (edge * xyz).sum(axis=-1, keepdims=True) * xyz
            nrm = np.sqrt((edge * edge).sum(axis=-1, keepdims=True))
            nvec = edge / np.maximum(nrm, 1e-12)
            c = -((vel - vel[js]) * nvec).sum(axis=-1)
            c = np.where(diff, c, 0.0)
            conv = np.clip(c, 0.0, 3.0 * conv_ref) / conv_ref
            div = np.clip(-c, 0.0, 3.0 * conv_ref) / conv_ref
            active_c = conv > crit
            active_d = div > crit
            cont_i = is_cont
            cont_j = w_cont[js] >= 0.5
            orog_raw += np.where(active_c & cont_i & cont_j, dt * p["orogeny_km_per_myr"] * rate_scale * conv, 0.0)
            arc_raw += np.where(active_c & cont_i & ~cont_j, dt * p["arc_cont_km_per_myr"] * rate_scale * conv, 0.0)
            over_oc = active_c & ~cont_i & ~cont_j & (age_w < age_w[js])
            arc_raw += np.where(over_oc, dt * p["arc_km_per_myr"] * rate_scale * conv, 0.0)
            rift_raw += np.where(active_d & cont_i, dt * p["rift_km_per_myr"] * rate_scale * div, 0.0)
            act_add += np.where((active_c & cont_i) | over_oc, dt * conv, 0.0) + np.where(active_d & cont_i, 0.25 * dt * div, 0.0)
        orog_s = sm(orog_raw.reshape(nlat, nlon), p["belt_width_km"]).ravel()
        arc_s = sm(arc_raw.reshape(nlat, nlon), p["belt_width_km"]).ravel()
        rift_s = sm(rift_raw.reshape(nlat, nlon), p["rift_width_km"]).ravel()

        # continental cells: thickening / arc addition / rift thinning
        cont_sel = is_cont & ((orog_s + arc_s - rift_s) != 0.0)
        if cont_sel.any():
            target = np.clip(w_thick + orog_s + arc_s - rift_s, p["min_continental_thickness_km"], p["max_crust_thickness_km"])
            inc = (target - w_thick).astype(np.float32)
            cs = np.flatnonzero(cont_sel & (inc != 0.0))
            for pid in np.unique(win_plate[cs]):
                m = cs[win_plate[cs] == pid]
                _scatter_add(thick[pid], win_midx[m], inc[m])
            w_thick[cs] = target[cs]

        # oceanic cells: island-arc growth; thick arcs convert to continental crust with continuous elevation
        oc_sel = (~is_cont) & (arc_s > 0.0)
        if oc_sel.any():
            oc_idx = np.flatnonzero(oc_sel)
            new_t = np.minimum(w_thick[oc_idx] + arc_s[oc_idx], p["max_crust_thickness_km"]).astype(np.float32)
            convert = new_t >= p["arc_convert_thickness_km"]
            # continuous conversion: thickness that gives the same surface elevation as the arc before conversion
            elev_o = -(
                p["ocean_ridge_depth_km"]
                + p["ocean_age_slope_km"] * np.sqrt(np.minimum(age_w[oc_idx], p["ocean_age_cap_myr"]))
                + p["ocean_old_slope_km_per_myr"] * np.maximum(age_w[oc_idx] - p["ocean_age_cap_myr"], 0.0)
            ) + np.maximum(new_t - 7.0, 0.0) * beta
            t_conv = np.clip((elev_o + datum) / beta, 10.0, p["max_crust_thickness_km"]).astype(np.float32)
            # non-converting arc cells: additive thickness
            nc = oc_idx[~convert]
            if nc.size:
                inc = (new_t[~convert] - w_thick[nc]).astype(np.float32)
                for pid in np.unique(win_plate[nc]):
                    m = nc[win_plate[nc] == pid]
                    _scatter_add(thick[pid], win_midx[m], inc[win_plate[nc] == pid])
                w_thick[nc] = new_t[~convert]
            cv = oc_idx[convert]
            if cv.size:
                inc = (t_conv[convert] - w_thick[cv]).astype(np.float32)
                for pid in np.unique(win_plate[cv]):
                    m = cv[win_plate[cv] == pid]
                    _scatter_add(thick[pid], win_midx[m], inc[win_plate[cv] == pid])
                    cont[pid].ravel()[win_midx[m]] = 1.0
                w_thick[cv] = t_conv[convert]
                w_cont[cv] = 1.0
                w_birth[cv] = 0.0

        # activity and volcanic decay written into material rasters
        for pid in range(P):
            act[pid] *= decay_act
            volc[pid] *= decay_volc
        w_act = w_act * decay_act + act_add.astype(np.float32)
        aa_idx = np.flatnonzero(act_add > 0.0)
        if aa_idx.size:
            for pid in np.unique(win_plate[aa_idx]):
                m = aa_idx[win_plate[aa_idx] == pid]
                _scatter_add(act[pid], win_midx[m], act_add[m].astype(np.float32))

        # hotspots: add uplift to the material currently over each plume
        for h_i in range(nh):
            h = hot[h_i]
            best_cov, best_pid, best_m = 0.0, -1, None
            for pid in range(P):
                co = _coords(h[None, :], g, om_axis[pid], float(om_mag[pid] * t_new))
                cv = float(_bilinear(cover[pid].ravel(), co)[0])
                if cv > best_cov:
                    best_cov, best_pid, best_m = cv, pid, pid
            if best_cov < 0.5 or best_pid < 0:
                continue
            # material position of the hotspot in the chosen plate's frame
            rot = _rotate(h[None, :], om_axis[best_pid], -float(om_mag[best_pid] * t_new))[0]
            # write a Gaussian-ish bump into that plate's material raster near rot
            deg = _ang_deg(xyz, rot)
            m = deg < hot_radii[h_i]
            if m.any():
                u = 1.0 - (deg[m] / hot_radii[h_i]) ** 2
                bump = (p["hotspot_uplift_km"] * u * u).astype(np.float32)
                vflat = volc[best_pid].ravel()
                vflat[m] = np.maximum(vflat[m], bump)

        # keep material values in physical bounds (scatter increments can land several times on one
        # material cell where the grid converges, e.g. near the poles)
        max_th = p["max_crust_thickness_km"]
        arc_cap = max(p["arc_max_thickness_km"], 7.0)
        for pid in range(P):
            tf = thick[pid].ravel()
            cf = cont[pid].ravel()
            c_mask = cf >= 0.5
            if c_mask.any():
                tf[c_mask] = np.clip(tf[c_mask], p["min_continental_thickness_km"], max_th)
            o_mask = ~c_mask
            if o_mask.any():
                tf[o_mask] = np.clip(tf[o_mask], 7.0, arc_cap)

        # history proxy from the world arrays just computed (pre-hotspot-update is fine)
        elev_now = elevation_from(w_cont, w_thick, w_birth, w_volc * decay_volc, t_new)
        land_now = elev_now > 0
        hist_cont.append(float(area_w[w_cont >= 0.5].sum()))
        hist_land.append(float(area_w[land_now].sum()))
        hist_thick.append(float((w_thick * area_w)[w_cont >= 0.5].sum() / max(area_w[w_cont >= 0.5].sum(), 1e-12)))

    # ---- final composite at T
    _, win_plate, win_midx, w_cont, w_thick, w_birth, w_volc, w_act, _ = composite(T)
    gap_final = win_plate < 0  # should not happen, but be safe
    if gap_final.any():
        win_plate[gap_final] = 0
        w_cont[gap_final] = 0.0
        w_thick[gap_final] = 7.0
        w_birth[gap_final] = T
    is_cont = w_cont >= 0.5
    age = np.where(is_cont, 0.0, np.maximum(T - w_birth, 0.0))
    elev = elevation_from(w_cont, w_thick, w_birth, w_volc, T)
    land = elev > 0

    # plate boundary type at present
    vel_final = np.cross(omega[win_plate], xyz) * R_EARTH_KM
    btype = np.zeros(n, dtype=np.int8)
    bestc = np.zeros(n, dtype=np.float64)
    for d in range(nbrs.shape[0]):
        j = nbrs[d]
        valid = j >= 0
        js = np.where(valid, j, 0)
        diff = valid & (win_plate[js] != win_plate)
        edge = xyz[js] - xyz
        edge = edge - (edge * xyz).sum(axis=-1, keepdims=True) * xyz
        nrm = np.sqrt((edge * edge).sum(axis=-1, keepdims=True))
        nvec = edge / np.maximum(nrm, 1e-12)
        c = -((vel_final - vel_final[js]) * nvec).sum(axis=-1)
        mag = np.where(diff & (np.abs(c) > 5.0), c, 0.0)
        pick = np.abs(mag) > np.abs(bestc)
        bestc = np.where(pick, mag, bestc)
    btype[bestc > 5.0] = 1
    btype[bestc < -5.0] = -1

    # scale activity relative to the strongest orogenic belts (top few percent of the surface ~ 1)
    nz = w_act[w_act > 0.0]
    act_scale = float(np.percentile(nz, 96)) if nz.size else 1.0
    act_final = np.clip(w_act / max(act_scale, 1e-6), 0.0, 1.5)

    hist_cont.append(float(area_w[is_cont].sum()))
    hist_land.append(float(area_w[land].sum()))
    hist_thick.append(float((w_thick * area_w)[is_cont].sum() / max(area_w[is_cont].sum(), 1e-12)))

    # Slow-state uplift potential. Under the timescale-splitting closure, lithosphere is fixed while
    # terrain erodes; terrain uses this field to restore eroded relief toward the supported tectonic
    # elevation at a rate proportional to recent/active tectonism.
    th_excess = np.clip((w_thick - p["min_continental_thickness_km"]) / 30.0, 0.0, 1.0)
    uplift_rate = p["uplift_rate_km_per_myr"] * np.clip(act_final, 0.0, 1.5) * (0.35 + 0.65 * th_excess)
    uplift_rate = np.where(land & is_cont, uplift_rate, 0.0)

    metrics = {
        "n_plates": P,
        "steps": n_steps,
        "step_myr_effective": round(dt, 4),
        "resolution_scale": round(res_scale, 4),
        "land_fraction": float(area_w[land].sum()),
        "continental_crust_fraction": float(area_w[is_cont].sum()),
        "mean_elevation_km": float((elev * area_w).sum()),
        "mean_land_elevation_km": float((elev[land] * area_w[land]).sum() / max(area_w[land].sum(), 1e-12)),
        "max_elevation_km": float(elev.max()),
        "min_elevation_km": float(elev.min()),
        "mean_continental_thickness_km": float((w_thick * area_w)[is_cont].sum() / max(area_w[is_cont].sum(), 1e-12)),
        "max_continental_thickness_km": float(w_thick[is_cont].max()) if is_cont.any() else 0.0,
        "mean_ocean_age_myr": float((age * area_w)[~is_cont].sum() / max(area_w[~is_cont].sum(), 1e-12)),
        "ocean_younger_than_60ma_fraction": float(area_w[(~is_cont) & (age < 60)].sum() / max(area_w[~is_cont].sum(), 1e-12)),
        "ocean_older_than_150ma_fraction": float(area_w[(~is_cont) & (age > 150)].sum() / max(area_w[~is_cont].sum(), 1e-12)),
        "convergent_boundary_cells": int((btype == 1).sum()),
        "divergent_boundary_cells": int((btype == -1).sum()),
        "hotspot_bumps_above_0_5km": int((w_volc > 0.5).sum()),
        "plate_speeds_deg_per_myr": [round(float(s), 3) for s in np.rad2deg(om_mag)],
        "initial_continental_land_fraction": float(area_w[(cont0_2d.ravel() > 0.5) & (thick0_2d.ravel() > (datum / beta))].sum()),
        "mean_land_uplift_rate_km_per_myr": float((uplift_rate * area_w)[land].sum() / max(area_w[land].sum(), 1e-12)) if land.any() else 0.0,
        "max_uplift_rate_km_per_myr": float(uplift_rate.max()),
    }
    arrays = {
        "elevation_km": elev.reshape(nlat, nlon).astype(np.float32),
        "crust_kind": is_cont.reshape(nlat, nlon).astype(np.uint8),
        "crust_thickness_km": w_thick.reshape(nlat, nlon).astype(np.float32),
        "crust_age_myr": age.reshape(nlat, nlon).astype(np.float32),
        "volcano_uplift_km": w_volc.reshape(nlat, nlon).astype(np.float32),
        "plate_id": win_plate.reshape(nlat, nlon).astype(np.int16),
        "boundary_type": btype.reshape(nlat, nlon).astype(np.int8),
        "tectonic_activity": act_final.reshape(nlat, nlon).astype(np.float32),
        "uplift_rate_km_per_myr": uplift_rate.reshape(nlat, nlon).astype(np.float32),
        "hist_land_fraction": np.array(hist_land, dtype=np.float32),
        "hist_continental_fraction": np.array(hist_cont, dtype=np.float32),
        "hist_mean_thickness_km": np.array(hist_thick, dtype=np.float32),
    }
    meta = {
        "metrics": metrics,
        "hotspot_vectors": hot.tolist(),
        "plate_seed_vectors_t0": seeds.tolist(),
        "euler_poles_deg_per_myr": omega.tolist(),
        "history_myr_per_step": dt,
    }
    return arrays, meta
