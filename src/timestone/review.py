"""Review bundles: preview PNGs, charts, metrics.json and report.md for every artifact."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from . import palette
from .core import Artifact, Grid
from .render import (
    apply_shade, categories, cmap, cmap_norm, contact_sheet, hillshade, line_chart, to_uint8, write_png,
)

PREVIEW_W = 720


# ----------------------------------------------------------------------------- resampling helpers for previews


def _resize_rgb(rgb: np.ndarray, width: int = PREVIEW_W) -> np.ndarray:
    arr = to_uint8(rgb)
    h, w = arr.shape[:2]
    if w == width:
        return rgb.astype(np.float64) if rgb.dtype != np.uint8 else arr.astype(np.float64) / 255.0
    nh = max(2, int(round(h * width / w)))
    mode = "RGBA" if arr.shape[2] == 4 else "RGB"
    im = Image.fromarray(arr, mode=mode).resize((width, nh), Image.BILINEAR)
    return np.asarray(im).astype(np.float64) / 255.0


def _resize_cont(field: np.ndarray, width: int = PREVIEW_W) -> np.ndarray:
    a = np.asarray(field, dtype=np.float32)
    h, w = a.shape
    if w == width:
        return a.astype(np.float64)
    nh = max(2, int(round(h * width / w)))
    im = Image.fromarray(a, mode="F").resize((width, nh), Image.BILINEAR)
    return np.asarray(im, dtype=np.float64)


def _resize_cat(field: np.ndarray, width: int = PREVIEW_W) -> np.ndarray:
    a = np.asarray(field)
    h, w = a.shape
    if w == width:
        return a
    nh = max(2, int(round(h * width / w)))
    im = Image.fromarray(a.astype(np.uint8), mode="L").resize((width, nh), Image.NEAREST)
    return np.asarray(im)


def _downsample_blocks(arr: np.ndarray, target_w: int) -> np.ndarray:
    """Area-average a (H,W) or (H,W,3) field by an integer block factor (better for noisy categorical maps)."""
    h, w = arr.shape[:2]
    f = max(1, int(round(w / target_w)))
    th, tw = (h // f) * f, (w // f) * f
    a = np.asarray(arr, dtype=np.float64)[:th, :tw]
    if a.ndim == 2:
        return a.reshape(th // f, f, tw // f, f).mean(axis=(1, 3))
    return a.reshape(th // f, f, tw // f, f, a.shape[2]).mean(axis=(1, 3))


def _relief_km(elev: np.ndarray, grid: Grid, shade: bool = True, z_factor: float = 2.2) -> np.ndarray:
    rgb = cmap(elev, palette.ELEVATION)
    if shade:
        hs = hillshade(elev, grid, z_factor=z_factor)
        rgb = apply_shade(rgb, hs, strength=0.55)
        # keep oceans a little flatter
        water = (elev < 0)[..., None]
        flat = cmap(elev, palette.ELEVATION)
        rgb = np.where(water, 0.55 * flat + 0.45 * rgb, rgb)
    return rgb


def _draw_arrows(rgb: np.ndarray, u: np.ndarray, v: np.ndarray, every: int = 10, scale: float = 0.45, color=(255, 255, 255), alpha: float = 0.85) -> np.ndarray:
    """Overlay wind arrows (vectors in arbitrary units) on an RGB image."""
    h, w = rgb.shape[:2]
    img = Image.fromarray(to_uint8(rgb), mode="RGB").convert("RGBA")
    ov = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    mag = np.sqrt(u * u + v * v)
    mmax = float(np.percentile(mag, 99)) + 1e-9
    step = max(grid_step := max(1, h // (every + 1)), 1)
    cell = max(1.0, scale * min(w / max(1, u.shape[1] / every), h / (every + 1)))
    for r in range(every // 2, u.shape[0], max(1, u.shape[0] // every)):
        for c in range(u.shape[1] // (2 * every), u.shape[1], max(1, u.shape[1] // (2 * every))):
            x0 = (c + 0.5) * w / u.shape[1]
            y0 = (r + 0.5) * h / u.shape[0]
            ux, vy = float(u[r, c]), float(v[r, c])
            m = math.hypot(ux, vy)
            if m < 1e-9:
                continue
            L = cell * min(1.0, 0.3 + 0.7 * m / mmax)
            dx, dy = ux / m * L, -vy / m * L
            col = (*color, int(255 * alpha))
            d.line([(x0 - dx / 2, y0 - dy / 2), (x0 + dx / 2, y0 + dy / 2)], fill=col, width=1)
            # arrow head
            ang = math.atan2(dy, dx)
            hl = max(2.0, L * 0.35)
            for da in (2.6, -2.6):
                d.line([(x0 + dx / 2, y0 + dy / 2), (x0 + dx / 2 + hl * math.cos(ang + da), y0 + dy / 2 + hl * math.sin(ang + da))], fill=col, width=1)
    return np.asarray(Image.alpha_composite(img, ov).convert("RGB")).astype(np.float64) / 255.0


# ----------------------------------------------------------------------------- per-node preview builders
# Each returns (list of preview PNG paths relative to outdir, list of (label, rgb) for the contact sheet).


def _system(arrays, meta, grid: Grid, outdir: Path):
    ann = arrays["insolation_annual_zonal"].astype(np.float64)  # (nlat,)
    stops = [(0, (22, 26, 60)), (120, (40, 84, 150)), (240, (120, 170, 190)), (340, (245, 214, 120)), (430, (255, 250, 225))]
    rgb_z = cmap(ann, stops)  # (nlat, 3)
    rgb = np.broadcast_to(rgb_z[:, None, :], (grid.nlat, grid.nlon, 3)).copy()
    write_png(outdir / "preview_insolation.png", _resize_rgb(rgb))
    ins = arrays["insolation_zonal"].astype(np.float64)  # (months, nlat)
    rows = [grid.nlat // 2 - 1, int(grid.nlat * (90 - 30) / 180), int(grid.nlat * (90 - 60) / 180), max(0, grid.nlat - 1 - int(grid.nlat * 5 / 180))]
    cols = [(250, 200, 90), (240, 130, 80), (120, 190, 240), (190, 160, 250)]
    series = [(f"{lat_d}N", ins[:, r], col) for lat_d, r, col in zip([0, 30, 60, 85], rows, cols)]
    line_chart(outdir / "chart_insolation_monthly.png", np.arange(1, ins.shape[0] + 1), series, "Top-of-atmosphere insolation by month", "month", "W/m2")
    return ["preview_insolation.png", "chart_insolation_monthly.png"], [("annual mean insolation (zonal)", _resize_rgb(rgb))]


def _plates(arrays, meta, grid: Grid, outdir: Path):
    """Starting conditions preview: plate partition and the initial continental crust before any simulation."""
    nlat, nlon = grid.nlat, grid.nlon
    lid = arrays["plate_id0"].astype(int)
    prgb = categories(lid % len(palette.PLATES), palette.PLATES)
    # make initial rift-ready plate boundaries visible: cells whose 4-neighbour has another plate id
    edge = np.zeros((nlat, nlon), dtype=bool)
    edge |= np.roll(lid, 1, axis=1) != lid
    edge |= np.roll(lid, -1, axis=1) != lid
    up = np.vstack([lid[:1], lid[:-1]])
    dn = np.vstack([lid[1:], lid[-1:]])
    edge |= (up != lid) | (dn != lid)
    prgb[edge] = (0.07, 0.08, 0.1)
    write_png(outdir / "preview_plates_start.png", _resize_rgb(prgb))

    cont = arrays["cont0"].astype(np.float64)
    thick = arrays["thick0"].astype(np.float64)
    beta = 1.0 - 2800.0 / 3300.0
    elev = np.where(cont >= 0.5, thick * beta - 5.2, -4.0)
    rgb = _relief_km(elev, grid)
    write_png(outdir / "preview_initial_crust.png", _resize_rgb(rgb))
    # boundary type preview omitted: there is no motion yet; polygon edges are enough for a starting-condition check
    items = [("plate partition (dark = cell boundaries)", _resize_rgb(prgb)), ("initial continental crust (shelves and cratons)", _resize_rgb(rgb))]
    contact_sheet(outdir / "contact_sheet.png", items, cols=2, thumb_w=420)
    return ["preview_plates_start.png", "preview_initial_crust.png", "contact_sheet.png"], items


def _lithosphere(arrays, meta, grid: Grid, outdir: Path):
    elev = arrays["elevation_km"].astype(np.float64)
    rgb = _relief_km(elev, grid)
    write_png(outdir / "preview_relief.png", _resize_rgb(rgb))

    # plates
    prgb = categories(arrays["plate_id"].astype(int) % len(palette.PLATES), palette.PLATES)
    bt = arrays["boundary_type"]
    land = elev > 0
    prgb = prgb * (0.72 + 0.28 * land[..., None])
    prgb[bt == 1] = (1.0, 0.92, 0.45)
    prgb[bt == -1] = (0.35, 0.95, 1.0)
    write_png(outdir / "preview_plates.png", _resize_rgb(prgb))

    # crust age (ocean) + thickness on land
    kind = arrays["crust_kind"]
    age = arrays["crust_age_myr"].astype(np.float64)
    age_stops = [(0, (230, 70, 50)), (15, (245, 150, 60)), (40, (250, 220, 110)), (80, (120, 200, 150)), (140, (40, 120, 170)), (220, (30, 40, 110))]
    argb = cmap(age, age_stops)
    thick = arrays["crust_thickness_km"].astype(np.float64)
    tstops = [(15, (70, 80, 110)), (30, (120, 160, 190)), (36, (160, 200, 160)), (42, (230, 220, 140)), (50, (230, 150, 80)), (60, (180, 70, 60)), (76, (250, 240, 250))]
    trgb = cmap(thick, tstops)
    # land: thickness colour shaded; ocean: age colours with slight hillshade of bathymetry
    hs = hillshade(elev, grid, z_factor=1.5)
    crgb = np.where(land[..., None], apply_shade(trgb, hs, 0.35), apply_shade(argb, hs, 0.3))
    write_png(outdir / "preview_crust.png", _resize_rgb(crgb))

    act = arrays["tectonic_activity"].astype(np.float64)
    astops = [(0, (14, 16, 26)), (0.2, (40, 30, 90)), (0.5, (150, 50, 120)), (0.8, (250, 130, 60)), (1.2, (255, 245, 190))]
    write_png(outdir / "preview_activity.png", _resize_rgb(cmap(act, astops)))

    hist = arrays["hist_land_fraction"].astype(np.float64)
    hcont = arrays["hist_continental_fraction"].astype(np.float64)
    dt = float(meta.get("history_myr_per_step", 1.0))
    x = (np.arange(len(hist)) + 1) * dt
    line_chart(
        outdir / "chart_history.png", x,
        [("land fraction", hist, (250, 200, 90)), ("continental crust fraction", hcont, (120, 190, 240))],
        "Continental crust and land through the tectonic history", "Myr (past -> present)", "surface fraction",
    )
    chart_rgb = np.asarray(Image.open(outdir / "chart_history.png").convert("RGB")).astype(np.float64) / 255.0
    items = [
        ("final relief (tectonic)", _resize_rgb(rgb)),
        ("plates (yellow=convergent, cyan=divergent)", _resize_rgb(prgb)),
        ("crust: land thickness / ocean age", _resize_rgb(crgb)),
        ("tectonic activity", _resize_rgb(cmap(act, astops))),
        ("history", chart_rgb),
    ]
    contact_sheet(outdir / "contact_sheet.png", items, cols=2, thumb_w=420)
    return ["preview_relief.png", "preview_plates.png", "preview_crust.png", "preview_activity.png", "chart_history.png", "contact_sheet.png"], items


def _hypsometry(elev: np.ndarray, grid: Grid) -> tuple[np.ndarray, np.ndarray]:
    land = elev[elev > 0]
    w = np.broadcast_to(grid.area_weights, elev.shape)[elev > 0]
    bins = np.linspace(0, max(1.0, float(land.max()) if land.size else 1.0), 40)
    hist, edges = np.histogram(land, bins=bins, weights=w, density=False)
    cum = np.cumsum(hist[::-1])[::-1] * 100.0 / max(hist.sum(), 1e-12)  # % of land above elevation
    return 0.5 * (edges[1:] + edges[:-1]), cum


def _terrain(arrays, meta, grid: Grid, outdir: Path):
    elev = arrays["elevation_km"].astype(np.float64)
    rgb = _relief_km(elev, grid)
    write_png(outdir / "preview_relief.png", _resize_rgb(rgb))
    items = [("final relief", _resize_rgb(rgb))]
    if "erosion_km" in arrays:
        ero = arrays["erosion_km"].astype(np.float64)
        estops = [(0, (22, 24, 34)), (0.3, (50, 80, 110)), (1.0, (80, 160, 120)), (2.0, (240, 200, 90)), (3.5, (230, 80, 60)), (5.0, (255, 240, 240))]
        ergb = cmap(ero, estops)
        write_png(outdir / "preview_erosion.png", _resize_rgb(ergb))
        items.append(("eroded rock column (initial - final, km)", _resize_rgb(ergb)))
    hx, cum = _hypsometry(elev, grid)
    line_chart(outdir / "chart_hypsometry.png", hx, [("% of land above", cum, (250, 200, 90))], "Hypsometric curve", "elevation (km)", "% of land area")
    chart_rgb = np.asarray(Image.open(outdir / "chart_hypsometry.png").convert("RGB")).astype(np.float64) / 255.0
    items.append(("hypsometry", chart_rgb))
    # land mask map
    land_rgb = np.where((elev > 0)[..., None], np.array([0.85, 0.82, 0.65]), np.array([0.10, 0.18, 0.30]))
    write_png(outdir / "preview_landmask.png", _resize_rgb(land_rgb))
    items.append(("land / ocean", _resize_rgb(land_rgb)))
    contact_sheet(outdir / "contact_sheet.png", items, cols=2, thumb_w=420)
    return ["preview_relief.png", "preview_erosion.png", "preview_landmask.png", "chart_hypsometry.png", "contact_sheet.png"], items


def _climate(arrays, meta, grid: Grid, outdir: Path):
    T = arrays["temperature_c"].astype(np.float64)  # (12, nlat, nlon)
    P = arrays["precip_mm_per_day"].astype(np.float64)
    months = T.shape[0]
    t_ann = T.mean(axis=0)
    p_ann = P.mean(axis=0) * 365.0  # P is a monthly-mean rate in mm/day
    trgb = cmap(t_ann, palette.TEMPERATURE)
    write_png(outdir / "preview_temperature.png", _resize_rgb(trgb))
    prgb = cmap(p_ann, palette.PRECIPITATION)
    write_png(outdir / "preview_precipitation.png", _resize_rgb(prgb))
    # winds on annual precip
    if ("wind_u_annual" in arrays and "wind_v_annual" in arrays) or ("wind_u" in arrays and "wind_v" in arrays):
        if "wind_u_annual" in arrays:
            wu = arrays["wind_u_annual"].astype(np.float64)
            wv = arrays["wind_v_annual"].astype(np.float64)
        else:
            wu = arrays["wind_u"].astype(np.float64).mean(axis=0)
            wv = arrays["wind_v"].astype(np.float64).mean(axis=0)
        # arrows at native-ish resolution then resize
        pv = _resize_rgb(prgb, width=960)
        h, w = pv.shape[:2]
        # resample winds onto the preview grid (nearest rows/cols)
        rr = np.clip((np.linspace(0, 1, 24) * (wu.shape[0] - 1)).astype(int), 0, wu.shape[0] - 1)
        cc = np.clip((np.linspace(0, 1, 48) * (wu.shape[1] - 1)).astype(int), 0, wu.shape[1] - 1)
        img = Image.fromarray(to_uint8(pv), mode="RGB").convert("RGBA")
        ov = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        d = ImageDraw.Draw(ov)
        mags = np.sqrt(wu ** 2 + wv ** 2)
        mmax = float(np.percentile(mags, 98)) + 1e-9
        for ri in rr:
            for ci in cc:
                x0 = (ci + 0.5) * w / wu.shape[1]
                y0 = (ri + 0.5) * h / wu.shape[0]
                ux, vy = float(wu[ri, ci]), float(wv[ri, ci])
                m = math.hypot(ux, vy)
                if m < 0.05:
                    continue
                L = 16.0 * min(1.0, m / mmax + 0.15)
                dx, dy = ux / m * L, -vy / m * L
                d.line([(x0 - dx, y0 - dy), (x0 + dx, y0 + dy)], fill=(255, 255, 255, 220), width=2)
                ang = math.atan2(dy, dx)
                d.line([(x0 + dx, y0 + dy), (x0 + dx - 6 * math.cos(ang - 0.5), y0 + dy - 6 * math.sin(ang - 0.5))], fill=(255, 255, 255, 220), width=2)
                d.line([(x0 + dx, y0 + dy), (x0 + dx - 6 * math.cos(ang + 0.5), y0 + dy - 6 * math.sin(ang + 0.5))], fill=(255, 255, 255, 220), width=2)
        pv2 = np.asarray(Image.alpha_composite(img, ov).convert("RGB")).astype(np.float64) / 255.0
        write_png(outdir / "preview_precip_winds.png", pv2)
    # monthly thumbnails
    items_month = []
    for m in range(months):
        month_rgb = cmap(P[m] * 30.0, palette.PRECIPITATION)  # mm/day * 30 = mm/month

        small = _resize_rgb(month_rgb, width=360)
        items_month.append((f"precip month {m + 1} (mm/month)", small))
    contact_sheet(outdir / "contact_sheet_precip_months.png", items_month, cols=4, thumb_w=300)
    # zonal profiles
    lat = grid.lat_deg
    wrow = grid.area_weights.sum(axis=1) / grid.area_weights.sum(axis=1).sum()
    tz = (t_ann * wrow[:, None]).sum(axis=1)
    pz = (p_ann * wrow[:, None]).sum(axis=1)
    line_chart(outdir / "chart_zonal_temperature.png", lat, [("annual mean", tz, (250, 160, 90))], "Zonal-mean annual temperature", "latitude (deg N)", "deg C")
    line_chart(outdir / "chart_zonal_precip.png", lat, [("annual", pz, (100, 180, 240))], "Zonal-mean annual precipitation", "latitude (deg N)", "mm/yr")
    chart1 = np.asarray(Image.open(outdir / "chart_zonal_temperature.png").convert("RGB")).astype(np.float64) / 255.0
    chart2 = np.asarray(Image.open(outdir / "chart_zonal_precip.png").convert("RGB")).astype(np.float64) / 255.0
    items = [
        ("annual mean temperature", _resize_rgb(trgb)),
        ("annual precipitation", _resize_rgb(prgb)),
        ("zonal temperature", chart1),
        ("zonal precipitation", chart2),
    ]
    previews_extra = []
    if "sst_anomaly_c" in arrays:
        sa = arrays["sst_anomaly_c"].astype(np.float64)
        smax = max(0.5, float(np.percentile(np.abs(sa[arrays["temperature_c"][0] > -100] if False else np.abs(sa)), 99)))
        sstops = [(-3.0, (30, 66, 130)), (-1.0, (70, 130, 190)), (0.0, (235, 238, 235)), (1.0, (236, 150, 96)), (3.0, (170, 40, 40))]
        srgb = cmap(np.clip(sa, -3.0, 3.0), sstops)
        ocean_mask = np.abs(sa) > 1e-6
        land_rgb = np.array([0.16, 0.18, 0.22])
        srgb = np.where((~ocean_mask)[..., None] & (arrays.get("temperature_annual_c", np.zeros(1)) is not None), np.where(sa[..., None] == 0.0, srgb, srgb), srgb)
        write_png(outdir / "preview_sst_anomaly.png", _resize_rgb(srgb))
        previews_extra.append("preview_sst_anomaly.png")
        items = items[:2] + [("mixed-layer SST anomaly vs zonal EBM (currents + cell forcing)", _resize_rgb(srgb))]
    contact_sheet(outdir / "contact_sheet.png", items, cols=2, thumb_w=420)
    return [
        "preview_temperature.png", "preview_precipitation.png", "preview_precip_winds.png",
        "contact_sheet_precip_months.png", "chart_zonal_temperature.png", "chart_zonal_precip.png",
    ] + previews_extra + ["contact_sheet.png"], items


def _hydrology(arrays, meta, grid: Grid, outdir: Path, ctx_relief: np.ndarray | None = None):
    elev = arrays["base_elevation_km"].astype(np.float64) if "base_elevation_km" in arrays else arrays["elevation_km"].astype(np.float64)
    base = _relief_km(elev, grid)
    acc = arrays["accumulation_km2"].astype(np.float64)
    riv = arrays["river_mask"].astype(bool)
    rgb = base.copy()
    rgb[riv] = (0.16, 0.42, 0.86)
    lake = arrays["lake_mask"].astype(bool)
    rgb[lake] = (0.28, 0.55, 0.92)
    if "dry_depression_mask" in arrays:
        dry = arrays["dry_depression_mask"].astype(bool)
        rgb[dry] = (0.86, 0.78, 0.55)
    write_png(outdir / "preview_rivers.png", _resize_rgb(rgb))
    # basins
    basins = arrays["basin_id"].astype(np.int64)
    uniq, inv = np.unique(basins, return_inverse=True)
    cols = np.array(palette.PLATES, dtype=np.float64) / 255.0
    brgb = cols[inv.reshape(grid.shape) % len(cols)]
    brgb[elev <= 0] = (0.08, 0.13, 0.2)
    write_png(outdir / "preview_basins.png", _resize_rgb(brgb))
    # discharge vs accumulation chart
    land = elev > 0
    items = [("rivers and lakes", _resize_rgb(rgb)), ("drainage basins", _resize_rgb(brgb))]
    if land.any():
        hx, cum2 = _hypsometry(elev, grid)
        line_chart(outdir / "chart_hypsometry.png", hx, [("% of land above", cum2, (250, 200, 90))], "Hypsometry of routed surface", "elevation (km)", "% of land area")
        items.append(("hypsometry", np.asarray(Image.open(outdir / "chart_hypsometry.png").convert("RGB")).astype(np.float64) / 255.0))
    contact_sheet(outdir / "contact_sheet.png", items, cols=2, thumb_w=420)
    return ["preview_rivers.png", "preview_basins.png", "contact_sheet.png"], items


def _biomes(arrays, meta, grid: Grid, outdir: Path):
    biome = arrays["biome"].astype(int)
    rgb = categories(biome, palette.BIOME_COLORS)
    elev = arrays["elevation_km"].astype(np.float64)
    hs = hillshade(elev, grid, z_factor=1.8)
    rgb = apply_shade(rgb, hs, strength=0.22, mask=(biome != 0).astype(np.float64))
    write_png(outdir / "preview_biomes.png", _resize_rgb(rgb))
    items = [("biomes", _resize_rgb(rgb))]
    contact_sheet(outdir / "contact_sheet.png", items, cols=1, thumb_w=620)
    return ["preview_biomes.png", "contact_sheet.png"], items


def _minerals(arrays, meta, grid: Grid, outdir: Path):
    enr = arrays["timestone_enrichment"].astype(np.float64)
    logv = np.log10(np.maximum(enr, 1e-3))
    stops = [(p[0], p[1]) for p in palette.TIMESTONE]
    rgb = cmap(np.clip(logv, 0.0, 3.2), stops)
    elev = arrays.get("elevation_km")
    if elev is not None:
        rgb = rgb * 0.72 + _relief_km(elev.astype(np.float64), grid) * 0.28
    write_png(outdir / "preview_timestone.png", _resize_rgb(rgb))
    # placer
    pl = arrays["placer_enrichment"].astype(np.float64)
    plr = cmap(np.clip(np.log10(np.maximum(pl, 1e-3)), 0.0, 2.2), stops)
    write_png(outdir / "preview_timestone_placer.png", _resize_rgb(plr))
    # histogram of log enrichment on land-ish cells
    v = logv[np.isfinite(logv)].ravel()
    bins = np.linspace(-1.0, 3.2, 60)
    h, e = np.histogram(v, bins=bins)
    x = 0.5 * (e[1:] + e[:-1])
    line_chart(outdir / "chart_timestone_hist.png", x, [("cells (log10 count scale)", np.log10(np.maximum(h, 0.1)), (240, 150, 200))], "Timestone enrichment distribution (log10 histogram)", "log10 enrichment over background", "log10 cell count")
    items = [("timestone enrichment (bedrock + placers)", _resize_rgb(rgb)), ("placer enrichment", _resize_rgb(plr)), ("histogram", np.asarray(Image.open(outdir / "chart_timestone_hist.png").convert("RGB")).astype(np.float64) / 255.0)]
    contact_sheet(outdir / "contact_sheet.png", items, cols=2, thumb_w=420)
    return ["preview_timestone.png", "preview_timestone_placer.png", "chart_timestone_hist.png", "contact_sheet.png"], items


def _export(arrays, meta, grid: Grid, outdir: Path):
    # export stores layer rasters next to meta.json inside the artifact; review tiles the main ones
    art_dir = Path(outdir).parent
    items = []
    for name, label in (("relief", "relief"), ("biomes", "biomes"), ("plates", "plates"), ("temperature", "temperature"), ("precipitation", "precipitation")):
        p = art_dir / "layers" / f"{name}.png"
        if p.exists():
            items.append((label, np.asarray(Image.open(p).convert("RGB").resize((480, 240))).astype(np.float64) / 255.0))
    tm = art_dir / "layers" / "timestone.png"
    if tm.exists() and items:
        base = items[0][1].copy()
        ov = Image.open(tm).convert("RGBA").resize((480, 240))
        comp = Image.alpha_composite(Image.fromarray(to_uint8(base)).convert("RGBA"), ov).convert("RGB")
        items.append(("timestone on relief", np.asarray(comp).astype(np.float64) / 255.0))
    previews: list[str] = []
    if items:
        contact_sheet(outdir / "contact_sheet.png", items, cols=3, thumb_w=420)
        previews = ["contact_sheet.png"]
    return previews, items


# ----------------------------------------------------------------------------- report


def _fmt(v: Any) -> str:
    if isinstance(v, float):
        if v != v:
            return "nan"
        return f"{v:.4g}"
    if isinstance(v, (list, tuple)):
        if len(v) > 8:
            return "[" + ", ".join(_fmt(x) for x in v[:6]) + f", ... ({len(v)} items)]"
        return "[" + ", ".join(_fmt(x) for x in v) + "]"
    if isinstance(v, dict):
        return json.dumps(v, default=str)
    return str(v)


def _write_report(outdir: Path, art: Artifact, previews: list[str]) -> None:
    meta = art.meta
    lines = [f"# {meta['node']} · `{art.id}`", ""]
    lines.append(f"- world: **{meta.get('world')}** · tier: **{meta.get('tier')}** · grid: {meta.get('grid', {}).get('nlon')}×{meta.get('grid', {}).get('nlat')}")
    lines.append(f"- root seed: `{meta.get('root_seed')}` · code: `{meta.get('code', '')[:12]}` · build time: {meta.get('elapsed_s', '?')}s")
    if meta.get("inputs"):
        lines.append("- inputs: " + ", ".join(f"`{k}`={v[:12]}" for k, v in meta["inputs"].items()))
    lines.append("")
    metrics = meta.get("metrics", {})
    if metrics:
        lines += ["## Metrics", "", "| metric | value |", "|---|---|"]
        for k, v in metrics.items():
            lines.append(f"| {k} | {_fmt(v)} |")
        lines.append("")
    if previews:
        lines += ["## Previews", ""]
        for p in previews:
            if p.endswith("contact_sheet.png"):
                lines += [f"![{p}]({p})", ""]
            else:
                lines.append(f"- [{p}]({p})")
        lines.append("")
    if meta.get("legend"):
        lines += ["## Legend / data dictionary", ""]
        for k, v in meta["legend"].items():
            lines.append(f"- `{k}`: {v}")
        lines.append("")
    params = meta.get("params", {})
    if params:
        lines += ["## Parameters", "", "| param | value |", "|---|---|"]
        for k, v in params.items():
            lines.append(f"| {k} | {_fmt(v)} |")
        lines.append("")
    notes = meta.get("notes")
    if notes:
        lines += ["## Notes", "", str(notes), ""]
    (outdir / "report.md").write_text("\n".join(lines), encoding="utf-8")
    (outdir / "metrics.json").write_text(json.dumps(metrics, indent=1, sort_keys=True, default=str))


_DISPATCH = {
    "system": _system,
    "plates": _plates,
    "lithosphere": _lithosphere,
    "terrain": _terrain,
    "climate": _climate,
    "hydrology": _hydrology,
    "biomes": _biomes,
    "minerals": _minerals,
    "export": _export,
}


def render_review(art: Artifact, grid: Grid, params: dict[str, Any], outdir: Path) -> None:
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    node = art.meta["node"]
    arrays = art.load()
    fn = _DISPATCH.get(node)
    previews: list[str] = []
    if fn is not None:
        previews, _ = fn(arrays, art.meta, grid, outdir)
    _write_report(outdir, art, previews)
