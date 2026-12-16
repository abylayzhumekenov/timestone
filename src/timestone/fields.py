"""Map-field catalog and lazy raster rendering for every pipeline stage.

Each node artifact declares the spatial fields it can show (scalar maps, categorical classes, vector
streamlines and overlays). The Lab stage view requests this manifest and the PNGs on demand; rendering
is cached inside the artifact directory under `mapfields/`. This is visualization only: it never
changes simulation physics or cache keys.
"""
from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from . import palette
from .core import Artifact
from .render import cmap, cmap_norm, categories, to_uint8

W, H = 1024, 512
FIELD_CACHE_VERSION = "v2"  # bump when vector/rendering output changes to invalidate cached PNGs

# ----------------------------------------------------------------------------- palettes (visualization)

ELEV = palette.ELEVATION
TEMP = palette.TEMPERATURE
PRECIP = palette.PRECIPITATION
TIMESTONE = palette.TIMESTONE
PLATES = palette.PLATES

INSOLATION = [(0, (12, 20, 48)), (150, (36, 64, 120)), (300, (120, 140, 160)), (450, (255, 224, 140)), (600, (255, 250, 225))]
CRUST_THICK = [(0, (18, 28, 52)), (10, (32, 76, 116)), (25, (64, 130, 120)), (40, (196, 176, 96)), (55, (226, 138, 78)), (75, (250, 240, 220))]
CRUST_AGE = [(0, (238, 96, 54)), (25, (246, 170, 70)), (60, (248, 226, 120)), (120, (80, 170, 180)), (200, (28, 70, 140))]
ACTIVITY = [(0, (20, 26, 40)), (0.25, (56, 72, 116)), (0.6, (198, 110, 70)), (1.0, (250, 196, 80)), (1.5, (255, 248, 220))]
UPLIFT = [(0, (16, 20, 32)), (0.04, (58, 58, 96)), (0.10, (170, 84, 92)), (0.18, (244, 152, 78)), (0.30, (255, 240, 190))]
EROSION = [(0, (18, 26, 38)), (0.15, (44, 74, 104)), (0.5, (90, 150, 146)), (1.2, (220, 190, 94)), (3.0, (255, 240, 200))]
SST_ANOM = [(-3.0, (30, 70, 180)), (-1.5, (96, 150, 226)), (0.0, (236, 238, 236)), (1.5, (238, 126, 86)), (3.0, (170, 30, 30))]
RUNOFF = [(0, (16, 26, 44)), (40, (30, 72, 118)), (150, (44, 128, 168)), (350, (90, 190, 206)), (700, (216, 246, 246))]
SNOW = [(0, (22, 32, 46)), (20, (54, 92, 132)), (80, (132, 184, 222)), (200, (222, 240, 255)), (500, (255, 255, 255))]
DISCHARGE = [(0, (16, 28, 44)), (1, (28, 74, 124)), (10, (40, 130, 178)), (100, (100, 200, 222)), (1000, (238, 252, 255))]
ARIDITY = [(0, (122, 52, 32)), (0.2, (204, 128, 64)), (0.5, (224, 204, 112)), (1.0, (124, 184, 112)), (2.5, (38, 114, 132))]
PET = [(0, (26, 34, 48)), (300, (92, 110, 84)), (700, (214, 174, 78)), (1200, (232, 102, 58)), (1800, (136, 26, 44))]
THICK_CRUST = CRUST_THICK
CONTINENTAL = [(0, (22, 48, 86)), (0.35, (54, 120, 156)), (0.5, (120, 172, 120)), (0.75, (176, 166, 104)), (1.0, (232, 220, 196))]

TIMESTONE_CLASS_COLORS = [(30, 34, 48), (94, 128, 168), (214, 164, 74), (246, 112, 108)]
BIOME_COLORS = palette.BIOME_COLORS
PLATE_COLORS = palette.PLATES

# ----------------------------------------------------------------------------- catalog

def _f(fid, name, group, kind, legend, description="", default=False, default_overlay=False, scale=None, **kw):
    d = {"id": fid, "name": name, "group": group, "kind": kind, "legend": legend, "description": description,
         "default": bool(default), "default_overlay": bool(default_overlay), "scale": scale}
    d.update(kw)
    return d


def _climate_fields(default_temperature=True, default_currents=True):
    return [
        _f("temperature_annual_c", "Temperature (annual mean)", "base", "scalar",
           {"type": "gradient", "label": "deg C", "stops": TEMP}, "Annual-mean surface air temperature.", default=default_temperature, arr="temperature_annual_c", stops=TEMP),
        _f("precip_annual_mm", "Precipitation (annual)", "base", "scalar",
           {"type": "gradient", "label": "mm/yr", "stops": PRECIP}, "Annual precipitation.", arr="precip_annual_mm", stops=PRECIP),
        _f("sst_anomaly_c", "SST anomaly", "base", "scalar",
           {"type": "gradient", "label": "deg C", "stops": SST_ANOM}, "Mixed-layer sea-surface temperature anomaly from currents/cells.", arr="sst_anomaly_c", stops=SST_ANOM),
        _f("ocean_currents", "Ocean currents", "overlay", "vector",
           {"type": "gradient", "label": "surface current m/s", "stops": [(0, (24, 48, 72)), (0.25, (90, 220, 255))]},
           "Annual-mean wind-driven surface current streamlines (idealized); arrows point downstream.", default_overlay=default_currents, u="current_u_annual", v="current_v_annual", color=(90, 220, 255), min_speed=0.015),
        _f("winds", "Surface winds", "overlay", "vector",
           {"type": "gradient", "label": "wind m/s", "stops": [(0, (70, 76, 86)), (12, (240, 244, 250))]},
           "Annual-mean surface wind streamlines; arrows point downwind.", u="wind_u_annual", v="wind_v_annual", color=(236, 240, 246), min_speed=0.4),
    ]


def _catalog() -> dict[str, list[dict]]:
    return {
        "system": [
            _f("insolation_zonal", "Insolation (annual mean)", "base", "scalar",
               {"type": "gradient", "label": "W/m2", "stops": INSOLATION}, "Zonal annual-mean top-of-atmosphere insolation.", default=True, arr="insolation_zonal", stops=INSOLATION, special="zonal"),
        ],
        "plates": [
            _f("plate_id0", "Initial plates", "base", "categorical",
               {"type": "categorical", "items": [{"name": f"Plate {i}", "color": c} for i, c in enumerate(PLATE_COLORS)]}, "Initial plate partition.", default=True, arr="plate_id0", colors=PLATE_COLORS, special="mod"),
            _f("cont0", "Initial continental crust", "base", "scalar",
               {"type": "gradient", "label": "continental fraction", "stops": CONTINENTAL}, "Initial continental coverage field.", arr="cont0", stops=CONTINENTAL),
            _f("thick0", "Initial crust thickness", "base", "scalar",
               {"type": "gradient", "label": "km", "stops": CRUST_THICK}, "Initial crust thickness.", arr="thick0", stops=CRUST_THICK),
        ],
        "lithosphere": [
            _f("elevation_km", "Relief & bathymetry", "base", "scalar",
               {"type": "gradient", "label": "Elevation (km)", "stops": ELEV}, "Tectonic surface elevation / ocean depth.", default=True, arr="elevation_km", stops=ELEV, special="relief"),
            _f("crust_thickness_km", "Crust thickness", "base", "scalar",
               {"type": "gradient", "label": "km", "stops": CRUST_THICK}, "Continental/oceanic crust thickness.", arr="crust_thickness_km", stops=CRUST_THICK),
            _f("crust_age_myr", "Crust / sea-floor age", "base", "scalar",
               {"type": "gradient", "label": "Myr", "stops": CRUST_AGE}, "Age of oceanic crust since formation; 0 on continental crust.", arr="crust_age_myr", stops=CRUST_AGE),
            _f("tectonic_activity", "Tectonic activity", "base", "scalar",
               {"type": "gradient", "label": "normalized activity", "stops": ACTIVITY}, "Current orogenic/volcanic activity proxy.", arr="tectonic_activity", stops=ACTIVITY),
            _f("uplift_rate_km_per_myr", "Uplift potential", "base", "scalar",
               {"type": "gradient", "label": "km/Myr", "stops": UPLIFT}, "Slow-state rock-uplift rate handed to erosion.", arr="uplift_rate_km_per_myr", stops=UPLIFT),
            _f("boundaries", "Plate boundaries", "overlay", "mask",
               {"type": "categorical", "items": [{"name": "Convergent", "color": (255, 214, 70)}, {"name": "Divergent", "color": (70, 220, 255)}]},
               "Present-day convergent / divergent plate boundaries.", default_overlay=True, arr="boundary_type", colors=None, special="boundaries"),
        ],
        "climate_pre": _climate_fields(),
        "climate": _climate_fields(),
        "terrain": [
            _f("elevation_km", "Elevation", "base", "scalar",
               {"type": "gradient", "label": "km", "stops": ELEV}, "Eroded surface elevation.", default=True, arr="elevation_km", stops=ELEV, special="relief"),
            _f("erosion_km", "Gross denudation", "base", "scalar",
               {"type": "gradient", "label": "km", "stops": EROSION}, "Eroded rock thickness (includes uplift-balanced removal).", arr="erosion_km", stops=EROSION),
            _f("uplift_km", "Uplift accumulated", "base", "scalar",
               {"type": "gradient", "label": "km", "stops": UPLIFT}, "Cumulative uplift added by the quasi-static lithosphere closure.", arr="uplift_km", stops=UPLIFT),
            _f("uplift_rate_km_per_myr", "Uplift forcing", "base", "scalar",
               {"type": "gradient", "label": "km/Myr", "stops": UPLIFT}, "Uplift forcing resampled from lithosphere.", arr="uplift_rate_km_per_myr", stops=UPLIFT),
            _f("net_erosion_km", "Net erosion", "base", "scalar",
               {"type": "gradient", "label": "km", "stops": EROSION}, "Net elevation change (tectonic elevation minus final).", arr="net_erosion_km", stops=EROSION),
        ],
        "hydrology": [
            _f("runoff_annual_mm", "Runoff (annual)", "base", "scalar",
               {"type": "gradient", "label": "mm/yr", "stops": RUNOFF}, "Snow/soil-bucket annual runoff.", default=True, arr="runoff_annual_mm", stops=RUNOFF),
            _f("snowpack_max_mm", "Snowpack maximum", "base", "scalar",
               {"type": "gradient", "label": "mm", "stops": SNOW}, "Seasonal maximum snowpack.", arr="snowpack_max_mm", stops=SNOW),
            _f("discharge_km3_per_yr", "Discharge (log)", "base", "scalar",
               {"type": "gradient", "label": "km3/yr", "stops": DISCHARGE}, "Routed annual discharge (log color scale).", arr="discharge_km3_per_yr", stops=DISCHARGE, scale="log1p"),
            _f("accumulation_km2", "Upstream catchment (log)", "base", "scalar",
               {"type": "gradient", "label": "km2 equiv.", "stops": DISCHARGE}, "Runoff-equivalent upstream accumulation (log color scale).", arr="accumulation_km2", stops=DISCHARGE, scale="log1p"),
            _f("rivers_lakes", "Rivers & lakes", "overlay", "mask",
               {"type": "categorical", "items": [{"name": "River", "color": (70, 140, 240)}, {"name": "Lake", "color": (86, 160, 240)}]},
               "River network, lakes and dry depressions.", default_overlay=True, arr=None, special="rivers_lakes"),
            _f("dry_depressions", "Dry depressions / playas", "overlay", "mask",
               {"type": "categorical", "items": [{"name": "Dry depression", "color": (214, 190, 138)}]}, "Endorheic depressions too dry to hold a lake.", default_overlay=False, arr="dry_depression_mask", special="mask", color=(214, 190, 138), alpha=210),
        ],
        "biomes": [
            _f("biome", "Biomes", "base", "categorical",
               {"type": "categorical", "items": [{"name": n, "color": palette.BIOME_COLORS[i]} for i, n in enumerate(palette.BIOME_NAMES) if i > 0]},
               "Biome classes from climate and aridity rules.", default=True, arr="biome", colors=BIOME_COLORS, special="biome"),
            _f("aridity_index", "Aridity index", "base", "scalar",
               {"type": "gradient", "label": "P/PET", "stops": ARIDITY}, "Annual precipitation over potential evapotranspiration.", arr="aridity_index", stops=ARIDITY),
            _f("pet_annual_mm", "Potential evapotranspiration", "base", "scalar",
               {"type": "gradient", "label": "mm/yr", "stops": PET}, "Thornthwaite annual PET.", arr="pet_annual_mm", stops=PET),
        ],
        "minerals": [
            _f("timestone_enrichment", "Timestone enrichment (log)", "base", "scalar",
               {"type": "gradient", "label": "log10 x background", "stops": TIMESTONE}, "Total timestone concentration factor over background.", default=True, arr="timestone_enrichment", stops=TIMESTONE, scale="log10", alpha_rule="timestone"),
            _f("primary_enrichment", "Primary bedrock enrichment", "base", "scalar",
               {"type": "gradient", "label": "log10 x background", "stops": TIMESTONE}, "Bedrock (tectonic/hydrothermal) timestone component.", arr="primary_enrichment", stops=TIMESTONE, scale="log10", alpha_rule="timestone"),
            _f("placer_enrichment", "Placer enrichment", "base", "scalar",
               {"type": "gradient", "label": "log10 x background", "stops": TIMESTONE}, "Fluvial placer timestone component.", arr="placer_enrichment", stops=TIMESTONE, scale="log10", alpha_rule="timestone"),
            _f("timestone_class", "Timestone deposit class", "base", "categorical",
               {"type": "categorical", "items": [{"name": "Background", "color": (30, 34, 48)}, {"name": "Anomalous (>2x)", "color": (94, 128, 168)}, {"name": "Subeconomic (>12x)", "color": (214, 164, 74)}, {"name": "Ore-grade (>60x)", "color": (246, 112, 108)}]},
               "0 background, 1 anomalous, 2 subeconomic deposit, 3 ore-grade deposit.", arr="timestone_class", colors=TIMESTONE_CLASS_COLORS),
        ],
    }


# ----------------------------------------------------------------------------- rendering helpers

def _bilinear(field: np.ndarray, h: int = H, w: int = W) -> np.ndarray:
    a = np.asarray(field, dtype=np.float32)
    im = Image.fromarray(a, mode="F").resize((w, h), Image.BILINEAR)
    return np.asarray(im, dtype=np.float64)


def _nearest(field: np.ndarray, h: int = H, w: int = W) -> np.ndarray:
    a = np.asarray(field)
    nlat, nlon = a.shape[-2], a.shape[-1]
    r = np.clip((np.arange(h) * nlat / h).astype(int), 0, nlat - 1)
    c = np.clip((np.arange(w) * nlon / w).astype(int), 0, nlon - 1)
    return a[np.ix_(r, c)]


def _to_png(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(to_uint8(arr)).save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def _rgba_png(rgb: np.ndarray, alpha: np.ndarray) -> bytes:
    out = np.empty(rgb.shape[:2] + (4,), dtype=np.uint8)
    out[..., :3] = to_uint8(rgb)
    out[..., 3] = to_uint8(alpha)
    buf = io.BytesIO()
    Image.fromarray(out, mode="RGBA").save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def _shade_relief(elev_hi: np.ndarray, rgb: np.ndarray) -> np.ndarray:
    # lightweight hillshade using row/col gradients at display resolution
    from .core import Grid
    from .render import apply_shade, hillshade
    g = Grid(nlon=rgb.shape[1], nlat=rgb.shape[0])
    shade = hillshade(elev_hi, g, z_factor=2.2)
    return apply_shade(rgb, shade, strength=0.55)


def _streamlines(u: np.ndarray, v: np.ndarray, color: tuple[int, int, int], min_speed: float) -> bytes:
    nlat, nlon = u.shape
    ug = np.asarray(u, dtype=np.float64)
    vg = np.asarray(v, dtype=np.float64)

    def uv_at(lat: float, lon: float):
        r = int(np.clip((90.0 - lat) / 180.0 * nlat, 0, nlat - 1))
        c = int(((lon + 180.0) % 360.0) / 360.0 * nlon) % nlon
        return float(ug[r, c]), float(vg[r, c])

    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    dt_days = 4.0
    sec = dt_days * 86400.0
    step_deg = 1.5  # max visual step in longitude/latitude degrees per integration step
    for py in range(10, H, 20):
        for px in range(8, W, 26):
            lon = -180.0 + (px + 0.5) / W * 360.0
            lat = 90.0 - (py + 0.5) / H * 180.0
            u0, v0 = uv_at(lat, lon)
            sp0 = (u0 * u0 + v0 * v0) ** 0.5
            if sp0 < min_speed:
                continue
            pts = [(px, py)]
            x, y = float(px), float(py)
            cur_lat, cur_lon = lat, lon
            for _ in range(48):
                uu, vv = uv_at(cur_lat, cur_lon)
                speed = (uu * uu + vv * vv) ** 0.5
                if speed < min_speed:
                    break
                coslat = max(np.cos(np.deg2rad(cur_lat)), 0.12)
                dlat = vv * sec / 111195.0
                dlon = uu * sec / (111195.0 * coslat)
                s = max(abs(dlat), abs(dlon)) / step_deg
                if s > 1.0:
                    dlat /= s; dlon /= s
                nlat2 = cur_lat + dlat; nlon2 = cur_lon + dlon
                # stop when crossing pole or if currents cross land (u,v zeroed over land)
                if nlat2 > 89.5 or nlat2 < -89.5:
                    break
                nx = x + (nlon2 - cur_lon) / 360.0 * W
                ny = y - (nlat2 - cur_lat) / 180.0 * H
                if nx < -W or nx > 2 * W or ny < 0 or ny > H:
                    break
                pts.append((nx, ny))
                x, y = nx, ny
                cur_lat, cur_lon = nlat2, nlon2
            if len(pts) < 3:
                continue
            # wrap-free drawing: skip segments with big x jumps
            seg = [pts[0]]
            segs = []
            for pt in pts[1:]:
                if abs(pt[0] - seg[-1][0]) > W * 0.25:
                    if len(seg) >= 2:
                        segs.append(seg)
                    seg = [pt]
                else:
                    seg.append(pt)
            if len(seg) >= 2:
                segs.append(seg)
            for sg in segs:
                draw.line(sg, fill=(*color, 150), width=1)
                # direction arrows (chevrons) along the flow: arrows point downstream / downwind
                arrow_every = 15
                for k in range(arrow_every, len(sg) - 1, arrow_every):
                    ax0, ay0 = sg[k - 1]
                    ax1, ay1 = sg[k + 1]
                    vx, vy = ax1 - ax0, ay1 - ay0
                    ln = (vx * vx + vy * vy) ** 0.5
                    if ln < 1e-6:
                        continue
                    vx /= ln; vy /= ln
                    size = 5.2
                    tip = (ax1 + vx * size, ay1 + vy * size)
                    base_x, base_y = tip[0] - vx * size * 1.5, tip[1] - vy * size * 1.5
                    nx, ny = -vy, vx
                    left = (base_x + nx * size * 0.72, base_y + ny * size * 0.72)
                    right = (base_x - nx * size * 0.72, base_y - ny * size * 0.72)
                    draw.polygon([tip, left, right], fill=(*color, 235))
    out = io.BytesIO()
    img.save(out, format="PNG", optimize=True)
    return out.getvalue()


def _boundaries_png(btype: np.ndarray) -> bytes:
    bt = _nearest(btype)
    out = np.zeros((H, W, 4), dtype=np.uint8)
    out[bt == 1] = (255, 214, 70, 235)
    out[bt == -1] = (70, 220, 255, 235)
    buf = io.BytesIO()
    Image.fromarray(out, mode="RGBA").save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def _rivers_lakes_png(arrays: dict) -> bytes:
    river = _nearest(arrays["river_mask"]).astype(bool)
    lake = _nearest(arrays["lake_mask"]).astype(bool)
    out = np.zeros((H, W, 4), dtype=np.uint8)
    out[river] = (70, 140, 240, 225)
    out[lake] = (86, 160, 240, 235)
    buf = io.BytesIO()
    Image.fromarray(out, mode="RGBA").save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def _biome_png(biome: np.ndarray, elev: np.ndarray) -> bytes:
    b = _nearest(biome).astype(int)
    rgb = categories(b, BIOME_COLORS)
    elev_hi = _bilinear(elev)
    ocean = b == 0
    ocean_stops = [(-8.0, (8, 22, 44)), (-4.0, (18, 50, 88)), (-1.2, (36, 86, 128)), (-0.15, (72, 132, 168)), (0.0, (92, 150, 178))]
    ocean_rgb = cmap(np.minimum(elev_hi, 0.0), ocean_stops)
    rgb = np.where(ocean[..., None], ocean_rgb, rgb)
    return _to_png(rgb)


def render_field_png(artifact: Artifact, field_id: str) -> bytes:
    """Render (and cache) one map-field PNG for an artifact."""
    cache_dir = artifact.path / f"mapfields_{FIELD_CACHE_VERSION}"
    cache_dir.mkdir(exist_ok=True)
    out_path = cache_dir / f"{field_id.replace(':', '_')}.png"
    if out_path.exists():
        return out_path.read_bytes()
    node = artifact.meta.get("node")
    catalog = {f["id"]: f for f in _catalog().get(node, [])}
    if node == "export":
        # export fields reference existing layer PNGs; this path is handled by the server
        raise KeyError(f"field {field_id!r} is not a generated field for export")
    if field_id not in catalog:
        raise KeyError(f"unknown field {field_id!r} for node {node!r}")
    spec = catalog[field_id]
    arrays = artifact.load()
    kind = spec["kind"]
    if kind == "vector":
        png = _streamlines(arrays[spec["u"]], arrays[spec["v"]], spec["color"], spec["min_speed"])
    elif spec.get("special") == "zonal":
        z = np.asarray(arrays[spec["arr"]])
        if z.ndim == 2:
            z = z.mean(axis=0)
        rgb = cmap(np.clip(z, spec["stops"][0][0], spec["stops"][-1][0]), spec["stops"])
        band = cmap(np.broadcast_to(z[:, None], (len(z), W)).astype(np.float64), spec["stops"])
        png = _to_png(band)
    elif spec.get("special") == "boundaries":
        png = _boundaries_png(arrays[spec["arr"]])
    elif spec.get("special") == "rivers_lakes":
        png = _rivers_lakes_png(arrays)
    elif spec.get("special") == "biome":
        elev = arrays.get("elevation_km", np.zeros_like(arrays[spec["arr"]], dtype=np.float32))
        png = _biome_png(arrays[spec["arr"]], elev)
    elif kind == "categorical":
        arr = _nearest(arrays[spec["arr"]]).astype(int)
        colors = spec.get("colors") or PLATE_COLORS
        idx = np.mod(arr, len(colors))
        png = _to_png(categories(idx, colors))
    elif spec.get("special") == "mask":
        m = _nearest(arrays[spec["arr"]]).astype(bool)
        out = np.zeros((H, W, 4), dtype=np.uint8)
        out[m] = (*spec.get("color", (214, 190, 138)), spec.get("alpha", 210))
        buf = io.BytesIO(); Image.fromarray(out, mode="RGBA").save(buf, format="PNG", optimize=True); png = buf.getvalue()
    else:
        arr = _bilinear(arrays[spec["arr"]])
        scale = spec.get("scale")
        if scale == "log1p":
            arr = np.log10(np.maximum(arr, 0.0) + 1.0)
            # use log-adjusted stops if needed (stops are in linear units; map by sampling positions)
            stops = spec["stops"]
            lo, hi = 0.0, np.log10(spec["stops"][-1][0] + 1.0)
            # remap stops into log space
            lstops = [(np.log10(v + 1.0), c) for v, c in stops]
            rgb = cmap(np.clip(arr, lo, hi), lstops)
        elif scale == "log10":
            logv = np.log10(np.maximum(arrays[spec["arr"]].astype(np.float64), 1e-3))
            logv_hi = _bilinear(logv)
            rgb = cmap(np.clip(logv_hi, 0.0, 3.2), spec["stops"])
            if spec.get("alpha_rule") == "timestone":
                enr_hi = _bilinear(arrays[spec["arr"]].astype(np.float64))
                alpha = np.clip((logv_hi - 0.35) / 1.5, 0.0, 0.88) * np.clip((enr_hi - 1.0) / 1.0, 0.0, 1.0)
                png = _rgba_png(rgb, alpha)
                out_path.write_bytes(png); return png
        else:
            rgb = cmap(np.clip(arr, spec["stops"][0][0], spec["stops"][-1][0]), spec["stops"])
        if spec.get("special") == "relief":
            rgb = _shade_relief(arr, rgb)
        png = _to_png(rgb)
    out_path.write_bytes(png)
    return png


def manifest_fields(artifact: Artifact, world: str | None = None, magic: str = "") -> list[dict]:
    """Return UI field manifest entries with image URLs for an artifact."""
    node = artifact.meta.get("node")
    aid = artifact.id
    prefix = f"/api/world/{world}/artifact/{aid}" if world else ""
    out: list[dict] = []
    if node == "export":
        man_path = artifact.path / "layers.json"
        if not man_path.exists():
            return []
        man = json.loads(man_path.read_text())
        for layer in man.get("layers", []):
            lid = layer["id"]
            out.append({
                "id": lid, "name": layer.get("name", lid), "group": layer.get("group", "base"), "kind": "raster",
                "legend": layer.get("legend", {}), "description": layer.get("description", ""),
                "default": bool(layer.get("default", False)),
                "default_overlay": bool(layer.get("group") == "overlay" and lid in ("rivers",)),
                "image_url": f"{prefix}/{layer['image']}",
            })
        return out
    for spec in _catalog().get(node, []):
        d = dict(spec)
        d.pop("arr", None); d.pop("u", None); d.pop("v", None); d.pop("stops", None); d.pop("colors", None)
        d.pop("color", None); d.pop("special", None)
        d["image_url"] = f"{prefix}/mapfield/{spec['id']}.png"
        out.append(d)
    return out
