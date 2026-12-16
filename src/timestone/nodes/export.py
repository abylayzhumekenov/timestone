"""Node: export. Renders web-viewer layer rasters (supersampled relief/hillshade, vector-like river lines) and manifest."""
from __future__ import annotations

import io
import json

import numpy as np
from PIL import Image, ImageDraw

from .. import palette
from ..core import Ctx, Grid, regrid, register
from ..render import apply_shade, categories, cmap, hillshade, to_uint8

DEFAULTS = {
    "export_width": 1536,
    "hillshade_z_factor": 2.2,
}
_INTS = ("export_width",)
_FLOATS = ("hillshade_z_factor",)


def _encode_png(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(to_uint8(arr)).save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def _up(arr: np.ndarray, width: int) -> np.ndarray:
    h, w = arr.shape[:2]
    nh = max(2, int(round(h * width / w)))
    return np.asarray(Image.fromarray(to_uint8(arr)).resize((width, nh), Image.BILINEAR))


def _up_field(field: np.ndarray, H: int, W: int) -> np.ndarray:
    """Bilinear upsample of a float field to (H, W)."""
    im = Image.fromarray(np.asarray(field, dtype=np.float32), mode="F").resize((W, H), Image.BILINEAR)
    return np.asarray(im, dtype=np.float64)


def _up_mask(mask: np.ndarray, H: int, W: int) -> np.ndarray:
    im = Image.fromarray((np.asarray(mask, dtype=np.uint8) * 255), mode="L").resize((W, H), Image.NEAREST)
    return np.asarray(im) > 127


def _rgba(rgb: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    out = np.empty(rgb.shape[:2] + (4,), dtype=np.uint8)
    out[..., :3] = to_uint8(rgb)
    out[..., 3] = to_uint8(alpha)
    return out


def _rivers_overlay(W: int, H: int, river: np.ndarray, lake: np.ndarray, receiver2d: np.ndarray, grid) -> np.ndarray:
    """Draw lakes as discs and rivers as antialiased polylines along D8 receiver links at export resolution."""
    ss = 2
    Ws, Hs = W * ss, H * ss
    nlat, nlon = grid.nlat, grid.nlon
    img = Image.new("RGBA", (Ws, Hs), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    # lakes: soft discs around lake cells
    rcell_x, rcell_y = Ws / nlon, Hs / nlat
    for r, c in zip(*np.nonzero(lake)):
        x, y = (c + 0.5) * rcell_x, (r + 0.5) * rcell_y
        rad = 0.62 * min(rcell_x, rcell_y)
        d.ellipse([x - rad, y - rad, x + rad, y + rad], fill=(86, 160, 240, 200))
    # rivers: segments from each river cell to its downstream receiver cell
    rec = receiver2d
    base_w = max(2, int(round(Ws / 1536.0 * 2.2)))
    rows, cols = np.nonzero(river)
    for r, c in zip(rows, cols):
        r2 = int(rec[r, c] // nlon)
        c2 = int(rec[r, c] % nlon)
        if rec[r, c] < 0 or abs(r2 - r) > 1:
            continue
        if abs(c - c2) > 1:  # wrap-around seam
            continue
        x0, y0 = (c + 0.5) * rcell_x, (r + 0.5) * rcell_y
        x1, y1 = (c2 + 0.5) * rcell_x, (r2 + 0.5) * rcell_y
        d.line([(x0, y0), (x1, y1)], fill=(70, 140, 240, 225), width=base_w)
    img = img.resize((W, H), Image.LANCZOS)
    return np.asarray(img)


@register(
    "export",
    inputs=("lithosphere", "terrain", "climate", "hydrology", "biomes", "minerals"),
    gate=False,
    description="Render base/overlay layer rasters at export resolution (upsampled relief + hillshade, vector rivers) and the layer manifest.",
    defaults=DEFAULTS,
    ints=_INTS,
    floats=_FLOATS,
)
def run(ctx: Ctx, p: dict, inputs: dict, out_dir) -> tuple[dict, dict]:
    g = ctx.grid
    nlat, nlon = g.nlat, g.nlon
    width = int(p["export_width"])
    height = int(round(nlat * width / nlon))
    litho = inputs["lithosphere"]
    terrain = inputs["terrain"]
    clim = inputs["climate"]
    hydro = inputs["hydrology"]
    bio = inputs["biomes"]
    mine = inputs["minerals"]

    def to_ctx(a, art, nearest=False):
        return regrid(a, art.grid, g, nearest=nearest) if art.grid.spec() != g.spec() else a

    elev = to_ctx(terrain.array("elevation_km").astype(np.float64), terrain)
    biome = to_ctx(bio.array("biome"), bio, nearest=True).astype(np.int32)
    t_ann = to_ctx(clim.array("temperature_annual_c").astype(np.float64), clim)
    p_ann = to_ctx(clim.array("precip_annual_mm").astype(np.float64), clim)
    plate_id = to_ctx(litho.array("plate_id"), litho, nearest=True).astype(np.int32)
    bt = to_ctx(litho.array("boundary_type"), litho, nearest=True).astype(np.int32)
    enr = to_ctx(mine.array("timestone_enrichment").astype(np.float64), mine)
    # river polylines and lake discs are drawn from the hydrology grid's D8 network directly
    hgrid = hydro.grid
    river = hydro.array("river_mask").astype(bool)
    lake = hydro.array("lake_mask").astype(bool)
    rec = hydro.array("receiver").astype(np.int64)

    files: dict[str, str | bytes] = {}
    layers: list[dict] = []

    def add_layer(layer_id, name, group, arr, legend, default=False, description="", pre_upsampled=False):
        if not pre_upsampled:
            arr = _up(arr, width)
        files[f"layers/{layer_id}.png"] = _encode_png(arr)
        layers.append({"id": layer_id, "name": name, "group": group, "image": f"layers/{layer_id}.png", "default": default,
                       "description": description, "legend": legend})

    # ---- relief: upsample the DEM first, then colour + hillshade at export resolution (sharper coasts and shaded relief)
    elev_hi = _up_field(elev, height, width)
    hi_grid = Grid(nlon=width, nlat=height)
    shade_hi = hillshade(elev_hi, hi_grid, z_factor=p["hillshade_z_factor"])
    relief_hi = cmap(elev_hi, palette.ELEVATION)
    relief_hi = apply_shade(relief_hi, shade_hi, strength=0.55)
    add_layer("relief", "Relief & bathymetry", "base", relief_hi, {"type": "gradient", "label": "Elevation (km)", "stops": palette.ELEVATION}, default=True, pre_upsampled=True)

    # ---- biomes rendered at export resolution. First decide land vs ocean from the upsampled LAND mask
    # (so the coast is the 0.5 land-fraction contour = same coastline as relief, no bias from splitting the
    # land vote between several biome classes), then pick the biome class by argmax of its indicator mask.
    land_w = _up_field((biome != 0).astype(np.float32), height, width).astype(np.float32)
    is_ocean = land_w < 0.5
    best = np.zeros((height, width), dtype=np.float32)
    bidx = np.zeros((height, width), dtype=np.uint8)
    for c in range(1, len(palette.BIOME_COLORS)):
        m = (biome == c).astype(np.float32)
        if not m.any():
            continue
        up = _up_field(m, height, width).astype(np.float32)
        better = up > best
        best[better] = up[better]
        bidx[better] = c
    brgb = categories(bidx, palette.BIOME_COLORS)
    ocean_stops = [(-8.0, (8, 22, 44)), (-4.0, (18, 50, 88)), (-1.2, (36, 86, 128)), (-0.15, (72, 132, 168)), (0.0, (92, 150, 178))]
    ocean_rgb = cmap(np.minimum(elev_hi, 0.0), ocean_stops)
    brgb = np.where(is_ocean[..., None], ocean_rgb, brgb)
    brgb = apply_shade(brgb, shade_hi, strength=0.25, mask=(~is_ocean).astype(np.float64))
    add_layer("biomes", "Biomes", "base", brgb, {"type": "categorical", "items": [{"name": n, "color": palette.BIOME_COLORS[i]} for i, n in enumerate(palette.BIOME_NAMES) if i > 0]}, pre_upsampled=True)

    add_layer("temperature", "Temperature (annual mean)", "base", cmap(_up_field(t_ann, height, width), palette.TEMPERATURE), {"type": "gradient", "label": "deg C", "stops": palette.TEMPERATURE}, pre_upsampled=True)
    add_layer("precipitation", "Precipitation (annual)", "base", cmap(_up_field(p_ann, height, width), palette.PRECIPITATION), {"type": "gradient", "label": "mm / yr", "stops": palette.PRECIPITATION}, pre_upsampled=True)

    plate_rgb = categories(plate_id % len(palette.PLATES), palette.PLATES)
    plate_rgb = plate_rgb * (0.72 + 0.28 * (elev > 0)[..., None])
    plate_rgb[bt == 1] = (1.0, 0.92, 0.45)
    plate_rgb[bt == -1] = (0.35, 0.95, 1.0)
    add_layer("plates", "Tectonic plates", "base", plate_rgb, {"type": "categorical", "items": [{"name": f"Plate {i}", "color": c} for i, c in enumerate(palette.PLATES)]}, description="Plate territories; yellow = convergent, cyan = divergent boundary cells.")

    # ---- overlays (RGBA at export resolution)
    riv_img = _rivers_overlay(width, height, river, lake, rec, hgrid)
    add_layer("rivers", "Rivers & lakes", "overlay", riv_img, {"type": "categorical", "items": [{"name": "River", "color": (70, 140, 240)}, {"name": "Lake", "color": (86, 160, 240)}]}, pre_upsampled=True)

    logv = np.log10(np.maximum(enr, 1e-3))
    trgb = cmap(np.clip(logv, 0.0, 3.2), palette.TIMESTONE)
    alpha = np.clip((logv - 0.35) / 1.5, 0.0, 0.88) * np.clip((enr - 1.0) / 1.0, 0.0, 1.0)
    add_layer("timestone", "Timestone enrichment", "overlay", _rgba(trgb, alpha), {"type": "gradient", "label": "log10 enrichment over background", "stops": palette.TIMESTONE}, description="Bedrock + placer timestone concentration (background = 1x).")

    ov = np.zeros((nlat, nlon, 4), dtype=np.uint8)
    ov[bt == 1] = (255, 214, 70, 235)
    ov[bt == -1] = (70, 220, 255, 235)
    add_layer("boundaries", "Plate boundaries", "overlay", ov, {"type": "categorical", "items": [{"name": "Convergent", "color": (255, 214, 70)}, {"name": "Divergent", "color": (70, 220, 255)}]})

    # Extra climate-product layers (ocean currents, surface winds, SST anomaly): rendered from the
    # climate artifact's own fields so the final viewer/export exposes them like any other layer.
    try:
        from .. import fields as _fields
        clim_art = inputs["climate"]
        clim_fields = {f["id"]: f for f in _fields.manifest_fields(clim_art)}
        for fid, lid, name, group in (
            ("ocean_currents", "ocean_currents", "Ocean currents", "overlay"),
            ("winds", "winds", "Surface winds", "overlay"),
            ("sst_anomaly_c", "sst_anomaly", "SST anomaly", "base"),
        ):
            meta_f = clim_fields.get(fid)
            if meta_f is None:
                continue
            files[f"layers/{lid}.png"] = _fields.render_field_png(clim_art, fid)
            layers.append({"id": lid, "name": name, "group": group, "image": f"layers/{lid}.png", "default": False,
                           "description": meta_f.get("description", ""), "legend": meta_f.get("legend", {})})
    except Exception:
        pass

    manifest = {
        "world": ctx.world, "tier": ctx.tier, "grid": g.spec(), "width": width, "height": height,
        "bounds": {"south": -90.0, "west": -180.0, "north": 90.0, "east": 180.0}, "layers": layers,
    }
    files["layers.json"] = json.dumps(manifest, indent=1, sort_keys=True)
    meta = {"metrics": {"layers": len(layers), "export_width": width, "export_height": height}}
    return {}, meta, files
