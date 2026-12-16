"""Raster rendering helpers: colormaps, hillshade, PNG I/O, tiny diagnostic charts."""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .core import Grid


def cmap(values: np.ndarray, stops: Sequence[tuple[float, tuple[int, int, int]]]) -> np.ndarray:
    """Interpolate RGB (float 0..1) through (data_value, (r,g,b)) stops."""
    v = np.asarray(values, dtype=np.float64)
    xs = np.array([s[0] for s in stops], dtype=np.float64)
    cols = np.array([s[1] for s in stops], dtype=np.float64) / 255.0
    out = np.empty(v.shape + (3,), dtype=np.float64)
    for c in range(3):
        out[..., c] = np.interp(v, xs, cols[:, c])
    return out


def cmap_norm(values: np.ndarray, stops: Sequence[tuple[float, tuple[int, int, int]]], vmin: float, vmax: float) -> np.ndarray:
    """Interpolate RGB using stops already expressed in 0..1 normalised space."""
    v = np.clip((np.asarray(values, dtype=np.float64) - vmin) / (vmax - vmin), 0.0, 1.0)
    return cmap(v, stops)


def categories(values: np.ndarray, colors: Sequence[tuple[int, int, int]]) -> np.ndarray:
    idx = np.clip(np.asarray(values).astype(int), 0, len(colors) - 1)
    pal = np.array(colors, dtype=np.float64) / 255.0
    return pal[idx]


def hillshade(elev_km: np.ndarray, grid: Grid, azimuth: float = 315.0, altitude: float = 42.0, z_factor: float = 2.2) -> np.ndarray:
    """Standard hillshade from a DEM in km. Returns 0..1 (0 = full shadow)."""
    h = np.asarray(elev_km, dtype=np.float64) * 1000.0 * z_factor
    # east-west gradient (periodic in longitude), cell width varies with latitude
    east = (np.roll(h, -1, axis=1) - np.roll(h, 1, axis=1)) / 2.0
    dx_m = np.maximum(grid.dx_km * 1000.0, 1.0)
    dhdx = east / dx_m[:, None]
    # north-south gradient (row 0 = north), one-sided at the poles
    south = np.gradient(h, axis=0)
    dhdy_north = -south / (grid.dy_km * 1000.0)
    nx, ny, nz = -dhdx, -dhdy_north, np.ones_like(h)
    norm = np.sqrt(nx * nx + ny * ny + nz * nz)
    nx, ny, nz = nx / norm, ny / norm, nz / norm
    az = np.deg2rad(azimuth)
    alt = np.deg2rad(altitude)
    lx, ly, lz = np.sin(az) * np.cos(alt), np.cos(az) * np.cos(alt), np.sin(alt)
    shade = np.clip(nx * lx + ny * ly + nz * lz, 0.0, 1.0)
    return shade


def apply_shade(rgb: np.ndarray, shade: np.ndarray, strength: float = 0.55, mask: np.ndarray | None = None) -> np.ndarray:
    """Multiply RGB by a hillshade-derived light factor."""
    factor = (1.0 - strength) + strength * (0.25 + 1.05 * shade)
    if mask is not None:
        m = np.asarray(mask, dtype=np.float64)
        factor = 1.0 + (factor - 1.0) * m
    return np.clip(rgb * factor[..., None], 0.0, 1.0)


def to_uint8(rgb: np.ndarray) -> np.ndarray:
    a = np.asarray(rgb)
    if a.dtype == np.uint8:
        return a
    return (np.clip(a, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


def write_png(path: Path, rgb: np.ndarray) -> None:
    """Write (H,W,3) or (H,W,4) RGB/RGBA float (0..1) or uint8 as PNG."""
    arr = to_uint8(np.asarray(rgb))
    if arr.ndim != 3 or arr.shape[2] not in (3, 4):
        raise ValueError(f"expected HxWx3 or HxWx4 image, got {arr.shape}")
    mode = "RGBA" if arr.shape[2] == 4 else "RGB"
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr, mode=mode).save(path, optimize=True)


def read_png(path: Path) -> Image.Image:
    return Image.open(path).convert("RGBA")


def upscale_rgb(rgb: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    """Bilinear upsample of a float RGB(A) image to (out_h, out_w)."""
    arr = to_uint8(np.asarray(rgb))
    img = Image.fromarray(arr).resize((out_w, out_h), Image.BILINEAR)
    return np.asarray(img).astype(np.float64) / 255.0


def region_mean(field: np.ndarray, factor: int) -> np.ndarray:
    """Block-average a (H,W[,C]) field by an integer factor (for previews)."""
    if factor <= 1:
        return np.asarray(field)
    a = np.asarray(field, dtype=np.float64)
    h, w = a.shape[:2]
    th, tw = h // factor * factor, w // factor * factor
    a = a[:th, :tw]
    if a.ndim == 2:
        return a.reshape(th // factor, factor, tw // factor, factor).mean(axis=(1, 3))
    return a.reshape(th // factor, factor, tw // factor, factor, -1).mean(axis=(1, 3))


def preview_downsample(field: np.ndarray, grid: Grid, target_width: int = 720) -> np.ndarray:
    """Downsample a field to roughly target_width for review previews (area-ish via block mean / PIL)."""
    h, w = field.shape[:2]
    if w <= target_width:
        return np.asarray(field, dtype=np.float64) if field.dtype != object else field
    new_h = max(2, int(round(h * target_width / w)))
    a = np.asarray(field, dtype=np.float64)
    if a.ndim == 2:
        img = Image.fromarray(a.astype(np.float32), mode="F").resize((target_width, new_h), Image.BILINEAR)
    else:
        img = Image.fromarray(a.astype(np.float32), mode="F").resize((target_width, new_h), Image.BILINEAR)
    return np.asarray(img, dtype=np.float64)


def _font(size: int = 12) -> ImageFont.ImageFont:
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # older Pillow
        return ImageFont.load_default()


def line_chart(
    path: Path,
    x: np.ndarray,
    series: Sequence[tuple[str, np.ndarray, tuple[int, int, int]]],
    title: str,
    xlabel: str = "",
    ylabel: str = "",
    width: int = 640,
    height: int = 320,
) -> None:
    """Minimal line chart (Pillow only)."""
    img = Image.new("RGB", (width, height), (18, 22, 28))
    d = ImageDraw.Draw(img)
    f = _font(12)
    ft = _font(14)
    left, right, top, bottom = 56, 16, 34, 38
    pw, ph = width - left - right, height - top - bottom
    d.text((left, 8), title, fill=(230, 234, 240), font=ft)
    x = np.asarray(x, dtype=np.float64)
    chunks = []
    for s in series:
        arr = np.asarray(s[1], dtype=np.float64)
        chunks.append(arr[np.isfinite(arr)].ravel())
    all_y = np.concatenate(chunks) if chunks else np.array([0.0, 1.0])
    if all_y.size == 0:
        all_y = np.array([0.0, 1.0])
    ymin, ymax = float(all_y.min()), float(all_y.max())
    if ymax - ymin < 1e-12:
        ymax = ymin + 1.0
    pad = (ymax - ymin) * 0.08
    ymin, ymax = ymin - pad, ymax + pad
    x0, x1 = float(x.min()), float(x.max())
    if x1 - x0 < 1e-12:
        x1 = x0 + 1.0
    # grid + ticks
    for i in range(5):
        gy = top + ph * i / 4
        d.line([(left, gy), (left + pw, gy)], fill=(38, 44, 54), width=1)
        val = ymax - (ymax - ymin) * i / 4
        d.text((4, gy - 7), f"{val:.3g}", fill=(140, 150, 160), font=f)
    for i in range(5):
        gx = left + pw * i / 4
        d.line([(gx, top), (gx, top + ph)], fill=(38, 44, 54), width=1)
        val = x0 + (x1 - x0) * i / 4
        d.text((gx - 12, top + ph + 6), f"{val:.3g}", fill=(140, 150, 160), font=f)
    if xlabel:
        d.text((left + pw - 70, height - 18), xlabel, fill=(140, 150, 160), font=f)
    if ylabel:
        d.text((4, top - 16), ylabel, fill=(140, 150, 160), font=f)
    for (label, ys, col) in series:
        ys = np.asarray(ys, dtype=np.float64)
        pts = []
        for xi, yi in zip(x, ys):
            if not np.isfinite(yi):
                continue
            px = left + pw * (float(xi) - x0) / (x1 - x0)
            py = top + ph * (1.0 - (float(yi) - ymin) / (ymax - ymin))
            pts.append((px, py))
        if len(pts) >= 2:
            d.line(pts, fill=tuple(int(c) for c in col), width=2)
    # legend
    lx = left + 8
    for (label, ys, col) in series:
        d.line([(lx, top + 10), (lx + 16, top + 10)], fill=tuple(int(c) for c in col), width=3)
        d.text((lx + 20, top + 3), label, fill=(210, 216, 224), font=f)
        lx += 30 + int(d.textlength(label, font=f))
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)


def contact_sheet(path: Path, items: Sequence[tuple[str, np.ndarray]], cols: int = 3, thumb_w: int = 420, pad: int = 10) -> None:
    """Tile RGB preview images with captions into one sheet."""
    if not items:
        return
    imgs = []
    for label, rgb in items:
        im = Image.fromarray(to_uint8(rgb), mode="RGB")
        th = max(1, int(round(im.height * thumb_w / im.width)))
        im = im.resize((thumb_w, th), Image.BILINEAR)
        imgs.append((label, im))
    th = max(im.height for _, im in imgs)
    rows = int(np.ceil(len(imgs) / cols))
    f = _font(12)
    W = cols * thumb_w + (cols + 1) * pad
    H = rows * (th + 26 + pad) + pad
    sheet = Image.new("RGB", (W, H), (16, 18, 22))
    d = ImageDraw.Draw(sheet)
    for i, (label, im) in enumerate(imgs):
        r, c = divmod(i, cols)
        x = pad + c * (thumb_w + pad)
        y = pad + r * (th + 26 + pad)
        sheet.paste(im, (x, y))
        d.text((x + 2, y + th + 4), label, fill=(220, 224, 230), font=f)
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path, optimize=True)


def hex_to_rgb(h: str) -> tuple[int, int, int]:
    h = h.lstrip("#")
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


# stops in 0..1 normalised space for log-scaled layers
def build_normalized_stops(values: np.ndarray, colors: np.ndarray) -> list[tuple[float, np.ndarray]]:
    xs = np.linspace(0.0, 1.0, len(colors))
    return [(float(x), np.asarray(c, dtype=np.float64)) for x, c in zip(xs, colors)]


__all__ = [
    "cmap", "cmap_norm", "categories", "hillshade", "apply_shade", "to_uint8", "write_png",
    "read_png", "upscale_rgb", "region_mean", "preview_downsample", "line_chart", "contact_sheet", "hex_to_rgb",
]
