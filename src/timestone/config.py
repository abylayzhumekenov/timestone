"""World specs, tier presets and parameter merging."""
from __future__ import annotations

import re
import tomllib
from pathlib import Path
from typing import Any

# Tier presets: resolution of the canonical equirectangular grid.
# draft is for fast iteration / seed selection, standard for review, final for the kept world.
# Resolution presets are named by simulation grid size: LONxLAT (equirectangular, 2:1).
TIERS: dict[str, dict[str, int]] = {
    "192x96": {"nlon": 192, "nlat": 96},
    "384x192": {"nlon": 384, "nlat": 192},
    "768x384": {"nlon": 768, "nlat": 384},
    "1536x768": {"nlon": 1536, "nlat": 768},
    "3072x1536": {"nlon": 3072, "nlat": 1536},
}
# deprecated editorial aliases kept only for old world.toml files / commands
RESOLUTION_ALIASES = {"draft": "192x96", "standard": "384x192", "final": "768x384"}

# Fixed topological order of stage 1.
PIPELINE = ["system", "plates", "lithosphere", "climate_pre", "terrain", "climate", "hydrology", "biomes", "minerals", "export"]


class SpecError(ValueError):
    pass


def world_dir(root: Path, world: str) -> Path:
    return root / "worlds" / world


def load_spec(root: Path, world: str) -> dict[str, Any]:
    path = world_dir(root, world) / "world.toml"
    if not path.exists():
        raise SpecError(f"no world spec at {path}")
    with path.open("rb") as fh:
        spec = tomllib.load(fh)
    name = spec.get("name", world)
    if not isinstance(spec.get("seed"), int):
        raise SpecError("world.toml needs an integer `seed`")
    if name != world:
        raise SpecError(f"world name mismatch: folder {world!r}, spec name {name!r}")
    return spec


def canonical_resolution(name: object | None) -> str:
    if name is None:
        return "192x96"
    text = str(name).strip().lower().replace("×", "x")
    if text in RESOLUTION_ALIASES:
        return RESOLUTION_ALIASES[text]
    if text in TIERS:
        return text
    m = re.fullmatch(r"(\d+)x(\d+)", text)
    if m:
        lon, lat = int(m.group(1)), int(m.group(2))
        if lon % 2 or lat % 2:
            raise SpecError("resolution dimensions must be even")
        if not (16 <= lon <= 4096 and 8 <= lat <= 2048):
            raise SpecError("resolution out of supported range (16x8 .. 4096x2048)")
        return f"{lon}x{lat}"
    raise SpecError(f"unknown resolution {name!r}; expected LONxLAT such as 384x192")


def _grid_for(raw: object, spec: dict[str, Any]) -> tuple[str, dict[str, int]]:
    name = canonical_resolution(raw)
    if name in TIERS:
        grid = dict(TIERS[name])
    else:
        lon, lat = (int(v) for v in name.split("x"))
        grid = {"nlon": lon, "nlat": lat}
    override = spec.get("grid", {})
    for k, v in override.items():
        if k in grid:
            grid[k] = int(v)
    if grid["nlon"] % 2 or grid["nlat"] % 2:
        raise SpecError("grid dimensions must be even")
    return name, grid


def resolve_grid(spec: dict[str, Any], tier: str | None) -> tuple[str, dict[str, int]]:
    raw = tier if tier is not None else spec.get("resolution", spec.get("tier", "192x96"))
    return _grid_for(raw, spec)


# Per-stage grid overrides. A stage override sets that stage's grid and is inherited by every later
# pipeline stage unless a later stage overrides it again. `surface_resolution` (world.toml) and
# `surface_tier` (old lab candidates) are accepted as backward-compatible aliases for a climate_pre override.
def stage_override_map(spec: dict[str, Any]) -> dict[str, str]:
    raw: dict[str, str] = {}
    if spec.get("surface_resolution") is not None:
        raw["climate_pre"] = canonical_resolution(spec["surface_resolution"])
    for node, value in (spec.get("stage_grids") or {}).items():
        if node not in PIPELINE:
            raise SpecError(f"stage_grids: unknown stage {node!r}; expected one of {PIPELINE}")
        if value not in (None, "", "inherit"):
            raw[node] = canonical_resolution(value)
    return raw


def resolve_pipeline(spec: dict[str, Any], tier: str | None = None,
                     stage_overrides: dict[str, object] | None = None) -> dict[str, tuple[str, dict[str, int]]]:
    """Per-stage (resolution name, grid dims).

    `tier` forces every node to one resolution (CLI override / verification). Otherwise each stage
    inherits the previous stage's grid unless `stage_grids` (or `stage_overrides`) sets it explicitly.
    """
    if tier is not None:
        name, grid = _grid_for(tier, spec)
        return {node: (name, dict(grid)) for node in PIPELINE}
    base_raw = spec.get("resolution", spec.get("tier", "192x96"))
    cur_name, cur_grid = _grid_for(base_raw, spec)
    raw = stage_override_map(spec)
    for node, value in (stage_overrides or {}).items():
        if node not in PIPELINE:
            raise SpecError(f"stage grid override: unknown stage {node!r}; expected one of {PIPELINE}")
        if value in (None, "", "inherit"):
            raw.pop(node, None)
        else:
            raw[node] = canonical_resolution(value)
    out: dict[str, tuple[str, dict[str, int]]] = {}
    prev_node, prev_name, prev_grid = None, None, None
    for node in PIPELINE:
        if node in raw:
            cur_name, cur_grid = _grid_for(raw[node], spec)
        if prev_grid is not None and (cur_grid["nlon"] < prev_grid["nlon"] or cur_grid["nlat"] < prev_grid["nlat"]):
            raise SpecError(
                f"stage {node!r} grid {cur_name} cannot be coarser than previous stage {prev_node!r} "
                f"grid {prev_name}; keep stages equal or refine further (reset by clearing the override "
                f"or starting a new seed/branch from an earlier stage)"
            )
        out[node] = (cur_name, dict(cur_grid))
        prev_node, prev_name, prev_grid = node, cur_name, cur_grid
    return out


def node_overrides(spec: dict[str, Any], node: str) -> dict[str, Any]:
    return dict(spec.get("nodes", {}).get(node, {}))
