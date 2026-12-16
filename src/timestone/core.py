"""Core plumbing: hashing, seeds, grid, artifacts, the node DAG, cache and approval ledger."""
from __future__ import annotations

import hashlib
import json
import math
import platform
import shutil
import tempfile
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from functools import cached_property
from pathlib import Path
from typing import Any, Callable

import numpy as np

R_EARTH_KM = 6371.0088

# ----------------------------------------------------------------------------- hashing / seeds


def _json_default(obj: Any) -> Any:
    if isinstance(obj, (np.floating, float)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"not JSON-serialisable: {type(obj)!r}")


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, default=_json_default)


def hash_obj(obj: Any, size: int = 16) -> str:
    return hashlib.blake2b(canonical_json(obj).encode("utf-8"), digest_size=size).hexdigest()


def subseed(root_seed: int, *path: object) -> int:
    """Derive an independent 64-bit seed from the root seed and a node/substep path."""
    msg = f"{int(root_seed)}|" + "/".join(str(p) for p in path)
    return int.from_bytes(hashlib.blake2b(msg.encode("utf-8"), digest_size=8).digest(), "little")


def make_rng(root_seed: int, *path: object) -> np.random.Generator:
    return np.random.Generator(np.random.PCG64(subseed(root_seed, *path)))


# ----------------------------------------------------------------------------- grid


@dataclass(frozen=True)
class Grid:
    """Equirectangular grid. Global grids cover lon [-180,180], lat [-90,90] with row 0 northernmost.
    Regional windows set west/north/span_lon/span_lat and are non-periodic in longitude."""

    nlon: int
    nlat: int
    west: float = -180.0
    north: float = 90.0
    span_lon: float = 360.0
    span_lat: float = 180.0

    @property
    def shape(self) -> tuple[int, int]:
        return (self.nlat, self.nlon)

    @property
    def is_global(self) -> bool:
        return abs(self.west + 180.0) < 1e-9 and abs(self.north - 90.0) < 1e-9 and abs(self.span_lon - 360.0) < 1e-9 and abs(self.span_lat - 180.0) < 1e-9

    @property
    def periodic_lon(self) -> bool:
        return abs(self.span_lon - 360.0) < 1e-9

    def spec(self) -> dict[str, Any]:
        if self.is_global:
            return {"nlon": self.nlon, "nlat": self.nlat}
        return {"nlon": self.nlon, "nlat": self.nlat, "west": round(self.west, 6), "north": round(self.north, 6),
                "span_lon": round(self.span_lon, 6), "span_lat": round(self.span_lat, 6)}

    @cached_property
    def dlon(self) -> float:
        return self.span_lon / self.nlon

    @cached_property
    def dlat(self) -> float:
        return self.span_lat / self.nlat

    @cached_property
    def lat_deg(self) -> np.ndarray:
        return self.north - (np.arange(self.nlat) + 0.5) * self.dlat

    @cached_property
    def lon_deg(self) -> np.ndarray:
        return self.west + (np.arange(self.nlon) + 0.5) * self.dlon

    @cached_property
    def lat2d(self) -> np.ndarray:
        return np.broadcast_to(self.lat_deg[:, None], self.shape).copy()

    @cached_property
    def lon2d(self) -> np.ndarray:
        return np.broadcast_to(self.lon_deg[None, :], self.shape).copy()

    @cached_property
    def lat_r(self) -> np.ndarray:
        return np.deg2rad(self.lat2d)

    @cached_property
    def lon_r(self) -> np.ndarray:
        return np.deg2rad(self.lon2d)

    @cached_property
    def cell_area_km2(self) -> np.ndarray:
        """Area of each cell in km^2 (exact on the sphere)."""
        top = self.north - np.arange(self.nlat) * self.dlat
        bot = top - self.dlat
        band = (R_EARTH_KM**2) * np.deg2rad(self.dlon) * (np.sin(np.deg2rad(top)) - np.sin(np.deg2rad(bot)))
        return np.repeat(band[:, None], self.nlon, axis=1)

    @cached_property
    def area_weights(self) -> np.ndarray:
        a = self.cell_area_km2
        return a / a.sum()

    @cached_property
    def dx_km(self) -> np.ndarray:
        """East-west cell width at each row."""
        return R_EARTH_KM * np.cos(np.deg2rad(self.lat_deg)) * np.deg2rad(self.dlon)

    @cached_property
    def dy_km(self) -> float:
        return R_EARTH_KM * np.deg2rad(self.dlat)

    @cached_property
    def xyz(self) -> np.ndarray:
        cl = np.cos(self.lat_r)
        return np.stack([cl * np.cos(self.lon_r), cl * np.sin(self.lon_r), np.sin(self.lat_r)], axis=-1)

    @classmethod
    def from_spec(cls, spec: dict[str, Any]) -> "Grid":
        return cls(
            nlon=int(spec["nlon"]), nlat=int(spec["nlat"]),
            west=float(spec.get("west", -180.0)), north=float(spec.get("north", 90.0)),
            span_lon=float(spec.get("span_lon", 360.0)), span_lat=float(spec.get("span_lat", 180.0)),
        )

    def weighted_fraction(self, mask: np.ndarray) -> float:
        return float((np.asarray(mask, dtype=np.float64) * self.area_weights).sum())


def _regrid2(a: np.ndarray, src: "Grid", dst: "Grid", nearest: bool) -> np.ndarray:
    """Resample a 2-D field from src to dst using true lat/lon coordinates. Longitude wraps only for
    global sources; regional sources clamp at their edges."""
    a = np.asarray(a)
    src_lat = src.north - (np.arange(src.nlat) + 0.5) * src.dlat
    src_lon = src.west + (np.arange(src.nlon) + 0.5) * src.dlon
    dst_lat, dst_lon = dst.lat_deg, dst.lon_deg
    rf = (src.north - dst_lat) / src.dlat - 0.5
    cf = (dst_lon - src.west) / src.dlon - 0.5
    if nearest:
        r = np.clip(np.floor((src.north - dst_lat) / src.dlat).astype(int), 0, src.nlat - 1)
        if src.periodic_lon:
            c = np.floor((dst_lon - src.west) / src.dlon).astype(int) % src.nlon
        else:
            c = np.clip(np.floor((dst_lon - src.west) / src.dlon).astype(int), 0, src.nlon - 1)
        return a[np.ix_(r, c)]
    rf = np.clip(rf, 0.0, src.nlat - 1.0)
    r0 = np.floor(rf).astype(int); wr = rf - r0
    r0i = np.clip(r0, 0, src.nlat - 1); r1i = np.clip(r0 + 1, 0, src.nlat - 1)
    if src.periodic_lon:
        c0 = np.floor(cf).astype(int); wc = cf - c0
        c0i = c0 % src.nlon; c1i = (c0 + 1) % src.nlon
    else:
        cf = np.clip(cf, 0.0, src.nlon - 1.0)
        c0 = np.floor(cf).astype(int); wc = cf - c0
        c0i = np.clip(c0, 0, src.nlon - 1); c1i = np.clip(c0 + 1, 0, src.nlon - 1)
    a00 = a[np.ix_(r0i, c0i)]; a01 = a[np.ix_(r0i, c1i)]
    a10 = a[np.ix_(r1i, c0i)]; a11 = a[np.ix_(r1i, c1i)]
    out = (a00 * (1 - wr)[:, None] * (1 - wc)[None, :] + a01 * (1 - wr)[:, None] * wc[None, :]
           + a10 * wr[:, None] * (1 - wc)[None, :] + a11 * wr[:, None] * wc[None, :])
    return out.astype(a.dtype, copy=False)


def regrid(a: np.ndarray, src: "Grid", dst: "Grid", nearest: bool = False) -> np.ndarray:
    """Resample a (lat,lon) or (...,lat,lon) field from src grid to dst grid (bilinear by default,
    longitude periodic only when the source grid is global)."""
    a = np.asarray(a)
    if src.spec() == dst.spec():
        return a
    if a.ndim == 2:
        return _regrid2(a, src, dst, nearest)
    lead = a.shape[:-2]
    flat = a.reshape(-1, *a.shape[-2:])
    out = np.stack([_regrid2(x, src, dst, nearest) for x in flat])
    return out.reshape(lead + dst.shape)


# ----------------------------------------------------------------------------- artifacts / DAG


@dataclass
class Artifact:
    id: str
    path: Path
    meta: dict[str, Any]

    def load(self) -> dict[str, np.ndarray]:
        with np.load(self.path / "data.npz", allow_pickle=False) as z:
            return {k: z[k] for k in z.files}

    def array(self, name: str) -> np.ndarray:
        """Load a single array lazily (npz members are not read until accessed)."""
        with np.load(self.path / "data.npz", allow_pickle=False) as z:
            return z[name]

    def arrays(self, names) -> dict[str, np.ndarray]:
        """Load only the requested arrays from the artifact."""
        with np.load(self.path / "data.npz", allow_pickle=False) as z:
            return {k: z[k] for k in names}

    @property
    def grid(self) -> Grid:
        return Grid.from_spec(self.meta["grid"])

    @property
    def metrics(self) -> dict[str, Any]:
        return dict(self.meta.get("metrics", {}))


@dataclass
class Node:
    name: str
    inputs: tuple[str, ...]
    gate: bool
    description: str
    fn: Callable[..., Any]
    defaults: dict[str, Any] = field(default_factory=dict)
    ints: tuple[str, ...] = ()
    floats: tuple[str, ...] = ()
    bools: tuple[str, ...] = ()
    strs: tuple[str, ...] = ()

    def resolve_params(self, overrides: dict[str, Any]) -> dict[str, Any]:
        unknown = set(overrides) - set(self.defaults)
        if unknown:
            raise ValueError(f"unknown parameters for node {self.name!r}: {sorted(unknown)}")
        params = dict(self.defaults)
        for k, v in overrides.items():
            d = self.defaults[k]
            if k in self.ints:
                v = int(v)
            elif k in self.floats:
                v = float(v)
            elif k in self.bools:
                v = bool(v)
            elif k in self.strs:
                v = str(v)
            elif isinstance(d, float) and isinstance(v, int):
                v = float(v)
            elif isinstance(d, int) and isinstance(v, bool):
                v = int(v)
            params[k] = v
        return params


REGISTRY: dict[str, Node] = {}


def register(
    name: str,
    inputs: tuple[str, ...] = (),
    gate: bool = False,
    description: str = "",
    **kind: Any,
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Decorator registering a node function. Extra kwargs: defaults, ints, floats, bools, strs."""

    def deco(fn: Callable[..., Any]) -> Callable[..., Any]:
        # allow @register(...) on a function that carries defaults as attributes set below
        defaults = kind.pop("defaults", None) or getattr(fn, "DEFAULTS", {})
        REGISTRY[name] = Node(
            name=name,
            inputs=tuple(inputs),
            gate=gate,
            description=description or (fn.__doc__ or "").strip().splitlines()[0],
            fn=fn,
            defaults=dict(defaults),
            **kind,
        )
        return fn

    return deco


# ----------------------------------------------------------------------------- versions


# Shared simulation modules that belong to a node's physics fingerprint. Presentation/review code
# (render.py, review.py) is deliberately excluded so cosmetic changes never invalidate artifacts.
_NODE_SHARED = {
    "system": [],
    "plates": ["noise.py"],
    "lithosphere": ["flow.py"],
    "terrain": ["flow.py"],
    "climate": [],
    "climate_pre": ["nodes/climate.py"],
    "hydrology": ["flow.py"],
    "biomes": ["palette.py"],
    "minerals": ["noise.py"],
    "export": ["palette.py", "render.py", "fields.py"],
}
_REVIEW_SHARED = ["render.py", "palette.py"]


def _fingerprint(tag: str, files: list[Path], pkg: Path) -> str:
    h = hashlib.blake2b(digest_size=16)
    h.update(tag.encode())
    for f in files:
        h.update(f.relative_to(pkg).as_posix().encode())
        h.update(b"\0")
        h.update(f.read_bytes())
        h.update(b"\0")
    return h.hexdigest()


def node_code_version(node_name: str) -> str:
    """Physics fingerprint of one node: its module plus the shared simulation modules it uses."""
    pkg = Path(__file__).parent
    files = [pkg / "nodes" / f"{node_name}.py"] + [pkg / f for f in _NODE_SHARED.get(node_name, [])]
    return _fingerprint("timestone-node-v2|", files, pkg)


def review_code_version() -> str:
    """Fingerprint of review/presentation rendering only."""
    pkg = Path(__file__).parent
    files = [pkg / "review.py"] + [pkg / f for f in _REVIEW_SHARED]
    return _fingerprint("timestone-review-v2|", files, pkg)


def code_version() -> str:
    """Whole-pipeline code fingerprint (display/diagnostics only; per-node keys use node_code_version)."""
    pkg = Path(__file__).parent
    files = sorted((pkg / "nodes").glob("*.py")) + [pkg / f for f in ("core.py", "config.py", "palette.py", "render.py", "review.py", "flow.py", "noise.py")]
    return _fingerprint("timestone-pipeline|", files, pkg)


def dependency_versions() -> dict[str, str]:
    import PIL
    import scipy

    return {
        "python": f"{platform.python_version()}",
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "pillow": PIL.__version__,
    }


# ----------------------------------------------------------------------------- runtime context


@dataclass
class Ctx:
    root: Path
    world: str
    grid: Grid
    tier: str
    root_seed: int
    code: str
    deps: dict[str, str]

    def rng(self, *path: object) -> np.random.Generator:
        return make_rng(self.root_seed, *path)

    @property
    def store(self) -> Path:
        return self.root / "store"

    @property
    def out(self) -> Path:
        return self.root / "out" / self.world

    @property
    def shape(self) -> tuple[int, int]:
        return self.grid.shape


class InputNotReady(RuntimeError):
    def __init__(self, node: str, dep: str, reason: str):
        super().__init__(f"{node}: input {dep} not ready ({reason})")
        self.node = node
        self.dep = dep
        self.reason = reason


class UnknownNode(KeyError):
    pass


# ----------------------------------------------------------------------------- ledger / runs


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _append_jsonl(path: Path, obj: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(obj, sort_keys=True) + "\n")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return out


def runs_path(root: Path, world: str) -> Path:
    return root / "worlds" / world / "runs.jsonl"


def ledger_path(root: Path, world: str) -> Path:
    return root / "worlds" / world / "ledger.jsonl"


def artifact_from_id(root: Path, aid: str) -> Artifact:
    path = root / "store" / aid
    meta_path = path / "meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"artifact {aid} not found in store")
    meta = json.loads(meta_path.read_text())
    return Artifact(id=aid, path=path, meta=meta)


def latest_run(root: Path, world: str, node: str, grid: dict[str, int] | None = None) -> Artifact | None:
    """Most recent existing artifact built for (world, node), optionally restricted to a grid."""
    for rec in reversed(_read_jsonl(runs_path(root, world))):
        if rec.get("node") != node:
            continue
        if grid is not None and rec.get("grid") != grid:
            continue
        p = root / "store" / rec["artifact"]
        if (p / "meta.json").exists():
            return artifact_from_id(root, rec["artifact"])
    return None


def latest_decision(root: Path, world: str, node: str) -> dict[str, Any] | None:
    for rec in reversed(_read_jsonl(ledger_path(root, world))):
        if rec.get("node") == node:
            return rec
    return None


def latest_approved(root: Path, world: str, node: str, grid: dict[str, int] | None = None) -> Artifact | None:
    """Latest approved artifact for (node, grid) that has not been rejected afterwards."""
    rejected: set[str] = set()
    for rec in reversed(_read_jsonl(ledger_path(root, world))):
        if rec.get("node") != node:
            continue
        if grid is not None and rec.get("grid") != grid:
            continue
        aid = rec.get("artifact")
        decision = rec.get("decision")
        if decision == "rejected":
            rejected.add(aid)
            continue
        if decision == "approved" and aid not in rejected:
            p = root / "store" / aid
            if (p / "meta.json").exists():
                return artifact_from_id(root, aid)
    return None


def approval_state(root: Path, world: str, art: Artifact) -> str:
    """Return 'approved', 'rejected' or 'unreviewed' for a specific artifact."""
    state = "unreviewed"
    for rec in _read_jsonl(ledger_path(root, world)):
        if rec.get("artifact") == art.id and rec.get("node") == art.meta.get("node"):
            state = "approved" if rec.get("decision") == "approved" else "rejected"
    return state


# ----------------------------------------------------------------------------- building


def _merge_meta(spec: dict[str, Any], node: Node) -> dict[str, Any]:
    return node.resolve_params(dict(spec.get("nodes", {}).get(node.name, {})))


def resolve_inputs(
    root: Path,
    world: str,
    node: Node,
    grid_spec: dict[str, int],
    use_draft: bool = False,
    dep_grids: dict[str, dict[str, int]] | None = None,
) -> dict[str, Artifact]:
    inputs: dict[str, Artifact] = {}
    for dep in node.inputs:
        dep_node = REGISTRY[dep]
        dgrid = (dep_grids or {}).get(dep, grid_spec)
        if use_draft or not dep_node.gate:
            art = latest_run(root, world, dep, dgrid)
            if art is None:
                raise InputNotReady(node.name, dep, "no build for this resolution yet")
        else:
            art = latest_approved(root, world, dep, dgrid)
            if art is None:
                drafted = latest_run(root, world, dep, dgrid)
                if drafted is not None:
                    raise InputNotReady(node.name, dep, f"artifact {drafted.id} awaits review")
                raise InputNotReady(node.name, dep, "not built yet")
        inputs[dep] = art
    return inputs


def build_key(
    node: Node,
    params: dict[str, Any],
    inputs: dict[str, Artifact],
    ctx: Ctx,
) -> dict[str, Any]:
    return {
        "node": node.name,
        "params": params,
        "inputs": {k: v.id for k, v in sorted(inputs.items())},
        "grid": ctx.grid.spec(),
        "root_seed": ctx.root_seed,
        "code": ctx.code,
        "deps": ctx.deps,
    }


def _write_artifact(
    root: Path,
    aid: str,
    arrays: dict[str, np.ndarray],
    meta: dict[str, Any],
    files: dict[str, str | bytes] | None = None,
) -> Artifact:
    store = root / "store"
    store.mkdir(parents=True, exist_ok=True)
    path = store / aid
    tmp = Path(tempfile.mkdtemp(prefix=f".{aid}-", dir=store))
    clean: dict[str, np.ndarray] = {}
    for k, v in arrays.items():
        a = np.asarray(v)
        if a.dtype == object or a.dtype.kind == "U":
            raise TypeError(f"artifact array {k!r} has unsupported dtype {a.dtype}")
        clean[k] = a
    np.savez(tmp / "data.npz", **clean)
    (tmp / "meta.json").write_text(json.dumps(meta, indent=1, sort_keys=True, default=_json_default))
    for rel, content in (files or {}).items():
        target = tmp / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, bytes):
            target.write_bytes(content)
        else:
            target.write_text(content, encoding="utf-8")
    if path.exists():
        shutil.rmtree(path)
    tmp.rename(path)
    return Artifact(id=aid, path=path, meta=meta)


def build_node(
    root: Path,
    world: str,
    spec: dict[str, Any],
    node_name: str,
    tier_name: str,
    grid_dims: dict[str, int],
    use_draft: bool = False,
    force: bool = False,
    log: Callable[[str], None] | None = None,
    dep_grids: dict[str, dict[str, int]] | None = None,
) -> tuple[Artifact, bool]:
    """Build a single node (resolving its inputs). Returns (artifact, cache_hit)."""
    from . import review

    node = REGISTRY[node_name]
    grid = Grid.from_spec(grid_dims)
    ctx = Ctx(
        root=root,
        world=world,
        grid=grid,
        tier=tier_name,
        root_seed=int(spec["seed"]),
        code=node_code_version(node_name),
        deps=dependency_versions(),
    )
    params = _merge_meta(spec, node)
    inputs = resolve_inputs(root, world, node, grid_dims, use_draft=use_draft, dep_grids=dep_grids)
    key = build_key(node, params, inputs, ctx)
    aid = hash_obj(key)
    art_path = root / "store" / aid
    if art_path.exists() and not force:
        art = artifact_from_id(root, aid)
        # presentation-only changes re-render the review bundle without recomputing physics
        rcode = review_code_version()
        if art.meta.get("review_code") != rcode:
            try:
                review.render_review(art, grid, params, art.path / "review")
                art.meta["review_code"] = rcode
                (art.path / "meta.json").write_text(json.dumps(art.meta, indent=1, sort_keys=True, default=_json_default))
            except Exception:
                pass
        _append_run(root, world, node_name, art, ctx, cache_hit=True)
        return art, True

    t0 = time.time()
    out_dir = Path(tempfile.mkdtemp(prefix=f"ts-{world}-{node_name}-"))
    try:
        result = node.fn(ctx, params, inputs, out_dir)
        if isinstance(result, tuple) and len(result) == 3:
            arrays, node_meta, files = result
        else:
            arrays, node_meta = result
            files = {}
        elapsed = time.time() - t0
        meta: dict[str, Any] = {
            "node": node_name,
            "world": world,
            "tier": tier_name,
            "grid": grid_dims,
            "root_seed": ctx.root_seed,
            "params": params,
            "inputs": {k: v.id for k, v in sorted(inputs.items())},
            "key": key,
            "code": ctx.code,
            "review_code": review_code_version(),
            "deps": ctx.deps,
            "elapsed_s": round(elapsed, 3),
            "arrays": {k: {"shape": list(np.asarray(v).shape), "dtype": str(np.asarray(v).dtype)} for k, v in arrays.items()},
        }
        meta.update(node_meta or {})
        art = _write_artifact(root, aid, arrays, meta, files)
        try:
            review.render_review(art, grid, params, art.path / "review")
        except Exception as exc:  # review rendering must never lose a good artifact
            (art.path / "review").mkdir(exist_ok=True)
            (art.path / "review" / "report.md").write_text(f"# Review render failed\n\n```\n{exc!r}\n```\n")
        _append_run(root, world, node_name, art, ctx, cache_hit=False, elapsed=elapsed)
        if log:
            log(f"built {node_name} -> {aid} ({elapsed:.1f}s)")
        return art, False
    finally:
        shutil.rmtree(out_dir, ignore_errors=True)


def _append_run(
    root: Path,
    world: str,
    node_name: str,
    art: Artifact,
    ctx: Ctx,
    cache_hit: bool,
    elapsed: float | None = None,
) -> None:
    _append_jsonl(
        runs_path(root, world),
        {
            "time": _now(),
            "node": node_name,
            "artifact": art.id,
            "tier": ctx.tier,
            "grid": ctx.grid.spec(),
            "cache_hit": cache_hit,
            **({"elapsed_s": round(elapsed, 3)} if elapsed is not None else {}),
        },
    )


def pipeline_grids(
    spec: dict[str, Any],
    tier_name: str | None = None,
    grid_dims: dict[str, int] | None = None,
    stage_overrides: dict[str, object] | None = None,
) -> dict[str, tuple[str, dict[str, int]]]:
    """Per-stage (resolution, grid).

    A tier/grid different from the spec base forces every node to that grid (CLI / verification).
    Otherwise per-stage `stage_grids` overrides apply with sequential inheritance, as do optional
    `stage_overrides` (used for planning a not-yet-saved UI grid choice).
    """
    from . import config as _cfg

    base_name, base_grid = _cfg.resolve_grid(spec, None)
    override = None
    if tier_name and tier_name != base_name:
        override = tier_name
    elif grid_dims is not None and grid_dims != base_grid:
        override = f"{grid_dims['nlon']}x{grid_dims['nlat']}"
    if override is not None:
        return _cfg.resolve_pipeline(spec, override)
    return _cfg.resolve_pipeline(spec, None, stage_overrides=stage_overrides)


# What a node does when one of its inputs lives on a different grid than the node's own grid.
RESAMPLE_POLICY: dict[str, dict[str, str]] = {
    "system": {},
    "plates": {},
    "lithosphere": {"plates": "plates seed fields resampled bilinearly / nearest before the tectonic sim"},
    "climate_pre": {
        "system": "zonal insolation interpolated in latitude; declination is grid-independent",
        "lithosphere": "elevation_km bilinear resample (fixed fields, sea level mask re-derived on destination grid)",
    },
    "terrain": {
        "lithosphere": "elevation_km + tectonic_activity bilinear resample",
        "climate_pre": "precip_annual_mm bilinear resample (erosion rainfall weights)",
    },
    "climate": {
        "system": "zonal insolation interpolated in latitude; declination is grid-independent",
        "terrain": "elevation_km bilinear resample",
        "climate_pre": "precip_annual_mm bilinear resample (two-pass residual only)",
    },
    "hydrology": {
        "system": "declination is grid-independent",
        "terrain": "elevation_km bilinear resample (then routing is recomputed on the hydrology grid)",
        "climate": "monthly temperature_c / precip_mm_per_day bilinear resample in lat/lon",
    },
    "biomes": {
        "system": "declination is grid-independent",
        "terrain": "elevation_km bilinear resample",
        "climate": "monthly temperature_c / precip_mm_per_day bilinear resample in lat/lon",
    },
    "minerals": {
        "lithosphere": "tectonic_activity bilinear; boundary_type nearest",
        "terrain": "elevation_km + erosion_km bilinear resample",
        "hydrology": "placer routing/flux computed on the hydrology grid, then placer_enrichment bilinear resampled; no D8 indices are interpolated",
    },
    "export": {
        "lithosphere": "plate_id / boundary_type nearest resample",
        "terrain": "elevation_km bilinear resample",
        "climate": "temperature/precip annual fields bilinear resample",
        "hydrology": "river/lake mask nearest; river polylines drawn from the hydrology grid's D8 network",
        "biomes": "biome class nearest resample",
        "minerals": "timestone enrichment bilinear resample",
    },
}


def describe_resampling(node_name: str, dep_grids: dict[str, dict[str, int]], node_grid: dict[str, int]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    node = REGISTRY[node_name]
    for dep in node.inputs:
        dg = dep_grids.get(dep)
        if dg is None or dg == node_grid:
            continue
        out.append({
            "input": dep, "from": dg, "to": node_grid,
            "policy": RESAMPLE_POLICY.get(node_name, {}).get(dep, "resampled before the node runs"),
        })
    return out


def adopt_cached(
    root: Path,
    world: str,
    spec: dict[str, Any],
    node_name: str,
    use_draft: bool = False,
    stage_overrides: dict[str, object] | None = None,
) -> Artifact | None:
    """If the exact artifact for this node at its effective grid is already in the store, record a
    cache-hit run for this world namespace (so the candidate can use it without a build job)."""
    node = REGISTRY[node_name]
    pipe = pipeline_grids(spec, None, None, stage_overrides)
    res_name, ngrid = pipe[node_name]
    dep_grids = {d: pipe[d][1] for d in node.inputs}
    try:
        inputs = resolve_inputs(root, world, node, ngrid, use_draft=use_draft, dep_grids=dep_grids)
    except InputNotReady:
        return None
    params = _merge_meta(spec, node)
    grid = Grid.from_spec(ngrid)
    ctx = Ctx(root, world, grid, res_name, int(spec["seed"]), node_code_version(node_name), dependency_versions())
    key = build_key(node, params, inputs, ctx)
    aid = hash_obj(key)
    if not (root / "store" / aid / "meta.json").exists():
        return None
    art = artifact_from_id(root, aid)
    latest = latest_run(root, world, node_name, ngrid)
    if latest is None or latest.id != aid:
        _append_run(root, world, node_name, art, ctx, cache_hit=True)
    return art


def check_ready(root: Path, world: str, spec: dict[str, Any], grid_dims: dict[str, int], use_draft: bool = False) -> dict[str, str]:
    """Per-node readiness at the given grid. Returns node -> 'ready' | 'needs-approval:<id>' | 'waiting'."""
    from .config import PIPELINE

    pipe = pipeline_grids(spec, None, grid_dims)
    status: dict[str, str] = {}
    for name in PIPELINE:
        node = REGISTRY[name]
        res_name, ngrid = pipe[name]
        grid = Grid.from_spec(ngrid)
        dep_grids = {d: pipe[d][1] for d in node.inputs}
        try:
            inputs = resolve_inputs(root, world, node, ngrid, use_draft=use_draft, dep_grids=dep_grids)
        except InputNotReady as exc:
            dep_node = REGISTRY[exc.dep]
            dg = pipe[exc.dep][1]
            if dep_node.gate and exc.reason.startswith("artifact"):
                drafted = latest_run(root, world, exc.dep, dg)
                status[name] = f"needs-approval:{exc.dep}:{drafted.id if drafted else exc.dep}"
            else:
                status[name] = "waiting"
            continue
        params = _merge_meta(spec, node)
        ctx = Ctx(root, world, grid, res_name, int(spec["seed"]), node_code_version(name), dependency_versions())
        key = build_key(node, params, inputs, ctx)
        aid = hash_obj(key)
        if (root / "store" / aid).exists():
            status[name] = f"built:{aid}"
        else:
            status[name] = "ready"
    return status


def plan_pipeline(
    root: Path,
    world: str,
    spec: dict[str, Any],
    use_draft: bool = False,
    stage_overrides: dict[str, object] | None = None,
) -> dict[str, Any]:
    """Plan every stage for the effective per-stage grids without building anything.

    For each stage returns its grid / resolution, whether its grid is an explicit override, its run
    state, whether the exact artifact is already cached globally, the current candidate artifact at
    that grid (if any), and which inputs will be resampled into the stage grid.
    """
    from . import config as _cfg
    from .config import PIPELINE

    pipe = pipeline_grids(spec, None, None, stage_overrides)
    raw_overrides = _cfg.stage_override_map(spec)
    for k, v in (stage_overrides or {}).items():
        if v in (None, "", "inherit"):
            raw_overrides.pop(k, None)
        else:
            raw_overrides[k] = _cfg.canonical_resolution(v)
    base_tier, base_grid = _cfg.resolve_grid(spec, None)
    stages: dict[str, Any] = {}
    previous_grid = base_grid
    seen_override = False
    for name in PIPELINE:
        node = REGISTRY[name]
        res_name, ngrid = pipe[name]
        dep_grids = {d: pipe[d][1] for d in node.inputs}
        explicit = name in raw_overrides
        if explicit:
            seen_override = True
        source = "override" if explicit else ("inherited" if seen_override or ngrid != base_grid else "base")
        resampling = describe_resampling(name, dep_grids, ngrid)
        existing = latest_run(root, world, name, ngrid)
        entry: dict[str, Any] = {
            "node": name, "tier": res_name, "grid": ngrid, "override": explicit, "source": source,
            "inherited_from": None if explicit else (previous_grid if ngrid == previous_grid else None),
            "resampling": resampling, "state": "waiting", "blocked_on": None,
            "artifact": None, "cached": False, "cached_artifact": None, "existing": existing.id if existing else None,
            "gate": node.gate,
        }
        try:
            inputs = resolve_inputs(root, world, node, ngrid, use_draft=use_draft, dep_grids=dep_grids)
        except InputNotReady as exc:
            dep_node = REGISTRY[exc.dep]
            dg = pipe[exc.dep][1]
            if dep_node.gate and exc.reason.startswith("artifact"):
                drafted = latest_run(root, world, exc.dep, dg)
                entry["state"] = "blocked"
                entry["blocked_on"] = {"node": exc.dep, "reason": "needs-approval", "artifact": drafted.id if drafted else None}
            else:
                entry["state"] = "waiting"
                entry["blocked_on"] = {"node": exc.dep, "reason": exc.reason}
            stages[name] = entry
            previous_grid = ngrid
            continue
        params = _merge_meta(spec, node)
        grid = Grid.from_spec(ngrid)
        ctx = Ctx(root, world, grid, res_name, int(spec["seed"]), node_code_version(name), dependency_versions())
        key = build_key(node, params, inputs, ctx)
        aid = hash_obj(key)
        cached = (root / "store" / aid / "meta.json").exists()
        entry["cached"] = cached
        if cached:
            entry["cached_artifact"] = aid
            art = artifact_from_id(root, aid)
            entry["artifact"] = aid
            entry["state"] = "cached" if existing is None or existing.id != aid else "built"
            entry["run_artifacts"] = {k: v.id for k, v in sorted(inputs.items())}
            if node.gate:
                entry["approval"] = approval_state(root, world, art)
            entry["elapsed_s"] = art.meta.get("elapsed_s")
        else:
            entry["state"] = "ready"
        stages[name] = entry
        previous_grid = ngrid
    return {
        "world": world, "base_tier": base_tier, "base_grid": base_grid,
        "overrides": raw_overrides, "stages": stages,
    }


def build_world(
    root: Path,
    world: str,
    spec: dict[str, Any],
    tier_name: str,
    grid_dims: dict[str, int],
    to: str | None = None,
    use_draft: bool = False,
    force: bool = False,
    log: Callable[[str], None] = print,
) -> dict[str, str]:
    """Build sequentially until `to` or until a gated input needs human approval."""
    from .config import PIPELINE

    if to is not None and to not in PIPELINE:
        raise UnknownNode(f"unknown node {to!r}; expected one of {PIPELINE}")
    targets = PIPELINE[: PIPELINE.index(to) + 1] if to else PIPELINE
    pipe = pipeline_grids(spec, tier_name, grid_dims)
    results: dict[str, str] = {}
    for name in targets:
        node = REGISTRY[name]
        res_name, ngrid = pipe[name]
        dep_grids = {d: pipe[d][1] for d in node.inputs}
        try:
            resolve_inputs(root, world, node, ngrid, use_draft=use_draft, dep_grids=dep_grids)
        except InputNotReady as exc:
            dep = REGISTRY[exc.dep]
            dg = pipe[exc.dep][1]
            if dep.gate and exc.reason.startswith("artifact"):
                drafted = latest_run(root, world, exc.dep, dg)
                log(
                    f"STOP: {name} needs an approved `{exc.dep}` artifact. "
                    f"Review it with `ts review {world} {exc.dep}` and approve with "
                    f"`ts approve {world} {exc.dep}{' ' + drafted.id if drafted else ''} --note \"...\"`, "
                    f"or pass --use-draft to bypass gates."
                )
            else:
                log(f"STOP: {name} is waiting on {exc.dep} ({exc.reason}).")
            break
        art, hit = build_node(
            root, world, spec, name, res_name, ngrid, use_draft=use_draft, force=force, log=None, dep_grids=dep_grids
        )
        results[name] = art.id
        state = approval_state(root, world, art)
        log(
            f"{'cached' if hit else 'built '} {name:<12} {art.id}  @{res_name}  "
            f"({'gate ' + state if node.gate else 'auto'})"
        )
    return results


# ----------------------------------------------------------------------------- approvals


def record_decision(root: Path, world: str, node_name: str, artifact_id: str, decision: str, note: str = "") -> dict[str, Any]:
    if decision not in ("approved", "rejected"):
        raise ValueError("decision must be approved or rejected")
    if node_name not in REGISTRY:
        raise UnknownNode(node_name)
    art = artifact_from_id(root, artifact_id)
    if art.meta.get("node") != node_name:
        raise ValueError(f"artifact {artifact_id} is a {art.meta.get('node')} artifact, not {node_name}")
    rec = {
        "time": _now(),
        "world": world,
        "node": node_name,
        "artifact": artifact_id,
        "decision": decision,
        "note": note,
        "tier": art.meta.get("tier"),
        "grid": art.meta.get("grid"),
    }
    _append_jsonl(ledger_path(root, world), rec)
    return rec
