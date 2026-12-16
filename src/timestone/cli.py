"""Timestone command line: init, build, status, review, approve/reject, explore, serve."""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from . import config
from .config import PIPELINE, SpecError

WORLD_TEMPLATE = '''# Timestone world spec. Everything here is an input; outputs are content-addressed artifacts.
name = "{name}"
seed = {seed}
resolution = "192x96"   # simulation grid LONxLAT (192x96, 384x192, 768x384, or custom)

[nodes.system]
obliquity_deg = 23.44

[nodes.plates]
n_plates = 14
continental_fraction = 0.37
continent_scale_deg = 24.0
mean_rotation_deg_per_myr = 0.42
continent_seed = 0

[nodes.lithosphere]
history_myr = 420.0
step_myr = 6.0
# sea_level_km = 0.0      # raise to flood more land, lower to expose shelves

[nodes.terrain]
# erosion_myr = 25.0
# erodibility = 0.018
'''

DEFAULT_SEED = 20261215


def _root(args) -> Path:
    return Path(args.root).expanduser().resolve()


def _res(args):
    """Resolution override from --resolution (or legacy --tier)."""
    return getattr(args, "resolution", None) or getattr(args, "tier", None)


def _load(root: Path, world: str):
    try:
        spec = config.load_spec(root, world)
    except SpecError as exc:
        raise SystemExit(f"error: {exc}")
    tier_name, grid_dims = config.resolve_grid(spec, None)
    return spec, tier_name, grid_dims


def cmd_init(args) -> int:
    root = _root(args)
    wdir = config.world_dir(root, args.name)
    if wdir.exists() and not args.force:
        raise SystemExit(f"world already exists: {wdir}")
    wdir.mkdir(parents=True, exist_ok=True)
    (wdir / "world.toml").write_text(WORLD_TEMPLATE.format(name=args.name, seed=args.seed))
    print(f"created {wdir / 'world.toml'}")
    print(f"next: ts build {args.name} --to lithosphere")
    return 0


def _print_status(root: Path, world: str, spec: dict, tier: str, grid: dict, use_draft: bool = False) -> None:
    from . import core

    core_status = core.check_ready(root, world, spec, grid, use_draft=use_draft)
    pipe = core.pipeline_grids(spec, tier, grid)
    grids_txt = "  ".join(sorted({f"{n}:{r}" for n, (r, _) in pipe.items()}))
    print(f"world {world}  seed {spec['seed']}  grids  {grids_txt}")
    print(f"{'node':<12} {'gate':<5} {'status':<28} {'latest built':<18} {'approved':<18} notes")
    for name in PIPELINE:
        node = core.REGISTRY[name]
        st = core_status.get(name, "?")
        ngrid = pipe[name][1]
        latest = core.latest_run(root, world, name, ngrid)
        appr = core.latest_approved(root, world, name, ngrid)
        if st.startswith("built:"):
            aid = st.split(":", 1)[1]
            art = core.artifact_from_id(root, aid)
            state = core.approval_state(root, world, art)
            status_txt = "built" if state == "unreviewed" else f"built ({state})"
            if latest and latest.id != aid:
                status_txt = "STALE (inputs changed)"
            notes = ""
        elif st.startswith("needs-approval:"):
            _, dep, aid = st.split(":", 2)
            status_txt = f"blocked: approve {dep}"
            notes = f"ts review {world} {dep} && ts approve {world} {dep} {aid[:12]}"
        elif st == "waiting":
            status_txt = "waiting"
            notes = ""
        else:
            status_txt = "ready to build"
            notes = ""
        lb = latest.id[:12] if latest else "-"
        ap = appr.id[:12] if appr else "-"
        print(f"{name:<12} {'yes' if node.gate else 'no':<5} {status_txt:<28} {lb:<18} {ap:<18} {notes}")
    # ledger notes for the latest decisions
    decs = {}
    for rec in core._read_jsonl(core.ledger_path(root, world)):
        decs[rec["node"]] = rec
    if decs:
        print("\nlatest decisions:")
        for name in PIPELINE:
            if name in decs:
                r = decs[name]
                print(f"  {name:<12} {r['decision']:<8} {r['artifact'][:12]}  {r.get('note', '')}")


def cmd_status(args) -> int:
    from . import core, nodes  # noqa: F401

    root = _root(args)
    spec, tier_name, grid_dims = _load(root, args.world)
    if _res(args):
        tier_name, grid_dims = config.resolve_grid(spec, _res(args))
    _print_status(root, args.world, spec, tier_name, grid_dims, use_draft=args.use_draft)
    return 0


def cmd_build(args) -> int:
    from . import core, nodes  # noqa: F401  (registers nodes)

    root = _root(args)
    world = args.world
    spec = config.load_spec(root, world)
    tier_name, grid_dims = config.resolve_grid(spec, _res(args))
    if _res(args):
        # an explicit `build --resolution X` forces every stage to that grid
        spec.pop("stage_grids", None)
        spec.pop("surface_resolution", None)
    results = core.build_world(
        root, world, spec, tier_name, grid_dims, to=args.to, use_draft=args.use_draft, force=args.force,
    )
    if not results:
        print("nothing built")
        return 1
    if not args.to or args.to == PIPELINE[-1]:
        done = set(results) == set(PIPELINE)
        if done:
            pipe = core.pipeline_grids(spec, tier_name, grid_dims)
            groups: dict[str, list[str]] = {}
            for node in PIPELINE:
                groups.setdefault(pipe[node][0], []).append(node)
            sched = "; ".join(f"{r}: {', '.join(ns)}" for r, ns in groups.items())
            print(f"\nworld '{world}' is fully built. Stage grids — {sched}.")
            print(f"inspect: ts serve   (then open http://127.0.0.1:{args.port if hasattr(args, 'port') else 8000})")
    return 0


def _select_artifact(root: Path, world: str, node: str, artifact: str | None, grid: dict | None = None):
    from . import core

    if artifact:
        art = core.artifact_from_id(root, artifact)
        if art.meta.get("node") != node:
            raise SystemExit(f"error: {artifact} is a {art.meta.get('node')} artifact, not {node}")
        return art
    art = core.latest_run(root, world, node, grid) or core.latest_run(root, world, node, None)
    if art is None:
        raise SystemExit(f"error: no artifact built yet for {node} in world {world}")
    return art


def cmd_review(args) -> int:
    from . import core, nodes  # noqa: F401

    root = _root(args)
    world = args.world
    spec, tier_name, grid_dims = _load(root, world)
    grid = core.Grid.from_spec(grid_dims)
    if not args.node:
        print(f"review artifacts for {world} (tier {tier_name}, {grid_dims['nlon']}x{grid_dims['nlat']}):\n")
        for name in PIPELINE:
            runs = [r for r in core._read_jsonl(core.runs_path(root, world)) if r["node"] == name and r.get("grid") == grid_dims]
            seen = []
            for r in reversed(runs):
                aid = r["artifact"]
                if aid in seen or not (root / "store" / aid / "meta.json").exists():
                    continue
                seen.append(aid)
                art = core.artifact_from_id(root, aid)
                state = core.approval_state(root, world, art)
                print(f"  {name:<12} {aid}  {state:<11} review: store/{aid}/review/report.md")
                if len(seen) >= 3:
                    break
        return 0
    if args.node not in PIPELINE:
        raise SystemExit(f"error: unknown node {args.node}; expected one of {PIPELINE}")
    art = _select_artifact(root, world, args.node, args.artifact, grid_dims if args.latest_tier else None)
    print(f"artifact {art.id}  ({art.meta['node']}, tier {art.meta.get('tier')}, grid {art.meta['grid']['nlon']}x{art.meta['grid']['nlat']})")
    print(f"state: {core.approval_state(root, world, art)}")
    print(f"review dir: {art.path / 'review'}")
    report = art.path / "review" / "report.md"
    if report.exists() and not args.short:
        print()
        print(report.read_text())
    return 0


def cmd_decide(args) -> int:
    from . import core, nodes  # noqa: F401

    root = _root(args)
    world = args.world
    node = args.node
    if node not in core.REGISTRY:
        raise SystemExit(f"error: unknown node {node}")
    art = _select_artifact(root, world, node, args.artifact)
    rec = core.record_decision(root, world, node, art.id, args.decision, note=args.note or "")
    print(f"{rec['decision']} {node} {art.id} ({art.meta.get('tier')}, {art.meta['grid']['nlon']}x{art.meta['grid']['nlat']})")
    if args.note:
        print(f"note: {args.note}")
    if rec["decision"] == "approved":
        print(f"next: ts build {world}")
    return 0


def cmd_explore(args) -> int:
    from .explore import explore_node

    root = _root(args)
    out = explore_node(root, args.world, args.node, seeds=args.seeds, count=args.count, tier=_res(args) or "192x96", base_seed=args.seed, force=args.force)
    print(f"wrote {out}")
    return 0


def _parse_window_arg(text: str) -> dict:
    import json

    t = text.strip()
    if t.startswith("{"):
        return json.loads(t)
    parts = [float(x) for x in t.replace(" ", "").split(",")]
    if len(parts) != 4:
        raise SystemExit("error: --window expects LON_MIN,LON_MAX,LAT_MIN,LAT_MAX or a JSON object")
    return {"lon_min": parts[0], "lon_max": parts[1], "lat_min": parts[2], "lat_max": parts[3]}


def cmd_refine(args) -> int:
    from . import nodes, region  # noqa: F401

    root = _root(args)
    params = {}
    for kv in args.param or []:
        k, _, v = kv.partition("=")
        try:
            params[k] = float(v) if "." in v or "e" in v.lower() else int(v)
        except ValueError:
            params[k] = v
    window = _parse_window_arg(args.window)
    rec = region.refine_region(
        root, args.world, window, resolution=args.resolution, parent_region=args.parent_region,
        halo_cells=args.halo, params=params, label=args.label, log=print,
    )
    print(f"region {rec['id']} artifact {rec['artifact']} depth {rec['depth']} grid {rec['grid']['nlon']}x{rec['grid']['nlat']} at {rec['resolution']}")
    print(f"viewer: /?world={args.world}  (tile panel lists the new refinement)")
    return 0


def cmd_regions(args) -> int:
    from . import region

    root = _root(args)
    recs = region.list_regions(root, args.world)
    if not recs:
        print(f"no regional refinements for {args.world}")
        return 0
    for rec in recs:
        g = rec["grid"]
        print(f"{rec['id']}  depth {rec['depth']}  parent {rec['parent']}  {rec['resolution']}  local {g['nlon']}x{g['nlat']}  window {rec['window']}  {rec.get('label', '')}")
    return 0


def cmd_gc(args) -> int:
    from .gc import gc_store

    root = _root(args)
    res = gc_store(root, dry_run=args.dry_run)
    if args.json:
        import json

        print(json.dumps(res, indent=1))
    return 0


def cmd_verify(args) -> int:
    from .verify import run_verification

    root = _root(args)
    res = run_verification(
        root, args.world, seeds=args.seeds, tier=_res(args) or "192x96", name=args.name,
        promote_baseline=args.promote_baseline, log=print,
    )
    print(f"report: {res['report_file']}")
    return 0


def _local_ipv4_addresses() -> list[str]:
    import socket

    ips: list[str] = []
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ip = info[4][0]
            if ip not in ips and not ip.startswith("127."):
                ips.append(ip)
    except OSError:
        pass
    try:  # usually the primary outbound interface
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("10.255.255.255", 1))
        ip = s.getsockname()[0]
        s.close()
        if ip and not ip.startswith("127.") and ip not in ips:
            ips.insert(0, ip)
    except OSError:
        pass
    return ips


def cmd_serve(args) -> int:
    import uvicorn

    from .server import create_app

    root = _root(args)
    app = create_app(root)
    host, port = args.host, args.port
    if host in ("0.0.0.0", "::"):
        print(f"timestone listening on all interfaces, port {port}  (root {root})")
        print(f"  this machine:  http://127.0.0.1:{port}/lab.html")
        for ip in _local_ipv4_addresses():
            print(f"  other devices: http://{ip}:{port}/lab.html   (viewer: http://{ip}:{port}/)")
        print("  note: no authentication - anyone who can reach this port can view, approve and run jobs.", flush=True)
    else:
        print(f"timestone viewer: http://{host}:{port}  (root {root})", flush=True)
    uvicorn.run(app, host=host, port=port, log_level="warning")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="ts", description="Timestone stage-1 worldbuilding pipeline")
    p.add_argument("--root", default=os.environ.get("TIMESTONE_ROOT", "."), help="project root (default: cwd)")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("init", help="create a new world spec")
    s.add_argument("name")
    s.add_argument("--seed", type=int, default=DEFAULT_SEED)
    s.add_argument("--force", action="store_true")
    s.set_defaults(func=cmd_init)

    s = sub.add_parser("build", help="build the pipeline until a gate needs review")
    s.add_argument("world")
    s.add_argument("--to", help="stop after this node")
    s.add_argument("--resolution", "--tier", dest="resolution", help="simulation grid LONxLAT, e.g. 384x192 (presets 192x96, 384x192, 768x384)")
    s.add_argument("--use-draft", action="store_true", help="bypass approval gates, use latest builds")
    s.add_argument("--force", action="store_true", help="recompute even if artifact is cached")
    s.set_defaults(func=cmd_build)

    s = sub.add_parser("status", help="show DAG status for a world")
    s.add_argument("world")
    s.add_argument("--resolution", "--tier", dest="resolution", help="simulation grid LONxLAT")
    s.add_argument("--use-draft", action="store_true")
    s.set_defaults(func=cmd_status)

    s = sub.add_parser("review", help="list artifacts or print one review report")
    s.add_argument("world")
    s.add_argument("node", nargs="?")
    s.add_argument("--artifact", help="specific artifact id")
    s.add_argument("--short", action="store_true", help="do not print report body")
    s.add_argument("--latest-tier", action="store_true", help="prefer the artifact at the world's spec tier")
    s.set_defaults(func=cmd_review)

    s = sub.add_parser("approve", help="approve a node artifact (unlocks downstream gates)")
    s.add_argument("world")
    s.add_argument("node")
    s.add_argument("artifact", nargs="?")
    s.add_argument("--note", default="")
    s.set_defaults(func=cmd_decide, decision="approved")

    s = sub.add_parser("reject", help="reject a node artifact (kept in lineage, does not unlock)")
    s.add_argument("world")
    s.add_argument("node")
    s.add_argument("artifact", nargs="?")
    s.add_argument("--note", default="")
    s.set_defaults(func=cmd_decide, decision="rejected")

    s = sub.add_parser("explore", help="build draft candidates across seeds and make a contact sheet")
    s.add_argument("world")
    s.add_argument("--node", default="lithosphere")
    s.add_argument("--seeds", default="", help="comma-separated root seeds (default: derived from the world seed)")
    s.add_argument("--count", type=int, default=6)
    s.add_argument("--resolution", "--tier", dest="resolution", default="192x96", help="simulation grid LONxLAT")
    s.add_argument("--seed", type=int, default=None, help="base seed when --seeds is empty")
    s.add_argument("--force", action="store_true")
    s.set_defaults(func=cmd_explore)

    s = sub.add_parser("refine", help="build a finer regional refinement window with boundary conditions from the parent")
    s.add_argument("world")
    s.add_argument("--window", required=True, help="LON_MIN,LON_MAX,LAT_MIN,LAT_MAX degrees (or JSON object)")
    s.add_argument("--resolution", default="1536x768", help="target grid LONxLAT for the refined window (default 1536x768)")
    s.add_argument("--parent-region", default=None, help="refine a region (nested level) instead of the whole world")
    s.add_argument("--halo", type=int, default=None, help="halo width in cells (default 4)")
    s.add_argument("--label", default="")
    s.add_argument("--param", action="append", help="region parameter override key=value")
    s.set_defaults(func=cmd_refine)

    s = sub.add_parser("regions", help="list regional refinement tiles for a world or candidate namespace")
    s.add_argument("world")
    s.set_defaults(func=cmd_regions)

    s = sub.add_parser("gc", help="evict unpinned artifacts from the store (approvals, stars, primary worlds, comments are pinned)")
    s.add_argument("--dry-run", action="store_true")
    s.add_argument("--json", action="store_true")
    s.set_defaults(func=cmd_gc)

    s = sub.add_parser("verify", help="batch-verify the generator across seeds (plausibility bands, invariants, baseline)")
    s.add_argument("world")
    s.add_argument("--seeds", type=int, default=3)
    s.add_argument("--resolution", "--tier", dest="resolution", default="192x96", help="simulation grid LONxLAT (verification default 192x96)")
    s.add_argument("--name")
    s.add_argument("--promote-baseline", action="store_true")
    s.set_defaults(func=cmd_verify)

    s = sub.add_parser("serve", help="serve the local viewer + lab")
    s.add_argument("--host", default="127.0.0.1", help="bind address; use 0.0.0.0 to allow other devices on your network")
    s.add_argument("--port", type=int, default=8000)
    s.set_defaults(func=cmd_serve)
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args) or 0)


if __name__ == "__main__":
    sys.exit(main())
