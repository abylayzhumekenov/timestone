"""Store garbage collection: keep pinned artifacts (approvals, starred candidates, comments, primary worlds), evict the rest."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

from . import config, core, lab


def _dir_bytes(d: Path) -> int:
    try:
        return sum(f.stat().st_size for f in d.rglob("*") if f.is_file())
    except OSError:
        return 0


def pinned_artifacts(root: Path) -> set[str]:
    root = Path(root)
    pins: set[str] = set()
    worlds = root / "worlds"
    if worlds.exists():
        for w in worlds.iterdir():
            # every approved artifact (in normal worlds and candidate namespaces) is pinned
            for rec in core._read_jsonl(core.ledger_path(root, w.name)):
                if rec.get("decision") == "approved":
                    pins.add(rec["artifact"])
            # refined regional tiles and their lineage artifacts
            for rec in core._read_jsonl(w / "regions.jsonl"):
                if rec.get("artifact"):
                    pins.add(rec["artifact"])
                if rec.get("parent_artifact"):
                    pins.add(rec["parent_artifact"])
            # primary projects keep their latest visible chain (so the viewer keeps working)
            if "~" not in w.name and (w / "world.toml").exists():
                try:
                    spec = config.load_spec(root, w.name)
                    pipe = core.pipeline_grids(spec)
                    for node in config.PIPELINE:
                        art = core.latest_run(root, w.name, node, pipe[node][1])
                        if art is not None:
                            pins.add(art.id)
                except Exception:
                    pass
    labd = root / "lab"
    if labd.exists():
        for proj in labd.iterdir():
            cd = proj / "candidates"
            if cd.is_dir():
                for f in cd.glob("*.json"):
                    try:
                        cand = json.loads(f.read_text())
                    except Exception:
                        continue
                    if not cand.get("star"):
                        continue
                    try:
                        spec = lab.candidate_spec(root, proj.name, cand)
                        pipe = core.pipeline_grids(spec)
                    except Exception:
                        continue
                    ns = lab.key_for(proj.name, cand["id"])
                    for node in config.PIPELINE:
                        art = core.latest_run(root, ns, node, pipe[node][1])
                        if art is not None:
                            pins.add(art.id)
            for c in lab.list_comments(root, proj.name):
                if c.get("artifact"):
                    pins.add(c["artifact"])
    return pins


def gc_store(root: Path, dry_run: bool = False, log=print) -> dict:
    root = Path(root)
    store = root / "store"
    pins = pinned_artifacts(root)
    artifacts = [d for d in store.iterdir() if d.is_dir() and not d.name.startswith(".")] if store.exists() else []
    kept = [d for d in artifacts if d.name in pins]
    unpinned = [d for d in artifacts if d.name not in pins]
    unpinned.sort(key=lambda d: d.stat().st_mtime)
    total_bytes = sum(_dir_bytes(d) for d in artifacts)
    pinned_bytes = sum(_dir_bytes(d) for d in kept)
    removed, removed_bytes = [], 0
    for d in unpinned:
        sz = _dir_bytes(d)
        if not dry_run:
            shutil.rmtree(d, ignore_errors=True)
        removed.append(d.name)
        removed_bytes += sz
    log(f"store: {len(artifacts)} artifacts, {total_bytes / 1e6:.1f} MB; pinned {len(kept)} ({pinned_bytes / 1e6:.1f} MB); "
        f"{'would remove' if dry_run else 'removed'} {len(removed)} unpinned artifacts ({removed_bytes / 1e6:.1f} MB)")
    return {
        "artifacts": len(artifacts),
        "pinned": sorted(pins & {d.name for d in artifacts}),
        "pinned_count": len(kept),
        "removed": removed,
        "removed_count": len(removed),
        "removed_bytes": removed_bytes,
        "total_bytes": total_bytes,
        "dry_run": dry_run,
    }
