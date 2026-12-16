"""Lab: candidate worlds (seed + tier + parameter overrides), starring, retiring, comments and stage status.

A candidate is a lightweight JSON record; its builds live in their own run namespace `<project>~<cid>`
with the normal runs/ledger files, so gates, approvals, caching and GC all work unchanged.
"""
from __future__ import annotations

import json
import secrets
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from . import config, core
from . import nodes  # noqa: F401  (ensure the registry is populated)

GATE_NODES = ("lithosphere", "terrain", "climate")
# preview image (relative to an artifact's review/ dir, or artifact dir when starting with layers/) per node
PREVIEW_FILE = {
    "system": "review/preview_insolation.png",
    "plates": "review/preview_initial_crust.png",
    "lithosphere": "review/preview_relief.png",
    "climate_pre": "review/preview_precipitation.png",
    "terrain": "review/preview_relief.png",
    "climate": "review/preview_temperature.png",
    "hydrology": "review/preview_rivers.png",
    "biomes": "review/preview_biomes.png",
    "minerals": "review/preview_timestone.png",
    "export": "review/contact_sheet.png",
}
THUMB_FILE = dict(PREVIEW_FILE)
THUMB_FILE.update({"plates": "review/contact_sheet.png", "export": "review/contact_sheet.png"})
KEY_METRICS = {
    "plates": ["initial_land_fraction", "n_plates", "initial_continental_coverage"],
    "lithosphere": ["land_fraction", "continental_crust_fraction", "max_elevation_km", "mean_ocean_age_myr"],
    "climate_pre": ["land_mean_precip_mm_per_yr", "global_mean_temperature_c"],
    "terrain": ["land_fraction", "mean_land_elevation_km", "max_denudation_km"],
    "climate": ["global_mean_temperature_c", "land_mean_precip_mm_per_yr", "land_arid_fraction_precip_lt_300"],
    "biomes": ["largest_biome", "mean_aridity_index_warm_land"],
    "minerals": ["ore_grade_land_fraction_gt_threshold3", "deposits_ge_subeconomic"],
    "hydrology": ["river_cell_fraction_of_land", "drainage_basins"],
}

# Curated per-stage knobs exposed in the Lab branching UI. Only these parameters can be changed when
# branching from a stage; they are ordinary node defaults, so typing/validation goes through Node.resolve_params.
CURATED_KNOBS: dict[str, list[str]] = {
    "plates": ["n_plates", "continental_fraction", "continent_scale_deg", "plate_wiggle_deg", "mean_rotation_deg_per_myr"],
    "lithosphere": ["history_myr", "step_myr", "sea_level_km"],
    "terrain": ["erodibility", "erosion_myr", "diffusion_km2_per_myr", "precip_weight_min", "precip_weight_max", "erodibility_activity_contrast"],
    "climate": ["lapse_rate_k_per_km", "continentality_land", "continentality_ocean", "wind_westerlies_m_s", "wind_trade_m_s",
                "saturation_scale", "k_evap_per_day", "evap_land_factor", "rh_condensation", "sst_cell_anomaly_amplitude_c",
                "cell_ascent_rain_per_day", "cell_subsidence_dry_per_day", "surface_current_factor"],
    "hydrology": ["river_threshold_km2", "soil_capacity_mm", "snow_degree_day_mm_per_c_day", "lake_basin_min_depth_m"],
    "biomes": ["climate_smoothing_sigma", "alpine_elevation_km", "alpine_max_warmest_c"],
    "minerals": ["primary_activity_boost", "placer_strength", "background_log", "seed_offset"],
}


def curated_knobs() -> dict:
    """Per-node curated knob metadata for the branch UI (key, type, default, min/max when known)."""
    ranges = {
        "n_plates": (4, 30), "continental_fraction": (0.1, 0.7), "continent_scale_deg": (8.0, 50.0),
        "plate_wiggle_deg": (0.0, 15.0), "mean_rotation_deg_per_myr": (0.05, 1.5), "history_myr": (100.0, 800.0),
        "step_myr": (1.0, 12.0), "sea_level_km": (-1.0, 1.0), "erodibility": (0.002, 0.08),
        "erosion_myr": (5.0, 60.0), "diffusion_km2_per_myr": (0.0, 80.0), "precip_weight_min": (0.0, 1.0),
        "precip_weight_max": (1.0, 6.0), "erodibility_activity_contrast": (0.0, 1.5), "lapse_rate_k_per_km": (2.0, 10.0),
        "continentality_land": (0.5, 8.0), "continentality_ocean": (0.2, 3.0), "wind_westerlies_m_s": (2.0, 18.0),
        "wind_trade_m_s": (1.0, 12.0), "saturation_scale": (0.8, 3.5), "k_evap_per_day": (0.05, 0.8),
        "evap_land_factor": (0.05, 0.9), "rh_condensation": (0.4, 0.95), "sst_cell_anomaly_amplitude_c": (0.0, 8.0),
        "cell_ascent_rain_per_day": (0.0, 0.08), "cell_subsidence_dry_per_day": (0.0, 0.08),
        "surface_current_factor": (0.0, 0.08), "river_threshold_km2": (20000.0, 1200000.0),
        "soil_capacity_mm": (30.0, 400.0), "snow_degree_day_mm_per_c_day": (1.0, 8.0),
        "lake_basin_min_depth_m": (1.0, 50.0), "climate_smoothing_sigma": (0.0, 5.0),
        "alpine_elevation_km": (1.5, 5.0), "alpine_max_warmest_c": (0.0, 20.0),
        "primary_activity_boost": (0.2, 3.0), "placer_strength": (0.0, 3.0), "background_log": (0.0, 1.0),
        "seed_offset": (0, 999),
    }
    out = {}
    for node, keys in CURATED_KNOBS.items():
        entry = core.REGISTRY[node]
        items = []
        for key in keys:
            if key not in entry.defaults:
                continue
            default = entry.defaults[key]
            kind = "int" if key in entry.ints or isinstance(default, int) else ("bool" if isinstance(default, bool) else "float")
            item = {"key": key, "type": kind, "default": default}
            if key in ranges:
                item["min"], item["max"] = ranges[key]
            items.append(item)
        out[node] = items
    return out



def now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=True, default=str))
    tmp.replace(path)


def lab_dir(root: Path, project: str) -> Path:
    return Path(root) / "lab" / project


def cand_dir(root: Path, project: str) -> Path:
    return lab_dir(root, project) / "candidates"


def key_for(project: str, cid: str) -> str:
    return f"{project}~{cid}"


def parse_key(key: str) -> tuple[str, str] | None:
    if "~" in key:
        a, b = key.split("~", 1)
        if a and b and b != "verify":
            return a, b
    return None


def list_projects(root: Path) -> list[str]:
    wdir = Path(root) / "worlds"
    if not wdir.exists():
        return []
    out = []
    for d in sorted(wdir.iterdir()):
        if "~" in d.name:
            continue
        if (d / "world.toml").exists():
            out.append(d.name)
    return out


def load_candidate(root: Path, project: str, cid: str) -> dict:
    p = cand_dir(root, project) / f"{cid}.json"
    if not p.exists():
        raise FileNotFoundError(f"candidate {cid} not found in project {project}")
    return json.loads(p.read_text())


def save_candidate(root: Path, project: str, cand: dict) -> None:
    _write_json(cand_dir(root, project) / f"{cand['id']}.json", cand)


def new_candidate(
    root: Path, project: str, seed: int | None = None, tier: str | None = None,
    overrides: dict[str, dict] | None = None, parent: str | None = None, label: str = "",
    surface_tier: str | None = None, stage_grids: dict[str, str] | None = None,
) -> dict:
    base = config.load_spec(root, project)
    base_tier = config.canonical_resolution(base.get("resolution", base.get("tier", "384x192")))
    tier = config.canonical_resolution(tier if tier is not None else base_tier)
    if seed is None:
        seed = secrets.randbelow(2**31 - 1) + 1
    # Per-stage grid overrides. Defaults: inherit the project's configured stage grids when the base
    # resolution is unchanged; a legacy surface_tier maps to a climate_pre override.
    if stage_grids is not None:
        sched = {str(k): config.canonical_resolution(v) for k, v in stage_grids.items() if v not in (None, "", "inherit")}
    elif surface_tier is not None:
        surf = config.canonical_resolution(surface_tier)
        sched = {"climate_pre": surf} if surf != tier else {}
    else:
        # new seeds inherit the project's configured per-stage grid schedule
        sched = config.stage_override_map(base)
    for k in sched:
        if k not in config.PIPELINE:
            raise ValueError(f"unknown stage {k!r} in stage_grids")
    # effective surface tier (first post-tectonic stage grid) retained for older summaries/tests
    spec_probe = {"resolution": tier, "stage_grids": sched}
    if base.get("grid"):
        spec_probe["grid"] = base["grid"]
    probe_pipe = config.resolve_pipeline(spec_probe, None)  # validates monotone stage grids
    surface_tier = probe_pipe["terrain"][0]
    cid = secrets.token_hex(3)
    while (cand_dir(root, project) / f"{cid}.json").exists():
        cid = secrets.token_hex(3)
    cand = {
        "id": cid,
        "project": project,
        "seed": int(seed),
        "tier": tier,
        "surface_tier": surface_tier,
        "stage_grids": sched,
        "overrides": overrides or {},
        "created": now(),
        "star": False,
        "retired": False,
        "parent": parent,
        "label": label,
    }
    save_candidate(root, project, cand)
    return cand


def candidate_spec(root: Path, project: str, cand: dict) -> dict:
    base = config.load_spec(root, project)
    spec = json.loads(json.dumps(base))
    spec["name"] = key_for(project, cand["id"])
    spec["seed"] = int(cand["seed"])
    spec["resolution"] = config.canonical_resolution(cand["tier"])
    # candidate owns its schedule; do not inherit project default surface_resolution / stage_grids
    spec.pop("surface_resolution", None)
    spec.pop("stage_grids", None)
    sched = cand.get("stage_grids")
    if sched is None:
        # old candidates only stored surface_tier
        st = cand.get("surface_tier")
        if st is not None and config.canonical_resolution(st) != spec["resolution"]:
            sched = {"climate_pre": config.canonical_resolution(st)}
        else:
            sched = {}
    sched = {str(k): config.canonical_resolution(v) for k, v in sched.items() if v not in (None, "", "inherit")}
    for k in sched:
        if k not in config.PIPELINE:
            raise ValueError(f"unknown stage {k!r} in stage_grids")
    if sched:
        spec["stage_grids"] = sched
    spec.setdefault("nodes", {})
    for node, params in (cand.get("overrides") or {}).items():
        spec["nodes"].setdefault(node, {}).update(params)
    return spec


def plan_candidate(root: Path, project: str, cid: str, use_draft: bool = True,
                   stage_overrides: dict[str, object] | None = None) -> dict:
    """Per-stage plan (effective grids, cache state, resampling) for a candidate."""
    cand = load_candidate(root, project, cid)
    spec = candidate_spec(root, project, cand)
    ns = key_for(project, cid)
    plan = core.plan_pipeline(root, ns, spec, use_draft=use_draft, stage_overrides=stage_overrides)
    stages = plan["stages"]
    for name, entry in stages.items():
        previews = {}
        aid = entry.get("artifact")
        if aid:
            try:
                art = core.artifact_from_id(root, aid)
            except FileNotFoundError:
                art = None
            if art is not None:
                for key_name, fname in (("contact_sheet", "review/contact_sheet.png"), ("report", "review/report.md"),
                                        ("preview", PREVIEW_FILE.get(name))):
                    if fname and (art.path / fname).exists():
                        previews[key_name] = _url(ns, art.id, fname)
                entry["metrics"] = {k: art.metrics[k] for k in KEY_METRICS.get(name, []) if k in art.metrics}
                entry["approval"] = core.approval_state(root, ns, art) if core.REGISTRY[name].gate else "auto"
                entry["elapsed_s"] = art.meta.get("elapsed_s")
        entry["previews"] = previews
    plan["candidate"] = {"id": cand["id"], "key": ns, "seed": cand["seed"], "tier": cand["tier"],
                         "stage_grids": cand.get("stage_grids") or {},
                         "label": cand.get("label", ""), "parent": cand.get("parent"),
                         "branch_from": cand.get("branch_from")}
    return plan


def set_stage_grid(root: Path, project: str, cid: str, node: str, grid: str | None) -> dict:
    """Set/clear one stage's grid override on a candidate; returns the updated candidate."""
    if node not in config.PIPELINE:
        raise ValueError(f"unknown stage {node!r}")
    cand = load_candidate(root, project, cid)
    sched = dict(cand.get("stage_grids") or {})
    if cand.get("stage_grids") is None and cand.get("surface_tier"):
        st = config.canonical_resolution(cand["surface_tier"])
        if st != config.canonical_resolution(cand["tier"]):
            sched = {"climate_pre": st}
    if grid in (None, "", "inherit"):
        sched.pop(node, None)
    else:
        sched[node] = config.canonical_resolution(grid)
    cand["stage_grids"] = sched
    # keep legacy surface_tier roughly in sync (effective terrain grid)
    spec = candidate_spec(root, project, {**cand, "stage_grids": sched})
    cand["surface_tier"] = config.resolve_pipeline(spec, None)["terrain"][0]
    save_candidate(root, project, cand)
    # Any stages whose exact artifacts already exist in the global cache are adopted immediately
    # (run records only, no computation) so cached grid choices load without a build job.
    ns = key_for(project, cid)
    spec2 = candidate_spec(root, project, cand)
    for stage_name in config.PIPELINE:
        try:
            core.adopt_cached(root, ns, spec2, stage_name, use_draft=True, stage_overrides=None)
        except Exception:
            pass
    return cand


def spec_for_key(root: Path, key: str) -> dict | None:
    parsed = parse_key(key)
    if parsed is None:
        return None
    project, cid = parsed
    try:
        cand = load_candidate(root, project, cid)
    except FileNotFoundError:
        return None
    return candidate_spec(root, project, cand)


def _url(ns: str, aid: str, rel: str | None) -> str | None:
    if not rel:
        return None
    return f"/api/world/{ns}/artifact/{aid}/{rel}"


def candidate_summary(root: Path, project: str, cand: dict) -> dict:
    spec = candidate_spec(root, project, cand)
    base_tier, base_grid = config.resolve_grid(spec, None)
    pipe = core.pipeline_grids(spec)
    surface_tier, surface_grid = pipe["terrain"][0], pipe["terrain"][1]
    ns = key_for(project, cand["id"])
    nodes = []
    latest = None
    for name in config.PIPELINE:
        node = core.REGISTRY[name]
        res_name, ngrid = pipe[name]
        art = core.latest_run(root, ns, name, ngrid)
        if art is None:
            continue
        state = core.approval_state(root, ns, art) if node.gate else "auto"
        metrics = art.metrics
        previews = {}
        for key_name, fname in (("contact_sheet", "review/contact_sheet.png"), ("report", "review/report.md"), ("preview", PREVIEW_FILE.get(name))):
            if fname and (art.path / fname).exists():
                previews[key_name] = _url(ns, art.id, fname)
        thumb_file = THUMB_FILE.get(name)
        thumb = _url(ns, art.id, thumb_file) if (thumb_file and (art.path / thumb_file).exists()) else previews.get("contact_sheet")
        entry = {
            "node": name,
            "gate": node.gate,
            "artifact": art.id,
            "state": state,
            "tier": res_name,
            "grid": ngrid,
            "elapsed_s": art.meta.get("elapsed_s"),
            "built": True,
            "previews": previews,
            "thumb_url": thumb,
            "metrics": {k: metrics[k] for k in KEY_METRICS.get(name, []) if k in metrics},
        }
        nodes.append(entry)
        latest = entry
    approved = {n["node"]: n["state"] == "approved" for n in nodes if n["gate"]}
    # next actions for the UI: one "continue" action per gate (implicitly accepts the current
    # artifact and runs the next stage), instead of a separate approve step.
    actions = []
    prev_ok = True
    built_by_name = {n["node"]: n for n in nodes}
    for i, gate in enumerate(GATE_NODES):
        if gate not in built_by_name:
            actions.append({"kind": "run", "node": gate, "enabled": prev_ok})
            prev_ok = False
            break
        if built_by_name[gate]["state"] != "approved":
            next_target = GATE_NODES[i + 1] if i + 1 < len(GATE_NODES) else "export"
            actions.append({"kind": "continue", "approve": gate, "run": next_target, "enabled": True})
            prev_ok = False
            break
    if prev_ok and all(approved.get(g) for g in GATE_NODES):
        remaining = [n for n in config.PIPELINE[config.PIPELINE.index("climate") + 1:] if n not in built_by_name]
        if remaining:
            actions.append({"kind": "run", "node": "export", "enabled": True})
        else:
            actions.append({"kind": "done", "enabled": True})
    comments = [c for c in list_comments(root, project) if c.get("candidate") == cand["id"]]
    # lineage / tree depth
    lineage = [cand["id"]]
    cursor = cand.get("parent")
    seen = {cand["id"]}
    while cursor and cursor not in seen:
        seen.add(cursor)
        lineage.append(cursor)
        try:
            cursor = load_candidate(root, project, cursor).get("parent")
        except FileNotFoundError:
            break
    lineage.reverse()
    return {
        "id": cand["id"],
        "project": project,
        "seed": cand["seed"],
        "tier": base_tier,
        "surface_tier": surface_tier,
        "grid": base_grid,
        "surface_grid": surface_grid,
        "stage_grids": dict(cand.get("stage_grids") or {}),
        "is_telescoped": any(pipe[n][1] != base_grid for n in config.PIPELINE),
        "star": bool(cand.get("star")),
        "retired": bool(cand.get("retired")),
        "created": cand.get("created"),
        "parent": cand.get("parent"),
        "branch_from": cand.get("branch_from"),
        "lineage": lineage,
        "depth": len(lineage) - 1,
        "label": cand.get("label", ""),
        "key": ns,
        "viewer_url": f"/?world={ns}",
        "viewer_embed_url": f"/index.html?embed=1&world={ns}",
        "nodes": nodes,
        "latest": latest,
        "thumb_url": latest["thumb_url"] if latest else None,
        "thumb_node": latest["node"] if latest else None,
        "actions": actions,
        "comments_count": len(comments),
        "has_export": any(n["node"] == "export" for n in nodes),
        "metrics": latest["metrics"] if latest else {},
    }


def list_candidates(root: Path, project: str, include_retired: bool = True) -> list[dict]:
    out = []
    d = cand_dir(root, project)
    if not d.exists():
        return out
    for f in sorted(d.glob("*.json")):
        try:
            cand = json.loads(f.read_text())
        except Exception:
            continue
        if not include_retired and cand.get("retired"):
            continue
        out.append(candidate_summary(root, project, cand))
    out.sort(key=lambda c: (c["retired"], not c["star"], c["created"]), reverse=False)
    return out


def set_star(root: Path, project: str, cid: str, star: bool) -> dict:
    cand = load_candidate(root, project, cid)
    cand["star"] = bool(star)
    if star:
        cand["retired"] = False
    save_candidate(root, project, cand)
    return cand


def set_retired(root: Path, project: str, cid: str, retired: bool) -> dict:
    cand = load_candidate(root, project, cid)
    cand["retired"] = bool(retired)
    if retired:
        cand["star"] = False
    save_candidate(root, project, cand)
    return cand


def approve_latest(root: Path, project: str, cid: str, node: str, note: str = "") -> dict:
    if node not in GATE_NODES:
        raise ValueError(f"node {node!r} is not a review gate")
    cand = load_candidate(root, project, cid)
    spec = candidate_spec(root, project, cand)
    pipe = core.pipeline_grids(spec)
    ns = key_for(project, cid)
    # upstream gates must already be approved for this gate to be meaningful (each at its pipeline grid)
    for prev in GATE_NODES[: GATE_NODES.index(node)]:
        if core.latest_approved(root, ns, prev, pipe[prev][1]) is None:
            raise ValueError(f"approve {prev} before {node}")
    res_name, ngrid = pipe[node]
    art = core.latest_run(root, ns, node, ngrid)
    if art is None:
        raise ValueError(f"{node} has not been built for candidate {cid} at tier {res_name}")
    return core.record_decision(root, ns, node, art.id, "approved", note=note)


def branch_candidate(
    root: Path, project: str, parent_cid: str, from_node: str,
    overrides: dict[str, dict] | None = None, label: str = "", surface_tier: str | None = None,
    seed: int | None = None, stage_grids: dict[str, str] | None = None,
) -> dict:
    """Create a child candidate that branches from a stage of `parent_cid`.

    Same root seed and inherited upstream overrides; only curated knobs of stages at/after `from_node`
    may change. Approval decisions for gates strictly upstream of `from_node` are inherited from the
    parent, and unchanged upstream artifacts are cache hits in the child namespace.
    """
    if from_node not in config.PIPELINE:
        raise ValueError(f"unknown stage {from_node!r}")
    parent = load_candidate(root, project, parent_cid)
    start_idx = config.PIPELINE.index(from_node)
    merged = json.loads(json.dumps(parent.get("overrides") or {}))
    for node, params in (overrides or {}).items():
        if node not in config.PIPELINE:
            raise ValueError(f"unknown node {node!r} in overrides")
        if config.PIPELINE.index(node) < start_idx:
            raise ValueError(f"cannot change {node}: it is upstream of the branch stage {from_node}")
        allowed = set(CURATED_KNOBS.get(node, []))
        if not allowed:
            raise ValueError(f"node {node!r} has no curated knobs exposed for branching")
        if not params:
            continue
        bad = sorted(set(params) - allowed)
        if bad:
            raise ValueError(f"parameters {bad} are not curated knobs for {node}; choose from {sorted(allowed)}")
        resolved = core.REGISTRY[node].resolve_params({k: params[k] for k in params})
        merged.setdefault(node, {})
        for k in params:
            merged[node][k] = resolved[k]
    p_sched = parent.get("stage_grids")
    if p_sched is None:
        p_sched = config.stage_override_map(candidate_spec(root, project, parent))
    if stage_grids is not None:
        child_sched = {**p_sched, **{str(k): config.canonical_resolution(v) for k, v in stage_grids.items() if v not in (None, "", "inherit")}}
    elif surface_tier is not None:
        surf = config.canonical_resolution(surface_tier)
        child_sched = {**p_sched, "climate_pre": surf} if surf != config.canonical_resolution(parent["tier"]) else {}
    else:
        child_sched = dict(p_sched)
    cand = new_candidate(
        root, project, seed=(parent["seed"] if seed is None else seed), tier=parent["tier"],
        stage_grids=child_sched, overrides=merged, parent=parent_cid, label=label,
    )
    cand["branch_from"] = from_node
    save_candidate(root, project, cand)
    # inherit approvals of gates strictly upstream of the branch stage
    pspec = candidate_spec(root, project, parent)
    ppipe = core.pipeline_grids(pspec)
    cspec = candidate_spec(root, project, cand)
    cpipe = core.pipeline_grids(cspec)
    pns = key_for(project, parent_cid)
    cns = key_for(project, cand["id"])
    for gate in GATE_NODES:
        if config.PIPELINE.index(gate) >= start_idx:
            continue
        approved = core.latest_approved(root, pns, gate, ppipe[gate][1])
        if approved is not None:
            core.record_decision(root, cns, gate, approved.id, "approved", note=f"inherited from parent {parent_cid} (branch from {from_node})")
    return cand


# ----------------------------------------------------------------------------- comments


def comments_path(root: Path, project: str) -> Path:
    return lab_dir(root, project) / "comments.jsonl"


def list_comments(root: Path, project: str) -> list[dict]:
    p = comments_path(root, project)
    if not p.exists():
        return []
    out = []
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out


def add_comment(root: Path, project: str, text: str, candidate: str | None = None, node: str | None = None, artifact: str | None = None, tag: str = "") -> dict:
    text = (text or "").strip()
    if not text:
        raise ValueError("comment text is empty")
    rec = {"time": now(), "project": project, "candidate": candidate, "node": node, "artifact": artifact, "tag": tag or "general", "text": text}
    p = comments_path(root, project)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, sort_keys=True) + "\n")
    return rec


def feedback_digest(root: Path, project: str) -> str:
    """Markdown digest of comments + candidate states, meant to be handed to the LLM for modelling work."""
    cands = {c["id"]: c for c in list_candidates(root, project)}
    lines = [f"# Feedback digest · {project}", ""]
    by_cand: dict[str, list[dict]] = {}
    for c in list_comments(root, project):
        by_cand.setdefault(c.get("candidate") or "-", []).append(c)
    for cid, items in by_cand.items():
        cs = cands.get(cid)
        if cs:
            lines.append(f"## Candidate {cid} · seed {cs['seed']} · tier {cs['tier']} · {'★' if cs['star'] else 'unstarred'}{' · retired' if cs['retired'] else ''}")
            lines.append(f"- built: {', '.join(n['node'] + ' (' + n['state'] + ')' for n in cs['nodes'])}")
            if cs.get("metrics"):
                lines.append("- metrics: " + ", ".join(f"{k}={v}" for k, v in cs["metrics"].items()))
        else:
            lines.append(f"## Candidate {cid}")
        for c in items:
            lines.append(f"- [{c.get('time', '')}] ({c.get('tag', 'general')}{', ' + c['node'] if c.get('node') else ''}{', ' + c['artifact'][:10] if c.get('artifact') else ''}): {c['text']}")
        lines.append("")
    return "\n".join(lines) + "\n"
