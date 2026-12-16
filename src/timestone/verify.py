"""Generator verification: build the whole stage-1 pipeline for several seeds at a cheap tier, check
plausibility bands + invariants, compare against a stored baseline, and write a markdown report.

This validates the *generator* (correctness/realism of the model across samples), not an individual world.
"""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image

from . import config, core
from .render import contact_sheet

# (node, metric, lo, hi, description) plausible bands for an Earth-like stage-1 pipeline (draft tier tolerant)
CHECKS = [
    ("plates", "initial_land_fraction", 0.18, 0.36, "initial continental land fraction"),
    ("plates", "initial_continental_coverage", 0.28, 0.46, "initial continental crust coverage incl. shelves"),
    ("lithosphere", "land_fraction", 0.15, 0.36, "land fraction after tectonic history"),
    ("lithosphere", "continental_crust_fraction", 0.25, 0.50, "continental crust share after tectonic history"),
    ("lithosphere", "max_elevation_km", 4.0, 9.5, "highest tectonic elevation"),
    ("lithosphere", "mean_ocean_age_myr", 35.0, 140.0, "mean sea-floor age"),
    ("terrain", "land_fraction", 0.12, 0.34, "land fraction after erosion"),
    ("terrain", "mean_land_elevation_km", 0.4, 1.8, "mean land elevation after erosion"),
    ("terrain", "max_denudation_km", 0.5, 8.0, "maximum eroded column"),
    ("climate", "global_mean_temperature_c", 7.0, 22.0, "global mean surface temperature (C)"),
    ("climate", "land_mean_precip_mm_per_yr", 450.0, 1500.0, "mean precipitation over land (mm/yr)"),
    ("climate", "global_mean_precip_mm_per_yr", 600.0, 1400.0, "global mean precipitation (mm/yr)"),
    ("climate", "land_arid_fraction_precip_lt_300", 0.03, 0.62, "share of land drier than 300 mm/yr"),
    ("climate", "ocean_sst_anomaly_mean_abs_c", 0.05, 3.0, "mean |mixed-layer SST anomaly| from currents/cells"),
    ("climate", "ocean_evap_minus_precip_mm_per_yr", -50.0, 450.0, "net ocean evaporation minus precipitation"),
    ("hydrology", "river_cell_fraction_of_land", 0.005, 0.15, "river-network extent on land"),
    ("hydrology", "land_runoff_ratio", 0.10, 0.70, "runoff / precipitation over land (snow + soil bucket)"),
    ("hydrology", "land_mean_snowpack_max_mm", 0.0, 2500.0, "seasonal snowpack maximum over land"),
    ("biomes", "mean_aridity_index_warm_land", 0.4, 2.5, "aridity index P/PET on warm land"),
    ("minerals", "ore_grade_land_fraction_gt_threshold3", 0.0005, 0.06, "ore-grade timestone share of land"),
    ("minerals", "anomalous_land_fraction_gt_2x", 0.02, 0.35, "anomalous timestone share of land"),
]


def seed_list(base_seed: int, count: int) -> list[int]:
    out = []
    for k in range(count):
        s = core.subseed(base_seed, "verify", k) % (2**31 - 1)
        if s not in out:
            out.append(s)
    return out


def _load_artifact_for(root: Path, ns: str, node: str, grid: dict, seed: int):
    for rec in reversed(core._read_jsonl(core.runs_path(root, ns))):
        if rec.get("node") == node and rec.get("grid") == grid and (root / "store" / rec["artifact"] / "meta.json").exists():
            art = core.artifact_from_id(root, rec["artifact"])
            if art.meta.get("root_seed") == int(seed):
                return art
    return None


def run_verification(
    root: Path, project: str, seeds: int = 3, tier: str = "192x96", name: str | None = None,
    seed_values: list[int] | None = None, promote_baseline: bool = False, baseline_tolerance: float = 0.30,
    log=print, **_,
) -> dict:
    from . import nodes  # noqa: F401

    root = Path(root)
    base = config.load_spec(root, project)
    tier_name, grid = config.resolve_grid(base, tier)
    seed_vals = seed_values or seed_list(int(base["seed"]), int(seeds))
    outroot = root / "out" / project / "verify"
    name = name or datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    outdir = outroot / name
    outdir.mkdir(parents=True, exist_ok=True)
    ns = f"{project}~verify"
    log(f"verification '{name}': {len(seed_vals)} seeds at tier {tier_name} ({grid['nlon']}x{grid['nlat']}): {seed_vals}")

    per_seed: dict[int, dict[str, float]] = {}
    full: dict[int, dict[str, dict[str, float]]] = {}
    items = []
    for i, seed in enumerate(seed_vals):
        log(f"[{i + 1}/{len(seed_vals)}] building seed {seed} ...")
        spec = json.loads(json.dumps(base))
        spec["seed"] = int(seed)
        # verification forces every stage to the requested verification grid
        spec.pop("stage_grids", None)
        spec.pop("surface_resolution", None)
        spec["resolution"] = tier_name
        core.build_world(root, ns, spec, tier_name, grid, use_draft=True, log=lambda *_: None)
        vals: dict[str, float] = {}
        sheet_rgb = None
        for node, metric, lo, hi, desc in CHECKS:
            art = _load_artifact_for(root, ns, node, grid, seed)
            if art is None:
                continue
            m = art.metrics
            full.setdefault(seed, {})[node] = {k: float(v) for k, v in m.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}
            if metric in m and isinstance(m[metric], (int, float)):
                vals[f"{node}.{metric}"] = float(m[metric])
            if node == "lithosphere" and sheet_rgb is None:
                pv = art.path / "review" / "preview_relief.png"
                if pv.exists():
                    sheet_rgb = np.asarray(Image.open(pv).convert("RGB")).astype(np.float64) / 255.0
        per_seed[seed] = vals
        if sheet_rgb is not None:
            items.append((f"seed {seed} · land {vals.get('lithosphere.land_fraction', float('nan')):.3f}", sheet_rgb))

    # evaluate checks
    results = []
    for node, metric, lo, hi, desc in CHECKS:
        key = f"{node}.{metric}"
        vals = [per_seed[s].get(key) for s in seed_vals]
        vals_ok = [v for v in vals if v is not None]
        if not vals_ok:
            results.append({"node": node, "metric": metric, "key": key, "lo": lo, "hi": hi, "desc": desc, "median": None, "min": None, "max": None, "passed": 0, "total": len(seed_vals), "status": "missing"})
            continue
        med = float(np.median(vals_ok))
        passed = sum(1 for v in vals_ok if lo <= v <= hi)
        status = "pass" if passed == len(seed_vals) else ("warn" if passed >= max(1, len(seed_vals) - 1) and passed > 0 else "fail")
        results.append({"node": node, "metric": metric, "key": key, "lo": lo, "hi": hi, "desc": desc, "median": med, "min": float(min(vals_ok)), "max": float(max(vals_ok)), "passed": passed, "total": len(seed_vals), "status": status})

    # invariants (per seed, cheap sanity)
    invariants = []
    for seed in seed_vals:
        v = per_seed[seed]
        if "terrain.land_fraction" in v and "plates.initial_land_fraction" in v:
            invariants.append({"seed": seed, "name": "erosion does not create land", "ok": v["terrain.land_fraction"] <= v["plates.initial_land_fraction"] + 0.02})
        if "climate.land_mean_precip_mm_per_yr" in v:
            invariants.append({"seed": seed, "name": "precipitation positive", "ok": v["climate.land_mean_precip_mm_per_yr"] > 0})
        if "minerals.ore_grade_land_fraction_gt_threshold3" in v:
            invariants.append({"seed": seed, "name": "timestone rich deposits are rare", "ok": v["minerals.ore_grade_land_fraction_gt_threshold3"] < 0.25})
        f = full.get(seed, {})
        wb = f.get("climate", {}).get("global_water_balance_evap_minus_precip_mm_per_yr")
        if wb is not None:
            invariants.append({"seed": seed, "name": "global water balance residual under 150 mm/yr", "ok": abs(wb) < 150.0})
        rr = f.get("hydrology", {}).get("land_runoff_ratio")
        if rr is not None:
            invariants.append({"seed": seed, "name": "land runoff ratio between 0 and 1", "ok": 0.0 <= rr <= 1.0})
        for key, name in (("snowmelt_share_of_land_runoff", "snowmelt share of runoff in [0,1]"), ("snow_precip_share_of_land_precip", "snow share of precipitation in [0,1]")):
            sv = f.get("hydrology", {}).get(key)
            if sv is not None:
                invariants.append({"seed": seed, "name": name, "ok": 0.0 <= sv <= 1.0})
        sst = f.get("climate", {}).get("ocean_sst_anomaly_mean_abs_c")
        if sst is not None:
            invariants.append({"seed": seed, "name": "ocean SST anomaly moderate (0.02..4 C mean abs)", "ok": 0.02 <= sst <= 4.0})
        if "hydrology.land_mean_runoff_mm_per_yr" in v and "hydrology.land_mean_precip_mm_per_yr" in v:
            invariants.append({"seed": seed, "name": "runoff does not exceed precipitation", "ok": v["hydrology.land_mean_runoff_mm_per_yr"] <= v["hydrology.land_mean_precip_mm_per_yr"] * 1.02})
    inv_fail = [x for x in invariants if not x["ok"]]

    # baseline comparison (median shifts)
    baseline_path = outroot / "baseline.json"
    baseline_diff = []
    current_medians = {r["key"]: r["median"] for r in results if r["median"] is not None}
    if baseline_path.exists() and not promote_baseline:
        try:
            base_med = json.loads(baseline_path.read_text()).get("medians", {})
        except Exception:
            base_med = {}
        for key, cur in current_medians.items():
            if key in base_med and base_med[key] is not None:
                old = float(base_med[key])
                denom = max(abs(old), 1e-6)
                rel = (cur - old) / denom
                if abs(rel) > baseline_tolerance:
                    baseline_diff.append({"key": key, "baseline": old, "current": cur, "rel_change": rel})
        baseline_status = "compared" if base_med else "no-baseline"
    else:
        baseline_status = "promoted" if promote_baseline else "no-baseline"

    summary = {
        "project": project,
        "name": name,
        "created": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "tier": tier_name,
        "grid": grid,
        "seeds": [int(s) for s in seed_vals],
        "results": results,
        "invariants": invariants,
        "invariant_failures": len(inv_fail),
        "baseline_status": baseline_status,
        "baseline_diff": baseline_diff,
        "counts": {s: sum(1 for r in results if r["status"] == s) for s in ("pass", "warn", "fail", "missing")},
    }
    (outdir / "summary.json").write_text(json.dumps(summary, indent=1))
    if promote_baseline:
        baseline_path.write_text(json.dumps({"created": summary["created"], "seeds": summary["seeds"], "tier": tier_name, "medians": current_medians}, indent=1))

    if items:
        contact_sheet(outdir / "contact_sheet.png", items, cols=2, thumb_w=420)

    # markdown report
    lines = [f"# Generator verification · {project} · {name}", ""]
    lines.append(f"- tier **{tier_name}** ({grid['nlon']}×{grid['nlat']}), seeds: {', '.join(str(s) for s in seed_vals)}")
    c = summary["counts"]
    lines.append(f"- checks: **{c['pass']} pass, {c['warn']} warn, {c['fail']} fail, {c['missing']} missing**; invariant failures: {len(inv_fail)}; baseline: {baseline_status}")
    lines.append("")
    if items:
        lines += ["![contact sheet](contact_sheet.png)", ""]
    lines += ["## Checks", "", "| status | metric | plausible band | median | range across seeds | seeds in band |", "|---|---|---|---|---|---|"]
    for r in results:
        if r["median"] is None:
            lines.append(f"| {r['status']} | `{r['key']}` | {r['lo']} – {r['hi']} | – | – | 0/{r['total']} |")
        else:
            lines.append(f"| {r['status']} | `{r['key']}` | {r['lo']} – {r['hi']} | {r['median']:.4g} | {r['min']:.4g} – {r['max']:.4g} | {r['passed']}/{r['total']} |")
    lines.append("")
    if invariants:
        lines += ["## Invariants", ""]
        for x in invariants:
            lines.append(f"- {'ok' if x['ok'] else 'FAIL'} · seed {x['seed']} · {x['name']}")
        lines.append("")
    if baseline_diff:
        lines += ["## Changes vs baseline", "", "| metric | baseline median | current median | relative change |", "|---|---|---|---|"]
        for d in baseline_diff:
            lines.append(f"| `{d['key']}` | {d['baseline']:.4g} | {d['current']:.4g} | {d['rel_change']:+.1%} |")
        lines.append("")
    lines += ["## Per-seed metrics", "", "| seed | " + " | ".join(r["key"].split(".")[1] for r in results) + " |", "|---" * (len(results) + 1) + "|"]
    for seed in seed_vals:
        v = per_seed[seed]
        lines.append(f"| {seed} | " + " | ".join(f"{v.get(r['key'], float('nan')):.3g}" if r["key"] in v else "–" for r in results) + " |")
    lines.append("")
    (outdir / "report.md").write_text("\n".join(lines))
    log(f"verification done: {c['pass']} pass / {c['warn']} warn / {c['fail']} fail -> {outdir / 'report.md'}")
    return {
        "name": name,
        "dir": str(outdir),
        "report": f"/api/lab/{project}/verify/{name}/report",
        "report_file": str(outdir / "report.md"),
        "summary": summary,
        "counts": c,
        "invariant_failures": len(inv_fail),
    }
