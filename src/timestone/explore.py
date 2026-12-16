"""Seed exploration: build draft candidates for several root seeds and render a contact sheet + summary."""
from __future__ import annotations

import html
import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

from . import config, core
from .config import PIPELINE
from .render import contact_sheet

PREVIEW_BY_NODE = {
    "system": "preview_insolation.png",
    "lithosphere": "preview_relief.png",
    "terrain": "preview_relief.png",
    "climate": "preview_precipitation.png",
    "hydrology": "preview_rivers.png",
    "biomes": "preview_biomes.png",
    "minerals": "preview_timestone.png",
    "export": "contact_sheet.png",
}
KEY_METRIC = {
    "system": "global_mean_insolation_w_m2",
    "lithosphere": "land_fraction",
    "terrain": "land_fraction",
    "climate": "land_mean_precip_mm_per_yr",
    "hydrology": "river_cells",
    "biomes": "largest_biome",
    "minerals": "ore_grade_land_fraction_gt_threshold3",
    "export": "layers",
}


def candidate_seeds(base: int, count: int) -> list[int]:
    out = []
    for k in range(count):
        s = core.subseed(base, "explore", k) % (2**31 - 1)
        if s not in out:
            out.append(s)
    return out


def explore_node(root: Path, world: str, node: str, seeds: str = "", count: int = 6, tier: str = "192x96", base_seed: int | None = None, force: bool = False) -> Path:
    from . import nodes  # noqa: F401  register nodes

    root = Path(root)
    if node not in PIPELINE:
        raise SystemExit(f"unknown node {node!r}")
    spec0 = config.load_spec(root, world)
    tier_name, grid = config.resolve_grid(spec0, tier)
    if seeds.strip():
        seed_list = [int(s) for s in seeds.replace(" ", "").split(",") if s]
    else:
        b = base_seed if base_seed is not None else int(spec0["seed"])
        seed_list = candidate_seeds(b, count)
    scratch = f"{world}__explore"
    outdir = root / "out" / world / "explore" / node
    outdir.mkdir(parents=True, exist_ok=True)

    rows = []
    items = []
    for seed in seed_list:
        spec = json.loads(json.dumps(spec0))
        spec["seed"] = int(seed)
        # scratch exploration forces every explored stage to the requested grid
        spec.pop("stage_grids", None)
        spec.pop("surface_resolution", None)
        spec["resolution"] = tier_name
        core.build_world(root, scratch, spec, tier_name, grid, to=node, use_draft=True, force=force, log=lambda *_: None)
        # latest built artifact for this root seed at this grid
        art = None
        for rec in reversed(core._read_jsonl(core.runs_path(root, scratch))):
            if rec.get("node") == node and rec.get("grid") == grid:
                cand = core.artifact_from_id(root, rec["artifact"])
                if cand.meta.get("root_seed") == int(seed):
                    art = cand
                    break
        if art is None:
            continue
        metrics = art.metrics
        keym = KEY_METRIC.get(node, "")
        val = metrics.get(keym, "")
        pv = art.path / "review" / PREVIEW_BY_NODE.get(node, "contact_sheet.png")
        if pv.exists():
            rgb = np.asarray(Image.open(pv).convert("RGB")).astype(np.float64) / 255.0
            cap = f"seed {seed} · {keym}={val if isinstance(val, str) else round(float(val), 4) if isinstance(val, (int, float)) else val}"
            items.append((cap, rgb))
        rows.append({"seed": int(seed), "artifact": art.id, "key_metric": keym, "key_value": val, "elapsed_s": art.meta.get("elapsed_s"), "metrics": metrics})

    sheet = outdir / "contact_sheet.png"
    contact_sheet(sheet, items, cols=3, thumb_w=420)

    # summary html + json
    head = "".join(f"<th>{html.escape(str(k))}</th>" for k in ("seed", "key_metric", "key_value", "land_fraction", "elapsed_s"))
    body = ""
    for r in rows:
        m = r["metrics"]
        body += "<tr>" + "".join(
            f"<td>{html.escape(str(x))}</td>"
            for x in (r["seed"], r["key_metric"], r["key_value"], m.get("land_fraction", ""), r.get("elapsed_s", ""))
        ) + "</tr>"
    md = f"""# Seed exploration · {world} · {node} · tier {tier_name} ({grid['nlon']}×{grid['nlat']})

Candidates were built under the scratch world `{scratch}` so they do not affect the main world's runs.

![contact sheet](contact_sheet.png)

| seed | key metric | value | land fraction | build s |
|---|---|---|---|---|
""" + "\n".join(f"| {r['seed']} | {r['key_metric']} | {r['key_value']} | {r['metrics'].get('land_fraction', '')} | {r.get('elapsed_s', '')} |" for r in rows) + "\n"
    (outdir / "summary.md").write_text(md)
    (outdir / "summary.json").write_text(json.dumps({"world": world, "node": node, "tier": tier_name, "grid": grid, "candidates": rows}, indent=1, default=str))
    (outdir / "index.html").write_text(
        "<!doctype html><meta charset='utf-8'><title>explore " + html.escape(node) + "</title>"
        "<style>body{background:#0e1218;color:#d9e0ea;font:14px system-ui;padding:20px}img{max-width:100%;border:1px solid #232c3a;border-radius:8px}"
        "table{border-collapse:collapse;margin-top:16px}td,th{border:1px solid #232c3a;padding:4px 8px;text-align:left;font-size:12px}</style>"
        f"<h2>{html.escape(world)} · {html.escape(node)} · {tier_name} {grid['nlon']}×{grid['nlat']}</h2>"
        f"<p>Use a seed from the table with <code>ts build {html.escape(world)} --tier {tier_name} --use-draft</code> after setting it in world.toml, or copy it as the root seed.</p>"
        f"<img src='contact_sheet.png'><table><tr>{head}</tr>{body}</table>"
    )
    return outdir / "index.html"
