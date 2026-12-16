"""Local web app server: read-only data API, lab (candidates/jobs/comments/verification) and the static frontend."""
from __future__ import annotations

import json
import re
import secrets
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles

from . import config, core, fields, gc, jobs, lab, region
from . import nodes  # noqa: F401  (registers all nodes for lab summaries)

VIEWER_DIR = Path(__file__).parent / "viewer"
GATE_NODES = {"lithosphere", "terrain", "climate"}


def _artifact_urls(world: str, aid: str) -> dict:
    base = f"/api/world/{world}/artifact/{aid}"
    return {"contact_sheet": f"{base}/review/contact_sheet.png", "report": f"{base}/review/report.md", "base": base}


def create_app(root: Path) -> FastAPI:
    root = Path(root).expanduser().resolve()
    app = FastAPI(title="Timestone viewer + lab", docs_url=None, redoc_url=None)

    @app.middleware("http")
    async def no_cache_frontend(request: Request, call_next):
        response = await call_next(request)
        path = request.url.path
        if not path.startswith("/api/") and (path in ("/", "/lab.html", "/index.html") or path.endswith((".js", ".css", ".html"))):
            response.headers["Cache-Control"] = "no-store, max-age=0"
            response.headers["Pragma"] = "no-cache"
        return response

    def spec_for(key: str) -> dict:
        if "~" in key:
            spec = lab.spec_for_key(root, key)
        elif (root / "worlds" / key / "world.toml").exists():
            spec = config.load_spec(root, key)
        else:
            spec = None
        if spec is None:
            raise HTTPException(404, f"unknown world or candidate {key!r}")
        return spec

    def project_or_404(project: str) -> None:
        if not (root / "worlds" / project / "world.toml").exists():
            raise HTTPException(404, f"unknown project {project!r}")

    # ------------------------------------------------------------------ worlds / candidates browsing

    @app.get("/api/worlds")
    def worlds():
        out = []
        for name in lab.list_projects(root):
            try:
                spec = config.load_spec(root, name)
                tier, grid = config.resolve_grid(spec, None)
            except Exception as exc:
                out.append({"name": name, "label": f"{name} (invalid: {exc})", "error": str(exc)})
                continue
            exp = core.latest_run(root, name, "export", grid) or core.latest_run(root, name, "export", None)
            out.append({"name": name, "label": f"{name} · project ({tier})", "project": name, "seed": spec["seed"], "tier": tier, "grid": grid,
                        "export_artifact": exp.id if exp else None, "export_tier": tier if exp else None})
            try:
                for c in lab.list_candidates(root, name, include_retired=False):
                    out.append({"name": c["key"], "label": f"{name} · {c['id']} · {c['tier']}" + (" ★" if c["star"] else ""), "project": name,
                                "candidate": c["id"], "seed": c["seed"], "tier": c["tier"], "grid": c["grid"],
                                "export_artifact": next((n["artifact"] for n in c["nodes"] if n["node"] == "export"), None), "export_tier": c["tier"]})
            except Exception:
                pass
        return {"worlds": out}

    @app.get("/api/world/{world}/export")
    def export(world: str, artifact: str | None = None):
        spec = spec_for(world)
        tier0, grid0 = config.resolve_grid(spec, None)
        if artifact:
            try:
                art = core.artifact_from_id(root, artifact)
            except FileNotFoundError:
                raise HTTPException(404, "unknown artifact")
            if art.meta.get("node") != "export":
                raise HTTPException(400, "not an export artifact")
        else:
            grid = grid0
            art = core.latest_run(root, world, "export", grid) or core.latest_run(root, world, "export", None)
            if art is None:
                raise HTTPException(404, "no export artifact yet; build the world first")
        manifest = json.loads((art.path / "layers.json").read_text())
        aid = art.id
        for layer in manifest["layers"]:
            layer["image"] = f"/api/world/{world}/artifact/{aid}/{layer['image']}"
        manifest.update({"world": world, "artifact": aid, "tier": f"{art.meta.get('grid', grid0)['nlon']}x{art.meta.get('grid', grid0)['nlat']}", "seed": spec["seed"],
                         "grid": art.meta.get("grid"), "inputs": art.meta.get("inputs", {}), "artifact_urls": _artifact_urls(world, aid)})
        return manifest

    @app.get("/api/world/{world}/artifacts")
    def artifacts(world: str, artifact: str | None = None):
        spec = spec_for(world)
        tier, grid = config.resolve_grid(spec, None)
        if artifact:
            try:
                ref = core.artifact_from_id(root, artifact)
                grid = ref.meta.get("grid", grid)
            except FileNotFoundError:
                raise HTTPException(404, "unknown artifact")
        exp = core.latest_run(root, world, "export", grid) or core.latest_run(root, world, "export", None)
        if exp is not None:
            grid = exp.meta.get("grid", grid)
        runs = core._read_jsonl(core.runs_path(root, world))
        entries = []
        for node in config.PIPELINE:
            found = None
            for rec in reversed(runs):
                if rec.get("node") != node or rec.get("grid") != grid:
                    continue
                if (root / "store" / rec["artifact"] / "meta.json").exists():
                    found = core.artifact_from_id(root, rec["artifact"])
                    break
            if found is None:
                continue
            state = core.approval_state(root, world, found)
            dec_note = ""
            for rec in core._read_jsonl(core.ledger_path(root, world)):
                if rec.get("artifact") == found.id and rec.get("node") == node:
                    dec_note = rec.get("note", "")
            rdir = found.path / "review"
            entries.append({"node": node, "artifact": found.id, "tier": f"{found.meta.get('grid', grid)['nlon']}x{found.meta.get('grid', grid)['nlat']}", "gate": node in GATE_NODES, "state": state,
                            "note": dec_note, "elapsed_s": found.meta.get("elapsed_s"),
                            "has_contact_sheet": (rdir / "contact_sheet.png").exists(), "has_report": (rdir / "report.md").exists(),
                            "urls": _artifact_urls(world, found.id)})
        return {"world": world, "tier": tier, "grid": grid, "export": exp.id if exp else None, "nodes": entries}

    @app.post("/api/world/{world}/decisions")
    async def decision(world: str, request: Request):
        spec_for(world)
        body = await request.json()
        try:
            rec = core.record_decision(root, world, str(body["node"]), str(body["artifact"]), str(body["decision"]), str(body.get("note", "")))
        except Exception as exc:
            raise HTTPException(400, str(exc))
        return JSONResponse({"ok": True, "record": rec})

    @app.get("/api/world/{world}/artifact/{aid}/mapfields")
    def artifact_mapfields(world: str, aid: str):
        if "/" in aid or "\\" in aid or ".." in aid or not aid:
            raise HTTPException(400, "bad artifact id")
        try:
            art = core.artifact_from_id(root, aid)
        except FileNotFoundError:
            raise HTTPException(404, "unknown artifact")
        items = fields.manifest_fields(art, world)
        if art.meta.get("node") == "export":
            # also expose climate-stage vector/SST layers on the export map (from the export's climate input)
            cid = (art.meta.get("inputs") or {}).get("climate")
            if cid:
                try:
                    cart = core.artifact_from_id(root, cid)
                    have = {f["id"] for f in items}
                    for f in fields.manifest_fields(cart, world):
                        if f["id"] in ("ocean_currents", "winds") and f["id"] not in have:
                            gf = dict(f)
                            gf["default_overlay"] = False
                            items.append(gf)
                except Exception:
                    pass
        return {"artifact": aid, "node": art.meta.get("node"), "fields": items}

    @app.get("/api/world/{world}/artifact/{aid}/mapfield/{field_id}.png")
    def artifact_mapfield(world: str, aid: str, field_id: str):
        if "/" in aid or "\\" in aid or ".." in aid or not aid:
            raise HTTPException(400, "bad artifact id")
        import re
        if not re.fullmatch(r"[A-Za-z0-9_]+", field_id):
            raise HTTPException(400, "bad field id")
        try:
            art = core.artifact_from_id(root, aid)
        except FileNotFoundError:
            raise HTTPException(404, "unknown artifact")
        try:
            png = fields.render_field_png(art, field_id)
        except KeyError as exc:
            raise HTTPException(404, str(exc))
        except Exception as exc:
            raise HTTPException(500, f"field render failed: {type(exc).__name__}: {exc}")
        return Response(content=png, media_type="image/png", headers={"Cache-Control": "public, max-age=3600"})

    @app.get("/api/world/{world}/artifact/{aid}/{relpath:path}")
    def artifact_file(world: str, aid: str, relpath: str):
        if "/" in aid or "\\" in aid or ".." in aid or not aid:
            raise HTTPException(400, "bad artifact id")
        base = (root / "store" / aid).resolve()
        target = (base / relpath).resolve()
        if not str(target).startswith(str(base) + "/"):
            raise HTTPException(403, "forbidden")
        if not target.is_file():
            raise HTTPException(404, "not found")
        media = {".png": "image/png", ".json": "application/json", ".md": "text/plain; charset=utf-8"}.get(target.suffix)
        return FileResponse(target, media_type=media)

    # ------------------------------------------------------------------ regional refinement tiles

    def _region_payload(world: str, rec: dict) -> dict | None:
        try:
            art = core.artifact_from_id(root, rec["artifact"])
        except FileNotFoundError:
            return None
        try:
            manifest = region.region_manifest(root, world, rec["artifact"])
        except Exception:
            return None
        aid = art.id
        for layer in manifest.get("layers", []):
            layer["image"] = f"/api/world/{world}/artifact/{aid}/{layer['image']}"
        manifest.update({
            "id": rec["id"], "artifact": aid, "label": rec.get("label", ""),
            "parent": rec.get("parent", "world"), "parent_artifact": rec.get("parent_artifact"),
            "parent_chain": rec.get("parent_chain"), "depth": rec.get("depth", 1),
            "window": rec.get("window"), "bounds": rec.get("bounds"), "core_bounds": rec.get("core_bounds"),
            "halo_cells": rec.get("halo_cells"), "resolution": rec.get("resolution"), "grid": art.meta.get("grid"),
            "created": rec.get("created"), "metrics": art.meta.get("metrics", {}),
            "provenance": manifest.get("provenance", {}),
            "report_url": f"/api/world/{world}/artifact/{aid}/review/report.md",
            "preview_url": f"/api/world/{world}/artifact/{aid}/review/preview_relief.png",
        })
        return manifest

    @app.get("/api/world/{world}/regions")
    def regions(world: str):
        spec_for(world)
        out = []
        for rec in region.list_regions(root, world):
            payload = _region_payload(world, rec)
            if payload is not None:
                out.append(payload)
        return {"world": world, "regions": out}

    @app.get("/api/world/{world}/regions/{rid}")
    def region_detail(world: str, rid: str):
        spec_for(world)
        try:
            rec = region.get_region(root, world, rid)
        except KeyError:
            raise HTTPException(404, f"unknown region {rid!r}")
        payload = _region_payload(world, rec)
        if payload is None:
            raise HTTPException(404, "region artifact was evicted from the store")
        return payload

    @app.post("/api/world/{world}/regions")
    async def region_create(world: str, request: Request):
        spec_for(world)
        body = await request.json() if await request.body() else {}
        parsed = lab.parse_key(world)
        project = parsed[0] if parsed else world
        project_or_404(project)
        window = body.get("window") or {}
        try:
            region._parse_window(window)
            res = config.canonical_resolution(body.get("resolution", "1536x768"))
        except Exception as exc:
            raise HTTPException(400, str(exc))
        active = [j for j in jobs.list_jobs(root, project) if j.get("status") in ("queued", "running") and j.get("type") == "refine" and j.get("world") == world]
        if active:
            raise HTTPException(409, "a refinement job for this world is already running")
        rec = jobs.create_job(root, project, "refine", world=world, window=window, resolution=res,
                              parent_region=body.get("parent_region") or None, halo_cells=body.get("halo_cells"),
                              params=body.get("params") or None, label=str(body.get("label", "")))
        jobs.launch_job(root, project, rec["id"])
        return {"job": rec}

    @app.get("/api/lab/{project}/regions")
    def lab_regions(project: str):
        project_or_404(project)
        out = []
        for wpath in sorted((root / "worlds").glob(f"{project}~*")):
            if wpath.is_dir():
                for rec in region.list_regions(root, wpath.name):
                    out.append({**{k: rec.get(k) for k in ("id", "world", "parent", "parent_chain", "depth", "window", "bounds", "resolution", "label", "created", "artifact")},
                                "preview_url": f"/api/world/{wpath.name}/artifact/{rec['artifact']}/review/preview_relief.png"})
        return {"project": project, "regions": out}

    # ------------------------------------------------------------------ lab API

    @app.post("/api/lab/projects")
    async def lab_new_project(request: Request):
        body = await request.json() if await request.body() else {}
        name = str(body.get("name", "")).strip()
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,40}", name):
            raise HTTPException(400, "project name must be 1-41 letters/digits/underscore/hyphen")
        wdir = root / "worlds" / name
        if wdir.exists():
            raise HTTPException(409, f"project {name!r} already exists")
        try:
            res = config.canonical_resolution(body.get("resolution", "384x192"))
        except Exception as exc:
            raise HTTPException(400, str(exc))
        seed = int(body.get("seed") or (secrets.randbelow(2**31 - 1) + 1))
        from .cli import WORLD_TEMPLATE

        text = WORLD_TEMPLATE.replace('name = "{name}"', f'name = "{name}"').replace("seed = {seed}", f"seed = {seed}")
        text = text.replace('resolution = "192x96"', f'resolution = "{res}"')
        wdir.mkdir(parents=True, exist_ok=False)
        (wdir / "world.toml").write_text(text)
        return {"project": name, "world": name, "seed": seed, "resolution": res}

    @app.get("/api/lab/{project}")
    def lab_project(project: str):
        project_or_404(project)
        base = config.load_spec(root, project)
        tier, grid = config.resolve_grid(base, None)
        cands = lab.list_candidates(root, project)
        active = [j for j in jobs.list_jobs(root, project) if j.get("status") in ("queued", "running")]
        base_surface, base_surface_grid = config.resolve_grid({**base, "resolution": base.get("surface_resolution", base.get("resolution", base.get("tier", "192x96")))}, None)
        return {"project": project, "base_tier": tier, "base_grid": grid,
                "base_schedule": config.stage_override_map(base),
                "base_surface_tier": base_surface, "base_surface_grid": base_surface_grid, "seed": base["seed"],
                "tiers": list(config.TIERS), "knobs": lab.curated_knobs(), "stages": config.PIPELINE,
                "candidates": cands, "active_jobs": active, "verifications": list_verifications(project),
                "stars": sum(1 for c in cands if c["star"])}

    @app.post("/api/lab/{project}/candidates")
    async def lab_new_candidate(project: str, request: Request):
        project_or_404(project)
        body = await request.json() if await request.body() else {}
        try:
            cand = lab.new_candidate(root, project, seed=body.get("seed"), tier=body.get("tier"), overrides=body.get("overrides"), parent=body.get("parent"), surface_tier=body.get("surface_tier"), stage_grids=body.get("stage_grids"))
        except Exception as exc:
            raise HTTPException(400, str(exc))
        return {"candidate": lab.candidate_summary(root, project, cand)}

    @app.get("/api/lab/{project}/candidates/{cid}")
    def lab_candidate(project: str, cid: str):
        project_or_404(project)
        try:
            cand = lab.load_candidate(root, project, cid)
        except FileNotFoundError:
            raise HTTPException(404, "unknown candidate")
        summary = lab.candidate_summary(root, project, cand)
        summary["comments"] = [c for c in lab.list_comments(root, project) if c.get("candidate") == cid]
        summary["overrides"] = cand.get("overrides") or {}
        try:
            summary["plan"] = lab.plan_candidate(root, project, cid, use_draft=True)
        except Exception:
            summary["plan"] = None
        summary["jobs"] = [j for j in jobs.list_jobs(root, project)
                           if j.get("candidate") == cid or (j.get("type") == "refine" and j.get("world") == summary["key"])][:8]
        return summary

    @app.post("/api/lab/{project}/candidates/{cid}/star")
    async def lab_star(project: str, cid: str, request: Request):
        project_or_404(project)
        body = await request.json()
        try:
            cand = lab.set_star(root, project, cid, bool(body.get("star", True)))
        except FileNotFoundError:
            raise HTTPException(404, "unknown candidate")
        return {"candidate": lab.candidate_summary(root, project, cand)}

    @app.post("/api/lab/{project}/candidates/{cid}/retire")
    async def lab_retire(project: str, cid: str, request: Request):
        project_or_404(project)
        body = await request.json()
        try:
            cand = lab.set_retired(root, project, cid, bool(body.get("retired", True)))
        except FileNotFoundError:
            raise HTTPException(404, "unknown candidate")
        if body.get("note"):
            lab.add_comment(root, project, str(body["note"]), candidate=cid, tag="retire")
        return {"candidate": lab.candidate_summary(root, project, cand)}

    @app.post("/api/lab/{project}/candidates/{cid}/reroll")
    async def lab_reroll(project: str, cid: str):
        project_or_404(project)
        try:
            old = lab.load_candidate(root, project, cid)
        except FileNotFoundError:
            raise HTTPException(404, "unknown candidate")
        new = lab.new_candidate(root, project, seed=None, tier=old.get("tier"), surface_tier=old.get("surface_tier"), stage_grids=old.get("stage_grids"), overrides=old.get("overrides"), parent=cid)
        return {"candidate": lab.candidate_summary(root, project, new)}

    @app.post("/api/lab/{project}/candidates/{cid}/branch")
    async def lab_branch(project: str, cid: str, request: Request):
        project_or_404(project)
        body = await request.json() if await request.body() else {}
        try:
            cand = lab.branch_candidate(
                root, project, cid, str(body.get("from_node", "terrain")),
                overrides=body.get("overrides") or {}, label=str(body.get("label", "")),
                surface_tier=body.get("surface_tier"), seed=body.get("seed"), stage_grids=body.get("stage_grids"),
            )
        except Exception as exc:
            raise HTTPException(400, str(exc))
        job = None
        try:
            if body.get("run", True) and jobs.active_job_for(root, project, cand["id"]) is None:
                to = str(body.get("to") or cand.get("branch_from") or "terrain")
                job = jobs.create_job(root, project, "build", candidate=cand["id"], to=to, use_draft=bool(body.get("use_draft", True)))
                jobs.launch_job(root, project, job["id"])
        except Exception as exc:
            raise HTTPException(400, str(exc))
        return {"candidate": lab.candidate_summary(root, project, cand), "job": job}

    @app.post("/api/lab/{project}/candidates/{cid}/run")
    async def lab_run(project: str, cid: str, request: Request):
        project_or_404(project)
        body = await request.json()
        to = body.get("to")
        if to not in config.PIPELINE:
            raise HTTPException(400, f"unknown target node {to!r}")
        try:
            lab.load_candidate(root, project, cid)
        except FileNotFoundError:
            raise HTTPException(404, "unknown candidate")
        if jobs.active_job_for(root, project, cid) is not None:
            raise HTTPException(409, "a job for this candidate is already running")
        rec = jobs.create_job(root, project, "build", candidate=cid, to=to, force=bool(body.get("force", False)), use_draft=bool(body.get("use_draft", True)))
        jobs.launch_job(root, project, rec["id"])
        return {"job": rec}

    @app.post("/api/lab/{project}/candidates/{cid}/advance")
    async def lab_advance(project: str, cid: str, request: Request):
        project_or_404(project)
        body = await request.json()
        try:
            rec = lab.approve_latest(root, project, cid, str(body["node"]), note=str(body.get("note", "")))
        except Exception as exc:
            raise HTTPException(400, str(exc))
        job = None
        run_to = body.get("run")
        if run_to:
            if run_to not in config.PIPELINE:
                raise HTTPException(400, f"unknown target node {run_to!r}")
            if jobs.active_job_for(root, project, cid) is None:
                job = jobs.create_job(root, project, "build", candidate=cid, to=run_to)
                jobs.launch_job(root, project, job["id"])
        cand = lab.load_candidate(root, project, cid)
        return {"decision": rec, "job": job, "candidate": lab.candidate_summary(root, project, cand)}

    @app.get("/api/lab/{project}/candidates/{cid}/plan")
    def lab_plan(project: str, cid: str, stage: str | None = None, grid: str | None = None, use_draft: bool = True):
        project_or_404(project)
        try:
            lab.load_candidate(root, project, cid)
            overrides = {stage: grid} if (stage and grid) else None
            if stage and stage not in config.PIPELINE:
                raise ValueError(f"unknown stage {stage!r}")
            return lab.plan_candidate(root, project, cid, use_draft=use_draft, stage_overrides=overrides)
        except FileNotFoundError:
            raise HTTPException(404, "unknown candidate")
        except Exception as exc:
            raise HTTPException(400, str(exc))

    @app.post("/api/lab/{project}/candidates/{cid}/stage-grid")
    async def lab_stage_grid(project: str, cid: str, request: Request):
        project_or_404(project)
        body = await request.json() if await request.body() else {}
        node = str(body.get("node", ""))
        try:
            lab.load_candidate(root, project, cid)
            cand = lab.set_stage_grid(root, project, cid, node, body.get("grid"))
            return {"candidate": lab.candidate_summary(root, project, cand),
                    "plan": lab.plan_candidate(root, project, cid)}
        except FileNotFoundError:
            raise HTTPException(404, "unknown candidate")
        except Exception as exc:
            raise HTTPException(400, str(exc))

    @app.post("/api/lab/{project}/candidates/{cid}/comments")
    async def lab_comment(project: str, cid: str, request: Request):
        project_or_404(project)
        body = await request.json()
        try:
            rec = lab.add_comment(root, project, str(body.get("text", "")), candidate=cid, node=body.get("node"), artifact=body.get("artifact"), tag=str(body.get("tag", "general")))
        except Exception as exc:
            raise HTTPException(400, str(exc))
        return {"comment": rec}

    @app.get("/api/lab/{project}/feedback")
    def lab_feedback(project: str):
        project_or_404(project)
        return JSONResponse({"markdown": lab.feedback_digest(root, project), "comments": lab.list_comments(root, project)})

    # ------------------------------------------------------------------ jobs

    @app.get("/api/lab/{project}/jobs/{jid}")
    def job_status(project: str, jid: str):
        project_or_404(project)
        try:
            rec = jobs.load_job(root, project, jid)
        except FileNotFoundError:
            raise HTTPException(404, "unknown job")
        rec["log"] = jobs.job_log_tail(root, project, jid, lines=40)
        return rec

    @app.post("/api/lab/{project}/jobs/{jid}/cancel")
    async def job_cancel(project: str, jid: str):
        project_or_404(project)
        try:
            rec = jobs.cancel_job(root, project, jid)
        except FileNotFoundError:
            raise HTTPException(404, "unknown job")
        return rec

    # ------------------------------------------------------------------ verification

    def list_verifications(project: str) -> list[dict]:
        vdir = root / "out" / project / "verify"
        out = []
        if vdir.exists():
            for d in sorted(vdir.iterdir(), reverse=True):
                sp = d / "summary.json"
                if not d.is_dir() or not sp.exists():
                    continue
                try:
                    s = json.loads(sp.read_text())
                except Exception:
                    continue
                out.append({"name": d.name, "created": s.get("created"), "tier": s.get("tier"), "seeds": s.get("seeds"),
                            "counts": s.get("counts"), "invariant_failures": s.get("invariant_failures"),
                            "report": f"/api/lab/{project}/verify/{d.name}/report", "contact_sheet": f"/api/lab/{project}/verify/{d.name}/contact_sheet.png"})
        return out

    @app.post("/api/lab/{project}/verify")
    async def lab_verify(project: str, request: Request):
        project_or_404(project)
        body = await request.json() if await request.body() else {}
        seeds = int(body.get("seeds", 3))
        if not (1 <= seeds <= 20):
            raise HTTPException(400, "seeds must be between 1 and 20")
        active = [j for j in jobs.list_jobs(root, project) if j.get("status") in ("queued", "running") and j.get("type") == "verify"]
        if active:
            raise HTTPException(409, "a verification run is already active")
        rec = jobs.create_job(root, project, "verify", seeds=seeds, tier=config.canonical_resolution(body.get("tier", "192x96")))
        jobs.launch_job(root, project, rec["id"])
        return {"job": rec}

    @app.get("/api/lab/{project}/verify/{name}/report")
    def verify_report(project: str, name: str):
        project_or_404(project)
        if "/" in name or "\\" in name or ".." in name:
            raise HTTPException(400, "bad name")
        p = root / "out" / project / "verify" / name / "report.md"
        if not p.is_file():
            raise HTTPException(404, "no such verification report")
        return FileResponse(p, media_type="text/plain; charset=utf-8")

    @app.get("/api/lab/{project}/verify/{name}/contact_sheet.png")
    def verify_sheet(project: str, name: str):
        project_or_404(project)
        if "/" in name or "\\" in name or ".." in name:
            raise HTTPException(400, "bad name")
        p = root / "out" / project / "verify" / name / "contact_sheet.png"
        if not p.is_file():
            raise HTTPException(404, "no contact sheet")
        return FileResponse(p, media_type="image/png")

    @app.post("/api/gc")
    async def run_gc(request: Request):
        body = await request.json() if await request.body() else {}
        return gc.gc_store(root, dry_run=bool(body.get("dry_run", False)), log=lambda *_: None)

    @app.get("/", include_in_schema=False)
    def index():
        # Single unified workspace (project → seeds → stages → map/globe canvas).
        return FileResponse(VIEWER_DIR / "lab.html")

    @app.get("/index.html", include_in_schema=False)
    def legacy_viewer_redirect(request: Request):
        # The old standalone viewer duplicated the map/globe implementation and exposed a different
        # flat list of "worlds"; keep old links working by redirecting to the unified workspace.
        q = request.url.query
        return RedirectResponse(url="/" + (("?" + q) if q else ""), status_code=307)

    app.mount("/", StaticFiles(directory=VIEWER_DIR, html=True), name="viewer")
    return app
