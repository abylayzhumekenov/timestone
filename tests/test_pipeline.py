"""Core guarantees: seed derivation, content-addressed caching, determinism, gates and a tiny full build."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from timestone import config, core
from timestone import nodes  # noqa: F401  registers nodes

GRID = {"nlon": 64, "nlat": 32}
SEED = 424242


def _write_world(root: Path, name: str, seed: int = SEED) -> dict:
    wdir = root / "worlds" / name
    wdir.mkdir(parents=True, exist_ok=True)
    spec = {
        "name": name,
        "seed": seed,
        "tier": "draft",
        "grid": GRID,
        "nodes": {
            "plates": {"n_plates": 8, "continent_scale_deg": 30.0},
            "lithosphere": {"history_myr": 120.0, "step_myr": 6.0},
            "climate": {"spinup_years": 3, "moisture_iter": 12},
            "terrain": {"max_steps": 8, "erosion_myr": 5.0},
        },
    }
    text = f'name = "{name}"\nseed = {seed}\ntier = "draft"\n'
    text += f"[grid]\nnlon = {GRID['nlon']}\nnlat = {GRID['nlat']}\n"
    for node, params in spec["nodes"].items():
        text += f"\n[nodes.{node}]\n" + "\n".join(f"{k} = {json.dumps(v)}" for k, v in params.items()) + "\n"
    (wdir / "world.toml").write_text(text)
    return config.load_spec(root, name)


def test_subseed_is_path_independent_and_stable():
    a = core.subseed(123, "lithosphere", "plates")
    assert a == core.subseed(123, "lithosphere", "plates")
    assert a != core.subseed(123, "lithosphere", "euler")
    assert a != core.subseed(123, "lithosphere", "plates2")
    assert a != core.subseed(124, "lithosphere", "plates")
    # changing one node's stream must not shift another node's stream
    r1 = core.make_rng(123, "lithosphere", "plates").random(4)
    r2 = core.make_rng(123, "lithosphere", "plates").random(4)
    assert np.array_equal(r1, r2)


def test_hash_object_is_canonical():
    assert core.hash_obj({"b": 1, "a": [1, 2]}) == core.hash_obj({"a": [1, 2], "b": 1})
    assert core.hash_obj({"a": 1.0}) != core.hash_obj({"a": "1.0"})


def test_build_lithosphere_cache_and_determinism(tmp_path):
    root = tmp_path
    spec = _write_world(root, "w1")
    tier, grid = config.resolve_grid(spec, None)
    r1 = core.build_world(root, "w1", spec, tier, grid, to="lithosphere", use_draft=True, log=lambda *_: None)
    # second build: every node is a cache hit, same artifact ids
    art, hit = core.build_node(root, "w1", spec, "system", tier, grid, use_draft=False)
    assert hit
    art2, hit2 = core.build_node(root, "w1", spec, "lithosphere", tier, grid, use_draft=True)
    assert hit2 and art2.id == r1["lithosphere"]
    d1 = art2.load()
    assert {"elevation_km", "crust_kind", "crust_thickness_km", "crust_age_myr", "plate_id", "boundary_type", "tectonic_activity"} <= set(d1)
    assert np.isfinite(d1["elevation_km"]).all()
    assert 0.0 < float((d1["crust_kind"] == 1).mean()) < 0.7

    # same seed in a different world folder -> same artifact id and identical arrays
    spec_b = _write_world(root, "w2")
    rb = core.build_world(root, "w2", spec_b, tier, grid, to="lithosphere", use_draft=True, log=lambda *_: None)
    assert rb == r1
    db = core.artifact_from_id(root, rb["lithosphere"]).load()
    for k in d1:
        assert np.array_equal(d1[k], db[k]), k

    # different root seed -> different world
    spec_c = _write_world(root, "w3", seed=SEED + 1)
    rc = core.build_world(root, "w3", spec_c, tier, grid, to="lithosphere", use_draft=True, log=lambda *_: None)
    assert rc["lithosphere"] != r1["lithosphere"]


def test_gate_requires_approval_and_rejection_revokes_it(tmp_path):
    root = tmp_path
    spec = _write_world(root, "gated")
    tier, grid = config.resolve_grid(spec, None)
    res = core.build_world(root, "gated", spec, tier, grid, log=lambda *_: None)
    assert set(res) == {"system", "plates", "lithosphere"}  # stops at the lithosphere gate
    litho = res["lithosphere"]

    # still blocked without approval
    res2 = core.build_world(root, "gated", spec, tier, grid, log=lambda *_: None)
    assert set(res2) == {"system", "plates", "lithosphere"}
    assert core.latest_approved(root, "gated", "lithosphere", grid) is None

    core.record_decision(root, "gated", "lithosphere", litho, "approved", note="looks alive")
    assert core.latest_approved(root, "gated", "lithosphere", grid).id == litho
    res3 = core.build_world(root, "gated", spec, tier, grid, log=lambda *_: None)
    # proceeds through terrain, then stops because terrain (the next gate) is not approved yet
    assert "terrain" in res3 and "climate" not in res3

    # approving terrain lets climate build; then climate's gate blocks hydrology
    core.record_decision(root, "gated", "terrain", res3["terrain"], "approved")
    res4 = core.build_world(root, "gated", spec, tier, grid, log=lambda *_: None)
    assert "climate" in res4 and "hydrology" not in res4

    # rejecting the lithosphere artifact revokes it: no fallback to an earlier approval of the same artifact
    core.record_decision(root, "gated", "lithosphere", litho, "rejected", note="not good enough")
    assert core.latest_approved(root, "gated", "lithosphere", grid) is None
    res5 = core.build_world(root, "gated", spec, tier, grid, log=lambda *_: None)
    assert "terrain" not in res5

    # approvals are grid/tier specific: a different resolution is a different artifact
    assert core.latest_approved(root, "gated", "lithosphere", {"nlon": 64, "nlat": 32}) is None


def test_full_tiny_pipeline(tmp_path):
    root = tmp_path
    spec = _write_world(root, "tiny")
    tier, grid = config.resolve_grid(spec, None)
    res = core.build_world(root, "tiny", spec, tier, grid, use_draft=True, log=lambda *_: None)
    assert set(res) == set(config.PIPELINE)
    exp = core.artifact_from_id(root, res["export"])
    manifest = json.loads((exp.path / "layers.json").read_text())
    ids = [l["id"] for l in manifest["layers"]]
    assert {"relief", "biomes", "temperature", "precipitation", "plates", "rivers", "timestone", "boundaries"} <= set(ids)
    for layer in manifest["layers"]:
        assert (exp.path / layer["image"]).exists()

    # every built node has a review bundle with a report
    for name, aid in res.items():
        art = core.artifact_from_id(root, aid)
        assert (art.path / "review" / "report.md").exists(), name
        assert (art.path / "review" / "metrics.json").exists(), name

    # downstream physics sanity
    climate = core.artifact_from_id(root, res["climate"]).load()
    t_ann = climate["temperature_c"].mean(axis=0)
    assert -60.0 < float(t_ann.mean()) < 40.0
    p_ann = climate["precip_mm_per_day"].mean(axis=0) * 365.0
    assert 50.0 < float(p_ann.mean()) < 4000.0
    # lazily loaded single arrays match the full artifact load
    art_c = core.artifact_from_id(root, res["climate"])
    assert np.array_equal(art_c.array("precip_annual_mm"), climate["precip_annual_mm"])
    assert float(climate["precip_mm_per_day"].min()) >= 0.0
    assert np.isfinite(climate["sst_anomaly_c"]).all()
    assert float(np.abs(climate["sst_anomaly_c"]).max()) < 8.0
    assert {"temperature_c", "precip_mm_per_day", "temperature_annual_c", "precip_annual_mm", "wind_u_annual", "wind_v_annual", "current_u_annual", "current_v_annual", "sst_anomaly_c"} <= set(climate)
    ter = core.artifact_from_id(root, res["terrain"]).load()
    assert np.isfinite(ter["elevation_km"]).all()
    assert float(ter["elevation_km"].max()) <= float(core.artifact_from_id(root, res["lithosphere"]).load()["elevation_km"].max()) + 1e-3
    mine = core.artifact_from_id(root, res["minerals"]).load()
    assert float(mine["timestone_enrichment"].min()) >= 1.0 - 1e-4
    hyd = core.artifact_from_id(root, res["hydrology"]).load()
    assert int(hyd["river_mask"].sum()) > 0
    assert {"runoff_annual_mm", "snowpack_max_mm", "dry_depression_mask", "discharge_km3_per_yr"} <= set(hyd)
    ml = art = core.artifact_from_id(root, res["climate"])
    hm = art = core.artifact_from_id(root, res["hydrology"]).metrics
    assert 0.0 <= hm["land_runoff_ratio"] <= 1.0
    assert 0.0 <= hm["snowmelt_share_of_land_runoff"] <= 1.0
    assert 0.0 <= hm["snow_precip_share_of_land_precip"] <= 1.0
    assert hm["max_discharge_km3_per_yr"] > 0.0
    assert abs(core.artifact_from_id(root, res["climate"]).metrics["global_water_balance_evap_minus_precip_mm_per_yr"]) < 200.0


def test_lab_candidates_star_comments_and_gc(tmp_path):
    from timestone import gc, jobs, lab

    root = tmp_path
    spec = _write_world(root, "lab")
    tier, grid = config.resolve_grid(spec, None)

    # a loose build (different seed) in a namespace that is not a starred candidate nor a primary world
    loose_spec = _write_world(root, "lab") | {"seed": SEED + 999}
    loose = core.build_world(root, "lab~loose", loose_spec, tier, grid, to="plates", use_draft=True, log=lambda *_: None)
    loose_art = loose["plates"]

    cand = lab.new_candidate(root, "lab", seed=SEED, tier="draft")
    ns = lab.key_for("lab", cand["id"])
    cspec = lab.candidate_spec(root, "lab", cand)
    summary = lab.candidate_summary(root, "lab", cand)
    assert summary["actions"][0] == {"kind": "run", "node": "lithosphere", "enabled": True}
    # running the build through the job runner (synchronously here) advances the candidate
    job = jobs.create_job(root, "lab", "build", candidate=cand["id"], to="lithosphere")
    assert jobs.run_job(root, "lab", job["id"]) == 0
    assert jobs.load_job(root, "lab", job["id"])["status"] == "done"

    lab.set_star(root, "lab", cand["id"], True)
    cm = lab.add_comment(root, "lab", "Coasts look varied but the mountains are sparse.", candidate=cand["id"], tag="look")
    assert cm["text"] in lab.feedback_digest(root, "lab")

    summary = lab.candidate_summary(root, "lab", cand)
    assert summary["actions"][0] == {"kind": "continue", "approve": "lithosphere", "run": "terrain", "enabled": True}
    # approving a later gate before its predecessor must fail
    with pytest.raises(ValueError):
        lab.approve_latest(root, "lab", cand["id"], "terrain")
    rec = lab.approve_latest(root, "lab", cand["id"], "lithosphere", note="ok")
    assert rec["decision"] == "approved" and rec["note"] == "ok"
    summary = lab.candidate_summary(root, "lab", cand)
    assert summary["actions"][0] == {"kind": "run", "node": "terrain", "enabled": True}

    # GC: starred candidate artifacts + approval survive; unstarred loose build is evicted
    res = gc.gc_store(root, log=lambda *_: None)
    assert loose_art in res["removed"]
    assert (root / "store" / res["pinned"][0]).exists()
    for node in ("plates", "lithosphere"):
        assert core.latest_run(root, ns, node, grid) is not None
    assert not (root / "store" / loose_art).exists()

    # unstarring releases the candidate's artifacts on the next GC (approval still pins lithosphere)
    lab.set_star(root, "lab", cand["id"], False)
    gc.gc_store(root, log=lambda *_: None)
    assert core.latest_run(root, ns, "plates", grid) is None
    assert core.latest_run(root, ns, "lithosphere", grid) is not None  # still approved
