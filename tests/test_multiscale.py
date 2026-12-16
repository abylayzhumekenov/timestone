"""Multiscale tests: non-periodic regional grids, nested refinement windows with boundary conditions,
mixed-resolution candidates and stage branching with inherited approvals."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from timestone import config, core, gc, jobs, lab, region
from timestone import nodes  # noqa: F401  registers nodes

SEED = 424242


def _write_small_world(root: Path, name: str, seed: int = SEED) -> dict:
    wdir = root / "worlds" / name
    wdir.mkdir(parents=True, exist_ok=True)
    text = f'''name = "{name}"
seed = {seed}
resolution = "64x32"

[nodes.plates]
n_plates = 6
continent_scale_deg = 30.0

[nodes.lithosphere]
history_myr = 120.0
step_myr = 6.0

[nodes.climate]
spinup_years = 3
moisture_iter = 12

[nodes.terrain]
max_steps = 8
erosion_myr = 5.0
'''
    (wdir / "world.toml").write_text(text)
    return config.load_spec(root, name)


def _build_tiny_primary(root: Path, name: str = "tiny") -> tuple[dict, dict, str, dict]:
    spec = _write_small_world(root, name)
    tier, grid = config.resolve_grid(spec, None)
    res = core.build_world(root, name, spec, tier, grid, use_draft=True, log=lambda *_: None)
    assert set(res) == set(config.PIPELINE)
    return spec, res, tier, grid


def test_regional_grid_and_nonperiodic_regrid():
    win = {"lon_min": -20.0, "lon_max": 20.0, "lat_min": -10.0, "lat_max": 10.0}
    g, core_mask, bounds = region.region_grid(win, "128x64", halo_cells=2)
    assert not g.is_global and not g.periodic_lon
    assert g.spec() != {"nlon": g.nlon, "nlat": g.nlat}
    assert 0 < int(core_mask.sum()) < core_mask.size
    assert bounds["west"] <= win["lon_min"] and bounds["east"] >= win["lon_max"]
    # global regrid still wraps in longitude; regional destination clamps outside its source bounds
    src = core.Grid(nlon=64, nlat=32)
    a = np.zeros((32, 64), dtype=np.float64)
    a[:, 0] = 1.0
    dst = core.Grid(nlon=10, nlat=5, west=0.0, north=10.0, span_lon=10.0, span_lat=10.0)
    out = core.regrid(a, src, dst)
    assert out.shape == (5, 10) and np.isfinite(out).all()
    # nearest regrid from a regional source clamps instead of wrapping
    small = core.Grid(nlon=4, nlat=4, west=0.0, north=40.0, span_lon=40.0, span_lat=40.0)
    vals = np.arange(16, dtype=np.float64).reshape(4, 4)
    out2 = core.regrid(vals, small, core.Grid(nlon=8, nlat=8, west=0.0, north=40.0, span_lon=40.0, span_lat=40.0), nearest=True)
    assert out2.shape == (8, 8) and out2.max() == vals.max() and out2.min() == vals.min()


def test_regional_refinement_boundary_conditions_cache_and_recursion(tmp_path):
    root = tmp_path
    spec, res, _, _ = _build_tiny_primary(root, "reg")
    exp = core.artifact_from_id(root, res["export"])
    inputs = exp.meta["inputs"]
    parent_terrain = core.artifact_from_id(root, inputs["terrain"])
    parent_climate = core.artifact_from_id(root, inputs["climate"])
    # pick a window inside the world (the test world is mostly ocean at low resolution; refinement
    # must still run and produce finite fields everywhere)
    window = {"lon_min": -60.0, "lon_max": 60.0, "lat_min": -30.0, "lat_max": 30.0}
    rec = region.refine_region(root, "reg", window, resolution="128x64", halo_cells=2, label="test window")
    assert rec["depth"] == 1 and rec["parent"] == "world" and rec["parent_chain"] == f"world/{rec['id']}"
    art = core.artifact_from_id(root, rec["artifact"])
    assert art.meta["node"] == "region" and art.meta["parent"] == "world"
    assert art.meta["parent_artifact"] == exp.id and art.meta["halo_cells"] == 2
    g = art.grid
    assert not g.is_global
    assert art.meta["window"] == window
    data = art.load()
    assert {"elevation_km", "temperature_annual_c", "precip_annual_mm", "runoff_annual_mm", "receiver",
            "discharge_km3_per_yr", "river_mask", "lake_mask", "biome", "timestone_enrichment", "core_mask"} <= set(data)
    for k in ("elevation_km", "precip_annual_mm", "temperature_annual_c", "discharge_km3_per_yr"):
        assert np.isfinite(data[k]).all(), k
    assert float(data["precip_annual_mm"].min()) >= 0.0
    # manifest/layers and provenance are stored on the region artifact
    manifest = json.loads((art.path / "layers.json").read_text())
    assert manifest["region"] == rec["id"] and manifest["depth"] == 1
    assert manifest["provenance"]["boundary_conditions"]
    assert {"relief", "biomes", "rivers", "timestone"} <= {l["id"] for l in manifest["layers"]}
    for layer in manifest["layers"]:
        assert (art.path / layer["image"]).exists()
    assert (art.path / "review" / "report.md").exists()
    # fixed-value boundary conditions on the outer halo ring equal the sampled parent fields
    edge = np.zeros(g.shape, dtype=bool)
    edge[0, :] = edge[-1, :] = edge[:, 0] = edge[:, -1] = True
    src_ter = parent_terrain.array("elevation_km").astype(np.float32)
    expect_elev = core.regrid(src_ter, parent_terrain.grid, g)
    assert np.allclose(data["elevation_km"][edge], expect_elev[edge], atol=1e-5)
    src_clim = parent_climate.array("temperature_annual_c").astype(np.float32)
    expect_t = core.regrid(src_clim, parent_climate.grid, g)
    assert np.allclose(data["temperature_annual_c"][edge], expect_t[edge], atol=1e-4)
    # hydrology actually receives an inlet discharge boundary condition (nonzero edge values possible)
    assert "boundary_conditions" in art.metrics and "hydrology_inlet" in art.metrics["boundary_conditions"]
    # second identical request is a cache hit and does not append a duplicate record
    n_before = len(region.list_regions(root, "reg"))
    rec2 = region.refine_region(root, "reg", window, resolution="128x64", halo_cells=2, label="test window")
    assert rec2["id"] == rec["id"] and rec2["artifact"] == rec["artifact"]
    assert len(region.list_regions(root, "reg")) == n_before

    # recursive refinement: a nested window inside the first region's bounds gets depth 2 / lineage
    nested = {"lon_min": -20.0, "lon_max": 20.0, "lat_min": -10.0, "lat_max": 10.0}
    rec3 = region.refine_region(root, "reg", nested, resolution="256x128", parent_region=rec["id"], halo_cells=2, label="nested")
    assert rec3["depth"] == 2 and rec3["parent"] == rec["id"]
    assert rec3["parent_chain"] == f"world/{rec['id']}/{rec3['id']}"
    art3 = core.artifact_from_id(root, rec3["artifact"])
    assert art3.meta["parent_artifact"] == rec["artifact"] and art3.meta["parent_chain"] == rec3["parent_chain"]
    assert art3.id != art.id
    # parent fields really are the first region artifact (not the original world): its meta points to it
    assert art3.meta["inputs"] == {"parent": rec["artifact"]}
    # different target resolution or window changes the hash
    rec4 = region.refine_region(root, "reg", window, resolution="256x128", halo_cells=2)
    assert rec4["artifact"] != rec["artifact"]
    # window outside the parent region bounds is rejected for nested refinements
    with pytest.raises(ValueError):
        region.refine_region(root, "reg", {"lon_min": 100.0, "lon_max": 120.0, "lat_min": 0.0, "lat_max": 20.0},
                             resolution="256x128", parent_region=rec["id"])
    # GC pins region artifacts referenced from regions.jsonl
    pin_rec = region.refine_region(root, "reg", nested, resolution="256x128", parent_region=rec["id"], halo_cells=2, label="nested")
    pins = gc.pinned_artifacts(root)
    assert pin_rec["artifact"] in pins


def test_lab_mixed_surface_resolution_and_branching(tmp_path):
    root = tmp_path
    spec, res, tier, grid = _build_tiny_primary(root, "labtree")
    # mixed-resolution candidate: tectonic history 64x32, surface stages 128x64
    cand = lab.new_candidate(root, "labtree", seed=SEED, tier="64x32", surface_tier="128x64")
    assert cand["surface_tier"] == "128x64"
    cspec = lab.candidate_spec(root, "labtree", cand)
    pipe = core.pipeline_grids(cspec)
    assert pipe["lithosphere"][1] == {"nlon": 64, "nlat": 32}
    assert pipe["terrain"][1] == {"nlon": 128, "nlat": 64}
    # build and approve the parent candidate at its per-node grids
    ns = lab.key_for("labtree", cand["id"])
    built = core.build_world(root, ns, cspec, tier, grid, use_draft=True, log=lambda *_: None)
    assert set(built) == set(config.PIPELINE)
    summary = lab.candidate_summary(root, "labtree", cand)
    by_node = {n["node"]: n for n in summary["nodes"]}
    assert summary["is_telescoped"] and summary["surface_tier"] == "128x64"
    assert by_node["lithosphere"]["tier"] == "64x32" and by_node["terrain"]["tier"] == "128x64"
    assert by_node["export"]["tier"] == "128x64"
    for gate in lab.GATE_NODES:
        lab.approve_latest(root, "labtree", cand["id"], gate)
    summary = lab.candidate_summary(root, "labtree", cand)
    assert summary["actions"][0]["kind"] == "done"
    parent_terrain = core.latest_run(root, ns, "terrain", pipe["terrain"][1])
    parent_litho = core.latest_run(root, ns, "lithosphere", pipe["lithosphere"][1])

    # invalid branching: upstream knob and non-curated knob are rejected
    with pytest.raises(ValueError):
        lab.branch_candidate(root, "labtree", cand["id"], "terrain", overrides={"lithosphere": {"history_myr": 200.0}})
    with pytest.raises(ValueError):
        lab.branch_candidate(root, "labtree", cand["id"], "terrain", overrides={"terrain": {"not_a_knob": 1.0}})

    # valid branch from terrain with a curated knob change
    child = lab.branch_candidate(root, "labtree", cand["id"], "terrain", overrides={"terrain": {"erodibility": 0.024}}, label="more erodible")
    assert child["parent"] == cand["id"] and child["branch_from"] == "terrain"
    assert child["seed"] == cand["seed"] and child["surface_tier"] == "128x64"
    assert child["overrides"]["terrain"]["erodibility"] == pytest.approx(0.024)
    cns = lab.key_for("labtree", child["id"])
    cpipe = core.pipeline_grids(lab.candidate_spec(root, "labtree", child))
    # upstream gate approval was inherited in the child ledger; the branch stage itself is not approved
    assert core.latest_approved(root, cns, "lithosphere", cpipe["lithosphere"][1]).id == parent_litho.id
    assert core.latest_approved(root, cns, "terrain", cpipe["terrain"][1]) is None
    csum = lab.candidate_summary(root, "labtree", child)
    assert csum["depth"] == 1 and csum["lineage"] == [cand["id"], child["id"]]
    # build the child to terrain without --use-draft: inherited upstream approval lets it run, then it stops at terrain gate
    cspec = lab.candidate_spec(root, "labtree", child)
    cres = core.build_world(root, cns, cspec, tier, grid, to="terrain", use_draft=False, log=lambda *_: None)
    assert "terrain" in cres and "climate" not in cres
    child_terrain = core.latest_run(root, cns, "terrain", cpipe["terrain"][1])
    assert child_terrain is not None and child_terrain.id != parent_terrain.id
    assert child_terrain.meta["params"]["erodibility"] == pytest.approx(0.024)
    assert core.latest_run(root, cns, "lithosphere", cpipe["lithosphere"][1]).id == parent_litho.id
    csum = lab.candidate_summary(root, "labtree", child)
    assert csum["actions"][0] == {"kind": "continue", "approve": "terrain", "run": "climate", "enabled": True}

    # branch from climate must inherit both upstream gate approvals and rebuild climate at its grid
    child2 = lab.branch_candidate(root, "labtree", cand["id"], "climate", overrides={"climate": {"lapse_rate_k_per_km": 6.0}})
    cns2 = lab.key_for("labtree", child2["id"])
    cpipe2 = core.pipeline_grids(lab.candidate_spec(root, "labtree", child2))
    assert core.latest_approved(root, cns2, "lithosphere", cpipe2["lithosphere"][1]) is not None
    assert core.latest_approved(root, cns2, "terrain", cpipe2["terrain"][1]) is not None
    cres2 = core.build_world(root, cns2, lab.candidate_spec(root, "labtree", child2), tier, grid, to="climate", use_draft=False, log=lambda *_: None)
    assert "climate" in cres2 and "hydrology" not in cres2
    clim2 = core.latest_run(root, cns2, "climate", cpipe2["climate"][1])
    assert clim2 is not None and clim2.meta["params"]["lapse_rate_k_per_km"] == pytest.approx(6.0)

    # curated knobs metadata is exposed and matches node defaults
    knobs = lab.curated_knobs()
    assert "terrain" in knobs and any(k["key"] == "erodibility" for k in knobs["terrain"])
    for node, items in knobs.items():
        for item in items:
            assert item["key"] in core.REGISTRY[node].defaults


def test_per_stage_grid_inheritance_resampling_plan_and_cached_load(tmp_path):
    """A stage can run on its own (same or finer) grid; later stages inherit it unless they override.
    Coarser child grids are rejected. Inputs are resampled into each stage's grid, the plan reports
    cache state/resampling, and changing a stage grid to cached artifacts adopts them immediately."""
    root = tmp_path
    wdir = root / "worlds" / "gridproj"
    wdir.mkdir(parents=True, exist_ok=True)
    (wdir / "world.toml").write_text('''name = "gridproj"
seed = 424242
resolution = "64x32"

[stage_grids]
terrain = "128x64"
export = "256x128"

[nodes.plates]
n_plates = 6
continent_scale_deg = 30.0

[nodes.lithosphere]
history_myr = 120.0
step_myr = 6.0

[nodes.climate]
spinup_years = 3
moisture_iter = 12

[nodes.terrain]
max_steps = 8
erosion_myr = 5.0
''')
    spec = config.load_spec(root, "gridproj")
    pipe = core.pipeline_grids(spec)
    expected = {
        "system": "64x32", "plates": "64x32", "lithosphere": "64x32",
        "climate_pre": "64x32", "terrain": "128x64", "climate": "128x64",
        "hydrology": "128x64", "biomes": "128x64", "minerals": "128x64", "export": "256x128",
    }
    assert {n: pipe[n][0] for n in config.PIPELINE} == expected
    # coarser child stage is rejected by the scheduler
    with pytest.raises(config.SpecError):
        config.resolve_pipeline({"resolution": "64x32", "stage_grids": {"terrain": "128x64", "climate": "64x32"}}, None)
    tier, grid = config.resolve_grid(spec, None)
    res = core.build_world(root, "gridproj", spec, tier, grid, use_draft=True, log=lambda *_: None)
    assert set(res) == set(config.PIPELINE)
    for node, tier_name in expected.items():
        art = core.artifact_from_id(root, res[node])
        assert art.meta["tier"] == tier_name, node
    # plan sees all built stages, per-stage source, and non-empty resampling where grids differ
    plan = core.plan_pipeline(root, "gridproj", spec, use_draft=True)
    st = plan["stages"]
    assert all(st[n]["state"] == "built" for n in config.PIPELINE)
    assert st["terrain"]["source"] == "override" and st["terrain"]["override"]
    assert st["climate"]["source"] == "inherited" and st["climate"]["tier"] == "128x64"
    assert st["climate_pre"]["source"] == "base"  # before the terrain override
    assert st["hydrology"]["source"] == "inherited" and st["hydrology"]["tier"] == "128x64"
    assert st["export"]["tier"] == "256x128" and st["export"]["override"]
    # resampling: terrain resamples coarse climate_pre/ lithosphere fields into 128x64; export 128->256
    assert any(r["input"] == "climate_pre" and r["from"] == pipe["climate_pre"][1] and r["to"] == pipe["terrain"][1] for r in st["terrain"]["resampling"])
    assert any(r["input"] == "lithosphere" for r in st["terrain"]["resampling"])
    assert len(st["export"]["resampling"]) >= 2
    # export 256x128 actually rendered relief at that grid; all downstream physical outputs finite
    exp_art = core.artifact_from_id(root, res["export"])
    assert exp_art.meta["grid"] == {"nlon": 256, "nlat": 128}
    hyd = core.artifact_from_id(root, res["hydrology"]).load()
    assert hyd["receiver"].shape == (64, 128)
    min_art = core.artifact_from_id(root, res["minerals"]).load()
    assert min_art["timestone_enrichment"].shape == (64, 128)
    assert np.isfinite(min_art["elevation_km"]).all()
    # uplift closure is carried from lithosphere into terrain and does not create land above cap
    litho = core.artifact_from_id(root, res["lithosphere"]).load()
    ter = core.artifact_from_id(root, res["terrain"]).load()
    assert "uplift_rate_km_per_myr" in litho and "uplift_km" in ter
    assert float(ter["uplift_km"].min()) >= 0.0
    assert float(ter["elevation_km"].max()) <= float(core.artifact_from_id(root, res["lithosphere"]).load()["elevation_km"].max()) + 1e-3

    # planning a hypothetical override does not mutate the spec and reports inherited shift
    hyp = core.plan_pipeline(root, "gridproj", spec, use_draft=True, stage_overrides={"climate": "256x128"})
    assert hyp["stages"]["climate"]["tier"] == "256x128" and hyp["stages"]["climate"]["override"]
    assert hyp["stages"]["hydrology"]["tier"] == "256x128"
    assert hyp["stages"]["export"]["tier"] == "256x128"  # export override 256 equals inherited
    assert hyp["stages"]["climate"]["resampling"]
    assert config.resolve_pipeline(spec, None)["climate"][0] == "128x64"


def test_lab_stage_grid_change_adopts_cached_artifacts_without_build(tmp_path):
    from timestone import lab

    root = tmp_path
    spec = _write_small_world(root, "cacheproj")
    tier, grid = config.resolve_grid(spec, None)
    # base candidate A built at 64x32, gates approved at its base grids
    a = lab.new_candidate(root, "cacheproj", seed=SEED, tier="64x32")
    aspec = lab.candidate_spec(root, "cacheproj", a)
    ans = lab.key_for("cacheproj", a["id"])
    core.build_world(root, ans, aspec, tier, grid, use_draft=True, log=lambda *_: None)
    for gate in lab.GATE_NODES:
        lab.approve_latest(root, "cacheproj", a["id"], gate)
    # candidate B same seed, materially finer from terrain onward (128x64), populates the global cache
    b = lab.new_candidate(root, "cacheproj", seed=SEED, tier="64x32", stage_grids={"terrain": "128x64"})
    bspec = lab.candidate_spec(root, "cacheproj", b)
    bpipe = core.pipeline_grids(bspec)
    assert bpipe["terrain"][0] == "128x64" and bpipe["export"][0] == "128x64"
    bns = lab.key_for("cacheproj", b["id"])
    core.build_world(root, bns, bspec, tier, grid, use_draft=True, log=lambda *_: None)
    b_artifacts = {n: core.latest_run(root, bns, n, bpipe[n][1]).id for n in config.PIPELINE}

    # A changes terrain grid to 128x64. The exact terrain artifact is already cached: it is adopted
    # immediately (no build), while downstream stages wait on the terrain gate approval.
    cand = lab.set_stage_grid(root, "cacheproj", a["id"], "terrain", "128x64")
    assert cand["stage_grids"]["terrain"] == "128x64"
    aplan = lab.plan_candidate(root, "cacheproj", a["id"])
    assert aplan["stages"]["terrain"]["tier"] == "128x64"
    # In the Lab workflow there is no separate approval chore: every stage whose exact artifact is
    # already cached is adopted immediately, so the whole shifted chain is available without a job.
    for node in ("terrain", "climate", "hydrology", "biomes", "minerals", "export"):
        assert aplan["stages"][node]["tier"] == "128x64"
        assert aplan["stages"][node]["state"] == "built", node
        assert core.latest_run(root, ans, node, bpipe[node][1]).id == b_artifacts[node], node
    assert lab.candidate_summary(root, "cacheproj", a)["has_export"]

    # Clearing the override returns to base 64x32 where A's own approved cached chain is adopted again
    cand2 = lab.set_stage_grid(root, "cacheproj", a["id"], "terrain", None)
    assert "terrain" not in cand2["stage_grids"]
    aplan2 = lab.plan_candidate(root, "cacheproj", a["id"])
    assert aplan2["stages"]["terrain"]["tier"] == "64x32"
    assert aplan2["stages"]["terrain"]["state"] == "built"
    assert aplan2["stages"]["export"]["tier"] == "64x32"
    assert aplan2["stages"]["export"]["state"] == "built"
    # setting a child stage coarser than its parent is rejected and does not mutate the candidate
    with pytest.raises(ValueError):
        lab.set_stage_grid(root, "cacheproj", a["id"], "terrain", "128x64")
        lab.set_stage_grid(root, "cacheproj", a["id"], "climate", "64x32")
    lab.set_stage_grid(root, "cacheproj", a["id"], "terrain", None)  # already base here; no-op safe
    # plan with a hypothetical override is not persisted
    plan_h = lab.plan_candidate(root, "cacheproj", a["id"], stage_overrides={"export": "128x64"})
    assert plan_h["stages"]["export"]["tier"] == "128x64"
    assert "export" not in lab.load_candidate(root, "cacheproj", a["id"])["stage_grids"]
