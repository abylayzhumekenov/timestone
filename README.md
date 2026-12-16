# Timestone

**Stage 1 of a seeded, reproducible procedural-worldbuilding pipeline: physical geography.**

Timestone turns orbital parameters and a root seed into a plate-tectonic world, erodes it, models a
quasi-steady seasonal climate and hydrology, classifies biomes, and enriches timestone deposits. Every
output is a cached, content-addressed artifact; the browser workspace lets you roll seeds, run and inspect
every stage on real map/globe views, tune per-stage grids, create parameter variants, and take notes for
later review. Timestone's time-bending properties are deliberately **not** part of stage 1 — it is an
ordinary rare-metal deposit class here.

There is one web workspace at `/` (also `/lab.html`). The old standalone viewer `/index.html` was retired
and redirects to `/`.

---

## Quickstart

Requirements: Python 3.11+ (tested on 3.14) and the dependencies in `pyproject.toml` (numpy, scipy, pillow,
fastapi, uvicorn, pytest for dev).

```bash
python3 -m venv .venv
.venv/bin/pip install -e .

# optional CLI world:
.venv/bin/ts init myworld --seed 20261215
.venv/bin/ts build myworld --use-draft       # dev shortcut: bypass review gates
.venv/bin/ts serve --host 0.0.0.0 --port 8000
```

Open `http://127.0.0.1:8000/` locally (the LAN banner prints URLs for other devices).

On a machine that only has a remote checkout, run `ts serve --host 0.0.0.0` to reach the Lab from a
phone/other computer on the same network. There is no authentication: anyone who can reach the port can
view, run jobs, edit lab candidates and clean the cache. Use it only on a trusted network.

---

## Using the Lab workspace

The workspace hierarchy is **Project → Seeds/Variants → Stages → Map/globe & outputs**.

### Layout

- **Top bar:** project switcher, breadcrumb (`project / seed / stage`), `⋯ Tools` (Verify generator,
  Feedback digest, Clean cache, New project).
- **Left sidebar:** seed/variant tree with star, lineage and build status; `＋ New seed`; filters;
  collapsible generator checks.
- **Workspace:**
  - seed header with base grid, lineage, `Edit parameters…` and `Retire/Restore`;
  - workflow navigation bar: `Stage N / 7 · stage · state · grid`, `← Previous`, `Next stage →`;
  - workflow stage strip (click a stage to inspect it);
  - persistent **map & globe canvas** with source/field/overlay controls, cursor readout, Reset view and
    Fullscreen;
  - right inspector: the stage's one Run action, **Stage steps** (grid selectors), key metrics and notes;
  - drawers below: Stage details & resampling, Edit parameters & provenance, Jobs & logs, Saved notes.

### Workflow stages and internal steps

Only seven stages are user-facing:

1. **Tectonics** (`lithosphere`) — internal steps: `system` (Orbital setup), `plates` (Plate setup)
2. **Erosion & terrain** (`terrain`) — internal step: `climate_pre` (Pre-erosion climate)
3. **Final climate** (`climate`)
4. **Hydrology** (`hydrology`)
5. **Biomes** (`biomes`)
6. **Minerals** (`minerals`)
7. **Export & map** (`export`)

Internal steps run automatically with the stage that owns them and are listed in the stage's **Stage
steps** with the same state badge and grid selector as the output step. Their data are always selectable
in the canvas **source** dropdown.

There is **no accept/approval chore in the Lab**. Reviewing a stage and moving on with **Next stage →**
is the sign-off; **Next stage →** only navigates and never starts a job. **Run <stage>** runs only the
currently viewed stage. If the previous stage is not built, Run is disabled. (CLI gates are documented
below for scripted/curated builds.)

`Edit parameters…` changes curated per-stage knobs and saves a linked **variant** of the seed, running from
the chosen stage; unchanged upstream artifacts are cache hits. Stage terminology: *internal* steps are
prerequisites; the last step in a stage is its **output**; the current dataset shown on the canvas is
selected by **source**.

### Per-stage grids and cache

Each step has its own grid selector (`inherit`, presets, custom even `LONxLAT`). Effective grids are
resolved in pipeline order:

- a grid override applies at that step and is inherited by later steps until another override changes it;
- effective grids must be equal or finer downstream (monotone); a coarser child grid is rejected by the
  UI and backend;
- inputs from a different grid are resampled into the step's grid before it runs (bilinear for continuous
  fields, nearest for categorical/masks, latitude interpolation for zonal insolation, no interpolation of
  D8 flow indices — placer routing is computed on the hydrology grid and resampled);
- if the exact artifact already exists in the global cache, changing to that grid adopts it immediately
  without a build job.

Presets: `192x96`, `384x192`, `768x384`, `1536x768` (heavy), `3072x1536` (very heavy); custom even
`LONxLAT` up to `4096x2048`. Heavy grids ask for confirmation before use.

### Map & globe canvas

The canvas is a real shared Leaflet map + Three.js globe, not a static preview image.

- Continuous smooth wheel/pinch zoom on both map and globe; **Reset view**.
- The equirectangular map has three world copies and wraps seamlessly across the antimeridian.
- A synchronized yellow cursor marker and lat/lon readout follow the pointer across map and globe.
- Fullscreen mode (Esc exits). Camera/view mode persist as you move between stages.
- **Source** selects the step whose fields are displayed (internal steps first, output last, plus a stable
  **Context: previous stage (upstream)** option). If the current stage is unbuilt, the canvas shows the
  latest built upstream stage as clearly labelled context; stale old-grid artifacts are never presented as
  the current output.
- Fields can be switched with the **field** selector; overlays have checkboxes and legends. Vector layers
  (ocean currents, surface winds) are streamlines with arrowheads pointing downstream/downwind.

Fields available by stage/source:

| source / stage | fields |
|---|---|
| `system` | zonal insolation |
| `plates` | initial plates, continental crust, crust thickness |
| `lithosphere` (Tectonics output) | relief, crust thickness, crust/sea-floor age, tectonic activity, uplift potential, plate boundaries |
| `climate_pre` (internal) / `climate` (Final climate output) | temperature, precipitation, SST anomaly, ocean currents, surface winds |
| `terrain` (Erosion & terrain output) | elevation, gross denudation, accumulated uplift, uplift forcing, net erosion |
| `hydrology` | runoff, snowpack, discharge, accumulation, rivers/lakes, dry depressions |
| `biomes` | biomes, aridity index, PET |
| `minerals` | timestone enrichment, primary enrichment, placer enrichment, deposit class |
| `export` | final rendered layers (relief, biomes, temperature, precipitation, plates, rivers, timestone, boundaries, ocean currents, surface winds, SST anomaly) |

### Typical session

1. **New seed** in the sidebar (project base grid/schedule) → the cheap `system` + `plates` build in under
   a second and show starting conditions.
2. At **Tectonics**, press **Run Tectonics**; inspect the relief/crust/activity fields and source steps.
3. **Next stage →** to **Erosion & terrain**; press **Run Erosion & terrain** (it runs `climate_pre`
   automatically if missing, then erodes).
4. **Next stage →** to **Final climate**; Run; then continue through Hydrology, Biomes, Minerals and
   Export & map the same way. The map updates after every job.
5. Write notes in the inspector; `Feedback digest` exports all notes as markdown for an LLM.
6. Optional: change a step grid, use `Edit parameters…` to make a variant, star or retire seeds.

### Jobs

Builds and verification run as detached subprocess jobs with logs under `lab/<project>/jobs/`. The UI
polls active jobs with retry/backoff, resumes polling on tab focus/visibility, and reconciles stale jobs
whose worker process died without reporting. Static frontend files are served `no-store` so browser
refreshes always pick up the current UI.

---

## CLI reference

```bash
ts init <world> [--seed N] [--force]
ts build <world> [--to NODE] [--resolution LONxLAT] [--use-draft] [--force]
ts status <world> [--resolution LONxLAT] [--use-draft]
ts review <world> [node] [--artifact ID] [--short]
ts approve <world> <node> [artifact] [--note TEXT]
ts reject <world> <node> [artifact] [--note TEXT]
ts verify <world> --seeds N [--resolution 192x96] [--name NAME] [--promote-baseline]
ts explore <world> --node lithosphere --count 6 [--resolution 192x96]
ts gc [--dry-run] [--json]
ts serve [--host 0.0.0.0] [--port 8000]
```

- `ts build` stops when a downstream input needs an approved gate unless `--use-draft` is passed.
  In the Lab, builds use latest upstream artifacts (`use_draft` semantics) and have no explicit approvals.
- `--resolution X` forces every stage to that grid. Without it, per-stage grids (`stage_grids`) apply.
- Job/build logs show the effective target grid and stage schedule, e.g.
  `build to terrain @ 768x384; base 384x192; overrides: climate_pre=768x384, terrain=768x384, …`.
- `ts verify` builds the full pipeline for several derived seeds at one grid, evaluates plausibility bands
  and invariants, and writes `out/<project>/verify/<name>/{report.md,summary.json,contact_sheet.png}`.
- `ts gc` removes unpinned artifacts from `store/`; pinned = approvals, starred seeds' latest chains,
  noted artifacts and primary project chains.

### `world.toml`

```toml
name = "earthlike-001"
seed = 20261215
resolution = "384x192"          # base simulation grid LONxLAT

[stage_grids]                    # optional per-stage grid overrides (inherited downstream)
climate_pre = "768x384"

[nodes.plates]
n_plates = 14
# … node parameters override node defaults …
```

The included `worlds/earthlike-001/world.toml` uses base `384x192` with `climate_pre = "768x384"` (coarse
tectonics, finer surface/climate/diagnostics, seed 20261215). Its primary chain is built with
`--use-draft`; CLI gates on the primary world remain unapproved.

---

## Pipeline and models

| node | gate | inputs | model | key outputs |
|---|---|---|---|---|
| `system` | no | – | orbital geometry + monthly TOA insolation | `insolation_zonal`, `declination_rad` |
| `plates` | no | system | cheap initial conditions: warped Voronoi plates, Euler poles, multi-octave continental crust, hotspots | `plate_id0`, `cont0`, `thick0`, Euler vectors, hotspots |
| `lithosphere` | yes | system, plates | reduced-order tectonic history: rigid material rasters, convergence/orogeny, arcs, rifting/breakup, sea-floor age, hotspots, uplift potential | `elevation_km`, `crust_thickness_km`, `crust_age_myr`, `boundary_type`, `tectonic_activity`, `uplift_rate_km_per_myr` |
| `climate_pre` | no | system, lithosphere | full seasonal climate model on the un-eroded tectonic relief; supplies rainfall weights for erosion | same fields as `climate` |
| `terrain` | yes | lithosphere, climate_pre | stream-power erosion + hillslope diffusion with quasi-static uplift closure and precipitation/rock erodibility weights | `elevation_km`, `erosion_km`, `uplift_km`, `net_erosion_km`, `uplift_rate_km_per_myr` |
| `climate` | yes | system, terrain, climate_pre | seasonal EBM temperature, continentality/lapse, wind belts + geostrophic anomalies, idealized overturning cells, surface currents + SST anomalies, semi-Lagrangian moisture transport | monthly T/P, annual fields, winds, currents, SST anomaly |
| `hydrology` | no | terrain, climate, system | snowpack/degree-day melt + soil bucket, depression fill, D8 routing with runoff-volume weights, lake water balance, dry depressions | `receiver`, `accumulation_km2`, `discharge_km3_per_yr`, `river_mask`, `lake_mask`, `dry_depression_mask` |
| `biomes` | no | terrain, climate, system | Thornthwaite PET, aridity index, rule-based biome classes | `biome`, `aridity_index`, `pet_annual_mm` |
| `minerals` | no | lithosphere, terrain, hydrology | timestone primary activity/noise enrichment + D8 placer concentration downstream | `timestone_enrichment`, `primary_enrichment`, `placer_enrichment`, `timestone_class` |
| `export` | no | lithosphere, terrain, climate, hydrology, biomes, minerals | rendered layer PNGs + manifest (includes currents/winds/SST layers) | `layers/` + `layers.json` |

### Time-scale splitting (deliberate closure)

The pipeline is an operator-splitting/coarse closure strategy, not a coupled Earth system model:

- Slow, persistent state is fixed first (`lithosphere`: ~420 Myr history by default).
- Fast responses are approximated as quasi-steady closures and deliberately cut feedbacks: `climate_pre`
  is a seasonal-equilibrium atmosphere on the un-eroded relief; `terrain` uses it as fixed rainfall
  weights over its erosion window instead of running climate inside every erosion step.
- After erosion, `climate` reruns the equilibrium atmosphere once on the new relief (a cheap closure
  update). `hydrology`, `biomes` and `minerals` are equilibrium/accumulated diagnostics on the final state.
- **Uplift closure:** `lithosphere` outputs `uplift_rate_km_per_myr`; `terrain` restores eroded relief
  toward the supported tectonic elevation at a fraction of that rate, adding `uplift_km` and recording
  gross denudation. It vanishes as elevation approaches the tectonic surface and is zero on stable/oceanic
  cells.

### Known limitations

- Plates/lithosphere are kinematic material-raster emulators, not a mantle-convection solver; plates never
  merge/split; continental crust never subducts; collisions thicken via smoothed kernels.
- Climate is a statistical-dynamical seasonal model (implicit zonal EBM, idealized winds/cells/currents);
  it is not a GCM. Ocean currents are wind-driven surface drift + idealized cells/SST anomalies.
- Erosion is a single post-tectonic 25 Myr pass with uplift closure; no sediment deposition on land.
- Hydrology fills depressions, routes D8, balances lakes annually; no seasonal lake levels/transients.
- Biomes are rule-based; timestone is an ordinary rare-metal geochemistry layer for stage 1.
- Regional refinement windows were prototyped and **parked**: they mixed different local physics with
  synthetic detail and lacked convergence/consistency tests, so they are not part of the main workflow.
  A future version needs an explicit goal (physical downscaling vs stochastic local variant), parent-
  consistent physics/BCs, and convergence tests first.

---

## Artifacts, labs and API

- **Store:** `store/<artifact-id>/` with `data.npz`, `meta.json` (node, params, inputs, grid, seed, code
  fingerprint, deps, elapsed, metrics), `review/` and cached `mapfields_v2/`. Build keys hash node params,
  input artifact ids, grid, root seed, node code fingerprint and dependency versions; artifacts are
  immutable/content-addressed. Review/presentation code changes re-render review bundles without
  recomputing physics.
- **Seeds:** one root seed per world; every node/substream draws PCG64 from
  `blake2b(root_seed | node/stream)`, so changing a stage's parameters/iterations never shifts another
  stream.
- **Lab data:** `lab/<project>/candidates/<id>.json` (seed, base `tier`, sparse `stage_grids`, parameter
  `overrides`, star/retired, parent/`branch_from`), `comments.jsonl`, `jobs/<id>.{json,log}`. A candidate
  uses runs/ledger namespace `worlds/<project>~<id>/`; a candidate is not a project spec.
- **Lab API:**
  - `GET /api/worlds`, `POST /api/lab/projects`, `GET /api/lab/{project}`,
  - `POST /api/lab/{project}/candidates`, `GET /api/lab/{project}/candidates/{cid}` (summary + plan),
  - `POST .../candidates/{cid}/run` (`{to}`), `POST .../stage-grid` (`{node, grid}`),
  - `POST .../branch` (creates a parameter variant), `POST .../star`, `.../retire`, `.../comments`,
  - `GET /api/lab/{project}/jobs/{jid}`, `POST /api/lab/{project}/verify`, `POST /api/gc`,
  - `GET /api/world/{w}/export`, `/artifacts`, `/artifact/{id}/mapfields`, `/artifact/{id}/mapfield/{field}.png`,
  - `/api/world/{w}/regions` (parked experimental prototype).

---

## Development

```bash
.venv/bin/pip install -e .
.venv/bin/python -m pytest -q tests
.venv/bin/ts verify earthlike-001 --seeds 2 --resolution 192x96
```

Tests cover seed derivation, canonical hashing, cache hits, cross-world/root-seed determinism, gate
approval/rejection semantics, a tiny full pipeline with artifact checks, per-stage grid
inheritance/resampling/planning, cached grid adoption, uplift fields, non-periodic regional-grid
prototype behavior, mixed-resolution candidates and parameter variants.

Repository layout:

```text
src/timestone/
  core.py config.py flow.py fields.py palette.py render.py review.py
  lab.py jobs.py server.py verify.py explore.py gc.py region.py cli.py
  nodes/   system plates lithosphere climate_pre terrain climate hydrology biomes minerals export
  viewer/  lab.html lab.js lab.css style.css vendor/ (Leaflet, Three.js)
tests/      test_pipeline.py test_multiscale.py
worlds/earthlike-001/world.toml
```

Generated `store/`, `out/`, `lab/`, per-world runs/ledgers and candidate namespaces are gitignored.
