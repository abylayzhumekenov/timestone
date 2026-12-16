/* Timestone Lab — candidate-centric workspace.
   Hierarchy: project → seed/branch tree → numbered stages → persistent map/globe + scoped inspector.
   Navigation (Next stage) and execution (Run current stage) are separate; secondary details live in drawers. */
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

const $ = (id) => document.getElementById(id);
const PIPELINE = ["system", "plates", "lithosphere", "climate_pre", "terrain", "climate", "hydrology", "biomes", "minerals", "export"];
// User-facing workflow stages. Internal DAG nodes are run automatically by their owning stage and
// are accessible through the stage's internal-steps controls and the map field-source selector.
const MAIN_STAGES = [
  { id: "lithosphere", num: 1, group: "Tectonics", label: "Tectonics", internal: ["system", "plates"], nodes: ["system", "plates", "lithosphere"] },
  { id: "terrain", num: 2, group: "Surface", label: "Erosion & terrain", internal: ["climate_pre"], nodes: ["climate_pre", "terrain"] },
  { id: "climate", num: 3, group: "Climate", label: "Final climate", internal: [], nodes: ["climate"] },
  { id: "hydrology", num: 4, group: "Water", label: "Hydrology", internal: [], nodes: ["hydrology"] },
  { id: "biomes", num: 5, group: "Life", label: "Biomes", internal: [], nodes: ["biomes"] },
  { id: "minerals", num: 6, group: "Deposits", label: "Minerals", internal: [], nodes: ["minerals"] },
  { id: "export", num: 7, group: "Output", label: "Export & map", internal: [], nodes: ["export"] },
];
const STAGE_DISPLAY = {
  system: "Orbital setup", plates: "Plate setup", lithosphere: "Tectonics",
  climate_pre: "Pre-erosion climate", terrain: "Erosion & terrain", climate: "Final climate",
  hydrology: "Hydrology", biomes: "Biomes", minerals: "Minerals", export: "Export & map",
};
const PARAM_STAGES = ["plates", "lithosphere", "terrain", "climate", "hydrology", "biomes", "minerals"];

const state = {
  project: null, data: null, selected: null, detail: null, stage: null,
  filter: "",
  pollBuild: null, pollVerify: null, modalText: "",
  branchStage: "terrain",
  drawers: { details: false, params: false, jobs: false, notes: false },
  svSource: null,
  newSeedGrid: null,
  projects: [],
};

function esc(s) {
  return String(s ?? "").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
}
function toast(msg, ms = 3400) {
  const t = $("toast");
  t.textContent = msg;
  t.classList.remove("hidden");
  clearTimeout(toast._t);
  toast._t = setTimeout(() => t.classList.add("hidden"), ms);
}
async function api(path, opts = {}) {
  const res = await fetch(path, { headers: { "Content-Type": "application/json" }, ...opts });
  let body = null;
  try { body = await res.json(); } catch (_) {}
  if (!res.ok) throw new Error((body && (body.detail || body.error)) || res.statusText);
  return body;
}
function fmtVal(v) {
  if (typeof v === "number") return (Math.abs(v) >= 100 ? v.toFixed(0) : Math.abs(v) >= 1 ? v.toFixed(2) : v.toFixed(3));
  return String(v);
}
function stageName(n) { return STAGE_DISPLAY[n] || n; }
function mainStageFor(node) {
  return MAIN_STAGES.find((m) => m.id === node || (m.internal || []).includes(node) || (m.nodes || []).includes(node)) || MAIN_STAGES[0];
}
function gridTxt(g) { return g ? `${g.nlon}×${g.nlat}` : "?"; }
function tierText(c) {
  const keys = Object.keys(c.stage_grids || {});
  if (!keys.length) return c.tier;
  const vals = [...new Set(keys.map((k) => c.stage_grids[k]))];
  return `${c.tier} → ${vals.join("/")}`;
}
function syncUrl() {
  const p = new URLSearchParams();
  if (state.project) p.set("project", state.project);
  if (state.selected) p.set("candidate", state.selected);
  if (state.stage) p.set("stage", state.stage);
  history.replaceState(null, "", `?${p.toString()}`);
}

// ----------------------------------------------------------------------------- top bar / project

async function reloadProjects(selectName = null) {
  state.projects = (await api("/api/worlds")).worlds.filter((w) => w.project === w.name && !w.candidate);
  const sel = $("project-select");
  sel.innerHTML = "";
  for (const w of state.projects) {
    const o = document.createElement("option");
    o.value = w.name; o.textContent = w.name; sel.appendChild(o);
  }
  if (selectName) sel.value = selectName;
}

async function init() {
  $("modal-close").addEventListener("click", () => $("modal").classList.add("hidden"));
  $("modal-copy").addEventListener("click", async () => {
    try { await navigator.clipboard.writeText(state.modalText); toast("Copied to clipboard"); } catch (_) { toast("Select the text and copy manually"); }
  });
  $("project-select").addEventListener("change", (e) => loadProject(e.target.value));
  $("new-seed-btn").addEventListener("click", () => $("new-seed-panel").classList.toggle("hidden"));
  $("roll-btn").addEventListener("click", rollNew);
  $("show-retired").addEventListener("change", renderGallery);
  $("seed-filter").addEventListener("input", (e) => { state.filter = e.target.value.trim().toLowerCase(); renderGallery(); });
  $("tools-btn").addEventListener("click", (e) => { e.stopPropagation(); $("tools-menu").classList.toggle("hidden"); });
  document.addEventListener("click", (e) => {
    if (!e.target.closest(".menu-wrap")) $("tools-menu").classList.add("hidden");
  });
  $("verify-btn").addEventListener("click", () => { $("tools-menu").classList.add("hidden"); startVerify(); });
  $("feedback-btn").addEventListener("click", () => { $("tools-menu").classList.add("hidden"); showFeedback(); });
  $("gc-btn").addEventListener("click", () => { $("tools-menu").classList.add("hidden"); cleanCache(); });
  $("np-create").addEventListener("click", createProject);
  document.addEventListener("visibilitychange", () => { if (!document.hidden) resumeActiveJobPoll(); });
  window.addEventListener("focus", resumeActiveJobPoll);

  initStageView();
  await reloadProjects();
  const params = new URLSearchParams(location.search);
  let project = params.get("project");
  let candidate = params.get("candidate");
  const world = params.get("world") || "";
  if (!project && world.includes("~")) {
    const [p, cid] = world.split("~"); project = p; candidate = cid;
  }
  project = project || ((state.projects[0] && state.projects[0].name) || null);
  if (!project) {
    $("detail").innerHTML = '<div class="empty pad">No projects yet. Create one under ⋯ Tools → New project, or run <code>ts init myname</code>.</div>';
    return;
  }
  $("project-select").value = project;
  await loadProject(project, candidate, params.get("stage"));
}

async function loadProject(project, initialCid = null, initialStage = null) {
  state.project = project;
  state.selected = null; state.detail = null; state.stage = null;
  try { state.data = await api(`/api/lab/${encodeURIComponent(project)}`); }
  catch (err) { toast("Failed to load project: " + err.message); return; }
  $("project-select").value = project;
  const sched = Object.entries(state.data.base_schedule || {}).map(([k, v]) => `${k}=${v}`).join(", ");
  $("project-meta").textContent = `seed ${state.data.seed} · base ${state.data.base_tier}${sched ? " · " + sched : ""}`;
  const gridSel = $("new-seed-grid");
  const tiers = [...new Set([...(state.data.tiers || []), state.data.base_tier])].sort((a, b) => {
    const ga = parseGridDims(a), gb = parseGridDims(b);
    return (ga.nlon * ga.nlat) - (gb.nlon * gb.nlat);
  });
  gridSel.innerHTML = tiers.map((t) => `<option value="${esc(t)}">${esc(gridOptionLabel(t))}</option>`).join("");
  gridSel.value = state.newSeedGrid && tiers.includes(state.newSeedGrid) ? state.newSeedGrid : state.data.base_tier;
  renderVerifyList();
  renderGallery();
  const active = (state.data.active_jobs || []).find((j) => j.type === "verify");
  if (active) pollVerify(active.id);
  const cands = visibleCandidates();
  const chosen = initialCid && cands.some((c) => c.id === initialCid)
    ? initialCid
    : ((state.data.active_jobs || []).find((j) => (j.type === "build" || j.type === "refine") && j.candidate)?.candidate)
      || (cands.find((c) => c.star) || cands[0] || {}).id || null;
  if (chosen) {
    state.selected = chosen;
    await loadDetail(chosen, initialStage, false);
    const buildJob = (state.detail.jobs || []).find((j) => ["queued", "running"].includes(j.status));
    if (buildJob) pollBuildJob(buildJob.id);
  } else {
    syncUrl();
    renderBreadcrumb();
    $("detail").innerHTML = '<div class="empty pad">No seeds here yet. Use <b>＋ New</b> in the sidebar to roll a starting world.</div>';
  }
}

async function createProject() {
  const name = ($("np-name").value || "").trim();
  if (!name) { toast("Enter a project name"); return; }
  const body = { name, resolution: $("np-grid").value };
  const seedTxt = ($("np-seed").value || "").trim();
  if (seedTxt) body.seed = parseInt(seedTxt, 10);
  try {
    const r = await api("/api/lab/projects", { method: "POST", body: JSON.stringify(body) });
    $("tools-menu").classList.add("hidden");
    $("np-name").value = ""; $("np-seed").value = "";
    await reloadProjects(r.project);
    await loadProject(r.project);
    toast(`Created project ${r.project} (seed ${r.seed}, base ${r.resolution})`);
  } catch (err) { toast("Create project failed: " + err.message); }
}

async function refreshProject(select, keepStage = null) {
  try { state.data = await api(`/api/lab/${encodeURIComponent(state.project)}`); }
  catch (err) { toast(err.message); return; }
  if (select !== undefined && select !== null) state.selected = select;
  renderVerifyList();
  renderGallery();
  if (state.selected) await loadDetail(state.selected, keepStage, true);
}

// ----------------------------------------------------------------------------- seed / branch tree

function visibleCandidates() {
  const all = (state.data && state.data.candidates) || [];
  const showRetired = $("show-retired").checked;
  return all.filter((c) => {
    if (!showRetired && c.retired) return false;
    if (!state.filter) return true;
    return `${c.seed} ${c.id} ${c.label || ""}`.toLowerCase().includes(state.filter);
  });
}

function sortCandidates(a, b) {
  if (a.star !== b.star) return a.star ? -1 : 1;
  return String(b.created).localeCompare(String(a.created));
}

function treeCandidates(cands) {
  const byId = new Map(cands.map((c) => [c.id, c]));
  const children = new Map(); const roots = [];
  for (const c of cands) {
    if (c.parent && byId.has(c.parent)) {
      if (!children.has(c.parent)) children.set(c.parent, []);
      children.get(c.parent).push(c);
    } else roots.push(c);
  }
  const out = [];
  const visit = (c, depth) => {
    out.push({ c, depth });
    for (const k of (children.get(c.id) || []).sort(sortCandidates)) visit(k, depth + 1);
  };
  for (const r of roots.sort(sortCandidates)) visit(r, 0);
  return out;
}

function candidateDot(c) {
  const nodes = c.nodes || [];
  if (!nodes.length) return "";
  if (nodes.some((n) => n.gate && n.state !== "approved")) return "warn";
  if (c.has_export) return "ok";
  return "info";
}
function candidateGridText(c) {
  const keys = Object.keys(c.stage_grids || {});
  if (!keys.length) return c.tier;
  const vals = [...new Set(keys.map((k) => c.stage_grids[k]))];
  return `${c.tier}›${vals.join("/")}`;
}

function renderGallery() {
  const list = $("cand-list");
  if (!state.data) return;
  const cands = visibleCandidates();
  if (!cands.length) {
    list.innerHTML = `<div class="empty">${state.filter ? "No seeds match the filter." : "No seeds yet — press ＋ New."}</div>`;
    return;
  }
  list.innerHTML = "";
  for (const { c, depth } of treeCandidates(cands)) {
    const row = document.createElement("div");
    row.className = "tree-row" + (c.id === state.selected ? " selected" : "") + (c.retired ? " retired" : "");
    row.style.marginLeft = Math.min(depth, 5) * 12 + "px";
    row.dataset.cid = c.id;
    const line = c.parent ? (c.branch_from ? `↳ ${c.parent} @ ${c.branch_from}` : `↳ reroll of ${c.parent}`) : (c.label || c.id);
    row.title = `seed ${c.seed} · ${tierText(c)}${c.parent ? " · " + line : ""}`;
    row.innerHTML = `
      <button class="star ${c.star ? "on" : ""}" title="${c.star ? "Unstar" : "Star / pin"}">${c.star ? "★" : "☆"}</button>
      <div class="tmain">
        <div class="ttitle">seed ${c.seed}${c.label ? ` <span class="muted" style="font-weight:400">· ${esc(c.label)}</span>` : ""}</div>
        <div class="tsub">#${esc(c.id)}${line ? ` · ${esc(line)}` : ""}${c.retired ? " · retired" : ""}</div>
      </div>
      <span class="tgrid">${esc(candidateGridText(c))}</span>
      <span class="sdot ${candidateDot(c)}" title="${c.has_export ? "export built" : "partially built"}"></span>`;
    row.addEventListener("click", () => selectCandidate(c.id));
    row.querySelector(".star").addEventListener("click", async (ev) => {
      ev.stopPropagation();
      try {
        await api(`/api/lab/${encodeURIComponent(state.project)}/candidates/${c.id}/star`, { method: "POST", body: JSON.stringify({ star: !c.star }) });
        await refreshProject(state.selected, state.stage);
      } catch (err) { toast(err.message); }
    });
    list.appendChild(row);
  }
}

async function selectCandidate(cid) {
  if (cid === state.selected && state.detail) return;
  state.selected = cid;
  state.stage = null;
  state.svSource = null;
  renderGallery();
  await loadDetail(cid, null, false);
  const j = (state.detail.jobs || []).find((x) => ["queued", "running"].includes(x.status));
  if (j) pollBuildJob(j.id);
}

function workflowStageState(plan, main) {
  const e = plan.stages[main.id];
  if (!e) return { state: "waiting", entry: null, main };
  if (e.state === "built" || e.state === "cached") return { state: e.state, entry: e, main };
  const idx = MAIN_STAGES.findIndex((m) => m.id === main.id);
  if (idx <= 0) return { state: "ready", entry: e, main };
  const prev = workflowStageState(plan, MAIN_STAGES[idx - 1]);
  if (prev.state === "built" || prev.state === "cached") return { state: "ready", entry: e, main };
  return { state: "waiting", entry: e, main, blocked: { node: MAIN_STAGES[idx - 1].id } };
}

function defaultStage(plan) {
  if (!plan || !plan.stages) return "terrain";
  for (const m of MAIN_STAGES) {
    const e = plan.stages[m.id];
    if (!e) continue;
    if (e.state !== "built") return m.id;
  }
  return "export";
}

// ----------------------------------------------------------------------------- detail / stage workspace

async function loadDetail(cid, forcedStage = null, keepStage = false) {
  try { state.detail = await api(`/api/lab/${encodeURIComponent(state.project)}/candidates/${cid}`); }
  catch (err) { toast("Failed to load candidate: " + err.message); return; }
  state.selected = cid;
  const plan = state.detail.plan;
  if (forcedStage && plan.stages[forcedStage]) state.stage = forcedStage;
  else if (keepStage && state.stage && plan.stages[state.stage]) { /* keep */ }
  else state.stage = defaultStage(plan);
  if (!MAIN_STAGES.some((m) => m.id === state.stage)) state.stage = mainStageFor(state.stage).id;
  if (!PARAM_STAGES.includes(state.branchStage)) state.branchStage = "terrain";
  syncUrl();
  renderBreadcrumb();
  renderDetail();
  renderGallery();
}

function renderBreadcrumb() {
  const el = $("breadcrumb");
  if (!state.project) { el.innerHTML = ""; return; }
  const c = state.detail;
  let html = `<button data-bc="project">${esc(state.project)}</button>`;
  if (c) {
    html += `<span class="sep">/</span><button data-bc="seed">seed ${c.seed}${c.label ? " · " + esc(c.label) : ""}</button>`;
    html += `<span class="sep">/</span><span class="here">${esc(state.stage ? stageName(state.stage) : "stage")}</span>`;
  }
  el.innerHTML = html;
  el.querySelectorAll("button[data-bc]").forEach((b) => b.addEventListener("click", () => {
    if (b.dataset.bc === "project") { loadProject(state.project); }
    else if (b.dataset.bc === "seed" && c) { selectCandidate(c.id); }
  }));
}

function internalStateBadge(e) {
  if (!e) return "";
  if (e.state === "built") return '<span class="badge ok">built</span>';
  if (e.state === "cached") return '<span class="badge ok">cached</span>';
  if (e.state === "ready") return '<span class="badge info">ready</span>';
  if (e.state === "blocked") return '<span class="badge warn">waiting</span>';
  return '<span class="badge">not built</span>';
}
function renderStageStrip(c, plan) {
  return MAIN_STAGES.map((m) => {
    const ws = workflowStageState(plan, m);
    const e = ws.entry || plan.stages[m.id] || {};
    const cls = ws.state;
    const sel = m.id === state.stage ? " selected" : "";
    const title = `${m.num}. ${m.label} (${m.id}) · ${e.tier || "?"} (${gridTxt(e.grid)}) · ${ws.state}`;
    const internalNote = (m.internal || []).length ? `<div class="sc-internal">includes ${m.internal.map((n) => stageName(n)).join(" · ")}</div>` : "";
    return `<div class="stage-card ${cls}${sel}" data-stage="${m.id}" role="button" tabindex="0" title="${esc(title)}">
      <div class="sc-top"><span class="sc-num">${m.num}</span><span class="sc-group">${esc(m.group)}</span><span class="sc-dot"></span></div>
      <div class="sc-title">${esc(m.label)}</div>
      <div class="sc-grid">${esc(e.tier || "")}${e.override ? ' <span class="ov">*</span>' : ""}</div>
      ${internalNote}
    </div>`;
  }).join("");
}

function parseGridDims(text) {
  const m = /^(\d+)x(\d+)$/i.exec(String(text || "").trim());
  return m ? { nlon: parseInt(m[1], 10), nlat: parseInt(m[2], 10) } : null;
}
function minGridForStage(stage, plan) {
  const idx = PIPELINE.indexOf(stage);
  if (idx <= 0) return { nlon: 16, nlat: 8 };
  const prev = PIPELINE[idx - 1];
  const e = plan && plan.stages ? plan.stages[prev] : null;
  return (e && e.grid) || { nlon: 16, nlat: 8 };
}
function gridAllowed(gridText, minGrid) {
  const g = parseGridDims(gridText);
  return !!g && g.nlon >= minGrid.nlon && g.nlat >= minGrid.nlat && g.nlon % 2 === 0 && g.nlat % 2 === 0 && g.nlon >= 16 && g.nlat >= 8;
}
function gridOptionLabel(t) {
  const g = parseGridDims(t);
  if (!g) return String(t);
  const cells = Math.round(g.nlon * g.nlat / 1000);
  if (g.nlon >= 3072 || g.nlat >= 1536) return `${t} · ${cells}k cells · very heavy`;
  if (g.nlon >= 1536 || g.nlat >= 768) return `${t} · ${cells}k cells · heavy`;
  return `${t} · ${cells}k cells`;
}
function gridIsHeavy(t) {
  const g = parseGridDims(t);
  return !!g && (g.nlon >= 1536 || g.nlat >= 768);
}
function allowedTiersForStage(stage, entry, tiers, plan) {
  const min = minGridForStage(stage, plan);
  const set = new Set((tiers || []).filter((t) => gridAllowed(t, min)));
  if (entry.tier && gridAllowed(entry.tier, min)) set.add(entry.tier);
  return [...set].sort((a, b) => {
    const ga = parseGridDims(a), gb = parseGridDims(b);
    return (ga.nlon * ga.nlat) - (gb.nlon * gb.nlat) || ga.nlon - gb.nlon;
  });
}
function gridSelectHtml(id, node, entry, tiers, plan) {
  const list = allowedTiersForStage(node, entry, tiers, plan);
  const min = minGridForStage(node, plan);
  let html = `<select id="${id}" class="stage-grid-select" data-node="${node}" title="Grid for ${node} (must be equal to or finer than the previous stage: ${min.nlon}×${min.nlat})">`;
  html += `<option value="" ${entry.override ? "" : "selected"}>inherit${entry.override ? "" : ` · ${esc(entry.tier)}`}</option>`;
  for (const t of list) html += `<option value="${esc(t)}" ${entry.override && entry.tier === t ? "selected" : ""}>${esc(gridOptionLabel(t))}</option>`;
  html += `<option value="__custom">custom…</option></select>`;
  return html;
}

function renderMetrics(entry, c) {
  const vals = entry.metrics || (c.nodes.find((n) => n.node === entry.node) || {}).metrics || {};
  const items = Object.entries(vals).slice(0, 4);
  if (!items.length) return "";
  return `<div class="insp-metrics">${items.map(([k, v]) => `<span class="metric">${esc(k.replace(/_/g, " "))} <b>${esc(fmtVal(v))}</b></span>`).join("")}</div>`;
}

function resamplingHtml(entry) {
  const rs = entry.resampling || [];
  if (!rs.length) return '<div class="muted">This stage runs on its inputs\' grids directly (no resampling needed).</div>';
  return rs.map((r) => `<div class="pill" style="display:block;margin-bottom:3px"><b>${esc(r.input)}</b> <span class="muted">${gridTxt(r.from)} → ${gridTxt(r.to)}</span><br>${esc(r.policy)}</div>`).join("");
}

function selectedAction(plan, stage) {
  const main = mainStageFor(stage);
  const ws = workflowStageState(plan, main);
  const e = plan.stages[main.id];
  if (!e) return { kind: "none" };
  if (e.state === "built") return { kind: "built", node: main.id, entry: e, ws };
  if (e.state === "cached") return { kind: "load", node: main.id, entry: e, ws };
  if (ws.state === "ready") return { kind: "run", node: main.id, entry: e, ws };
  return { kind: "blocked", node: main.id, entry: e, ws, blocked: ws.blocked };
}

function actionBoxHtml(action, main) {
  if (!action) return "";
  const e = action.entry || {};
  const label = stageName(action.node);
  if (action.kind === "run") {
    const extra = (main.internal || []).length ? ` It runs its internal steps automatically (${main.internal.map((n) => stageName(n)).join(", ")}) if needed.` : "";
    return `<button class="advance" data-action="run" data-node="${action.node}">▶ Run ${esc(label)} at ${esc(e.tier)}</button>
      <div class="muted" style="font-size:11px">Runs this stage only. Inputs are resampled into ${gridTxt(e.grid)} automatically if needed.${extra}</div>`;
  }
  if (action.kind === "load") {
    return `<button class="advance" data-action="load" data-node="${action.node}">↻ Load cached ${esc(label)} at ${esc(e.tier)}</button>
      <div class="muted" style="font-size:11px">Exact artifact is already in the store — loading records it for this seed without recomputing.</div>`;
  }
  if (action.kind === "built") {
    return `<div class="built-note"><b>Built · complete</b><br><span class="muted">Review the map and fields, then use <b>Next stage →</b> in the stage header to move on. Nothing runs automatically. To try another grid, choose one below.</span></div>`;
  }
  if (action.kind === "blocked") {
    const dep = (action.blocked && action.blocked.node) || (main.num > 1 ? MAIN_STAGES[MAIN_STAGES.indexOf(main) - 1].id : null) || PIPELINE[0];
    return `<button class="advance" disabled>▶ Run ${esc(label)} at ${esc(e.tier)}</button>
      <div class="muted" style="font-size:11px">Build the previous stage first: <b>${esc(stageName(dep))}</b>.</div>
      <div><button data-action="stage" data-node="${esc(dep)}">Open ${esc(stageName(dep))}</button></div>`;
  }
  return '<div class="muted">No action available for this stage.</div>';
}

// ----------------------------------------------------------------------------- persistent stage map/globe

const SV = {
  inited: false, map: null, mapLayers: [], globe: { ready: false }, viewMode: "split",
  world: null, artifact: null, fields: [], base: null, overlays: new Set(),
  manifestCache: {}, images: {}, layerToken: 0, token: 0, sources: [], context: null,
  textureCanvas: null, textureCtx: null, texture: null,
  mapFitted: false, mapRecenterPending: false, mapMarker: null, cursor: null,
};

function wrapLon(lon) { lon = ((lon + 180) % 360 + 360) % 360 - 180; return lon === -180 ? 180 : lon; }
function setSVCursor(lat, lon) {
  SV.cursor = { lat, lon };
  const el = $("sv-cursor");
  if (el) el.textContent = `lat ${Math.abs(lat).toFixed(2)}°${lat >= 0 ? "N" : "S"} · lon ${Math.abs(lon).toFixed(2)}°${lon >= 0 ? "E" : "W"}`;
  positionSVMarker();
  if (SV.globe.ready && SV.globe.marker) {
    const phi = lat * Math.PI / 180, lam = lon * Math.PI / 180, r = 1.012;
    SV.globe.marker.position.set(r * Math.cos(phi) * Math.cos(lam), r * Math.sin(phi), -r * Math.cos(phi) * Math.sin(lam));
    SV.globe.marker.visible = true;
  }
}
function positionSVMarker() {
  if (!SV.map || !SV.cursor) return;
  const { lat, lon } = SV.cursor;
  const center = SV.map.getCenter();
  const lng = lon + 360 * Math.round((center.lng - lon) / 360);
  if (!SV.mapMarker) {
    SV.mapMarker = L.circleMarker([lat, lng], { radius: 5, color: "#ffd24a", weight: 2, fillColor: "#ffd24a", fillOpacity: 0.9, interactive: false }).addTo(SV.map);
  } else {
    SV.mapMarker.setLatLng([lat, lng]);
  }
  if (SV.mapMarker.bringToFront) SV.mapMarker.bringToFront();
}
function ensureStageMapFit() {
  if (!SV.map) return;
  requestAnimationFrame(() => {
    if (!SV.map) return;
    const size = SV.map.getSize();
    if (size.x < 10 || size.y < 10) return; // not attached/visible yet; renderDetail calls again after attach
    SV.map.invalidateSize();
    if (!SV.mapFitted) {
      SV.map.fitBounds([[-90, -180], [90, 180]], { padding: [10, 10], animate: false });
      SV.mapFitted = true;
      positionSVMarker();
    }
  });
}
function resetStageView() {
  SV.mapFitted = false;
  ensureStageMapFit();
  if (SV.globe.ready) {
    const g = SV.globe;
    g.camera.position.copy(g.initialPos);
    g.targetDistance.value = g.initialPos.length();
    g.controls.target.set(0, 0, 0);
    g.controls.update();
  }
}
function toggleStageViewFullscreen(force) {
  const el = $("stage-view");
  const on = force !== undefined ? !!force : !el.classList.contains("fullscreen");
  el.classList.toggle("fullscreen", on);
  const btn = $("sv-fullscreen");
  if (btn) btn.textContent = on ? "Exit fullscreen" : "Fullscreen";
  setTimeout(() => {
    if (SV.map) SV.map.invalidateSize();
    if (SV.globe && SV.globe.resize) SV.globe.resize();
  }, 80);
}

function initStageView() {
  if (SV.inited) return;
  SV.inited = true;
  let saved = "split";
  try { saved = localStorage.getItem("ts_stage_view") || "split"; } catch (_) {}
  setStageViewMode(saved, false);
  document.querySelectorAll("#sv-tabs button").forEach((b) => b.addEventListener("click", () => setStageViewMode(b.dataset.view, true)));
  const resetBtn = $("sv-reset"); if (resetBtn) resetBtn.addEventListener("click", resetStageView);
  const fsBtn = $("sv-fullscreen"); if (fsBtn) fsBtn.addEventListener("click", () => toggleStageViewFullscreen());
  document.addEventListener("keydown", (ev) => {
    if (ev.key === "Escape" && $("stage-view") && $("stage-view").classList.contains("fullscreen")) toggleStageViewFullscreen(false);
  });
  window.addEventListener("resize", () => { if (SV.map) SV.map.invalidateSize(); });
  const srcSel = $("sv-source");
  if (srcSel) srcSel.addEventListener("change", () => {
    const src = (SV.sources || []).find((x) => x.key === srcSel.value);
    if (!src || !SV.context) return;
    state.svSource = src.key;
    showSVSource(src);
  });
  initSVMap();
  initSVGlobe();
}

function setStageViewMode(mode, persist = true) {
  if (!["map", "globe", "split"].includes(mode)) mode = "split";
  SV.viewMode = mode;
  const body = $("sv-body");
  if (body) body.className = "sv-body mode-" + mode;
  document.querySelectorAll("#sv-tabs button").forEach((b) => b.classList.toggle("active", b.dataset.view === mode));
  if (persist) { try { localStorage.setItem("ts_stage_view", mode); } catch (_) {} }
  if (SV.map && mode !== "globe") requestAnimationFrame(() => { SV.map.invalidateSize(); if (!SV.mapFitted) ensureStageMapFit(); });
}

function initSVMap() {
  if (typeof L === "undefined") return;
  const map = L.map("sv-map", {
    crs: L.CRS.Simple, minZoom: -2, maxZoom: 5,
    zoomSnap: 0.01, zoomDelta: 0.2, wheelPxPerZoomLevel: 110, wheelDebounceTime: 18,
    zoomAnimation: true, fadeAnimation: true, markerZoomAnimation: true,
    attributionControl: false, zoomControl: true, maxBoundsViscosity: 0.3,
  });
  map.fitBounds([[-90, -180], [90, 180]], { padding: [8, 8], animate: false });
  map.setMaxBounds([[-140, -560], [140, 560]]);
  map.on("mousemove", (e) => {
    const lat = Math.max(-90, Math.min(90, e.latlng.lat));
    setSVCursor(lat, wrapLon(e.latlng.lng));
  });
  map.on("click", (e) => {
    const lat = Math.max(-90, Math.min(90, e.latlng.lat));
    setSVCursor(lat, wrapLon(e.latlng.lng));
  });
  map.on("moveend", () => {
    positionSVMarker();
    if (SV.mapRecenterPending) return;
    const c = map.getCenter();
    if (c.lng <= 180 && c.lng >= -180) return;
    SV.mapRecenterPending = true;
    setTimeout(() => {
      SV.mapRecenterPending = false;
      const cc = map.getCenter();
      if (cc.lng > 180 || cc.lng < -180) {
        const shifted = cc.lng - 360 * Math.round(cc.lng / 360);
        map.setView([Math.max(-90, Math.min(90, cc.lat)), shifted], map.getZoom(), { animate: false });
      }
    }, 0);
  });
  const pane = $("sv-pane-2d");
  if (pane && typeof ResizeObserver !== "undefined") new ResizeObserver(() => { map.invalidateSize(); }).observe(pane);
  SV.map = map;
  ensureStageMapFit();
}

function initSVGlobe() {
  const canvasEl = $("sv-globe");
  const holder = $("sv-pane-3d");
  if (!canvasEl || !holder) return;
  const renderer = new THREE.WebGLRenderer({ canvas: canvasEl, antialias: true, alpha: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(42, 1, 0.1, 50);
  const initialPos = new THREE.Vector3(2.85, 0.55, 1.25);
  camera.position.copy(initialPos);
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true; controls.dampingFactor = 0.08; controls.enablePan = false;
  controls.enableZoom = false; // custom smooth dolly below
  controls.minDistance = 1.3; controls.maxDistance = 8; controls.rotateSpeed = 0.55;
  controls.target.set(0, 0, 0);
  scene.add(new THREE.HemisphereLight(0xdcecff, 0x25303f, 1.35));
  scene.add(new THREE.AmbientLight(0xffffff, 0.35));
  const key = new THREE.DirectionalLight(0xfff3dd, 1.55);
  camera.add(key); key.position.set(1.5, 2.0, 1.0); scene.add(camera);
  const mesh = new THREE.Mesh(new THREE.SphereGeometry(1, 96, 48), new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 1.0, metalness: 0.0 }));
  scene.add(mesh);
  const marker = new THREE.Mesh(new THREE.SphereGeometry(0.018, 12, 12), new THREE.MeshBasicMaterial({ color: 0xffd24a, depthTest: false, transparent: true }));
  marker.renderOrder = 10; marker.visible = false; scene.add(marker);
  const resize = () => {
    const w = holder.clientWidth, h = holder.clientHeight;
    if (w < 2 || h < 2) return;
    renderer.setSize(w, h, false);
    camera.aspect = w / h; camera.updateProjectionMatrix();
  };
  if (typeof ResizeObserver !== "undefined") new ResizeObserver(resize).observe(holder);
  window.addEventListener("resize", resize);
  resize();
  const targetDistance = { value: initialPos.length() };
  const canvas = renderer.domElement;
  canvas.addEventListener("wheel", (ev) => {
    ev.preventDefault();
    const unit = ev.deltaMode === 1 ? 16 : (ev.deltaMode === 2 ? 120 : 1);
    const delta = ev.deltaY * unit;
    targetDistance.value = Math.max(1.3, Math.min(7.5, targetDistance.value * Math.exp(delta * 0.00115)));
  }, { passive: false });
  let pinchDist = 0;
  const touchDist = (e) => Math.hypot(e.touches[0].clientX - e.touches[1].clientX, e.touches[0].clientY - e.touches[1].clientY);
  canvas.addEventListener("touchstart", (e) => { if (e.touches.length === 2) pinchDist = touchDist(e); }, { passive: true });
  canvas.addEventListener("touchmove", (e) => {
    if (e.touches.length === 2) {
      const d = touchDist(e);
      if (d > 0 && pinchDist > 0) {
        targetDistance.value = Math.max(1.3, Math.min(7.5, targetDistance.value * pinchDist / d));
        pinchDist = d;
      }
    }
  }, { passive: true });
  const raycaster = new THREE.Raycaster();
  const ndc = new THREE.Vector2();
  canvas.addEventListener("pointermove", (ev) => {
    const rect = canvas.getBoundingClientRect();
    if (rect.width < 2) return;
    ndc.x = ((ev.clientX - rect.left) / rect.width) * 2 - 1;
    ndc.y = -((ev.clientY - rect.top) / rect.height) * 2 + 1;
    raycaster.setFromCamera(ndc, camera);
    const hits = raycaster.intersectObject(mesh, false);
    if (hits.length) {
      const p = hits[0].point.clone().normalize();
      const lat = Math.asin(Math.max(-1, Math.min(1, p.y))) * 180 / Math.PI;
      const lon = -Math.atan2(p.z, p.x) * 180 / Math.PI;
      setSVCursor(lat, lon);
    }
  });
  SV.globe = { renderer, scene, camera, controls, mesh, marker, ready: true, targetDistance, initialPos: initialPos.clone(), resize };
  (function loop() {
    requestAnimationFrame(loop);
    const dist = camera.position.length();
    const want = targetDistance.value;
    if (Math.abs(dist - want) > 0.0015) {
      const dir = camera.position.clone().normalize();
      const nd = dist + (want - dist) * 0.2;
      camera.position.copy(dir.multiplyScalar(nd));
      camera.lookAt(0, 0, 0);
    }
    controls.update();
    renderer.render(scene, camera);
  })();
}

function loadSVImage(url) {
  if (SV.images[url]) return Promise.resolve(SV.images[url]);
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => { SV.images[url] = img; resolve(img); };
    img.onerror = () => reject(new Error("failed to load " + url));
    img.src = url;
  });
}

async function getSVManifest(world, aid) {
  const key = world + "|" + aid;
  if (SV.manifestCache[key]) return SV.manifestCache[key];
  const man = await api(`/api/world/${encodeURIComponent(world)}/artifact/${aid}/mapfields`);
  SV.manifestCache[key] = man;
  return man;
}

function rgbCss(c) { return `rgb(${c.map((v) => Math.round(v)).join(",")})`; }

function renderSVLegendBlock(field) {
  const leg = field.legend || {};
  const block = document.createElement("div");
  block.className = "legend-block";
  const title = document.createElement("div");
  title.className = "legend-title";
  title.textContent = `${field.name}${leg.label ? " · " + leg.label : ""}`;
  block.appendChild(title);
  if (leg.type === "gradient" && leg.stops) {
    const stops = leg.stops;
    const min = stops[0][0], max = stops[stops.length - 1][0];
    const bar = document.createElement("div");
    bar.className = "bar";
    bar.style.background = "linear-gradient(90deg, " + stops.map(([v, c]) => `${rgbCss(c)} ${(((v - min) / Math.max(max - min, 1e-9)) * 100).toFixed(1)}%`).join(", ") + ")";
    block.appendChild(bar);
    const labels = document.createElement("div");
    labels.className = "bar-labels";
    labels.innerHTML = `<span>${esc(min)}</span><span>${esc(max)}</span>`;
    block.appendChild(labels);
  } else if (leg.type === "categorical" && leg.items) {
    const grid = document.createElement("div");
    grid.className = "cat-grid";
    for (const item of leg.items.slice(0, 16)) {
      const el = document.createElement("div");
      el.className = "cat-item";
      const sw = document.createElement("span");
      sw.className = "swatch"; sw.style.background = rgbCss(item.color);
      const nm = document.createElement("span");
      nm.textContent = item.name; nm.title = item.name;
      el.append(sw, nm); grid.appendChild(el);
    }
    block.appendChild(grid);
  }
  return block;
}

function clearSVMapLayers() {
  if (SV.map) {
    for (const el of SV.mapLayers) { try { SV.map.removeLayer(el); } catch (_) {} }
  }
  SV.mapLayers = [];
}

function drawSVGlobeTexture(active, imgs) {
  if (!SV.globe.ready) return;
  const W = 1024, H = 512;
  if (!SV.textureCanvas) {
    SV.textureCanvas = document.createElement("canvas");
    SV.textureCanvas.width = W; SV.textureCanvas.height = H;
    SV.textureCtx = SV.textureCanvas.getContext("2d");
  }
  const ctx = SV.textureCtx;
  ctx.clearRect(0, 0, W, H);
  ctx.fillStyle = "#0a1019"; ctx.fillRect(0, 0, W, H);
  active.forEach((f, i) => { if (imgs[i]) ctx.drawImage(imgs[i], 0, 0, W, H); });
  if (!SV.texture) {
    const tex = new THREE.CanvasTexture(SV.textureCanvas);
    tex.colorSpace = THREE.SRGBColorSpace;
    tex.wrapS = THREE.RepeatWrapping;
    tex.anisotropy = SV.globe.renderer.capabilities.getMaxAnisotropy();
    tex.minFilter = THREE.LinearMipmapLinearFilter;
    tex.magFilter = THREE.LinearFilter;
    SV.texture = tex;
    SV.globe.mesh.material.map = tex;
    SV.globe.mesh.material.needsUpdate = true;
  } else {
    SV.texture.needsUpdate = true;
  }
}

async function refreshSVLayers() {
  const token = ++SV.layerToken;
  const fields = SV.fields || [];
  const base = fields.find((f) => f.id === SV.base) || null;
  const overlays = fields.filter((f) => f.group === "overlay" && SV.overlays.has(f.id));
  const active = [];
  if (base) active.push(base);
  for (const o of overlays) active.push(o);
  clearSVMapLayers();
  if (SV.map) {
    active.forEach((f, i) => {
      // three copies side by side make horizontal panning wrap seamlessly across the antimeridian
      for (const shift of [-360, 0, 360]) {
        const el = L.imageOverlay(f.image_url, [[-90, -180 + shift], [90, 180 + shift]], { opacity: 1, interactive: false, zIndex: f.group === "base" ? 10 : 20 + i });
        el.addTo(SV.map);
        SV.mapLayers.push(el);
      }
    });
  }
  const leg = $("sv-legend");
  if (leg) {
    leg.innerHTML = "";
    for (const f of active) leg.appendChild(renderSVLegendBlock(f));
  }
  if (!active.length) {
    if ($("sv-map-msg")) { $("sv-map-msg").textContent = "No map field available for this artifact."; $("sv-map-msg").classList.remove("hidden"); }
    if ($("sv-globe-msg")) { $("sv-globe-msg").textContent = "No map field available for this artifact."; $("sv-globe-msg").classList.remove("hidden"); }
    return;
  }
  try {
    const imgs = await Promise.all(active.map((f) => loadSVImage(f.image_url)));
    if (token !== SV.layerToken) return;
    drawSVGlobeTexture(active, imgs);
  } catch (_) { /* map still loads images directly */ }
}

function populateSVControls(fields, preserve) {
  const baseSel = $("sv-base");
  const ovBox = $("sv-overlays");
  const baseFields = fields.filter((f) => f.group === "base");
  const overlayFields = fields.filter((f) => f.group === "overlay");
  if (preserve && baseFields.some((f) => f.id === SV.base)) { /* keep */ }
  else SV.base = (baseFields.find((f) => f.default) || baseFields[0] || {}).id || "";
  baseSel.innerHTML = baseFields.length ? baseFields.map((f) => `<option value="${esc(f.id)}" ${f.id === SV.base ? "selected" : ""}>${esc(f.name)}</option>`).join("") : '<option value="">—</option>';
  baseSel.disabled = !baseFields.length;
  baseSel.onchange = () => { SV.base = baseSel.value; refreshSVLayers(); };
  if (preserve) {
    const avail = new Set(overlayFields.map((f) => f.id));
    SV.overlays = new Set([...SV.overlays].filter((id) => avail.has(id)));
  } else {
    SV.overlays = new Set(overlayFields.filter((f) => f.default_overlay).map((f) => f.id));
  }
  ovBox.innerHTML = overlayFields.map((f) => `<label title="${esc(f.description || "")}"><input type="checkbox" data-field="${esc(f.id)}" ${SV.overlays.has(f.id) ? "checked" : ""}>${esc(f.name)}</label>`).join("");
  ovBox.querySelectorAll("input").forEach((inp) => inp.addEventListener("change", () => {
    if (inp.checked) SV.overlays.add(inp.dataset.field); else SV.overlays.delete(inp.dataset.field);
    refreshSVLayers();
  }));
}

function emptyStageView(msg, title, prov) {
  SV.artifact = null; SV.world = null; SV.fields = []; SV.base = null; SV.overlays = new Set();
  SV.layerToken++;
  clearSVMapLayers();
  const bs = $("sv-base"); if (bs) { bs.innerHTML = '<option value="">—</option>'; bs.disabled = true; }
  const ov = $("sv-overlays"); if (ov) ov.innerHTML = "";
  const leg = $("sv-legend"); if (leg) leg.innerHTML = "";
  if (title !== undefined) $("sv-title").textContent = title;
  if (prov !== undefined) $("sv-prov").textContent = prov;
  for (const id of ["sv-map-msg", "sv-globe-msg"]) {
    const el = $(id);
    if (el) { el.textContent = msg || "Nothing built to display yet."; el.classList.remove("hidden"); }
  }
  if (SV.textureCanvas && SV.textureCtx) {
    SV.textureCtx.clearRect(0, 0, 1024, 512);
    SV.textureCtx.fillStyle = "#0a1019"; SV.textureCtx.fillRect(0, 0, 1024, 512);
    if (SV.texture) SV.texture.needsUpdate = true;
  }
}

async function showStageArtifact({ world, aid, title, prov, emptyMsg }) {
  const token = ++SV.token;
  if (!aid) { emptyStageView(emptyMsg, title, prov); return; }
  let man;
  try { man = await getSVManifest(world, aid); }
  catch (err) { if (token === SV.token) emptyStageView("Could not load map fields: " + err.message, title, prov); return; }
  if (token !== SV.token) return;
  const same = SV.artifact === aid && SV.world === world;
  SV.artifact = aid; SV.world = world; SV.fields = man.fields || [];
  $("sv-title").textContent = title || "";
  $("sv-prov").textContent = prov || "";
  for (const id of ["sv-map-msg", "sv-globe-msg"]) { const el = $(id); if (el) el.classList.add("hidden"); }
  populateSVControls(SV.fields, same);
  await refreshSVLayers();
}

function showSVSource(source) {
  const ctx = SV.context;
  if (!ctx || !source) return;
  let title, prov;
  if (source.context) {
    title = `${ctx.stageLabel} · context from ${stageName(source.node)}`;
    prov = `upstream context (not this stage's output) · ${source.tier} · ${gridTxt(source.grid)} · artifact ${source.aid.slice(0, 12)}`;
  } else {
    title = `${ctx.stageLabel} · ${source.primary ? "output" : "internal"}: ${stageName(source.node)}`;
    prov = `${source.tier} · ${gridTxt(source.grid)} · ${source.state} · artifact ${source.aid.slice(0, 12)}`;
  }
  showStageArtifact({ world: ctx.c.key, aid: source.aid, title, prov, emptyMsg: `${ctx.stageLabel} is not built yet.` });
}

function syncStageViewForDetail(c, plan, stage, e, stageLabel) {
  const main = mainStageFor(stage);
  const usable = (node) => {
    const x = plan.stages[node];
    return x && (x.state === "built" || x.state === "cached") && x.artifact ? x : null;
  };
  // current-stage sources in pipeline order: internal nodes first, primary output last
  const stageSources = [];
  for (const node of (main.nodes || [main.id])) {
    const x = usable(node);
    if (!x) continue;
    stageSources.push({
      key: node, node, aid: x.artifact, primary: node === main.id, context: false,
      state: x.state, tier: x.tier, grid: x.grid,
      label: `${stageName(node)}${node === main.id ? " — stage output" : " — internal"}`,
    });
  }
  // stable context source: latest built previous workflow stage (never disappears)
  let contextSource = null;
  const idx = MAIN_STAGES.findIndex((m) => m.id === main.id);
  for (let i = idx - 1; i >= 0; i--) {
    const pm = MAIN_STAGES[i];
    const px = usable(pm.id);
    if (px) {
      contextSource = {
        key: "context:" + pm.id, node: pm.id, aid: px.artifact, primary: false, context: true,
        state: px.state, tier: px.tier, grid: px.grid, label: `Context: ${stageName(pm.id)} (upstream)`,
      };
      break;
    }
  }
  const sources = stageSources.slice();
  if (contextSource) sources.push(contextSource);
  SV.sources = sources;
  SV.context = { c, plan, stage, stageLabel };
  const srcSel = $("sv-source");
  if (!sources.length) {
    if (srcSel) { srcSel.innerHTML = '<option value="">—</option>'; srcSel.disabled = true; }
    state.svSource = null;
    emptyStageView(`${stageLabel} is not built yet, and no upstream stage is built either. Run this stage to populate the map.`, `${stageLabel} · not built`, "");
    return;
  }
  let chosen = sources.find((x) => x.key === state.svSource);
  if (!chosen) {
    const primary = stageSources.find((x) => x.primary);
    if (primary) chosen = primary;
    else if (stageSources.length) chosen = stageSources[stageSources.length - 1];
    else chosen = contextSource || sources[0];
  }
  state.svSource = chosen.key;
  if (srcSel) {
    srcSel.disabled = sources.length < 2;
    srcSel.innerHTML = sources.map((x) => `<option value="${esc(x.key)}" ${x.key === chosen.key ? "selected" : ""}>${esc(x.label)}</option>`).join("");
  }
  showSVSource(chosen);
}

function stageNavigation(c, plan, stage, e, stageLabel) {
  const main = mainStageFor(stage);
  const mainIdx = MAIN_STAGES.findIndex((m) => m.id === main.id);
  const prevMain = mainIdx > 0 ? MAIN_STAGES[mainIdx - 1] : null;
  const nextMain = mainIdx + 1 < MAIN_STAGES.length ? MAIN_STAGES[mainIdx + 1] : null;
  const ws = workflowStageState(plan, main);
  const nextEnabled = !!nextMain && ws.state === "built";
  const nextLabel = nextMain ? "Next stage →" : "End of pipeline";
  const prevLabel = prevMain ? `← ${prevMain.label}` : "← Previous";
  const stateTxt = ws.state === "waiting" ? "not ready (build previous stage)" : ws.state;
  return `<div class="stage-nav-bar">
    <div class="here-line">Stage <b>${main.num} / ${MAIN_STAGES.length}</b> · <b>${esc(stageLabel)}</b> · ${esc(stateTxt)} · grid ${esc(e.tier)}</div>
    <div class="nav-btns">
      <button id="stage-prev" ${prevMain ? "" : "disabled"} title="Move to previous stage (no build)">${esc(prevLabel)}</button>
      <button id="stage-next" class="${nextEnabled ? "primary" : ""}" ${nextEnabled ? "" : "disabled"} title="${nextEnabled ? `Open ${esc(nextMain.label)}; does not run it` : "Build this stage first"}">${esc(nextLabel)}</button>
    </div>
  </div>`;
}

async function goNextStage() {
  const c = state.detail; if (!c) return;
  const plan = c.plan; const main = mainStageFor(state.stage);
  const idx = MAIN_STAGES.findIndex((m) => m.id === main.id);
  const next = MAIN_STAGES[idx + 1];
  if (!next) return;
  const ws = workflowStageState(plan, main);
  if (ws.state !== "built") { toast("Build this stage before moving to the next one"); return; }
  selectStage(next.id);
}

function goPrevStage() {
  const main = mainStageFor(state.stage);
  const idx = MAIN_STAGES.findIndex((m) => m.id === main.id);
  if (idx > 0) selectStage(MAIN_STAGES[idx - 1].id);
}

// ----------------------------------------------------------------------------- detail rendering

function workflowBadge(ws) {
  const cls = ws.state === "built" || ws.state === "cached" ? "ok" : ws.state === "ready" ? "info" : ws.state === "blocked" ? "warn" : "";
  const txt = ws.state === "waiting" ? "build previous stage first" : ws.state;
  return `<span class="badge ${cls}">${esc(txt)}</span>`;
}

function renderDetail(preserveScroll = false) {
  const el = $("detail");
  const c = state.detail;
  if (!c || !c.plan) { el.innerHTML = '<div class="empty pad">Select a seed.</div>'; return; }
  const plan = c.plan;
  const sc = preserveScroll ? el.scrollTop : 0;
  const stage = state.stage;
  const main = MAIN_STAGES.find((m) => m.id === stage) || MAIN_STAGES[0];
  const e = plan.stages[main.id] || {};
  const ws = workflowStageState(plan, main);
  const tiers = (state.data && state.data.tiers) || ["192x96", "384x192", "768x384"];
  const activeJob = (c.jobs || []).find((j) => ["queued", "running"].includes(j.status));
  const action = selectedAction(plan, stage);
  const previews = e.previews || {};
  const nodeLatest = (c.nodes || []).find((n) => n.node === main.id);
  const metricsForMetrics = e.metrics || (nodeLatest && nodeLatest.metrics) || {};
  const comments = c.comments || [];
  const stageLabel = stageName(main.id);
  const cacheChip = e.state === "cached" ? `<span class="cache-chip">cached ✓ ${esc((e.artifact || "").slice(0, 10))}</span>` : "";
  const actionHtml = actionBoxHtml(action, main);
  const stepNodes = main.nodes || [main.id];
  const stepsHtml = `<div class="stage-steps"><div class="nlabel">Stage steps · pipeline order</div>${stepNodes.map((node) => {
    const ne = plan.stages[node] || {};
    const isOutput = node === main.id;
    const selId = isOutput ? "stage-grid-select" : `stage-grid-${node}`;
    return `<div class="step-row${isOutput ? " is-output" : ""}">
      <div class="step-head"><span class="step-name">${esc(stageName(node))}</span>${isOutput ? '<span class="badge info">output</span>' : ""}<span class="step-node muted">${esc(node)}</span>${internalStateBadge(ne)}</div>
      <div class="step-grid">${gridSelectHtml(selId, node, ne, tiers, plan)}</div>
      <div class="step-note muted">${ne.source === "override" ? `override ${esc(ne.tier)}` : ne.source === "inherited" ? `inherited ${esc(ne.tier)}` : `base ${esc(ne.tier || "?")}`} · grids equal or finer downstream only</div>
    </div>`;
  }).join("")}</div>`;
  const navHtml = stageNavigation(c, plan, stage, e, stageLabel);

  const noteForm = `<div class="note-box">
      <textarea id="comment-text" placeholder="What do you see? What should change in the model?"></textarea>
      <div class="nrow"><select id="comment-tag">
        <option value="look">look / taste</option><option value="parameter">parameter</option>
        <option value="model bug">model bug</option><option value="seed">seed</option><option value="general">general</option>
      </select><button id="comment-add">Add note</button></div>
    </div>`;

  const footLinks = [];
  if (previews.report) footLinks.push(`<a href="${previews.report}" target="_blank" rel="noopener">report ↗</a>`);
  if (previews.contact_sheet) footLinks.push(`<a href="${previews.contact_sheet}" target="_blank" rel="noopener">review sheet ↗</a>`);
  if (previews.preview) footLinks.push(`<a href="${previews.preview}" target="_blank" rel="noopener">preview ↗</a>`);
  const canvasFoot = `<div class="canvas-foot"><span>${esc(stageLabel)} · ${esc(e.tier)} (${gridTxt(e.grid)})${e.artifact ? ` · artifact ${esc(e.artifact.slice(0, 12))}` : ""}${e.elapsed_s != null ? ` · ${Number(e.elapsed_s).toFixed(1)}s` : ""}</span><span>${footLinks.join(" ")}</span></div>`;

  // parameters / variant drawer
  if (!PARAM_STAGES.includes(state.branchStage)) state.branchStage = "terrain";
  const paramOpts = PARAM_STAGES.map((s) => `<option value="${s}" ${s === state.branchStage ? "selected" : ""}>${esc(stageName(s))} (${s})</option>`).join("");
  const branchKnobs = (state.data.knobs && state.data.knobs[state.branchStage]) || [];
  const branchOverrides = c.overrides || {};
  const branchKnobHtml = branchKnobs.length ? branchKnobs.map((k) => {
    const cur = (branchOverrides[state.branchStage] && Object.prototype.hasOwnProperty.call(branchOverrides[state.branchStage], k.key)) ? branchOverrides[state.branchStage][k.key] : k.default;
    const min = k.min !== undefined ? `min="${k.min}"` : ""; const max = k.max !== undefined ? `max="${k.max}"` : "";
    return `<label>${esc(k.key)} <span class="muted">${k.type}${k.min !== undefined ? ` ${k.min}..${k.max}` : ""}</span>
      <input type="number" data-key="${esc(k.key)}" data-kind="${esc(k.type)}" data-orig="${esc(cur)}" value="${esc(cur)}" ${min} ${max} ${k.type === "int" ? 'step="1"' : 'step="any"'}></label>`;
  }).join("") : '<div class="muted">No curated knobs for this stage.</div>';

  const paramsPreview = JSON.stringify(c.overrides || {}, null, 1);
  const gridSummary = c.stage_grids && Object.keys(c.stage_grids).length ? Object.entries(c.stage_grids).map(([k, v]) => `${k}=${v}`).join(", ") : "(base schedule)";
  const drawer = (key, title, sub, body) => `<details class="drawer" data-drawer="${key}" ${state.drawers[key] ? "open" : ""}>
      <summary>${title}${sub ? ` <span class="sub">${sub}</span>` : ""}</summary>
      <div class="drawer-body">${body}</div>
    </details>`;

  const lineage = c.lineage || [c.id];
  const seedHtml = `<div class="seed-head">
    <div>
      <div class="seed-title">seed ${c.seed}${c.label ? ` <span class="label">· ${esc(c.label)}</span>` : ""}</div>
      <div class="seed-sub">
        <span class="badge">#${esc(c.id)}</span>
        <span class="badge info">base ${esc(c.tier)} (${gridTxt(c.grid)})</span>
        ${c.stage_grids && Object.keys(c.stage_grids).length ? `<span class="badge">${esc(Object.entries(c.stage_grids).map(([k, v]) => `${k}=${v}`).join(" · "))}</span>` : ""}
        ${c.parent ? `<span class="muted">${c.branch_from ? `variant of ${esc(c.parent)} from ${esc(c.branch_from)}` : `variant of ${esc(c.parent)}`}</span>` : ""}
        ${c.retired ? '<span class="badge">retired</span>' : ""}
        ${c.comments_count ? `<span class="muted">${c.comments_count} note${c.comments_count === 1 ? "" : "s"}</span>` : ""}
      </div>
    </div>
    <div class="seed-actions">
      <button id="act-params" title="Edit curated parameters; changes create a linked variant">✎ Edit parameters…</button>
      <button id="act-retire">${c.retired ? "Restore" : "Retire"}</button>
    </div>
  </div>`;

  const jobHtml = activeJob ? `<div class="job-box" id="job-box"><div class="job-head"><span class="spinner"></span><span id="job-title">${esc(activeJob.type)} ${esc(activeJob.to || activeJob.world || "")} · ${esc(activeJob.status)}</span></div><pre id="job-log">${esc(activeJob.log || "starting…")}</pre></div>` : "";

  const secondary = `<div class="secondary-stack" style="margin-top:10px">
    ${drawer("details", "Stage details &amp; resampling", esc(stageLabel), `
      <div class="kv">
        <span class="k">workflow state</span><span class="v">${esc(ws.state)}</span>
        <span class="k">primary node</span><span class="v">${esc(main.id)} · ${esc(e.tier)} (${gridTxt(e.grid)}) · ${esc(e.source || "")}</span>
        <span class="k">artifact</span><span class="v">${e.artifact ? esc(e.artifact) : "—"}</span>
        <span class="k">inputs</span><span class="v">${e.run_artifacts ? Object.entries(e.run_artifacts).map(([k, v]) => `${esc(k)} ${esc(v.slice(0, 8))}`).join(" · ") : "—"}</span>
      </div>
      <div class="prompt">Resampling into ${gridTxt(e.grid)}</div>
      ${resamplingHtml(e)}
      ${(main.internal || []).map((node) => {
        const ne = plan.stages[node] || {};
        return `<div class="prompt">Internal: ${esc(stageName(node))} (${esc(node)}) · ${esc(ne.tier || "?")} · ${esc(ne.state || "")}</div>${resamplingHtml(ne)}`;
      }).join("")}
      ${Object.keys(metricsForMetrics).length ? `<div class="prompt">Key metrics</div><div class="kv">${Object.entries(metricsForMetrics).map(([k, v]) => `<span class="k">${esc(k)}</span><span class="v">${esc(typeof v === "number" ? fmtVal(v) : JSON.stringify(v))}</span>`).join("")}</div>` : ""}
    `)}
    ${drawer("params", "Edit parameters &amp; provenance", "creates a linked variant", `
      <div class="branch-box">
        <div class="brow">
          <label class="muted" style="font-size:11px">from stage <select id="branch-stage">${paramOpts}</select></label>
          <input type="text" id="branch-label" placeholder="variant label (optional)">
        </div>
        <div class="muted" style="font-size:11px">Changing curated parameters saves a separate linked variant of this seed and runs from the chosen stage; unchanged upstream artifacts are cache hits. Stage grids can be changed directly in their stage view without creating a variant.</div>
        <div id="branch-knobs" class="knob-grid">${branchKnobHtml}</div>
        <div><button id="branch-create" class="primary small">Save variant &amp; run stage</button></div>
      </div>
      <div class="prompt">Current candidate</div>
      <div class="kv">
        <span class="k">lineage</span><span class="v">${esc(lineage.join(" → "))}</span>
        <span class="k">stage grid schedule</span><span class="v">${esc(gridSummary)}</span>
        <span class="k">base grid</span><span class="v">${esc(c.tier)} (${gridTxt(c.grid)})</span>
        <span class="k">parameter overrides</span><span class="v">${Object.keys(c.overrides || {}).length ? "" : "(none — base defaults)"}</span>
      </div>
      ${Object.keys(c.overrides || {}).length ? `<pre style="margin:5px 0 0;background:#0a0f16;border:1px solid var(--line);border-radius:5px;padding:6px;font-size:11px;color:#b9c6d8;overflow:auto">${esc(paramsPreview)}</pre>` : ""}
      <div class="prompt">Stage grids</div>
      <div class="muted" style="font-size:11px">A stage grid override applies at that stage and is inherited by later stages. Grids may stay equal or get finer downstream; a coarser child is rejected. Inputs from different grids are resampled before the stage runs (including uplift from lithosphere into terrain).</div>
    `)}
    ${drawer("jobs", "Jobs &amp; logs", activeJob ? "1 active" : `${(c.jobs || []).length} recent`, `
      <div class="job-history">${(c.jobs || []).slice(0, 8).map((j) => `<div class="vitem">${esc(j.type)} ${esc(j.to || j.world || "")} · <b>${esc(j.status)}</b>${j.error ? " · " + esc(j.error) : ""} <span class="muted">${esc(j.created || "")}</span></div>`).join("") || '<div class="empty">No jobs yet.</div>'}</div>
      ${activeJob ? '<div class="muted" style="font-size:11px;margin-top:5px">The active job log is pinned above the stage strip.</div>' : ""}
    `)}
    ${drawer("notes", "Saved notes", `${comments.length}`, `${comments.map((cm) => `<div class="comment"><div class="cmeta"><span class="tag">${esc(cm.tag || "general")}</span>${esc(cm.time || "")}${cm.node ? " · " + esc(cm.node) : ""}</div>${esc(cm.text)}</div>`).join("") || '<div class="empty">No notes yet.</div>'}`)}
  </div>`;

  const svEl = $("stage-view");
  if (svEl && svEl.parentElement) svEl.remove();

  el.innerHTML = `
    ${seedHtml}
    ${jobHtml}
    ${navHtml}
    <div id="stage-strip" class="stage-strip">${renderStageStrip(c, plan)}</div>
    <div class="stage-workspace">
      <div class="canvas-col">
        <div class="canvas-card">
          <div class="canvas-head"><span class="ctitle">${esc(stageLabel)}${activeJob ? ` · <span class="muted" style="font-weight:400">map updates when the job finishes</span>` : ""}</span><span class="muted" style="font-size:11px">actual map &amp; globe · pick source and field above</span></div>
          <div id="canvas-slot"></div>
          ${canvasFoot}
        </div>
      </div>
      <aside class="inspector">
        <div class="insp-head">
          <div><h3>${esc(stageLabel)}</h3><div class="isub">stage node ${esc(main.id)} · grid ${esc(e.tier)} (${gridTxt(e.grid)}) · ${esc(e.source || "")}</div></div>
          <div>${workflowBadge(ws)} ${cacheChip}</div>
        </div>
        <div class="primary-action">${actionHtml}</div>
        ${stepsHtml}
        ${renderMetrics(e, c)}
        ${noteForm}
      </aside>
    </div>
    ${secondary}
  `;

  if (svEl) {
    const slot = $("canvas-slot");
    if (slot) { slot.appendChild(svEl); svEl.classList.remove("hidden"); }
  }
  ensureStageMapFit();
  syncStageViewForDetail(c, plan, stage, e, stageLabel);

  // events
  el.querySelectorAll(".stage-card").forEach((card) => {
    card.addEventListener("click", () => selectStage(card.dataset.stage));
    card.addEventListener("keydown", (ev) => { if (ev.key === "Enter" || ev.key === " ") { ev.preventDefault(); selectStage(card.dataset.stage); } });
  });
  el.querySelectorAll("[data-action]").forEach((b) => b.addEventListener("click", () => {
    const a = b.dataset.action;
    if (a === "run" || a === "load") runTo(b.dataset.node);
    else if (a === "stage") selectStage(b.dataset.node);
  }));
  const prevBtn = $("stage-prev"); if (prevBtn) prevBtn.addEventListener("click", goPrevStage);
  const nextBtn = $("stage-next"); if (nextBtn) nextBtn.addEventListener("click", goNextStage);
  el.querySelectorAll("select.stage-grid-select").forEach((sel) => sel.addEventListener("change", () => onGridSelect(sel)));
  $("act-params").addEventListener("click", () => {
    state.drawers.params = true;
    const preferred = PARAM_STAGES.includes(state.stage) ? state.stage : (state.stage === "export" ? "minerals" : "terrain");
    state.branchStage = preferred;
    renderDetail(true);
    const bd = document.querySelector('details[data-drawer="params"]');
    if (bd) bd.scrollIntoView({ behavior: "smooth", block: "nearest" });
  });
  $("act-retire").addEventListener("click", () => toggleFlag("retire", !c.retired));
  $("comment-add").addEventListener("click", addComment);
  const ct = $("comment-text");
  if (ct) ct.addEventListener("keydown", (e) => { if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) addComment(); });
  el.querySelectorAll("details.drawer").forEach((d) => d.addEventListener("toggle", () => { state.drawers[d.dataset.drawer] = d.open; }));
  const bs = $("branch-stage");
  if (bs) bs.addEventListener("change", () => { state.branchStage = bs.value; updateBranchKnobs(c); });
  const bc = $("branch-create");
  if (bc) bc.addEventListener("click", createBranch);
  el.scrollTop = preserveScroll ? sc : 0;
}

function selectStage(node) {
  if (!state.detail || !state.detail.plan.stages[node]) return;
  const main = mainStageFor(node);
  state.stage = main.id;
  state.svSource = null;
  syncUrl(); renderBreadcrumb(); renderDetail(false);
}

function updateBranchKnobs(c) {
  const box = $("branch-knobs");
  if (!box) return;
  const knobs = (state.data.knobs && state.data.knobs[state.branchStage]) || [];
  const overrides = c.overrides || {};
  box.innerHTML = knobs.length ? knobs.map((k) => {
    const cur = (overrides[state.branchStage] && Object.prototype.hasOwnProperty.call(overrides[state.branchStage], k.key)) ? overrides[state.branchStage][k.key] : k.default;
    const min = k.min !== undefined ? `min="${k.min}"` : ""; const max = k.max !== undefined ? `max="${k.max}"` : "";
    return `<label>${esc(k.key)} <span class="muted">${k.type}${k.min !== undefined ? ` ${k.min}..${k.max}` : ""}</span>
      <input type="number" data-key="${esc(k.key)}" data-kind="${esc(k.type)}" data-orig="${esc(cur)}" value="${esc(cur)}" ${min} ${max} ${k.type === "int" ? 'step="1"' : 'step="any"'}></label>`;
  }).join("") : '<div class="muted">No curated knobs for this stage.</div>';
}

// ----------------------------------------------------------------------------- stage grid actions

function onGridSelect(sel) {
  const node = sel.dataset.node;
  const plan = state.detail && state.detail.plan;
  const min = minGridForStage(node, plan || { stages: {} });
  if (sel.value === "__custom") {
    const cur = (plan.stages[node] || {}).tier || "384x192";
    const answer = window.prompt(`Custom stage grid LONxLAT for ${stageName(node)} (even dimensions, must be ${min.nlon}×${min.nlat} or finer):`, cur);
    if (answer === null) { renderDetail(true); return; }
    const t = answer.trim().toLowerCase().replace("×", "x");
    if (!gridAllowed(t, min)) {
      toast(`Grid must be an even LONxLAT at least ${min.nlon}×${min.nlat} (previous stage); child stages cannot get coarser`);
      renderDetail(true); return;
    }
    setStageGrid(node, t);
    return;
  }
  const val = sel.value || null;
  if (val && !gridAllowed(val, min)) {
    toast(`Grid must be at least ${min.nlon}×${min.nlat} (previous stage); child stages cannot get coarser`);
    renderDetail(true); return;
  }
  setStageGrid(node, val);
}

async function setStageGrid(node, grid) {
  if (!state.selected) return;
  if (grid && gridIsHeavy(grid)) {
    if (!window.confirm(`Grid ${grid} is very large and may run slowly / use a lot of memory. Continue?`)) { renderDetail(true); return; }
  }
  try {
    const r = await api(`/api/lab/${encodeURIComponent(state.project)}/candidates/${state.selected}/stage-grid`, {
      method: "POST", body: JSON.stringify({ node, grid: grid || null }),
    });
    const e = r.plan.stages[node];
    await loadDetail(state.selected, state.stage, true);
    state.detail.plan = r.plan;
    if (e && (e.state === "built" || e.state === "cached")) {
      toast(`Cached ${stageName(node)} artifact loaded at ${e.tier}`);
    } else if (e) {
      toast(`${stageName(node)} set to ${e.tier} (${e.source}) — ${e.state}`);
    }
    // update note: set_stage_grid already adopts cached; re-render using fresh plan
  } catch (err) { toast("Grid change failed: " + err.message); }
}

async function runTo(to) {
  if (!state.selected) return;
  try {
    const r = await api(`/api/lab/${encodeURIComponent(state.project)}/candidates/${state.selected}/run`, {
      method: "POST", body: JSON.stringify({ to }),
    });
    await loadDetail(state.selected, state.stage, true);
    pollBuildJob(r.job.id);
  } catch (err) { toast(err.message); }
}

async async function toggleFlag(kind, value) {
  if (!state.selected) return;
  try {
    if (kind === "star") await api(`/api/lab/${encodeURIComponent(state.project)}/candidates/${state.selected}/star`, { method: "POST", body: JSON.stringify({ star: value }) });
    else await api(`/api/lab/${encodeURIComponent(state.project)}/candidates/${state.selected}/retire`, { method: "POST", body: JSON.stringify({ retired: value }) });
    await refreshProject(state.selected, state.stage);
  } catch (err) { toast(err.message); }
}

async async function rollNew() {
  const tier = $("new-seed-grid").value;
  if (gridIsHeavy(tier) && !window.confirm(`Base grid ${tier} is very large; every stage will default to this heavy grid. Continue?`)) return;
  state.newSeedGrid = tier;
  $("roll-btn").disabled = true;
  try {
    const r = await api(`/api/lab/${encodeURIComponent(state.project)}/candidates`, { method: "POST", body: JSON.stringify({ tier }) });
    const cand = r.candidate;
    toast(`Rolled seed ${cand.seed} (base ${tier}) — generating starting conditions…`);
    const job = await api(`/api/lab/${encodeURIComponent(state.project)}/candidates/${cand.id}/run`, { method: "POST", body: JSON.stringify({ to: "plates" }) });
    state.stage = null;
    await refreshProject(cand.id);
    pollBuildJob(job.job.id);
  } catch (err) { toast("Roll failed: " + err.message); }
  finally { $("roll-btn").disabled = false; }
}

async function createBranch() {
  const c = state.detail;
  if (!c) return;
  const stage = $("branch-stage").value;
  const overrides = {};
  document.querySelectorAll("#branch-knobs input").forEach((inp) => {
    const orig = parseFloat(inp.dataset.orig);
    const val = inp.value === "" ? NaN : parseFloat(inp.value);
    if (!Number.isFinite(val)) return;
    if (val !== orig) {
      overrides[stage] = overrides[stage] || {};
      overrides[stage][inp.dataset.key] = inp.dataset.kind === "int" ? Math.round(val) : val;
    }
  });
  const body = {
    from_node: stage, overrides, label: ($("branch-label").value || "").trim(),
    to: stage, run: true,
  };
  try {
    const r = await api(`/api/lab/${encodeURIComponent(state.project)}/candidates/${c.id}/branch`, { method: "POST", body: JSON.stringify(body) });
    const cand = r.candidate;
    toast(`Branched ${c.id} → ${cand.id} from ${stage}`);
    state.stage = stage;
    await refreshProject(cand.id, stage);
    if (r.job) pollBuildJob(r.job.id);
  } catch (err) { toast("Branch failed: " + err.message); }
}

async function addComment() {
  const ta = $("comment-text");
  const text = (ta.value || "").trim();
  if (!text) { toast("Write a note first"); return; }
  const tag = $("comment-tag").value;
  const latest = state.detail && state.detail.latest;
  try {
    await api(`/api/lab/${encodeURIComponent(state.project)}/candidates/${state.selected}/comments`, {
      method: "POST", body: JSON.stringify({ text, tag, node: (latest && latest.node) || state.stage, artifact: latest ? latest.artifact : null }),
    });
    toast("Note saved");
    await refreshProject(state.selected, state.stage);
  } catch (err) { toast(err.message); }
}

// ----------------------------------------------------------------------------- jobs

function pollBuildJob(jid) {
  if (state.pollBuild && state.pollBuild.jid === jid) return;
  const token = { jid };
  state.pollBuild = token;
  let failures = 0;
  const tick = async () => {
    if (state.pollBuild !== token) return;
    let j;
    try {
      j = await api(`/api/lab/${encodeURIComponent(state.project)}/jobs/${jid}`);
      failures = 0;
    } catch (err) {
      if (state.pollBuild !== token) return;
      failures += 1;
      const box = $("job-box");
      if (box) {
        const title = $("job-title");
        if (title) title.textContent = `job ${jid} · connection issue (retry ${failures})`;
      }
      if (failures <= 15) { setTimeout(tick, Math.min(5000, 400 * failures)); return; }
      state.pollBuild = null;
      toast("Lost contact with the job — focus/refresh to check its state", 5000);
      return;
    }
    const box = $("job-box");
    if (box) {
      const title = $("job-title");
      if (title) title.textContent = `${j.type} ${j.to || j.world || ""} · ${j.status}`;
      const log = $("job-log");
      if (log) { log.textContent = j.log || "…"; log.scrollTop = log.scrollHeight; }
    }
    if (["done", "failed", "cancelled"].includes(j.status)) {
      state.pollBuild = null;
      if (j.status === "done") { state.svSource = null; toast("Job finished"); }
      else if (j.status === "failed") toast("Job failed: " + (j.error || "see log"), 5000);
      await refreshProject(state.selected, state.stage);
      if (j.status === "failed") {
        const box2 = $("job-box");
        if (box2) { box2.classList.add("failed"); const log = $("job-log"); if (log) log.textContent = (j.log || "") + "\n" + (j.error || ""); }
      } else if (j.status === "cancelled") toast("Job cancelled");
      return;
    }
    setTimeout(tick, 700);
  };
  setTimeout(tick, 250);
}

async function resumeActiveJobPoll() {
  if (!state.project || !state.selected || !state.detail || document.hidden) return;
  try {
    const d = await api(`/api/lab/${encodeURIComponent(state.project)}/candidates/${state.selected}`);
    if (state.selected !== d.id) return;
    const active = (d.jobs || []).find((j) => ["queued", "running"].includes(j.status));
    const shown = (state.detail.jobs || []).find((j) => ["queued", "running"].includes(j.status));
    if (active) {
      if (!state.pollBuild || state.pollBuild.jid !== active.id) pollBuildJob(active.id);
    } else if (shown || state.pollBuild) {
      // Job finished/was reconciled while the tab was hidden or polling was interrupted.
      if (!state.pollBuild || state.pollBuild.jid === (shown && shown.id)) state.pollBuild = null;
      await refreshProject(state.selected, state.stage);
    }
  } catch (_) { /* transient; next focus/visibility retries */ }
}

// ----------------------------------------------------------------------------- verification + tools

function renderVerifyList() {
  const el = $("verify-list");
  const cnt = $("verify-count");
  if (!el) return;
  const vs = (state.data && state.data.verifications) || [];
  if (cnt) cnt.textContent = vs.length ? `· ${vs.length}` : "";
  if (!vs.length) { el.innerHTML = ""; return; }
  el.innerHTML = vs.slice(0, 8).map((v) => {
    const c = v.counts || {};
    return `<div class="vitem"><b>${esc(v.name)}</b> <span class="muted">${esc(v.tier)} · ${v.seeds.length} seeds</span>
      <div class="vcounts"><span class="pass">✓ ${c.pass || 0}</span><span class="warn">● ${c.warn || 0}</span><span class="fail">✗ ${c.fail || 0}</span>${v.invariant_failures ? `<span class="fail">invariants failed: ${v.invariant_failures}</span>` : '<span class="muted">invariants ok</span>'}</div>
      <a href="${v.report}" target="_blank" rel="noopener">report ↗</a>${v.contact_sheet ? `<a href="${v.contact_sheet}" target="_blank" rel="noopener">map sheet ↗</a>` : ""}</div>`;
  }).join("");
}

async function startVerify() {
  const answer = window.prompt("How many draft seeds should the generator check? (1–20)\nEach seed runs the full pipeline once; existing cached seeds are reused.", "3");
  if (answer === null) return;
  const seeds = parseInt(answer, 10);
  if (!(seeds >= 1 && seeds <= 20)) { toast("Enter a number between 1 and 20"); return; }
  try {
    const r = await api(`/api/lab/${encodeURIComponent(state.project)}/verify`, { method: "POST", body: JSON.stringify({ seeds, tier: "192x96" }) });
    toast("Verification job started in the background");
    pollVerify(r.job.id);
  } catch (err) { toast(err.message); }
}

function pollVerify(jid) {
  if (state.pollVerify === jid) return;
  state.pollVerify = jid;
  const box = () => $("verify-box");
  const tick = async () => {
    if (state.pollVerify !== jid) return;
    let j;
    try { j = await api(`/api/lab/${encodeURIComponent(state.project)}/jobs/${jid}`); }
    catch (err) { state.pollVerify = null; return; }
    const b = box();
    if (b) b.innerHTML = `<div class="job-box"><div class="job-head"><span class="spinner"></span><span>Verifying · ${esc(j.status)} (${esc(j.seeds || "")} seeds)</span></div><pre>${esc(j.log || "starting…")}</pre></div>`;
    if (["done", "failed", "cancelled"].includes(j.status)) {
      state.pollVerify = null;
      if (j.status === "done") {
        const c = (j.result && j.result.counts) || {};
        toast(`Verification done: ${c.pass || 0} pass / ${c.warn || 0} warn / ${c.fail || 0} fail`);
      } else if (j.status === "failed") toast("Verification failed: " + (j.error || "see log"), 5000);
      if (b) b.innerHTML = "";
      await refreshProject(state.selected, state.stage);
      return;
    }
    setTimeout(tick, 900);
  };
  setTimeout(tick, 300);
}

async function cleanCache() {
  if (!window.confirm("Remove unpinned trial artifacts from the store?\nStarred candidates, approvals, noted artifacts, refined tiles and primary worlds are kept.")) return;
  try {
    const r = await api("/api/gc", { method: "POST", body: "{}" });
    toast(`Cache cleaned: removed ${r.removed_count} artifacts (${(r.removed_bytes / 1e6).toFixed(1)} MB), kept ${r.pinned_count} pinned`);
    await refreshProject(state.selected, state.stage);
  } catch (err) { toast("GC failed: " + err.message); }
}

async function showFeedback() {
  try {
    const r = await api(`/api/lab/${encodeURIComponent(state.project)}/feedback`);
    state.modalText = r.markdown || "(no notes yet)";
    $("modal-title").textContent = `Feedback digest · ${state.project}`;
    $("modal-body").textContent = state.modalText;
    $("modal").classList.remove("hidden");
  } catch (err) { toast(err.message); }
}

init().catch((err) => toast("Lab failed to start: " + err.message, 6000));
