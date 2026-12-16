"""Background jobs (subprocess based) for the lab UI: build a candidate to a node, or run verification."""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
import traceback
import uuid
from pathlib import Path

from . import config, core, lab


def jobs_dir(root: Path, project: str) -> Path:
    return lab.lab_dir(root, project) / "jobs"


def job_path(root: Path, project: str, jid: str) -> Path:
    return jobs_dir(root, project) / f"{jid}.json"


def log_path(root: Path, project: str, jid: str) -> Path:
    return jobs_dir(root, project) / f"{jid}.log"


def _pid_alive(pid: object) -> bool:
    try:
        pid_i = int(pid)
    except (TypeError, ValueError):
        return False
    if pid_i <= 0:
        return False
    try:
        os.kill(pid_i, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass
    except OSError:
        return False
    # A finished child that the server has not reaped yet can be a zombie; /proc tells us.
    try:
        stat_txt = Path(f"/proc/{pid_i}/stat").read_text()
        state = stat_txt.rsplit(")", 1)[1].split()[0]
        if state == "Z":
            return False
    except (FileNotFoundError, IndexError, OSError):
        pass
    return True


def _reconcile(root: Path, project: str, rec: dict) -> dict:
    """Mark a queued/running job failed if its worker process died without reporting."""
    if rec.get("status") not in ("queued", "running"):
        return rec
    pid = rec.get("pid")
    changed = False
    if pid is not None:
        if not _pid_alive(pid):
            rec["status"] = "failed"
            rec["error"] = "worker process exited unexpectedly without reporting a result"
            rec["finished"] = lab.now()
            changed = True
    else:
        # The worker records its pid as soon as it starts. If nothing appeared after a grace
        # period, the launch failed before the worker could run.
        try:
            age = time.time() - job_path(root, project, rec["id"]).stat().st_mtime
        except OSError:
            age = 999.0
        if age > 20.0:
            rec["status"] = "failed"
            rec["error"] = "worker process did not start"
            rec["finished"] = lab.now()
            changed = True
    if changed:
        save_job(root, project, rec)
    return rec


def load_job(root: Path, project: str, jid: str) -> dict:
    p = job_path(root, project, jid)
    if not p.exists():
        raise FileNotFoundError(f"job {jid} not found")
    rec = json.loads(p.read_text())
    return _reconcile(root, project, rec)


def save_job(root: Path, project: str, rec: dict) -> None:
    lab._write_json(job_path(root, project, rec["id"]), rec)


def list_jobs(root: Path, project: str) -> list[dict]:
    d = jobs_dir(root, project)
    if not d.exists():
        return []
    out = []
    for f in d.glob("*.json"):
        try:
            out.append(_reconcile(root, project, json.loads(f.read_text())))
        except Exception:
            pass
    out.sort(key=lambda r: r.get("created", ""), reverse=True)
    return out


def active_job_for(root: Path, project: str, cid: str) -> dict | None:
    for j in list_jobs(root, project):
        if j.get("status") in ("queued", "running") and j.get("type") == "build" and j.get("candidate") == cid:
            return j
    return None


def create_job(root: Path, project: str, job_type: str, **payload) -> dict:
    jid = uuid.uuid4().hex[:8]
    rec = {
        "id": jid,
        "project": project,
        "type": job_type,
        "status": "queued",
        "created": lab.now(),
        "started": None,
        "finished": None,
        "pid": None,
        "error": None,
        "result": None,
        **payload,
    }
    save_job(root, project, rec)
    return rec


def launch_job(root: Path, project: str, jid: str) -> dict:
    rec = load_job(root, project, jid)
    lp = log_path(root, project, jid)
    lp.parent.mkdir(parents=True, exist_ok=True)
    with lp.open("ab") as fh:
        proc = subprocess.Popen(
            [sys.executable, "-m", "timestone.jobs", str(Path(root).resolve()), project, jid],
            stdout=fh, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, cwd=str(Path(root).resolve()), start_new_session=True,
        )
    # Do NOT write this stale `queued` record back after spawning: the worker may already have
    # written `running`/`done`, and overwriting it would leave the job stuck in `queued` forever.
    # The worker persists its own pid/status as its first action; reconcile_job covers launches
    # that die before the worker starts. Return pid in the in-memory response only.
    rec["pid"] = proc.pid
    return rec


def cancel_job(root: Path, project: str, jid: str) -> dict:
    rec = load_job(root, project, jid)
    if rec.get("status") in ("queued", "running") and rec.get("pid"):
        try:
            os.killpg(os.getpgid(int(rec["pid"])), signal.SIGTERM)
        except (ProcessLookupError, PermissionError, OSError):
            pass
        rec["status"] = "cancelled"
        rec["finished"] = lab.now()
        save_job(root, project, rec)
    return rec


def job_log_tail(root: Path, project: str, jid: str, lines: int = 30) -> str:
    p = log_path(root, project, jid)
    if not p.exists():
        return ""
    text = p.read_text(encoding="utf-8", errors="replace").splitlines()
    return "\n".join(text[-lines:])


def run_job(root: Path, project: str, jid: str) -> int:
    from . import nodes  # noqa: F401

    rec = load_job(root, project, jid)
    rec["status"] = "running"
    rec["started"] = lab.now()
    rec["pid"] = os.getpid()
    save_job(root, project, rec)
    ok = True
    try:
        if rec["type"] == "build":
            cand = lab.load_candidate(root, project, rec["candidate"])
            spec = lab.candidate_spec(root, project, cand)
            tier, grid = config.resolve_grid(spec, None)
            ns = lab.key_for(project, cand["id"])
            to = rec.get("to")
            pipe = core.pipeline_grids(spec, tier, grid)
            target = to or config.PIPELINE[-1]
            tt, tg = pipe.get(target, (tier, grid))
            sched = ", ".join(f"{n}={pipe[n][0]}" for n in config.PIPELINE if n in ("climate_pre", "terrain", "climate", "hydrology", "biomes", "minerals", "export") and pipe[n][0] != tier)
            print(
                f"[{project}/{cand['id']}] build to {target} @ {tt} ({tg['nlon']}x{tg['nlat']}); "
                f"base {tier} ({grid['nlon']}x{grid['nlat']})" + (f"; overrides: {sched}" if sched else ""),
                flush=True,
            )
            res = core.build_world(
                root, ns, spec, tier, grid, to=to, use_draft=bool(rec.get("use_draft", False)),
                force=bool(rec.get("force", False)), log=lambda m: print(m, flush=True),
            )
            rec["result"] = {"artifacts": res}
        elif rec["type"] == "refine":
            from . import region

            res = region.refine_region(
                root, rec["world"], rec["window"], resolution=rec.get("resolution", "1536x768"),
                parent_region=rec.get("parent_region"), halo_cells=rec.get("halo_cells"),
                params=rec.get("params"), label=rec.get("label", ""), log=lambda m: print(m, flush=True),
            )
            rec["result"] = {"region": res}
        elif rec["type"] == "verify":
            from . import verify

            res = verify.run_verification(
                root, project, seeds=int(rec.get("seeds", 3)), tier=rec.get("tier", "192x96"),
                name=rec.get("name"), log=lambda m: print(m, flush=True),
            )
            rec["result"] = res
        else:
            raise ValueError(f"unknown job type {rec['type']!r}")
    except BaseException as exc:  # noqa: BLE001
        ok = False
        rec["status"] = "failed"
        rec["error"] = f"{type(exc).__name__}: {exc}"
        traceback.print_exc()
    if rec["status"] != "cancelled":
        rec["status"] = "done" if ok else "failed"
    rec["finished"] = lab.now()
    save_job(root, project, rec)
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 3:
        print("usage: python -m timestone.jobs <root> <project> <job_id>", file=sys.stderr)
        return 2
    root, project, jid = argv
    return run_job(Path(root), project, jid)


if __name__ == "__main__":
    sys.exit(main())
