"""Lab job status safety: stale workers are reconciled and launch never overwrites a finished job."""
from __future__ import annotations

import os
import time
from types import SimpleNamespace

from timestone import jobs


def test_launch_does_not_overwrite_finished_worker(tmp_path, monkeypatch):
    root = tmp_path
    rec = jobs.create_job(root, "proj", "build", candidate="abc", to="plates")
    jid = rec["id"]

    def fake_popen(*args, **kwargs):
        # Simulate a very fast worker that writes running -> done before the parent resumes.
        cur = jobs.load_job(root, "proj", jid)
        cur.update(status="done", pid=43210, result={"artifacts": {"plates": "x"}})
        jobs.save_job(root, "proj", cur)
        return SimpleNamespace(pid=43210)

    monkeypatch.setattr(jobs.subprocess, "Popen", fake_popen)
    returned = jobs.launch_job(root, "proj", jid)
    assert returned["pid"] == 43210
    stored = jobs.load_job(root, "proj", jid)
    assert stored["status"] == "done"  # launch_job must not write a stale queued record back
    assert jobs.active_job_for(root, "proj", "abc") is None


def test_stale_job_reconciliation(tmp_path):
    root = tmp_path
    # dead pid -> failed
    rec = jobs.create_job(root, "proj", "build", candidate="a", to="plates")
    rec["pid"] = 99999999
    jobs.save_job(root, "proj", rec)
    got = jobs.load_job(root, "proj", rec["id"])
    assert got["status"] == "failed" and "exited unexpectedly" in got["error"]
    assert jobs.active_job_for(root, "proj", "a") is None
    # queued with no pid yet is allowed briefly, then fails after the grace period
    rec2 = jobs.create_job(root, "proj", "build", candidate="b", to="plates")
    assert jobs.load_job(root, "proj", rec2["id"])["status"] == "queued"
    old = time.time() - 60
    os.utime(jobs.job_path(root, "proj", rec2["id"]), (old, old))
    got2 = jobs.load_job(root, "proj", rec2["id"])
    assert got2["status"] == "failed" and "did not start" in got2["error"]
