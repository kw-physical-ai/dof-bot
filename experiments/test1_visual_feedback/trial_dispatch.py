"""Open a queued two-camera preflight while keeping the motor stop marker set."""
import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time


STOP = Path("/tmp/test1_paper_live.stop")


def verified_job(queue):
    receipt = json.loads((queue / "ready.json").read_text())
    if receipt["status"] != "ready":
        return None
    expected = {"plan.json": "plan_sha256", "before.jpg": "camera_frame_sha256",
                "rule_sort.py": "runner_sha256"}
    files = {name: (queue / name).read_bytes() for name in expected}
    if any(hashlib.sha256(files[name]).hexdigest() != receipt[expected[name]] for name in files):
        return None
    plan = json.loads(files["plan.json"])
    if (plan.get("require_prestart_review") is not True
            or time.time() > plan["queue_expires_unix_s"]
            or plan["queue_photo_sha256"] != receipt["camera_frame_sha256"]):
        return None
    name = receipt["material"]
    if not plan["routes"] or plan["routes"][0]["order"][0] != name:
        return None
    action = "relocate" if "relocation" in plan else "sort"
    if action != receipt["action"]:
        return None
    return files, {"material": name, "action": action, "pixel": plan["objects"][name],
                   "plan_sha256": receipt["plan_sha256"]}


def preflight_attempt(args, site):
    # A stop before acquire does not count as a grasp failure. Reopen that preflight
    # only after the pickup has moved or an actual trial has progressed past acquire.
    if args.journal.is_file():
        previous = json.loads(args.journal.read_text())
        if previous["plan_sha256"] == site["plan_sha256"]:
            return 0, "bundle_already_dispatched"
        same_site = (previous["material"] == site["material"] and previous["action"] == site["action"]
                     and math.dist(previous["pixel"], site["pixel"]) <= 8)
        log = args.runtime / previous["trial"] / "results/log.jsonl"
        if same_site:
            events = [json.loads(line) for line in log.read_text().splitlines()] if log.is_file() else []
            if not any(row["event"] == "acquire" for row in events):
                attempt = previous.get("preflight_attempt", 1)
                last = events[-1] if events else {}
                if (attempt == 1 and last.get("event") == "stopped"
                        and last.get("reason") == "prestart: visual review timed out"
                        and STOP.is_file() and STOP.stat().st_mtime_ns == previous.get("stop_revision")):
                    if time.time() - log.stat().st_mtime < 120:
                        return 0, "waiting_to_retry_preflight"
                    return 2, None
                return 0, "preflight_already_attempted"
    return 1, None


def dispatch(args, job):
    files, site = job
    attempt, blocked = preflight_attempt(args, site)
    if blocked is not None:
        return {"status": blocked, **site}
    if not STOP.is_file():
        return {"status": "waiting_for_stop_marker"}
    revision = STOP.stat().st_mtime_ns
    if subprocess.run(["pgrep", "-f", "[r]ule_sort.py"], stdout=subprocess.DEVNULL).returncode != 1:
        return {"status": "waiting_for_active_trial"}
    trial = Path(tempfile.mkdtemp(prefix="rule-sort.", dir=args.runtime))
    for name, contents in files.items():
        (trial / name).write_bytes(contents)
    temporary = args.journal.with_suffix(".tmp")
    temporary.write_text(json.dumps(dict(site, trial=trial.name, preflight_attempt=attempt,
                                         stop_revision=revision), indent=2) + "\n")
    temporary.replace(args.journal)
    command = [sys.executable, "-u", str(trial / "rule_sort.py"), "run",
               "--camera", str(args.camera.resolve()), "--canvas-map", str(args.canvas_map.resolve()),
               "--before", str(trial / "before.jpg"), "--annotations", str(trial / "plan.json"),
               "--out", str(trial / "results"), "--limit", "1"]
    print(json.dumps({"status": "preflight_started", "trial": trial.name, "attempt": attempt, **site}), flush=True)
    with (trial / "launcher.log").open("wb") as output:
        run = subprocess.Popen(command, cwd=args.release, stdin=subprocess.DEVNULL, stdout=output,
                               stderr=subprocess.STDOUT, start_new_session=True,
                               env={**os.environ, "PYTHONPATH": f"{args.release}:{args.vendor}"})
        code = run.wait()
    return {"status": "preflight_finished", "trial": trial.name, "exit_code": code}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("queue", "runtime", "release", "vendor", "camera", "canvas-map", "journal"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--seconds", type=int, default=0)
    parser.add_argument("--interval", type=int, default=5)
    args = parser.parse_args()
    args.runtime = args.runtime.resolve()
    args.release = args.release.resolve()
    if args.seconds < 0 or args.interval < 1 or args.release.resolve().parent != args.runtime.resolve():
        parser.error("Use a verified release inside the runtime, with a nonnegative duration and a positive interval.")
    subprocess.run(["sha256sum", "-c", "--quiet", "MANIFEST.sha256"], cwd=args.release, check=True)
    deadline = time.monotonic() + args.seconds
    previous = None
    with args.journal.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            try:
                job = verified_job(args.queue)
                status = dispatch(args, job) if job is not None else {"status": "waiting_for_ready_trial"}
            except (OSError, ValueError, KeyError) as error:
                status = {"status": "waiting_for_valid_bundle", "reason": str(error)}
            if status != previous:
                print(json.dumps(status), flush=True)
                previous = status
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            time.sleep(min(args.interval, remaining))


if __name__ == "__main__":
    main()
