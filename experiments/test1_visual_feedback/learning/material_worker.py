"""Evaluate each material once enough independent field outcomes are available."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time


def groups_by_material(rows, material):
    return [len({r["trial"] for r in rows
                 if r["material"] == material and r["visually_lifted"] is outcome})
            for outcome in (False, True)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--bundle", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--seconds", type=int, default=0)
    mode.add_argument("--offline-once", action="store_true", help="Evaluate a local snapshot without Pi access")
    args = parser.parse_args()
    deadline = time.monotonic() + args.seconds
    last = None
    print(json.dumps({"event": "started", "duration_seconds": args.seconds}), flush=True)
    while args.offline_once or time.monotonic() < deadline:
        stop = Path("/tmp/test1_paper_live.stop").is_file()
        busy = not args.offline_once and subprocess.run(["pgrep", "-f", "[r]ule_sort.py"], stdout=subprocess.DEVNULL,
                              check=False).returncode != 1
        if args.offline_once or (stop and not busy):
            snapshot = (args.dataset / "grasp-index.jsonl").read_text()
            if snapshot and snapshot != last:
                try:
                    rows = [json.loads(line) for line in snapshot.splitlines()]
                except json.JSONDecodeError:
                    rows = []
                if rows:
                    for material in ("paper", "vinyl", "plastic"):
                        negative, positive = groups_by_material(rows, material)
                        if min(negative, positive) < 2:
                            print(json.dumps({"material": material, "status": "insufficient_groups",
                                              "negative": negative, "positive": positive}), flush=True)
                            continue
                        command = [sys.executable, str(Path(__file__).with_name("train_visual_lift.py")),
                                   "--bundle", str(args.bundle), "--dataset", str(args.dataset),
                                   "--fallback-camera", str(args.dataset / "fallback-camera.json"),
                                   "--material", material, "--output-dir", str(args.output)]
                        subprocess.run(command, check=True)
                        subprocess.run([*command, "--paired"], check=True)
                        subprocess.run([*command, "--wrist"], check=True)
                    last = snapshot
        if args.offline_once:
            if not last:
                raise ValueError("No valid snapshot")
            break
        time.sleep(min(60, max(0, deadline - time.monotonic())))
    print(json.dumps({"event": "finished"}), flush=True)


if __name__ == "__main__":
    main()
