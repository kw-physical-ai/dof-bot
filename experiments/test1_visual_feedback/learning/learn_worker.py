"""Update an offline dataset from completed, explicitly reviewed trials."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time


def append_reviewed_trials(runtime, dataset, records):
    seen = {(row[0], row[1]) for row in records}
    archived_approach = False
    for log in sorted(runtime.glob("rule-sort.*/results/log.jsonl")):
        events = [json.loads(line) for line in log.read_text().splitlines()]
        if not events or events[-1]["event"] not in ("result", "stopped"):
            continue
        group = str(log.parent.relative_to(runtime))
        carry_verdicts = {event["frame"] for event in events if event["event"] == "carry_verdict"}
        for event in events:
            legacy_carry = (event["event"] == "visual_decision" and event.get("phase") == "carry"
                            and event["frame"] not in carry_verdicts)
            if event["event"] in {"carry_guard", "carry_verdict"} or legacy_carry:
                frame = event["frame"]
                overhead = log.parent / frame
                wrist = log.parent / "wrist" / frame
                archive = dataset / "carry" / group
                metadata = archive / (Path(frame).stem + ".json")
                if (Path(frame).name == frame and not metadata.exists()
                        and overhead.is_file() and wrist.is_file()):
                    (archive / "wrist").mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(overhead, archive / frame)
                    shutil.copyfile(wrist, archive / "wrist" / frame)
                    temporary = metadata.with_suffix(".tmp")
                    source = "automatic_guard" if event["event"] == "carry_guard" else "paired_visual_review"
                    evidence = dict(event, decision_source=source,
                                    overhead_sha256=hashlib.sha256(overhead.read_bytes()).hexdigest(),
                                    wrist_sha256=hashlib.sha256(wrist.read_bytes()).hexdigest())
                    if legacy_carry:
                        if "material" not in evidence:
                            review = next((row for row in events if row["event"] == "visual_review"
                                           and row.get("frame") == frame), {})
                            evidence["material"] = review.get("material")
                        evidence["retained_after_motion"] = True if event["action"] == "proceed" else None
                    temporary.write_text(json.dumps(evidence, indent=2) + "\n")
                    temporary.replace(metadata)
            receipt = event.get("first_contact")
            if event["event"] != "verify" or event.get("placement_confirmed") is not True or not receipt:
                continue
            name = receipt["frame_file"]
            if Path(name).name != name:
                continue
            archive = dataset / "placements" / group
            metadata = archive / (Path(name).stem + ".json")
            frame_path = log.parent / name
            if metadata.exists() or not frame_path.is_file():
                continue
            jpeg = frame_path.read_bytes()
            if hashlib.sha256(jpeg).hexdigest() != receipt["frame_sha256"]:
                continue
            archive.mkdir(parents=True, exist_ok=True)
            (archive / name).write_bytes(jpeg)
            temporary = metadata.with_suffix(".tmp")
            temporary.write_text(json.dumps(receipt, indent=2) + "\n")
            temporary.replace(metadata)
        if events[-1]["event"] == "stopped" and not any(event["event"] == "grip" for event in events):
            phases = {"descent", "descent_midway", "preclose", "wide_close", "staged_close"}
            stop = next((event for event in reversed(events) if event.get("phase") in phases and (
                event["event"] == "approach_guard"
                or (event["event"] == "visual_decision" and event.get("action") == "stop")
            )), None)
            dest = dataset / "raw" / group
            if stop is not None and not (dest / "log.jsonl").exists():
                frame = stop["frame"]
                overhead = log.parent / frame
                wrist = log.parent / "wrist" / frame
                if Path(frame).name == frame and overhead.is_file() and wrist.is_file():
                    (dest / "wrist").mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(overhead, dest / frame)
                    shutil.copyfile(wrist, dest / "wrist" / frame)
                    temporary = dest / "log.jsonl.tmp"
                    shutil.copyfile(log, temporary)
                    temporary.replace(dest / "log.jsonl")
                    archived_approach = True
        for index, decision in enumerate(events):
            if (decision["event"], decision.get("phase"), decision.get("action")) not in (
                ("visual_decision", "lift", "proceed"), ("visual_decision", "lift", "stop")
            ):
                continue
            frame = decision["frame"]
            subsequent = events[index + 1:]
            next_lift = next((i for i, event in enumerate(subsequent)
                              if event["event"] == "visual_decision" and event.get("phase") == "lift"),
                             len(subsequent))
            if ((decision["action"] == "stop" and decision.get("lift_outcome") != "missed")
                    or any(event.get("grasp_evidence_uncertain") is True for event in subsequent[:next_lift])):
                records[:] = [row for row in records if (row[0], row[1]) != (group, frame)]
                continue
            if Path(frame).name != frame:
                continue
            held = decision["action"] == "proceed"
            placed = False
            if held:
                verification = next((event for event in subsequent[:next_lift]
                                     if event["event"] == "verify" and event.get("lift") == frame), None)
                placed = None
                if verification and verification.get("placement_confirmed") is True:
                    placed = True
                elif verification and any(event["event"] == "visual_decision"
                        and event.get("phase") == "placement"
                        and event.get("frame") == verification.get("after")
                        and event.get("placement_outcome") == "missed"
                        for event in subsequent[:next_lift]):
                    placed = False
            if (group, frame) in seen:
                if held and placed is not None:
                    records[:] = [row[:3] + [placed] if (row[0], row[1]) == (group, frame)
                                  and row[2] is True and row[3] is None else row for row in records]
                continue
            lift = next((event for event in events if event.get("frame") == frame
                         and event["event"] == "visual_review" and event.get("phase") == "lift"), None)
            if lift is None:
                continue
            material = lift.get("material")
            grip = next((event["frame"] for event in reversed(events[:events.index(lift)])
                         if event["event"] == "grip" and event.get("material") == material), None)
            if grip is None or Path(grip).name != grip:
                continue
            dest = dataset / "raw" / group
            dest.mkdir(parents=True, exist_ok=True)
            for name in ("log.jsonl", grip, frame):
                shutil.copyfile(log.parent / name, dest / name)
            for name in (grip, frame):
                wrist = log.parent / "wrist" / name
                if wrist.is_file():
                    (dest / "wrist").mkdir(exist_ok=True)
                    shutil.copyfile(wrist, dest / "wrist" / name)
            plan = log.parent.parent / "plan.json"
            if plan.is_file():
                calibration = json.loads(plan.read_text()).get("camera_override")
                if calibration:
                    (dest / "camera_fit.json").write_text(json.dumps(calibration))
            records.append([group, frame, held, placed])
            seen.add((group, frame))
    return archived_approach


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seconds", type=int)
    parser.add_argument("bundle", type=Path)
    args = parser.parse_args()
    dataset = Path(__file__).resolve().parent
    runtime = dataset.parent
    deadline = time.monotonic() + args.seconds
    labels = dataset / "reviewed.json"
    marker = Path("/tmp/test1_paper_live.stop")
    last = None
    print(json.dumps({"event": "learning_started", "duration_seconds": args.seconds}), flush=True)
    while time.monotonic() < deadline:
        busy = subprocess.run(["pgrep", "-f", "[r]ule_sort.py"],
                              stdout=subprocess.DEVNULL, check=False).returncode != 1
        if marker.is_file() and not busy:
            records = json.loads(labels.read_text())
            before = records.copy()
            archived_approach = append_reviewed_trials(runtime, dataset, records)
            if records != before:
                temporary = labels.with_suffix(".tmp")
                temporary.write_text(json.dumps(records, indent=2) + "\n")
                temporary.replace(labels)
            if records != last or archived_approach:
                subprocess.run([sys.executable, str(dataset / "prepare_grasp_data.py")], check=True)
            if records != last:
                subprocess.run([sys.executable, str(dataset / "train_visual_lift.py"),
                                "--bundle", str(args.bundle), "--dataset", str(dataset),
                                "--fallback-camera", str(dataset / "fallback-camera.json")], check=True)
                last = records
                print(json.dumps({"event": "model_evaluated", "reviewed_attempts": len(last)}), flush=True)
        time.sleep(min(60, max(0, deadline - time.monotonic())))
    print(json.dumps({"event": "learning_finished"}), flush=True)


if __name__ == "__main__":
    main()
