"""Build a reviewed trial index and compare simple lift baselines offline."""
from collections import Counter
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
RAW = ROOT / "raw"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build():
    rows = []
    for group, frame, lifted, placed in json.loads((ROOT / "reviewed.json").read_text()):
        folder = RAW / group
        log = folder / "log.jsonl"
        events = [json.loads(line) for line in log.read_text().splitlines()]
        review = next((i for i, e in enumerate(events) if e["event"] == "visual_review"
                       and e.get("phase") == "lift" and e.get("frame") == frame), None)
        if review is None:
            grip = f"{int(frame[:3])-1:03d}_" + frame[4:].replace("_lift.jpg", "_grip.jpg")
            match, = (i for i, e in enumerate(events) if e["event"] == "grip" and e.get("frame") == grip)
        else:
            material = events[review]["material"]
            match = next(i for i in range(review - 1, -1, -1)
                         if events[i]["event"] == "grip" and events[i].get("material") == material)
            grip = events[match]["frame"]
        event = events[match]
        before = next((e for e in reversed(events[:match]) if e["event"] == "pre_close"), {})
        calibration = folder / "camera_fit.json"
        rows.append({
            "camera_calibration": ({"path": str(calibration.relative_to(ROOT)), "sha256": sha(calibration)}
                                   if calibration.is_file() else None),
            "trial": group, "material": event["material"], "visually_lifted": lifted,
            "verified_placement": placed, "grip_resistance": event["resisted"],
            "jaw_error_deg": abs(event["commanded"] - event["measured"][5]),
            "preclose_gap_mm": before.get("closed_gap_mm"), "measured_joints": event["measured"],
            "grip_frame": {"path": f"raw/{group}/{grip}", "sha256": sha(folder / grip)},
            "lift_frame": {"path": f"raw/{group}/{frame}", "sha256": sha(folder / frame)},
            "log": {"path": f"raw/{group}/log.jsonl", "sha256": sha(log)},
        })
    return rows


def learned_threshold(rows, key):
    # Fit a one-feature threshold; ties favor the existing 3 degree rule.
    return min(range(1, 11), key=lambda t: (
        sum((r["jaw_error_deg"] >= t) != r[key] for r in rows), abs(t-3)))


def index_aborted_approaches():
    rows = []
    for log in sorted(RAW.rglob("log.jsonl")):
        events = [json.loads(line) for line in log.read_text().splitlines()]
        if any(e["event"] == "grip" for e in events):
            continue
        stopped = next((event for event in reversed(events) if event["event"] == "stopped"), None)
        if stopped is None:
            continue
        reviews = [event for event in events if event["event"] == "visual_decision"
                   and event.get("phase") == "preclose"]
        stop_phases = {"descent": "before_descent", "descent_midway": "descent_midway",
                       "preclose": "before_close", "wide_close": "partial_close",
                       "staged_close": "partial_close"}
        review_stop = next((event for event in reversed(events) if event.get("phase") in stop_phases and (
            event["event"] == "approach_guard"
            or (event["event"] == "visual_decision" and event.get("action") == "stop")
        )), None)
        fingers = [event for event in events if event["event"] == "fingers" and event.get("frames")]
        if review_stop:
            frame = log.parent / review_stop["frame"]
            phase = stop_phases[review_stop["phase"]]
            reason = review_stop.get("reason") or stopped.get("reason")
        elif reviews:
            review = reviews[-1]
            frame = log.parent / review["frame"]
            commands = events[events.index(review) + 1:]
            partially_closed = review["action"] == "proceed" and any(
                event["event"] == "command" and event.get("target", [0])[-1] >= 100 for event in commands)
            phase = "partial_close" if partially_closed else "before_close"
            reason = review.get("reason") if review["action"] == "stop" else stopped.get("reason")
        elif fingers and "Finger" in stopped.get("reason", ""):
            frame = log.parent / fingers[-1]["frames"][-1]
            phase, reason = "hover_calibration", stopped.get("reason")
        else:
            continue
        row = {"trial": str(log.parent.relative_to(RAW)), "phase": phase, "outcome": "approach_aborted",
               "frame": str(frame.relative_to(ROOT)), "sha256": sha(frame), "reason": reason}
        acquired = next((event for event in events if event["event"] == "acquire"), {})
        reviewed = next((event for event in reversed(events) if event["event"] == "visual_review"
                         and event.get("frame") == frame.name), {})
        for key, value in (("material", reviewed.get("material") or acquired.get("material")),
                           ("pickup_px", acquired.get("pixel")),
                           ("measured_joints", reviewed.get("measured"))):
            if value is not None:
                row[key] = value
        if review_stop is not None and review_stop["event"] == "approach_guard":
            row["decision_source"] = "automatic_guard"
        wrist = log.parent / "wrist" / frame.name
        if wrist.is_file():
            row["wrist_frame"] = str(wrist.relative_to(ROOT))
            row["wrist_sha256"] = sha(wrist)
        rows.append(row)
    (ROOT / "aborted-approaches.json").write_text(json.dumps(rows, indent=2) + "\n")
    return len(rows)


def main():
    rows = build()
    index = ROOT / "grasp-index.jsonl"
    temporary = index.with_suffix(".tmp")
    with temporary.open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    temporary.replace(index)
    paper = [row for row in rows if row["material"] == "paper"]
    folds = []
    for held_out in sorted({r["trial"] for r in paper}):
        train = [r for r in paper if r["trial"] != held_out]
        test = [r for r in paper if r["trial"] == held_out]
        threshold = learned_threshold(train, "visually_lifted")
        folds += [{"trial": held_out, "threshold": threshold,
                   "lifted": r["visually_lifted"], "predicted": r["jaw_error_deg"] >= threshold,
                   "fixed": r["grip_resistance"]} for r in test]
    report = {
        "reviewed_attempts": len(rows), "reviewed_approach_aborts": index_aborted_approaches(), "materials": dict(Counter(r["material"] for r in rows)),
        "lifted": sum(r["visually_lifted"] for r in rows),
        "placed": sum(r["verified_placement"] is True for r in rows),
        "unknown_placements": sum(r["verified_placement"] is None for r in rows),
        "paper_trial_group_heldout": {"n": len(folds),
            "fitted_threshold_correct": sum(r["lifted"] == r["predicted"] for r in folds),
            "fixed_rule_correct": sum(r["lifted"] == r["fixed"] for r in folds),
            "fold_predictions": folds},
        "placements_missed_after_lift": [
            r["trial"] for r in rows if r["visually_lifted"] and r["verified_placement"] is False],
    }
    (ROOT / "baseline-report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k:v for k,v in report.items() if k != "paper_trial_group_heldout"}))
    print({k:v for k,v in report["paper_trial_group_heldout"].items() if k != "fold_predictions"})


if __name__ == "__main__":
    main()
