"""Append explicitly reviewed, successful transfers or rejected lifts to a new training snapshot."""
import argparse
import json
import shutil
from pathlib import Path
import prepare_grasp_data as prep


def extend(source, dest, trials):
    reviews = json.loads((source / "reviewed.json").read_text())
    shutil.copytree(source, dest)
    for trial in trials:
        group = trial.name + "/results"
        if any(row[0] == group for row in reviews):
            raise ValueError("Duplicate trial")
        root = trial / "results"
        events = list(map(json.loads, (root / "log.jsonl").read_text().splitlines()))
        grip, = [e for e in events if e["event"] == "grip"]
        name = grip["material"]
        lift = next(e for e in events if e.get("phase") == "lift" and
                    e["event"] == "visual_review" and e["material"] == name)
        placed = any(e["event"] == "transfer_complete" and e["material"] == name for e in events)
        rejected = any(e["event"] == "grasp_verdict" and e["material"] == name
                       and e.get("confirmed") is False for e in events)
        if placed == rejected:
            raise ValueError("Require exactly one verified transfer or reviewed lift failure")
        plan = json.loads((trial / "plan.json").read_text())
        target = dest / "raw" / group
        (target / "wrist").mkdir(parents=True)
        (target / "camera_fit.json").write_text(json.dumps(plan["camera_override"]))
        shutil.copy(root / "log.jsonl", target)
        for view in (".", "wrist"):
            for event in (grip, lift):
                shutil.copy(root / view / event["frame"], target / view)
        reviews.append([group, lift["frame"], placed, placed])
    (dest / "reviewed.json").write_text(json.dumps(reviews, indent=2))
    prep.ROOT, prep.RAW = dest, dest / "raw"
    prep.main()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("reviewed", nargs="+", type=Path)
    args = parser.parse_args()
    extend(args.source, args.dest, args.reviewed)
