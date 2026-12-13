"""Append explicitly reviewed, successful transfers or rejected lifts to a new training snapshot."""
import argparse
import json
import shutil
from pathlib import Path
if __package__:
    from . import prepare_grasp_data as prep
else:
    import prepare_grasp_data as prep


def verified_transfers(events):
    """Only pair completed transfers with the most recent grip in that acquisition."""
    name = grip = lift = verified = None
    uncertain = True
    for event in events:
        kind = event["event"]
        if kind in ("stopped", "result"):
            break
        if kind == "acquire":
            name = event["material"]
            grip = lift = verified = None
            uncertain = False
        uncertain |= bool(event.get("grasp_evidence_uncertain"))
        if uncertain or not name or event.get("material") != name:
            continue
        if kind == "grip":
            grip, lift, verified = event, None, None
        elif kind == "visual_review" and event.get("phase") == "lift" and grip:
            lift, verified = event, None
        elif kind == "verify" and lift:
            verified = (event.get("placement_confirmed") is True and event.get("first_contact")
                        and event.get("lift") == lift["frame"])
        elif kind == "transfer_complete":
            if verified:
                yield grip, lift, True
            name = None


def extend(source, dest, trials):
    reviews = json.loads((source / "reviewed.json").read_text())
    shutil.copytree(source, dest)
    for trial in trials:
        group = trial.name + "/results"
        if any(row[0] == group for row in reviews):
            raise ValueError("Duplicate trial")
        root = trial / "results"
        events = list(map(json.loads, (root / "log.jsonl").read_text().splitlines()))
        if any(sum(e["event"] == kind for e in events) > 1 for kind in ("grip", "acquire")):
            samples = list(verified_transfers(events))
            if not samples:
                raise ValueError("No confirmed transfers in batch")
        else:
            grip, = [e for e in events if e["event"] == "grip"]
            name = grip["material"]
            lift = next(e for e in events if e.get("phase") == "lift" and
                        e["event"] == "visual_review" and e["material"] == name)
            placed = any(e["event"] == "transfer_complete" and e["material"] == name for e in events)
            rejected = any(e["event"] == "grasp_verdict" and e["material"] == name
                           and e.get("confirmed") is False for e in events)
            if placed == rejected:
                raise ValueError("Require exactly one verified transfer or reviewed lift failure")
            samples = [(grip, lift, placed)]
        plan = json.loads((trial / "plan.json").read_text())
        target = dest / "raw" / group
        (target / "wrist").mkdir(parents=True)
        (target / "camera_fit.json").write_text(json.dumps(plan["camera_override"]))
        shutil.copy(root / "log.jsonl", target)
        for grip, lift, placed in samples:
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
