"""Compare lift classifier crops using nested trial-group validation."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np

from train_visual_lift import fit, predict, read_features


CROP_SIZES = (96, 120, 144, 168, 192)


def evaluate(rows, args, arm, project, camera):
    outcomes = np.array([row["visually_lifted"] for row in rows], dtype=bool)
    groups = np.array([row["trial"] for row in rows])
    counts = {str(label).lower(): len(set(groups[outcomes == label])) for label in (True, False)}
    report = {"examples": len(rows), "trial_groups": len(set(groups)), "groups_by_outcome": counts}
    if min(counts.values()) < 3:
        return {**report, "status": "insufficient independent positive or negative trials"}
    features = {size: np.stack([read_features(row, args.dataset, arm, project, camera, size)
                                for row in rows]) for size in CROP_SIZES}
    scores = Counter()
    selections = Counter()
    predictions = []
    for group in sorted(set(groups)):
        test = groups == group
        outer_train = ~test
        inner_scores = Counter()
        for inner_group in sorted(set(groups[outer_train])):
            validation = groups == inner_group
            train = outer_train & ~validation
            for size, values in features.items():
                guess = predict(values[validation], fit(values[train], outcomes[train]))
                inner_scores[size] += int(np.sum(guess == outcomes[validation]))
        size = min(CROP_SIZES, key=lambda n: (-inner_scores[n], abs(n - 144)))
        selections[size] += 1
        for label, crop in (("nested_selected_crop", size), ("fixed_144_crop", 144)):
            values = features[crop]
            guesses = predict(values[test], fit(values[outer_train], outcomes[outer_train]))
            scores[label] += int(np.sum(guesses == outcomes[test]))
        predictions.append({"held_out_trial": group, "selected_crop_size": size})
    scores["jaw_resistance"] = sum(row["grip_resistance"] == row["visually_lifted"] for row in rows)
    return {**report, "status": "evaluated", "correct": dict(scores),
            "selected_crop_sizes": dict(selections), "folds": predictions}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", required=True, type=Path)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--fallback-camera", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    modules = args.bundle / "school_pdf" if (args.bundle / "school_pdf").is_dir() else args.bundle
    sys.path[:0] = [str(modules.resolve()), str(args.bundle.resolve())]
    from test1_auto import JawClampedArm, project

    camera = json.loads(args.fallback_camera.read_text())
    arm = JawClampedArm(modules / "vendor_hulls.json")
    rows = [json.loads(line) for line in (args.dataset / "grasp-index.jsonl").read_text().splitlines()]
    result = {}
    for material in ("paper", "plastic", "vinyl"):
        result[material] = evaluate([row for row in rows if row["material"] == material], args, arm, project, camera)
        print(json.dumps({material: {k: v for k, v in result[material].items() if k != "folds"}}), flush=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
