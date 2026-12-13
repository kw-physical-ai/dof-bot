"""Offline lift classifier pilot. The exported model never controls the arm."""
import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
HOG = cv2.HOGDescriptor((64, 64), (16, 16), (8, 8), (8, 8), 9)


def read_features(row, root, arm, project, fallback_camera, crop_size=144, paired=False):
    events = [json.loads(line) for line in (root / row["log"]["path"]).read_text().splitlines()]
    grip_name = Path(row["grip_frame"]["path"]).name
    start, = [i for i, e in enumerate(events) if e.get("frame") == grip_name and e["event"] == "grip"]
    lift = next(e for e in events[start:] if e.get("tag") == f"{row['material']}_lift" and e["event"] == "moved")
    calibration = row.get("camera_calibration")
    camera = json.loads((root / calibration["path"]).read_text()) if calibration else fallback_camera
    if camera is None:
        raise ValueError("A calibration is required for archived trials with no per-run camera fit")

    def describe(frame, joints):
        xyz = arm.measure(joints)["gripping_point_mm"]
        u, v = project(xyz, camera)
        image = cv2.imread(str(root / row[frame]["path"]), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise ValueError(f"{frame} is unreadable")
        window = cv2.getRectSubPix(image, (crop_size, crop_size), (float(u), float(v)))
        patch = cv2.resize(window, (64, 64), interpolation=cv2.INTER_AREA)
        feature = HOG.compute(patch).ravel()
        return feature / max(np.linalg.norm(feature), 1e-8)

    lifted = describe("lift_frame", lift["measured"])
    if not paired:
        return lifted
    gripped = describe("grip_frame", events[start]["measured"])
    return np.concatenate((lifted, .5 * (lifted - gripped)))


def fit(features, outcomes):
    return np.stack([features[outcomes == klass].mean(axis=0) for klass in (False, True)])


def predict(features, prototypes):
    return np.argmin(np.linalg.norm(features[:, None] - prototypes, axis=2), axis=1).astype(bool)


def wrist_pair(row, root):
    folder = Path(row["trial"])
    names = [Path(row[key]["path"]).name for key in ("grip_frame", "lift_frame")]
    for wrist in (root / "raw" / folder / "wrist", root.parent / folder / "wrist"):
        paths = [wrist / name for name in names]
        if all(path.is_file() for path in paths):
            return paths
    return None


def wrist_features(paths):
    features = []
    for path in paths:
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise ValueError(f"Unreadable wrist frame: {path}")
        width = image.shape[1]
        patch = image[image.shape[0] // 3:, width // 8:width - width // 8]
        feature = HOG.compute(cv2.resize(patch, (64, 64), interpolation=cv2.INTER_AREA)).ravel()
        features.append(feature / max(np.linalg.norm(feature), 1e-8))
    gripped, lifted = features
    return np.concatenate((lifted, .5 * (lifted - gripped)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=ROOT.parent.parent)
    parser.add_argument("--dataset", type=Path, default=ROOT)
    parser.add_argument("--fallback-camera", type=Path)
    parser.add_argument("--material", choices=("paper", "vinyl", "plastic"), default="paper")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--paired", action="store_true")
    parser.add_argument("--wrist", action="store_true", help="Evaluate paired overhead and wrist features")
    args = parser.parse_args()
    bundle = args.bundle.resolve()
    modules = bundle / "school_pdf" if (bundle / "school_pdf").is_dir() else bundle
    sys.path[:0] = [str(modules), str(bundle)]
    from test1_auto import JawClampedArm, project

    root = args.dataset.resolve()
    output = args.output_dir.resolve() if args.output_dir else root
    output.mkdir(parents=True, exist_ok=True)
    fallback = args.fallback_camera or bundle / "trials/field_20261212_133601/camera_fit2.json"
    camera = json.loads(fallback.read_text()) if fallback.is_file() else None
    arm = JawClampedArm(modules / "vendor_hulls.json")
    rows = [json.loads(line) for line in (root / "grasp-index.jsonl").read_text().splitlines()]
    rows = [r for r in rows if r["material"] == args.material]
    available = len(rows)
    if args.wrist:
        samples = [(row, paths) for row in rows if (paths := wrist_pair(row, root)) is not None]
        rows = [row for row, _ in samples]
    outcomes = np.array([r["visually_lifted"] for r in rows], dtype=bool)
    groups = np.array([r["trial"] for r in rows])
    resistance = np.array([r["grip_resistance"] for r in rows])
    if min(len(set(groups[outcomes == label])) for label in (False, True)) < 2:
        if args.wrist:
            print(json.dumps({"material": args.material, "status": "insufficient_wrist_groups",
                              "wrist_samples": len(rows), "reviewed_samples": available}))
            return
        raise ValueError("Trial-group validation requires both outcomes in at least two independent trials")
    overhead = np.stack([read_features(r, root, arm, project, camera, paired=args.paired or args.wrist)
                         for r in rows])
    features = overhead
    if args.wrist:
        features = np.concatenate((overhead, .5 * np.stack([wrist_features(paths) for _, paths in samples])), axis=1)
    folds = []
    for group in sorted(set(groups)):
        mask = groups == group
        measured = predict(features[mask], fit(features[~mask], outcomes[~mask]))
        baseline = predict(overhead[mask], fit(overhead[~mask], outcomes[~mask]))
        folds.extend({"trial": group, "lifted": bool(target), "prediction": bool(pred), "jaw": bool(jaw)}
                     for target, pred, jaw in zip(outcomes[mask], measured, resistance[mask]))
        if args.wrist:
            for row, pred in zip(folds[-len(baseline):], baseline):
                row["overhead_only"] = bool(pred)
    suffix = "-wrist" if args.wrist else "-paired" if args.paired else ""
    np.savez_compressed(output / f"{args.material}-visual-lift{suffix}-pilot.npz", prototypes=fit(features, outcomes))
    agreed = [r for r in folds if r["prediction"] == r["jaw"]]
    result = {"scope": f"{args.material} only; experimental offline lift confirmation",
              "image_features": "grip-to-lift plus lift" if args.paired else "lift only",
              "n": len(folds), "trial_groups": len(set(groups)),
              "image_model_correct": sum(r["lifted"] == r["prediction"] for r in folds),
              "false_lift_confirmations": sum(r["prediction"] and not r["lifted"] for r in folds),
              "missed_lifts": sum(r["lifted"] and not r["prediction"] for r in folds),
              "jaw_rule_correct": sum(r["lifted"] == r["jaw"] for r in folds),
              "agrees_with_jaw": {"n": len(agreed), "correct": sum(r["lifted"] == r["prediction"] for r in agreed),
                                  "positive": sum(r["prediction"] for r in agreed),
                                  "false_lift_confirmations": sum(r["prediction"] and not r["lifted"] for r in agreed),
                                  "abstained": len(folds) - len(agreed)},
              "predictions": folds}
    report_name = "visual-lift-evaluation.json" if args.material == "paper" else f"{args.material}-lift-evaluation.json"
    if args.paired:
        report_name = f"{args.material}-paired-lift-evaluation.json"
    if args.wrist:
        report_name = f"{args.material}-wrist-lift-evaluation.json"
        result.update(image_features="paired overhead and wrist", reviewed_samples=available,
                      overhead_only_correct=sum(row["lifted"] == row["overhead_only"] for row in folds))
    (output / report_name).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k:v for k,v in result.items() if k != "predictions"}))


if __name__ == "__main__":
    main()
