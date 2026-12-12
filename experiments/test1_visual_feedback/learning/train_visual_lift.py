"""Offline lift classifier pilot. The exported model never controls the arm."""
import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
HOG = cv2.HOGDescriptor((64, 64), (16, 16), (8, 8), (8, 8), 9)


def read_features(row, root, arm, project, fallback_camera, crop_size=144):
    events = [json.loads(line) for line in (root / row["log"]["path"]).read_text().splitlines()]
    grip_name = Path(row["grip_frame"]["path"]).name
    start, = [i for i, e in enumerate(events) if e.get("frame") == grip_name and e["event"] == "grip"]
    lift = next(e for e in events[start:] if e.get("tag") == f"{row['material']}_lift" and e["event"] == "moved")
    xyz = arm.measure(lift["measured"])["gripping_point_mm"]
    calibration = row.get("camera_calibration")
    camera = json.loads((root / calibration["path"]).read_text()) if calibration else fallback_camera
    if camera is None:
        raise ValueError("A calibration is required for archived trials with no per-run camera fit")
    u, v = project(xyz, camera)
    image = cv2.imread(str(root / row["lift_frame"]["path"]), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError("Lift image is unreadable")
    window = cv2.getRectSubPix(image, (crop_size, crop_size), (float(u), float(v)))
    patch = cv2.resize(window, (64, 64), interpolation=cv2.INTER_AREA)
    feature = HOG.compute(patch).ravel()
    return feature / max(np.linalg.norm(feature), 1e-8)


def fit(features, outcomes):
    return np.stack([features[outcomes == klass].mean(axis=0) for klass in (False, True)])


def predict(features, prototypes):
    return np.argmin(np.linalg.norm(features[:, None] - prototypes, axis=2), axis=1).astype(bool)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=ROOT.parent.parent)
    parser.add_argument("--dataset", type=Path, default=ROOT)
    parser.add_argument("--fallback-camera", type=Path)
    parser.add_argument("--material", choices=("paper", "vinyl", "plastic"), default="paper")
    parser.add_argument("--output-dir", type=Path)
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
    outcomes = np.array([r["visually_lifted"] for r in rows])
    groups = np.array([r["trial"] for r in rows])
    for label in (False, True):
        if len(set(groups[outcomes == label])) < 2:
            raise ValueError("Trial-group validation requires both outcomes in at least two independent trials")
    features = np.stack([read_features(r, root, arm, project, camera) for r in rows])
    folds = []
    for group in sorted(set(groups)):
        mask = groups == group
        measured = predict(features[mask], fit(features[~mask], outcomes[~mask]))
        folds.extend({"trial": group, "lifted": bool(target), "prediction": bool(pred)}
                     for target, pred in zip(outcomes[mask], measured))
    np.savez_compressed(output / f"{args.material}-visual-lift-pilot.npz", prototypes=fit(features, outcomes))
    result = {"scope": f"{args.material} only; experimental offline lift confirmation",
              "n": len(folds), "trial_groups": len(set(groups)),
              "image_model_correct": sum(r["lifted"] == r["prediction"] for r in folds),
              "jaw_rule_correct": sum(r["visually_lifted"] == r["grip_resistance"] for r in rows),
              "predictions": folds}
    report_name = "visual-lift-evaluation.json" if args.material == "paper" else f"{args.material}-lift-evaluation.json"
    (output / report_name).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k:v for k,v in result.items() if k != "predictions"}))


if __name__ == "__main__":
    main()
