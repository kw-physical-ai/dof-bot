"""Fit and replay trial-grouped lift classifiers on a workstation. No servo access."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from learning.train_visual_lift import HOG, wrist_features, wrist_pair
from test1_auto import JawClampedArm, project

MATERIALS = ("paper", "vinyl", "plastic")


def load(path):
    return json.loads(path.read_text())


def features(arm, camera, events, grip_file, lift_file, wrist, *, final_pose=False):
    index, = [i for i, e in enumerate(events) if e["event"] == "grip" and e["frame"] == grip_file.name]
    grip = events[index]
    tag = grip["material"] + "_lift"
    if final_pose:
        from learning.lift_crops import last_lift_pose
        lift = last_lift_pose(events[index+1:], grip["material"])
    else:
        lift = next(e for e in events[index+1:] if e["event"] == "moved" and e.get("tag") == tag)
    def patch(path, q):
        gray = cv2.imread(str(path), 0)
        if gray is None or gray.shape != (480, 640):
            raise ValueError(f"Missing 640x480 view {path}")
        center = project(arm.measure(q)["gripping_point_mm"], camera)
        crop = cv2.getRectSubPix(gray, (144, 144), tuple(map(float, center)))
        h = HOG.compute(cv2.resize(crop, (64, 64), interpolation=cv2.INTER_AREA)).ravel()
        return h / max(1e-8, np.linalg.norm(h))
    first = patch(grip_file, grip["measured"])
    second = patch(lift_file, lift["measured"])
    visual = np.r_[second, .5 * (second - first)]
    hand = wrist_features(wrist) if wrist else np.zeros_like(visual)
    gap = np.abs(grip["commanded"]-np.array([grip["measured"][5], lift["measured"][5]]))
    return np.r_[visual, .5*hand, np.clip(gap-2, -2, 4), 1.]


def fit(x, y):
    # Solve the regularized linear regression in sample space.
    return x.T @ np.linalg.solve(x @ x.T + .25*np.eye(len(x)), 2*y.astype(float)-1)


def train(dataset, bank, out):
    arm = JawClampedArm()
    rows = list(map(json.loads, (dataset/"grasp-index.jsonl").read_text().splitlines()))
    with np.load(bank, allow_pickle=False) as b:
        weights = {name: b[name] for name in MATERIALS}
    report = {}
    for name in MATERIALS:
        samples, coords, shifts = [], [], []
        for row in rows:
            if row["material"] != name:
                continue
            def verified(key):
                path = dataset/row[key]["path"]
                if hashlib.sha256(path.read_bytes()).hexdigest() != row[key]["sha256"]:
                    raise ValueError(f"Modified input {path}")
                return path
            events = list(map(json.loads, verified("log").read_text().splitlines()))
            camera = load(verified("camera_calibration") if row.get("camera_calibration")
                          else dataset/"fallback-camera.json")
            wrist = wrist_pair(row, dataset)
            grip = verified("grip_frame")
            sample = features(arm, camera, events, grip, verified("lift_frame"), wrist)
            samples.append((row["trial"], row["visually_lifted"], sample, bool(wrist)))
            stop = next(i for i,e in enumerate(events) if e.get("frame")==grip.name and e["event"]=="grip")
            start = next((i for i in reversed(range(stop)) if events[i]["event"]=="acquire"), None)
            if start is not None and row["visually_lifted"] and events[start]["material"] == name:
                adjustments = [e["shift_mm"][:2] for e in events[start:stop]
                               if e["event"]=="visual_target" and e["material"]==name]
                coords.append(events[start]["pixel"])
                shifts.append(np.sum(adjustments, axis=0) if adjustments else np.zeros(2))
        groups, y, x, paired = map(np.asarray, zip(*samples))
        weights[name+"_points"] = np.array(coords).reshape(-1, 2)
        weights[name+"_corrections"] = np.array(shifts).reshape(-1, 2)
        counts = [len(set(groups[y == value])) for value in (False, True)]
        result = dict(samples=len(y), paired=int(paired.sum()), lifted=int(y.sum()),
                      successful_locations=len(coords), independent_groups=counts)
        report[name] = result
        if min(counts) < 2:
            result["status"] = "insufficient_groups"
            continue
        predictions = np.empty(len(x))
        for group in set(groups):
            test = groups == group
            predictions[test] = x[test] @ fit(x[~test], y[~test])
        weights[name+"_lift"] = fit(x, y)
        positive = predictions > 0
        result.update(status="experimental", correct=int((positive==y).sum()),
                      false_lifts=int((positive & ~y).sum()), missed=int((~positive & y).sum()),
                      trials=groups.tolist(), scores=predictions.round(4).tolist())
    out.parent.mkdir(exist_ok=True, parents=True)
    with out.with_suffix(".tmp").open("wb") as handle:
        np.savez_compressed(handle, **weights)
    out.with_suffix(".tmp").replace(out)
    report["sha256"] = hashlib.sha256(out.read_bytes()).hexdigest()
    out.with_suffix(".json").write_text(json.dumps(report, indent=2))
    return {k: {i:v for i,v in report[k].items() if i not in ("trials","scores")} for k in MATERIALS}


def correction(model, name, pixel):
    pts = model[name+"_points"]
    distance = np.linalg.norm(pts-pixel, axis=1)
    near = distance <= 48
    if name == "plastic" or not near.any():
        return None
    coeff = np.exp(-.5*(distance[near]/20)**2)
    shift = np.average(model[name+"_corrections"][near], axis=0, weights=coeff)
    return dict(nearest_px=round(float(distance.min()), 1), samples=int(near.sum()),
                total_shift_mm=shift.round(1).tolist())


def infer(model, trial):
    events = list(map(json.loads, (trial/"log.jsonl").read_text().splitlines()))
    event = events[-1]
    if event.get("phase")!="lift" or event["event"]!="visual_review":
        raise ValueError("A pending lift gate is required")
    name = event["material"]
    key = name+"_lift"
    if key not in model:
        return dict(material=name, verdict="untrained")
    grip = next(e for e in reversed(events) if e["event"]=="grip")
    if grip["material"] != name:
        raise ValueError("Mismatched grip")
    pair = [trial/"wrist"/e["frame"] for e in (grip,event)]
    camera = load(trial.parent/"plan.json")["camera_override"]
    x = features(JawClampedArm(), camera, events, trial/grip["frame"], trial/event["frame"], pair)
    score = float(x @ model[key])
    return dict(material=name, frame=event["frame"], score=round(score, 4),
                verdict="lift" if score>.35 else "miss" if score<-.35 else "uncertain")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--train", type=Path)
    mode.add_argument("--trial", type=Path)
    mode.add_argument("--scene", type=Path)
    parser.add_argument("--bank", type=Path)
    args = parser.parse_args()
    if args.train:
        if not args.bank:
            parser.error("--train requires --bank")
        result = train(args.train, args.bank, args.model)
    else:
        with np.load(args.model, allow_pickle=False) as data:
            if args.trial:
                result = infer(data, args.trial)
            else:
                result = {name: correction(data, name, row["pixel"])
                          for name,row in load(args.scene)["tracks"].items() if row["status"]=="candidate"}
    print(json.dumps(result))
