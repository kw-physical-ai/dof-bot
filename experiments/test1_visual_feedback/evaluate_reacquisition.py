"""Replay whole-frame pickup matching on archived Test1 positions without moving the arm."""
import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np


def features(path):
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None or image.shape != (480, 640):
        raise ValueError(f"Expected a 640x480 Test1 image at {path}")
    image = image.astype(np.float32)
    return cv2.GaussianBlur(image, (0, 0), 1.1) - cv2.GaussianBlur(image, (0, 0), 5)


def exemplars(trials):
    materials = {}
    for annotations in sorted(trials.glob("*/annotations.json")):
        image = annotations.with_name("before.jpg")
        if not image.is_file():
            continue
        for material, point in json.loads(annotations.read_text()).get("objects", {}).items():
            samples = materials.setdefault(material, [])
            if all(math.dist(point, prior) >= 35 for _, prior, _ in samples):
                samples.append((annotations.parent.name, point, features(image)))
    return materials


def neighborhoods(source, point, target):
    x, y = map(round, point)
    best = np.full(target.shape, -1., np.float32)
    for radius in (13, 19):
        size = 2 * radius + 1
        patch = source[y-radius:y+radius+1, x-radius:x+radius+1]
        if patch.shape != (size, size):
            continue
        mask = np.zeros(patch.shape, np.uint8)
        cv2.circle(mask, (radius, radius), radius - 1, 1, -1)
        for angle in range(0, 360, 30):
            rotation = cv2.getRotationMatrix2D((radius, radius), angle, 1)
            template = cv2.warpAffine(patch, rotation, (size, size))
            score = cv2.matchTemplate(target, template, cv2.TM_CCORR_NORMED, mask=mask)
            np.nan_to_num(score, copy=False, nan=-1., posinf=-1., neginf=-1.)
            interior = best[radius:-radius, radius:-radius]
            np.maximum(interior, score, out=interior)
    return cv2.dilate(best, np.ones((13, 13), np.uint8))


def estimate(samples, target, excluded=None):
    maps = [neighborhoods(source, point, target) for _, point, source in samples
            if excluded is None or math.dist(point, excluded) >= 45]
    if len(maps) < 2:
        return None
    score = np.partition(np.stack(maps), -2, axis=0)[-2:].mean(0)
    score[np.abs(target) < 1.2] -= .05
    _, peak, _, (x, y) = cv2.minMaxLoc(score)
    rows, cols = np.ogrid[:score.shape[0], :score.shape[1]]
    alternative = float(score[(cols-x)**2 + (rows-y)**2 > 22**2].max())
    return {"pixel": [x, y], "score": round(peak, 3), "margin": round(peak-alternative, 3)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trials", type=Path)
    parser.add_argument("--empty", required=True, type=Path)
    parser.add_argument("--scene", type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(2)
    empty = features(args.empty)
    scene = features(args.scene) if args.scene else None
    report = {}
    for material, samples in exemplars(args.trials).items():
        cases = []
        for name, point, target in samples:
            hit = estimate(samples, target, excluded=point)
            if hit is not None:
                cases.append({"trial": name, **hit, "error_px": round(math.dist(point, hit["pixel"]), 1)})
        report[material] = {"cases": cases, "within_16px": sum(row["error_px"] <= 16 for row in cases),
                            "empty": estimate(samples, empty)}
        if scene is not None:
            report[material]["scene"] = estimate(samples, scene)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
