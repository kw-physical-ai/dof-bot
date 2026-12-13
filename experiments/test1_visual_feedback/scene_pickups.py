"""Learn pickup templates from reviewed field scenes. Output image candidates only."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np


RADII = {"paper": 42, "vinyl": 64, "plastic": 30}


def features(path):
    gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if gray is None or gray.shape != (480, 640):
        raise ValueError("Expected a 640x480 overhead image")
    # Suppress the black gripper and saturated pads before computing gradients.
    raw = gray
    gray = np.maximum(gray, 125)
    smooth = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), 1.5)
    contrast = smooth - cv2.GaussianBlur(smooth, (0, 0), 12)
    contrast[cv2.dilate((gray <= 125).astype(np.uint8), np.ones((15,15),np.uint8)) > 0] = 0
    return cv2.merge([cv2.resize(im, (320, 240), interpolation=cv2.INTER_AREA)
                      for im in (np.clip(contrast, -24, 24), raw.astype(np.float32))])


def knot_texture(scene):
    # Both thin lobes produce edge energy, even when their folds change polarity.
    return cv2.GaussianBlur(np.abs(scene), (0, 0), 2.5)


def train(folders):
    bank = {name: [] for name in RADII}
    for folder in folders:
        scene = features(folder / "before.jpg")
        scene = scene[:, :, 0]
        labels = json.loads((folder / "plan.json").read_text())["objects"]
        vinyl = knot_texture(scene)
        for name, (x, y) in labels.items():
            r = RADII[name] // 2
            for angle in range(0, 360, 15) if name == "vinyl" else (0,):
                transform = cv2.getRotationMatrix2D((x / 2, y / 2), angle, 1)
                transform[:, 2] += [r - x / 2, r - y / 2]
                source = vinyl if name == "vinyl" else scene
                bank[name].append(cv2.warpAffine(source, transform, (2*r+1, 2*r+1)))
    if not all(bank.values()):
        raise ValueError("Missing reviewed material")
    return {name: np.stack(templates) for name, templates in bank.items()}


def locate(scene, bank):
    texture, gray = cv2.split(scene)
    result = {}
    for name, radius in RADII.items():
        source = knot_texture(texture) if name == "vinyl" else texture
        scores = np.maximum.reduce([cv2.matchTemplate(source, t, cv2.TM_CCOEFF_NORMED)
                                    for t in bank[name]])
        r = radius // 2
        means = cv2.blur(gray, (7, 7))
        valid = cv2.erode(gray, (np.ones((9,9),np.uint8))) > 85
        valid &= means > 128
        if name == "vinyl":
            # Downweight isolated boundaries and low-texture knot centers.
            density = cv2.blur(source, (49, 49))[r:-r, r:-r]
            scores *= np.minimum(1., density / 3)
            scores *= np.minimum(1., cv2.blur(source, (9, 9))[r:-r, r:-r] / 4)
        if name == "paper":
            edges = cv2.absdiff(gray, cv2.GaussianBlur(gray, (0, 0), 1.5))
            density = cv2.blur(np.minimum(edges, 16), (33, 33))[r:-r, r:-r]
            scores = density / 12 + .15 * scores
        scores[~valid[r:-r, r:-r]] = -1
        _, peak, _, (u, v) = cv2.minMaxLoc(scores)
        cv2.circle(scores, (u, v), radius // 2, -1, -1)
        result[name] = dict(pixel=[2*u+radius, 2*v+radius], score=round(peak, 3),
                            margin=round(peak-float(scores.max()), 3))
    return result


def review(first, second, bank):
    if first.read_bytes() == second.read_bytes():
        raise ValueError("Need two distinct overhead captures")
    pair = [locate(features(path), bank) for path in (first, second)]
    result = pair[-1]
    for name, item in result.items():
        stable = np.linalg.norm(np.subtract(item["pixel"], pair[0][name]["pixel"])) <= 5
        distinct = all(np.linalg.norm(np.subtract(item["pixel"], other["pixel"])) > 54
                       for key, other in result.items() if key != name)
        threshold = .76 if name == "vinyl" else .5
        confident = all(frame[name]["score"] >= threshold and frame[name]["margin"] >= .1 for frame in pair)
        item["status"] = "candidate" if stable and distinct and confident else "unconfirmed"
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bank", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--train", type=Path, nargs="+")
    mode.add_argument("--review", type=Path, nargs=2)
    args = parser.parse_args()
    if args.train:
        np.savez_compressed(args.bank, **train(args.train))
    else:
        with np.load(args.bank, allow_pickle=False) as templates:
            print(json.dumps(review(*args.review, templates)))
