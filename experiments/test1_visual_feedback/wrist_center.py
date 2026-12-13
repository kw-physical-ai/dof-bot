"""Measure the rim in an elevated wrist view and suggest a small observation step."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def locate(gray):
    if gray is None or gray.shape != (480, 640):
        return None
    # For the calibrated translucent rim, the bright lip surrounds a darker opening.
    smooth = cv2.GaussianBlur(gray, (9, 9), 2.2).astype(np.float32)
    contrast = smooth - cv2.GaussianBlur(smooth, (0, 0), 10)
    choices = []
    for rx in range(54, 85, 3):
        for aspect in (.67, .74, .81):
            ry = round(rx * aspect)
            y, x = np.mgrid[-ry-7:ry+8, -rx-7:rx+8]
            radius = np.hypot(x/rx, y/ry)
            template = np.exp(-((radius-1)/.087)**2) - .5*np.exp(-((radius-.83)/.1)**2) - .5*np.exp(-((radius-1.17)/.1)**2)
            scores = cv2.matchTemplate(contrast, template.astype(np.float32), cv2.TM_CCOEFF_NORMED)
            low = cv2.erode(smooth, np.ones((ry,rx),np.uint8))
            scores[low[ry+7:-ry-7,rx+7:-rx-7]<85]=-1
            _, score, _, (u, v) = cv2.minMaxLoc(scores)
            choices.append((score, u+rx+7, v+ry+7, rx, ry))
    score, cx, cy, rx, ry = max(choices)
    if score < .45:
        return None
    return dict(center=[cx, cy], radii=[rx, ry], score=round(score, 3))


def observation_step(frames):
    hits = [locate(im) for im in frames]
    if len(hits) < 2 or None in hits or any(np.array_equal(a, b) for i,a in enumerate(frames) for b in frames[i+1:]):
        return {"status": "missing_rim"}
    centers = np.array([hit["center"] for hit in hits])
    # At least two distinct captures must support the same center.
    if max(np.ptp(centers, axis=0)) > 5:
        return {"status": "unstable_rim"}
    x, y = np.mean(centers, axis=0) if len(frames)==3 else np.median(centers, axis=0)
    # Local slope observed on approach, including the shoulder's effect on x.
    shoulder = (239.5-y)/14
    yaw = (319.5-x-.9*shoulder)/21
    return {"status": "centered" if abs(x-319.5) <= 10 and abs(y-239.5) <= 12 else "off_center",
            "center": [float(x), float(y)], "min_score": min(hit["score"] for hit in hits),
            "observation_delta_deg": np.clip(np.round([yaw, shoulder], 2), -4, 4).tolist()}


def trial_observation(root):
    """Read only frames belonging to the latest still-pending wrist review."""
    rows = list(map(json.loads, (root / "log.jsonl").read_text().splitlines()))
    event = rows[-1]
    if event.get("event") != "visual_review" or event.get("phase") != "wrist_center":
        raise ValueError("No pending wrist alignment review")
    names = event["wrist_pair"]
    if len(names) != 2 or names[-1] != event["frame"] or any(Path(n).name != n for n in names):
        raise ValueError("Mismatched observation pair")
    if "wrist_middle" in event:
        middle = event["wrist_middle"]
        if middle in names or Path(middle).name != middle:
            raise ValueError("Invalid middle wrist frame")
        names = [names[0],middle,names[1]]
    result = observation_step([cv2.imread(str(root / "wrist" / n), 0) for n in names])
    result.update(samples=len(names),frame=event["frame"], measured=event["measured"], response=event["response"])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frames", type=Path, nargs="*")
    parser.add_argument("--trial", type=Path)
    args = parser.parse_args()
    if args.trial and not args.frames:
        print(json.dumps(trial_observation(args.trial)))
    elif not args.trial and len(args.frames) >= 2:
        print(json.dumps(observation_step([cv2.imread(str(f), 0) for f in args.frames])))
    else:
        parser.error("Pass a trial results directory or two distinct frame paths")
