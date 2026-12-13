"""Estimate projection error of the exposed fingertip on the left edge of the board."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from neck_fit import tips
from test1_auto import JawClampedArm, finger_points, project


def observations(trial):
    arm = JawClampedArm()
    right = tips(arm)[0]
    camera = json.loads((trial/"plan.json").read_text())["camera_override"]
    results = trial/"results"
    rows = []
    for event in map(json.loads, (results/"log.jsonl").read_text().splitlines()):
        if event["event"] != "bottle_descent_guard":
            continue
        q = event["measured"]
        if q[5] > 32 or not (130 <= q[0] <= 140 and 87 <= q[4] <= 95):
            raise ValueError("Out of calibration")
        im = cv2.imread(str(results/event["frame"]), 0)
        y, x = np.where(im[225:, :118] < 72)
        if len(y) < 10 or np.ptp(x[y < y.min()+5]) > 25:
            raise ValueError("Ambiguous cap")
        cap = [float(np.median(x[y < y.min()+5])), int(225+y.min())]
        mesh = finger_points(arm, q)[right]
        pixels = np.array([project(point, camera) for point in mesh])
        predicted = [pixels[:, 0].mean(), pixels[:, 1].min()]
        rows.append(dict(frame=event["frame"], measured=q, cap=cap,
                         residual=np.subtract(cap, predicted).tolist()))
    if len(rows) < 4:
        raise ValueError("Insufficient descent samples")
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("train", type=Path)
    p.add_argument("test", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    if args.train.resolve() == args.test.resolve():
        p.error("Use different trials")
    training, test = observations(args.train), observations(args.test)
    bias = np.median([r["residual"] for r in training], axis=0)
    residual = np.array([r["residual"] for r in test])
    stats = dict(train=args.train.name, test=args.test.name, n_train=len(training), n_test=len(test),
                 bias=bias.tolist(), raw_px=np.linalg.norm(residual, axis=1).mean(),
                 corrected_px=np.linalg.norm(residual-bias, axis=1).mean())
    print(stats)
    args.output.write_text(json.dumps(dict(**stats, training=training, validation=test), indent=2))
