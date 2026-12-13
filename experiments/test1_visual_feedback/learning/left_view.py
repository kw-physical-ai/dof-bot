"""Offline geometry screen only. This module never builds or runs a motion plan."""
import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np

from learning.neck_fit import search, tips, contact
from learning.neck_visibility import visibility
from rule_sort import centered_neck, neck_contact_balance
from test1_auto import JawClampedArm, finger_points


def screen(camera, axis):
    arm = JawClampedArm()
    seeds = [[138, *body, roll] for body in ((86,13,32), (66,52,6), (74,36,14), (81,25,23))
             for roll in range(25,164,15)]
    ranked, tested = search(axis, seeds)
    passed = []
    for row in ranked:
        q = list(row["pose"])
        if not centered_neck(neck_contact_balance(arm, q, axis, row["jaw"])):
            continue
        view = visibility(arm, camera, q+[30])
        if min(view) < .25:
            continue
        # Count tolerance to +/-1 degree of base, shoulder and wrist roll.
        stable = 0
        for yaw, shoulder, roll in product((-1,0,1), repeat=3):
            pose = [q[0]+yaw, q[1]+shoulder, *q[2:4], q[4]+roll]
            mesh = finger_points(arm, pose+[row["jaw"]])-axis
            if (mesh[:,2].min() >= -14.8 and contact(mesh, tips(arm))
                    and centered_neck(neck_contact_balance(arm, pose, axis, row["jaw"]))
                    and min(visibility(arm, camera, pose+[30])) >= .25):
                stable += 1
        passed.append(dict(**row, view=view, retained=stable, perturbations=27))
    return dict(axis=axis.tolist(), tested=tested, opposed=len(ranked), candidates=passed)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("plan", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    scene = json.loads(args.plan.read_text())
    xy = scene["reviewed_pickup_xy"]["plastic"]
    if np.linalg.norm(np.subtract(xy,[140.56,156.19])) > .01:
        p.error("Expected the reviewed left-edge scene")
    report = screen(scene["camera_override"], np.array([140.56,156.19,94.35]))
    args.output.write_text(json.dumps(report, indent=2))
    print(report)
