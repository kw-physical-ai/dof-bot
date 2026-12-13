"""Screen external-neck poses for joint clearance and two visible tips. No hardware access."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from neck_fit import search, tips
from neck_visibility import visibility
from test1_auto import Runner, finger_points
from test1_metric_plan import camera_point, reject_contact_pose


def screen(cam, plane, pixel):
    runner = Runner(None, None, cam, None, None, False)
    runner.plane = plane
    axis = np.zeros(3)
    for _ in range(5):
        axis = camera_point(pixel, runner.canvas(axis[:2]) + 80, cam)
    yaw = 90 + math.degrees(math.atan2(axis[1], axis[0]))
    if not 26 <= yaw <= 159 or np.linalg.norm(axis[:2]) > 230:
        raise ValueError("Outside yaw or reach envelope")
    arm = runner.arm
    spans = tips(arm)

    def center(q):
        mesh = finger_points(arm, [*q, 140])
        return np.mean([mesh[s].mean(0) for s in spans], axis=0)

    def fit(seed, target):
        return least_squares(lambda v: np.r_[center(v)-target, (v-seed)*.2], seed,
                             bounds=([25,8,0,0,84], [160,135,98,130,96])).x

    seeds = []
    for seed in [[yaw,90,11,30,90], [yaw,67,46,12,90], [yaw,77,21,30,90]]:
        v = fit(seed, axis+[0,0,10])
        for y in (int(yaw), int(yaw)+1):
            seeds.append([y, *np.rint(v[1:]).astype(int)])
    ranked, num = search(axis, seeds)
    for c in ranked:
        c["view"] = visibility(arm, cam, [*c["pose"], 30])
        c["quality"] = min(c["view"]) - .05*c["score"]
    result = dict(pickup=pixel, axis=axis.tolist(), tested=num, opposed=len(ranked),
                  visible=sum(min(c["view"]) >= .25 for c in ranked), route=None)
    for candidate in sorted(ranked, key=lambda x: -x["quality"]):
        q = candidate["pose"]
        if min(candidate["view"]) < .25:
            continue
        route = [list(q)]
        try:
            for dz in range(8, 57, 8):
                v = fit(route[-1], center(q)+[0,0,dz])
                if np.max(abs(v-route[-1])) > 7:
                    raise ValueError("Discontinuous path")
                route.append(np.rint(v).astype(int).tolist())
            route = [[*p,30] for p in route[::-1]]
            prev = [q[0],150,0,0,90,30]
            for pose in route:
                for z in np.linspace(prev, pose, int(max(abs(np.subtract(prev,pose))))+2):
                    reject_contact_pose(z)
                    if runner.finger_gap(z) < 72 or finger_points(arm,z)[:,2].min() < axis[2]+5:
                        raise ValueError("Insufficient clearance")
                prev = pose
            result.update(route=route, model=candidate)
            break
        except ValueError:
            continue
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("camera", type=Path)
    parser.add_argument("canvas", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--rim", nargs=2, type=float, required=True)
    args = parser.parse_args()
    report = screen(json.loads(args.camera.read_text()), json.loads(args.canvas.read_text())["plane"], args.rim)
    args.output.write_text(json.dumps(report, indent=2))
    print(report)
