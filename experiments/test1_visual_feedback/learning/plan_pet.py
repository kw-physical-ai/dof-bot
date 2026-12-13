"""Screen external-neck poses for joint clearance and two visible tips. No hardware access."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from neck_fit import search, tips, contact
from neck_visibility import visibility
from test1_auto import Runner, finger_points
from test1_metric_plan import camera_point, reject_contact_pose


def screen(cam, plane, pixel, *, broad=False):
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
                             bounds=([25,8,0,0,75 if broad else 84], [160,135,98,130,105 if broad else 96])).x

    seeds = []
    for seed in [[yaw,90,11,30,90], [yaw,67,46,12,90], [yaw,77,21,30,90],
                 [yaw,101,4,37,90], [yaw,80,32,20,90], [yaw,70,38,16,90]]:
        v = fit(seed, axis+[0,0,10])
        for y in (int(yaw), int(yaw)+1):
            for wrist in (85,90,95):
                seeds.append([y, *np.rint(v[1:4]).astype(int), wrist])
    if broad:
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from rule_sort import centered_neck, neck_contact_balance
        from broad_pet import search as wide_search
        ranked, num = wide_search(axis)
    else:
        ranked, num = search(axis, seeds, jaw_step=1)
    for c in ranked:
        c["view"] = visibility(arm, cam, [*c["pose"], 30])
        c["quality"] = min(c["view"]) - .05*c["score"]
    result = dict(pickup=pixel, axis=axis.tolist(), tested=num, opposed=len(ranked),
                  visible=sum(min(c["view"]) >= .25 for c in ranked), route=None)
    # Right-side trials showed up to one degree of shoulder error and early
    # unilateral contact. Reject a fit that requires a perfect servo response.
    result["robust"] = 0
    robust = []
    for candidate in ranked:
        q = list(candidate["pose"])
        if any(max(abs(x-y) for x,y in zip(q, failed)) <= 1 for failed in
               [(56,96,9,25,89), (56,95,9,25,89), (56,94,9,25,89), (57,93,9,27,88), (57,74,43,4,93), (58,71,50,1,75)]):
            continue
        # The first nominal match may miss one edge under shoulder error.
        # Evaluate the full probe range before discarding this pose.
        for jaw in range(136, 150):
            meshes = [finger_points(arm, [q[0], q[1]+delta, *q[2:], jaw])-axis
                      for delta in (0, -1, 1)]
            if any(m[:, 2].min() < -14.8 for m in meshes):
                break
            contacts = [contact(m, spans) for m in meshes]
            if all(contacts):
                worst = max(c[0] for c in contacts)
                if broad:
                    if contacts[0][1] < 165 or not all(
                        centered_neck(neck_contact_balance(arm, [*q[:4], q[4]+dr], axis, jaw))
                        for dr in (-1, 0, 1)
                    ):
                        continue
                robust.append(dict(candidate, jaw=jaw, score=worst, separation=contacts[0][1],
                                   quality=(.15*min(candidate["view"]) - worst + .03*contacts[0][1] if broad else min(candidate["view"]) - .05*worst)))
                break
    result["robust"] = len(robust)
    for candidate in sorted(robust, key=lambda x: -x["quality"]):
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
    parser.add_argument("--broad", action="store_true")
    args = parser.parse_args()
    report = screen(json.loads(args.camera.read_text()), json.loads(args.canvas.read_text())["plane"], args.rim, broad=args.broad)
    args.output.write_text(json.dumps(report, indent=2))
    print(report)
