"""Offline search for opposed, exterior bottle contacts in the vendor finger geometry."""
import argparse
import json
from pathlib import Path
from itertools import product
import numpy as np
from test1_auto import FINGER_LINKS, JawClampedArm, finger_points
from test1_metric_plan import reject_contact_pose


def tips(arm):
    offset = 0
    spans = []
    for name, *_, vertices in arm.joints:
        if name in FINGER_LINKS:
            if name in ("Rlink2_Link", "Llink2_Link"):
                spans.append(slice(offset, offset+vertices.shape[1]))
            offset += vertices.shape[1]
    return spans


def contact(mesh, spans, radius=14):
    points = []
    for span in spans:
        band = mesh[span]
        band = band[(band[:, 2] < -1) & (band[:, 2] > -14)]
        if not len(band):
            return
        points.append(band[np.argmin(np.sum(band[:, :2]**2, axis=1))])
    a, b = np.array(points)[:, :2]
    radii = np.linalg.norm([a, b], axis=1)
    if min(radii) < radius-2 or max(radii) > radius+.5:
        return
    angle = np.degrees(np.arccos(np.clip(a@b/radii.prod(), -1, 1)))
    if angle < 145:
        return
    return float(max(abs(radii-radius)) + (180-angle)*.05), float(angle)


def search(axis, seeds, *, jaw_step=2):
    arm = JawClampedArm()
    spans = tips(arm)
    poses = set()
    for seed in seeds:
        for delta in product([0], range(-3, 5), range(-2, 3), range(-3, 4), range(-2, 3)):
            poses.add(tuple(int(i+j) for i, j in zip(seed, delta)))
    ranked = []
    for pose in sorted(poses):
        if not all(low <= angle <= high for angle, low, high in
                   zip(pose, (25, 5, 0, 0, 20), (160, 130, 100, 130, 165))):
            continue
        try:
            reject_contact_pose(pose)
        except ValueError:
            continue
        for jaw in range(136, 152, jaw_step):
            mesh = finger_points(arm, [*pose, jaw])-axis
            if mesh[:, 2].min() < -14.8:
                break
            result = contact(mesh, spans)
            if result:
                score, angle = result
                ranked.append(dict(score=score, pose=pose, jaw=jaw, separation=angle))
                break
    return sorted(ranked, key=lambda row: row["score"]), len(poses)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--axis", nargs=3, required=True, type=float)
    p.add_argument("--seed", nargs=5, action="append", required=True, type=int)
    args = p.parse_args()
    ranked, total = search(np.array(args.axis), args.seed)
    print(total, len(ranked), ranked[:3])
    args.output.write_text(json.dumps(dict(axis=args.axis, tested=total, candidates=ranked), indent=2))
