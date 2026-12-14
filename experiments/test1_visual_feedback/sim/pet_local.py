"""Offline test around the best opposed pose. No command output for hardware."""
import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
from learning.neck_fit import tips
from sim.pet_sectors import opposed
from sim.camera_layout import links, bottle_surface, fractions
from sim.pet_contact_sweep import views
from test1_auto import JawClampedArm, finger_points
from test1_metric_plan import camera_point, reject_contact_pose


def scan(plan, seed, radius=2):
    cal = plan['camera_override']
    pose = seed['valid'][0]['pose']
    axis = camera_point(plan['objects']['plastic'], seed['axis'][2], cal)
    if np.linalg.norm(axis - seed['axis']) > .01:
        raise ValueError("Seed belongs to a different observation")
    arm = JawClampedArm()
    spans = tips(arm)
    cams = views(cal)
    surface = bottle_surface(axis)
    available = np.zeros(2, int)
    tested = valid = 0
    for delta in product(range(-radius,radius+1),range(-3,4),range(-3,4),
                         range(-3,4),range(-8,9)):
        q = np.add(pose,delta).tolist()
        try:
            reject_contact_pose(q)
        except ValueError:
            continue
        tested += 1
        for jaw in range(136,152):
            mesh = finger_points(arm,[*q,jaw])
            if opposed(mesh,spans,axis):
                valid += 1
                h = dict(links(arm,[*q,30]))
                h['bottle'] = surface
                for i,cam in enumerate(cams):
                    if all(f['visible']>=.25 and f['margin']>=10 for f in fractions(h,cam)):
                        available[i] += 1
                break
    return dict(tested=tested, balanced=valid, original=int(available[0]),
                virtual=int(available[1]), radius_mm=float(np.linalg.norm(axis[:2]-cal['radial_origin_xy_mm'])),
                surveyed_radius_mm=plan['workspace_radius_mm'])


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('plan',type=Path)
    parser.add_argument('seed',type=Path)
    args = parser.parse_args()
    print(json.dumps(scan(json.loads(args.plan.read_text()),json.loads(args.seed.read_text())),indent=2))
