"""Screen an upright PET at the measured radius with vendor meshes. No motion commands."""
from itertools import product
import argparse
import json
from pathlib import Path

import numpy as np

from learning.neck_fit import tips, contact
from learning.neck_visibility import visibility
from test1_auto import JawClampedArm, finger_points, project


def opposed(mesh, spans, axis):
    local = mesh-axis
    if local[:,2].min() < -14.8 or not contact(local, spans):
        return False
    radii = []
    for s in spans:
        finger = local[s]
        band = finger[(finger[:,2] < -1) & (finger[:,2] > -14)]
        radii.append(float(np.linalg.norm(band[:,:2],axis=1).min()))
    return abs(radii[0]-radii[1]) <= 1.5


def rotate(axis, degrees):
    c,s = np.cos(np.deg2rad(degrees)), np.sin(np.deg2rad(degrees))
    return np.array([[c,-s,0],[s,c,0],[0,0,1]]) @ axis


def make_search():
    from learning.neck_fit import search
    axis = np.array([140.56,156.19,94.35])
    seeds = [[138,*body,roll] for body in ((91,11,29),(85,20,24),(80,29,19),
             (75,38,13),(68,50,6),(63,58,2),(95,3,34))
             for roll in (22,27,32,37,42,47,122,127,132,137,142,147,152,157,162)]
    ranked, total = search(axis,seeds)
    arm = JawClampedArm()
    spans = tips(arm)
    for row in ranked:
        mesh = finger_points(arm,[*row["pose"],row["jaw"]])
        row["balanced"] = bool(opposed(mesh,spans,axis))
    return dict(axis=axis.tolist(),tested=total,results=ranked)


def screen(cam, search):
    arm = JawClampedArm()
    spans = tips(arm)
    axis = np.asarray(search['axis'])
    choices = [row for row in search['results'] if row['balanced']]
    result = []
    for yaw in (138,133,128,118,105,90,75,60,48):
        point = rotate(axis,yaw-138)
        # Positions are rotated around joint 1 at fixed height and radius.
        available = []
        seen = 0
        for row in choices:
            q = [yaw,*row['pose'][1:],30]
            view = visibility(arm,cam,q)
            if min(view)<.25:
                continue
            seen += 1
            mesh = finger_points(arm,q)
            uv = np.asarray([project(mesh[s].mean(axis=0),cam) for s in spans])
            if min(uv.min(),(np.array([639,479])-uv).min()) < 20:
                continue
            if not opposed(finger_points(arm,q[:5]+[row['jaw']]),spans,point):
                continue
            available.append((row,q))
        best = 0
        for row,q in available:
            passed = 0
            for base,shoulder,roll in product((-1,0,1),repeat=3):
                pose = [yaw+base,q[1]+shoulder,*q[2:4],q[4]+roll,30]
                if min(visibility(arm,cam,pose))<.25:
                    continue
                mesh = finger_points(arm,pose)
                uv = np.asarray([project(mesh[s].mean(axis=0),cam) for s in spans])
                if min(uv.min(),(np.array([639,479])-uv).min()) < 20:
                    continue
                closed = finger_points(arm,pose[:5]+[row['jaw']])
                for delta in ([0,0,0],[2,0,0],[-2,0,0],[0,2,0],[0,-2,0]):
                    passed += int(opposed(closed,spans,point+delta))
            best = max(best,passed)
        result.append(dict(yaw=yaw, pixel=project(point,cam).round(1).tolist(),
                           both_visible=seen, with_margin=len(available), best_retained=best,
                           perturbations=135))
        print(result[-1], flush=True)
    return dict(balanced=len(choices),sectors=result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('plan','search','out'):
        parser.add_argument(arg,type=Path)
    args=parser.parse_args()
    if not args.search.exists():
        args.search.write_text(json.dumps(make_search()))
    report=screen(json.loads(args.plan.read_text())['camera_override'],json.loads(args.search.read_text()))
    args.out.write_text(json.dumps(report,indent=2))
