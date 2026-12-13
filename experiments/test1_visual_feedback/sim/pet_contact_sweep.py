"""Offline paired sensitivity study at the archived left bottle. No robot I/O."""
from itertools import product
import json
from pathlib import Path
import sys

import cv2
import numpy as np

from learning.neck_fit import tips
from test1_auto import JawClampedArm, finger_points
from .camera_layout import bottle_surface, camera_point, fractions, links, view_at
from .pet_sectors import opposed


def views(cal):
    r = cv2.Rodrigues(np.array(cal['camera_rvec']))[0]
    eye = -r.T @ cal['camera_tvec_mm']
    k = np.array(cal['camera_matrix'])
    target = camera_point([319.5,239.5],14.35,cal)
    new = eye + [100,-40,40]
    return (eye,r,k), (new,view_at(r,new,target),k)


def visible(hulls, cam):
    return all(f['visible'] >= .25 and f['margin'] >= 10 for f in fractions(hulls,cam))


def evaluate(arm, spans, cam, axis, pose, errors):
    counts = dict(samples=0, visible=0, contact=0, both=0)
    cache = {}
    for dq, offset in errors:
        key = tuple(dq)
        if key not in cache:
            q = np.add(pose, [*dq,0])
            cache[key] = dict(links(arm,[*q[:5],30])), finger_points(arm,q)
        hulls, mesh = cache[key]
        center = axis + offset
        touch = bool(opposed(mesh, spans, center))
        hulls['bottle'] = bottle_surface(center)
        seen = visible(hulls, cam)
        counts['samples'] += 1
        counts['visible'] += int(seen)
        counts['contact'] += int(touch)
        counts['both'] += int(touch and seen)
    return counts


def grid():
    return [((b,s,0,0,r), (x,y,0)) for b,s,r in product((0,-1,1),repeat=3)
            for x,y in [(0,0),(2,0),(-2,0),(0,2),(0,-2)]]


def paired(n, seed):
    rng = np.random.default_rng(seed)
    angles = rng.integers(-1,2,(n,5))
    offsets = rng.normal(size=(n,3))
    offsets[:,2] = 0
    yield 'all', list(zip(angles,offsets))
    for i in range(5):
        corrected = angles.copy()
        corrected[:,i] = 0
        yield f'perfect_joint_{i+1}', list(zip(corrected,offsets))
    for scale in (.5,.25,.1):
        yield f'residual_{scale}', list(zip(angles*scale, offsets))
    yield 'forward_bias_5.5mm', list(zip(np.zeros_like(angles),offsets+[5.5,0,0]))
    yield 'perfect_xy', list(zip(angles,np.zeros_like(offsets)))
    yield 'perfect_angles', list(zip(np.zeros_like(angles),offsets))


def run(plan, fit):
    old, new = views(plan['camera_override'])
    axis = np.array(fit['axis'])
    arm = JawClampedArm()
    spans = tips(arm)
    poses = [[*row['pose'],row['jaw']] for row in fit['results'] if row['balanced']]
    ranked = []
    original = 0
    for pose in poses:
        hulls = dict(links(arm,[*pose[:5],30]))
        hulls['bottle'] = bottle_surface(axis)
        original += int(visible(hulls,old))
        if visible(hulls,new):
            ranked.append(dict(q=pose, **evaluate(arm,spans,new,axis,pose,grid())))
    ranked.sort(key=lambda x:(x['both'],x['visible']),reverse=True)
    baseline = [138,82,25,22,130,142]
    study = {}
    for label,q in [('archived',baseline),('selected',ranked[0]['q'])]:
        study[label] = dict(q=q, grid=evaluate(arm,spans,new,axis,q,grid()),
            jitter={k:evaluate(arm,spans,new,axis,q,errors) for k,errors in paired(500,6701)})
    return dict(axis_mm=axis.tolist(), balanced=len(poses), original_visible=original,
                virtual_visible=len(ranked), top=ranked[:5], paired_seed=6701, study=study)


if __name__ == '__main__':
    plan,fit,destination = map(Path,sys.argv[1:])
    result = run(json.loads(plan.read_text()),json.loads(fit.read_text()))
    destination.write_text(json.dumps(result,indent=2)+'\n')
