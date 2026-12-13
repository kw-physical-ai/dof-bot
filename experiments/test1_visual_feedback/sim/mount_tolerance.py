"""Virtual mount sensitivity for two archived PET observations, without hardware control."""
from itertools import product
from pathlib import Path
import argparse
import json

import cv2
import numpy as np

from .camera_layout import (JawClampedArm, bottle_surface, camera_point, fractions,
                            links, project, screen_margin, view_at)


def trial_views(arm, pose, axis):
    views=[]
    for base,shoulder,roll in product((0,-1,1),repeat=3):
        q=np.add(pose,[base,shoulder,0,0,roll,0])
        hulls=dict(links(arm,q))
        hulls['bottle']=bottle_surface(np.asarray(axis))
        views.append(hulls)
    return views


def check(views,cam):
    pairs=[fractions(h,cam) for h in views]
    scores=[min(f['visible'] if f['margin']>=10 else 0 for f in p) for p in pairs]
    return dict(visible=min(f['visible'] for f in pairs[0]),worst=min(scores),
                passing=sum(x>=.25 for x in scores))


def sweep(plan):
    arm=JawClampedArm()
    cal=plan['camera_override']
    r=cv2.Rodrigues(np.array(cal['camera_rvec']))[0]
    eye=-r.T @ cal['camera_tvec_mm']
    k=np.array(cal['camera_matrix'])
    target=camera_point([319.5,239.5],14.35,cal)
    pads=np.array([camera_point(v,14.35,cal) for v in plan['known_pad_pixels'].values()])
    left=trial_views(arm,[138,82,25,22,130,30],[140.56,156.19,94.35])
    right=trial_views(arm,[63,66,52,6,101,30],[185.50,-92.25,94.35])
    results=[]
    for dx,dy,dz in product(range(0,181,20),(-80,-40,0,40),range(0,161,40)):
        new=eye+[dx,dy,dz]
        cam=(new,view_at(r,new,target),k)
        margin=screen_margin(project(pads,cam)[1])
        if margin<40 and (dx or dy or dz):
            continue
        a,b=check(left,cam),check(right,cam)
        results.append(dict(mm=[dx,dy,dz],pad_margin=round(margin,1),left=a,right=b))
    valid=[x for x in results if min(x['left']['passing'],x['right']['passing'])==27]
    robust=None
    for candidate in sorted(valid,key=lambda x:np.linalg.norm(x['mm'])):
        bounds=[]
        for epsilon in product((-10,10),repeat=3):
            new=eye+candidate['mm']+epsilon
            cam=(new,view_at(r,new,target),k)
            margin=screen_margin(project(pads,cam)[1])
            if margin<40:
                break
            a,b=check(left,cam),check(right,cam)
            if min(a['passing'],b['passing'])<27:
                break
            bounds.append([margin,a['worst'],b['worst']])
        if len(bounds)==8:
            robust=dict(candidate,corner_minima=np.min(bounds,axis=0).round(4).tolist())
            break
    current=next(row for row in results if row['mm']==[0,0,0])
    return dict(grid=200,with_pad_margin=sum(x['pad_margin']>=40 for x in results),
                both=len(valid),current=current,robust=robust,
                closest=min(valid,key=lambda x:np.linalg.norm(x['mm']),default=None),
                best=max(results,key=lambda x:min(x['left']['worst'],x['right']['worst'])))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('plan',type=Path)
    args=p.parse_args()
    print(json.dumps(sweep(json.loads(args.plan.read_text())),indent=2))
