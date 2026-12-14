"""Measure two separate jaw patches in an open/partial-close pair from this pickup."""
import math
from pathlib import Path

import cv2
import numpy as np

from approach_geometry import geometry
from sim.camera_layout import links
from test1_auto import project


def centers(cam,q):
    fingers=dict(links(geometry(),q))
    return np.array([project(fingers[name].mean(axis=0),cam)
                     for name in ('Rlink2_Link','Llink2_Link')])


def pulse_bias(segment):
    """Compare the second bias with the correction applied before that measurement."""
    pulses=[(i,r) for i,r in enumerate(segment) if r['event']=='fingers']
    if not pulses:
        return None
    i,pulse=pulses[-1]
    bias=np.asarray(pulse['correction_mm'],float)
    if bias.shape!=(2,) or not np.isfinite(bias).all():
        return None
    updates=[(k,r) for k,r in enumerate(segment) if r['event']=='hover_correction']
    if not updates:
        return bias if np.linalg.norm(bias)<=4 else None
    k,update=updates[-1]
    if len(pulses)!=2 or not pulses[0][0]<k<i or len(updates)!=1:
        return None
    applied=np.asarray(update['offset_mm'],float)
    if (not np.array_equal(applied,pulses[0][1]['correction_mm'])
            or max(np.linalg.norm(applied),np.linalg.norm(bias))>10
            or np.linalg.norm(bias-applied)>4):
        return None
    return bias


def track(folder, segment, camera, ref, current, alignment):
    """Local image evidence only. Never sends a servo correction or changes the camera fit."""
    ac,e=segment[0],segment[-1]
    if (ac['material'] not in ('paper','vinyl') or e['phase'] not in ('descent','preclose')
            or not 35<=e['measured'][5]<=42 or alignment.get('lateral_mm',math.inf)>8
            or math.dist(alignment['target_px'],ac['pixel'])>3):
        return None
    pulse=next((r for r in reversed(segment) if r['event']=='fingers'),None)
    bias=pulse_bias(segment)
    if not pulse or bias is None:
        return None
    q=pulse.get('measured')
    if not q:
        return None
    now=e['measured']
    if abs(q[0]-now[0])>2 or abs(q[4]-now[4])>3 or abs(q[5]-now[5])>2:
        return None
    xyz=geometry().measure(q)['gripping_point_mm']
    if math.dist(xyz[:2]+bias,alignment['target_mm'][:2])>6:
        return None
    names=pulse['frames']
    if len(names)!=2 or any(Path(n).name!=n for n in names):
        return None
    opened,closed=[cv2.imread(str(folder/n),0) for n in names]
    if any(im is None or im.shape!=ref.shape for im in (opened,closed)):
        return None
    # A finger must appear against the original background and move out of
    # the patch when the jaws approach one another. Stationary shadows do not count.
    moved=((opened<85)&(closed.astype(float)-opened>45)&(ref.astype(float)-opened>45))
    moved=cv2.morphologyEx(moved.astype('uint8'),cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
    initial=centers(camera,q)
    predicted=centers(camera,now)
    result=[]
    for start,goal in zip(initial,predicted):
        yy,xx=np.nonzero(moved)
        use=(xx-start[0])**2+(yy-start[1])**2<=24**2
        if use.sum()<60:
            return None
        x,y=np.rint([np.median(xx[use]),np.median(yy[use])]).astype(int)
        u,v=np.rint([x,y]+(goal-start)).astype(int)
        if min(x,y,639-x,479-y)<15 or min(u,v,639-u,479-v)<26:
            return None
        patch=opened[y-15:y+16,x-15:x+16]
        scene=current[v-26:v+27,u-26:u+27]
        scores=cv2.matchTemplate(scene,patch,cv2.TM_CCOEFF_NORMED)
        _,score,_,(i,j)=cv2.minMaxLoc(scores)
        scores[max(j-4,0):j+5,max(i-4,0):i+5]=-1
        delta=np.array([i-11,j-11])
        obs=np.array([u,v])+delta
        if (score<.8 or score-scores.max()<.06 or np.linalg.norm(delta)>7
                or current[obs[1],obs[0]]>=85):
            return None
        result.append(dict(xy=obs.tolist(),delta=delta.tolist(),score=round(score,3)))
    if math.dist(result[0]['delta'],result[1]['delta'])>5:
        return None
    spread=np.subtract(result[0]['xy'],result[1]['xy'])
    if np.linalg.norm(spread-(predicted[0]-predicted[1]))>15:
        return None
    return result
