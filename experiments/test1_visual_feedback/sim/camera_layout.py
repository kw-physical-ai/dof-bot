"""Compare virtual overhead camera mounts without changing calibration or issuing motion."""
from pathlib import Path
import argparse
import json

import cv2
import numpy as np

from test1_auto import JawClampedArm
from test1_metric_plan import camera_point, transform


def links(arm, pose):
    frames={"base_link":np.eye(4)}
    angles=np.deg2rad((np.asarray(pose)-[90,90,90,90,90,30])*[1,-1,-1,-1,1,.6])
    for i,(name,parent,origin,axis,mult,mesh) in enumerate(arm.joints):
        rot=cv2.Rodrigues(axis*angles[min(i,5)]*mult)[0]
        frames[name]=frames[parent] @ origin @ transform([0,0,0],rot)
        if name!="Gripping_point_Link":
            yield name,(frames[name] @ mesh)[:3].T


def view_at(rotation,eye,target):
    forward=target-eye
    forward/=np.linalg.norm(forward)
    right=np.cross(rotation[1],forward)
    right/=np.linalg.norm(right)
    return np.array([right,np.cross(forward,right),forward])


def project(points,cam):
    eye,rot,k=cam
    xyz=(points-eye) @ rot.T
    if xyz[:,2].min() <= 0:
        raise ValueError("Mesh behind camera")
    return xyz[:,2],(xyz @ k.T)[:,:2]/xyz[:,2:]


def screen_margin(uv):
    return float(min(uv.min(),(np.array([639,479])-uv).min()))


def fractions(hulls,cam):
    uv={name:project(points,cam) for name,points in hulls.items()}
    result=[]
    for finger in ('Rlink2_Link','Llink2_Link'):
        z,pix=uv[finger]
        offset=np.floor(pix.min(axis=0)).astype(int)-2
        size=np.ceil(pix.max(axis=0)).astype(int)-offset+3
        mask=np.zeros(tuple(size[::-1]),np.uint8)
        def paint(points,value):
            hull=cv2.convexHull(np.rint(points-offset).astype(np.int32))
            cv2.fillConvexPoly(mask,hull,value)
        paint(pix,1)
        total=max(1,int(mask.sum()))
        for name,(depth,points) in uv.items():
            if name==finger:
                continue
            front=points[depth<z.mean()]
            if len(front)>2:
                paint(front,0)
        free=int(mask.sum())
        y,x=np.nonzero(mask)
        x+=offset[0]
        y+=offset[1]
        inside=int(((x>=0)&(x<640)&(y>=0)&(y<480)).sum())
        result.append(dict(unobstructed=round(free/total,4),visible=round(inside/total,4),
                           margin=round(screen_margin(pix),2)))
    return result


def bottle_surface(axis):
    angle=np.arange(48)*np.pi/24
    return np.vstack([axis+np.stack([r*np.cos(angle),r*np.sin(angle),np.full_like(angle,dz)],axis=1)
                      for r,dz in [(16,0),(16,-14),(26,-29),(26,-80)]])


def evaluate(plan,search):
    cal=plan["camera_override"]
    r=cv2.Rodrigues(np.array(cal["camera_rvec"]))[0]
    eye=-r.T @ cal["camera_tvec_mm"]
    k=np.array(cal["camera_matrix"])
    target=camera_point([319.5,239.5],14.35,cal)
    pads=np.array([camera_point(v,14.35,cal) for v in plan["known_pad_pixels"].values()])
    if len(pads)!=3:
        raise ValueError("Three pad centers required")
    axis=np.array(search['axis'])
    arm=JawClampedArm()
    poses=[row['pose'] for row in search['results'] if row['balanced']]
    scenes=[]
    for pose in poses:
        h=dict(links(arm,pose+[30]))
        h['bottle']=bottle_surface(axis)
        scenes.append(h)
    observed=dict(links(arm,[138,82,25,22,130,30]))
    observed['bottle']=bottle_surface(axis)
    rows=[]
    for dx in (0,80,-80):
        for dy in (0,100,200,-100):
            for dz in (0,80,160):
                new_eye=eye+[dx,dy,dz]
                cam=(new_eye,view_at(r,new_eye,target),k)
                pad_margin=screen_margin(project(pads,cam)[1])
                if pad_margin < 30 and (dx or dy or dz):
                    continue
                f=fractions(observed,cam)
                visible=complete=0
                for scene in scenes:
                    pair=fractions(scene,cam)
                    if min(t['unobstructed'] for t in pair)>=.25:
                        visible+=1
                        if min(t['margin'] for t in pair)>=10:
                            complete+=1
                rows.append(dict(delta_mm=[dx,dy,dz],pad_center_margin=round(pad_margin,1),
                                 observed=f,partial=visible,in_frame=complete))
    return dict(poses=len(poses),tested=36,layouts=rows)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ('plan','search','out'):
        p.add_argument(arg,type=Path)
    args=p.parse_args()
    data=evaluate(json.loads(args.plan.read_text()),json.loads(args.search.read_text()))
    args.out.write_text(json.dumps(data,indent=2))
    print(len(data['layouts']),data['layouts'][0],max(data['layouts'],key=lambda x:x['in_frame']))
