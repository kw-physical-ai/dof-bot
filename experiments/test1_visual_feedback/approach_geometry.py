"""Mac computation of lateral error, in the plane through the observed target."""
from functools import lru_cache
import math
import cv2
import numpy as np

# Fixed board plane from canvas_map_probe2. PET observation is its lip, not its grasp height.
HEIGHT = {'paper':20., 'vinyl':10., 'plastic':80.}


@lru_cache(maxsize=1)
def geometry():
    from test1_auto import JawClampedArm
    return JawClampedArm()


def estimate(cam, pose, pixel, material, plane=(14.35,0.,0.)):
    from test1_auto import project
    from test1_metric_plan import camera_point
    if len(pose)!=6 or len(pixel)!=2 or not np.isfinite([*pose,*pixel,*plane]).all():
        raise ValueError('Invalid measurement')
    grip = np.array(geometry().measure(pose)['gripping_point_mm'])
    height=plane[0]+HEIGHT[material]
    for _ in range(4):
        target=camera_point(pixel,height,cam)
        height=plane[0]+plane[1]*target[0]+plane[2]*target[1]+HEIGHT[material]
    delta=target[:2]-grip[:2]
    projected=project([*grip[:2],target[2]],cam)
    yaw=90+math.degrees(math.atan2(target[1],target[0]))
    change=camera_point(pixel,height+10,cam)-target
    points=np.array([p[:2] for p,_ in cam.get('pairs',[])],np.float32)
    inside=len(points)>=3 and cv2.pointPolygonTest(cv2.convexHull(points),tuple(map(float,target[:2])),False)>=0
    return dict(target_px=np.round(pixel,2).tolist(),grip_px=project(grip,cam).round(2).tolist(),
                grip_plane_px=projected.round(2).tolist(),grip_mm=grip.round(2).tolist(),
                target_mm=target.round(2).tolist(),delta_mm=delta.round(2).tolist(),
                lateral_mm=round(float(np.linalg.norm(delta)),2),height_effect_mm=round(math.hypot(*change[:2]),2),
                yaw_deg=round(yaw,2),inside_calibration=bool(inside))


def text(row):
    zone='' if row['inside_calibration'] else ' · 보정점 외부'
    return f"수평 차이 {row['lateral_mm']:.1f} mm · 높이 10 mm당 {row['height_effect_mm']:.1f} mm{zone}"


def draw(im,row):
    target,grip,foot=[tuple(map(round,row[k])) for k in ('target_px','grip_px','grip_plane_px')]
    cv2.line(im,grip,foot,(230,170,80),1,cv2.LINE_AA)
    cv2.line(im,foot,target,(80,210,255),2,cv2.LINE_AA)
    cv2.circle(im,grip,7,(255,205,80),2)
    cv2.drawMarker(im,foot,(255,205,80),cv2.MARKER_CROSS,18,2)
    cv2.circle(im,target,11,(40,225,255),2)


def pose_at(meta):
    """Interpolate only for the live display. The decision path always uses measured joints."""
    sample=meta.get('motion')
    if not sample or not sample.get('q'):
        return None,None
    q=np.array(sample['q'],float)
    if 'goal' in sample:
        age=(meta['monotonic_ns']-sample['ns'])/1e6
        if age<0 or age>sample['ms']+450:
            return None,None
        q=q+(np.array(sample['goal'])-q)*min(age/sample['ms'],1.)
        return q,'이동 추정'
    return q,'관절 실측 기반'


def finger_support(reference,current,cam,q):
    """Measure new dark pixels at both projected fingertip hulls. Not a center estimate."""
    from sim.camera_layout import links
    delta=(current<85)&(reference.astype(np.int16)-current>38)
    ratios=[]
    for name,points in links(geometry(),q):
        if name not in ('Rlink2_Link','Llink2_Link'):
            continue
        uv=cv2.projectPoints(points.copy(),np.float64(cam['camera_rvec']),
                             np.float64(cam['camera_tvec_mm']),np.float64(cam['camera_matrix']),
                             np.float64(cam['distortion']))[0]
        hull=cv2.convexHull(np.int32(np.rint(uv)))
        mask=np.zeros_like(current)
        cv2.fillConvexPoly(mask,hull,1)
        n=cv2.countNonZero(mask)
        ratios.append(round(float(delta[mask>0].mean()),3) if n>60 else 0.)
    return ratios


def check_alignment(reference, current, cam, ac, event):
    from approach_view import match
    shift=match(reference,current,ac['pixel'])
    if shift is None:
        return dict(aligned=False,message='목표 가림 · 수평 차이 미확인')
    point=np.add(ac['pixel'],shift)
    row=estimate(cam,event['measured'],point,ac['material'])
    support=finger_support(reference,current,cam,event['measured'])
    row['support']=support
    supported=len(support)==2 and min(support)>=.2
    row['aligned']=bool(supported and row['inside_calibration'] and row['lateral_mm']<=10
                        and math.hypot(*shift)<=4)
    row['message']=text(row)+('' if supported else ' · 두 손끝 일치 미확인')
    return row


def checkpoint(folder,plan,ac,event):
    import json
    result=check_alignment(cv2.imread(str(folder/ac['frame']),0),cv2.imread(str(folder/event['frame']),0),
                           plan['camera_override'],ac,event)
    with (folder/'alignment.jsonl').open('a') as out:
        print(json.dumps(dict(frame=event['frame'],material=ac['material'],**result),ensure_ascii=False),file=out)
    return result
