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
    margin=(cv2.pointPolygonTest(cv2.convexHull(points),tuple(map(float,target[:2])),True)
            if len(points)>=3 else None)
    inside=margin is not None and margin>=0
    return dict(target_px=np.round(pixel,2).tolist(),grip_px=project(grip,cam).round(2).tolist(),
                grip_plane_px=projected.round(2).tolist(),grip_mm=grip.round(2).tolist(),
                target_mm=target.round(2).tolist(),delta_mm=delta.round(2).tolist(),
                lateral_mm=round(float(np.linalg.norm(delta)),2),height_effect_mm=round(math.hypot(*change[:2]),2),
                yaw_deg=round(yaw,2),inside_calibration=bool(inside),
                calibration_margin_mm=round(margin,1) if margin is not None else None)


def text(row):
    margin=row.get('calibration_margin_mm')
    zone='' if row['inside_calibration'] else (' · 보정 영역 미확인' if margin is None
                                             else f' · 보정 영역 밖 {abs(margin):.1f} mm')
    return f"관절각 기반 수평 차이 {row['lateral_mm']:.1f} mm · 높이 10 mm당 {row['height_effect_mm']:.1f} mm{zone}"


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
    shift=match(reference,current,ac['pixel'],ac['material'])
    tips=visible_fingers(reference,current,cam,event['measured'])
    if shift is None:
        return dict(aligned=False,tips=tips,message='목표 가림 · 수평 차이 미확인 · '+finger_text(tips))
    point=np.add(ac['pixel'],shift)
    row=estimate(cam,event['measured'],point,ac['material'])
    support=finger_support(reference,current,cam,event['measured'])
    row['support']=support
    row['tips']=tips
    supported=(len(support)==2 and min(support)>=.2 and
               len(tips)==2 and all(t['ok'] for t in tips))
    row['aligned']=bool(supported and row['inside_calibration'] and row['lateral_mm']<=10
                        and math.hypot(*shift)<=4)
    row['message']=text(row)+' · '+finger_text(tips)
    return row


def checkpoint(folder,plan,ac,event):
    import json
    result=check_alignment(cv2.imread(str(folder/ac['frame']),0),cv2.imread(str(folder/event['frame']),0),
                           plan['camera_override'],ac,event)
    with (folder/'alignment.jsonl').open('a') as out:
        print(json.dumps(dict(frame=event['frame'],material=ac['material'],**result),ensure_ascii=False),file=out)
    return result


def visible_fingers(reference, current, cam, q, overlay=None):
    """Exclude projected occluders and count offscreen area against each finger."""
    from sim.camera_layout import links
    rot = np.float64(cam['camera_rvec'])
    trans = np.float64(cam['camera_tvec_mm']).reshape(3)
    forward = cv2.Rodrigues(rot)[0][2]
    parts = {}
    for name, points in links(geometry(), q):
        depth = points @ forward + trans[2]
        if depth.min() <= 0:
            return []
        uv = cv2.projectPoints(points.copy(), rot, trans, np.float64(cam['camera_matrix']),
                               np.float64(cam['distortion']))[0].reshape(-1, 2)
        parts[name] = depth, np.rint(uv).astype(np.int32)
    delta = (current < 85) & (reference.astype(np.int16)-current > 38)
    silhouette = np.zeros(current.shape, np.uint8)
    for _, pts in parts.values():
        cv2.fillConvexPoly(silhouette, cv2.convexHull(pts), 1)
    results = []
    for name in ('Rlink2_Link', 'Llink2_Link'):
        depth, uv = parts[name]
        hull = cv2.convexHull(uv)
        area = max(cv2.contourArea(hull), 1.)
        mask = np.zeros(current.shape, np.uint8)
        cv2.fillConvexPoly(mask, hull, 1)
        original = cv2.countNonZero(mask)
        for other, (z, pts) in parts.items():
            if other != name:
                front = pts[z < depth.mean()]
                if len(front) >= 3:
                    cv2.fillConvexPoly(mask, cv2.convexHull(front), 0)
        count = cv2.countNonZero(mask)
        visible = min(1., count / max(original, area))
        support = float(delta[mask > 0].mean()) if count > 60 else 0.
        ok = visible >= .2 and support >= .2
        shift = tip_shift(mask, silhouette, delta) if visible >= .2 else None
        # A confident displaced silhouette vetoes a misleading dark overlap.
        # Never convert a single tip's displacement into an actuator correction.
        if shift is not None and math.hypot(*shift) > 10:
            ok = False
        ys, xs = np.nonzero((mask > 0) & delta)
        center = [float(np.median(xs)),float(np.median(ys))] if len(xs)>=30 else None
        results.append(dict(shift_px=shift, observed_px=center, visible=round(visible, 3),
                            support=round(support, 3), ok=bool(ok)))
        if overlay is not None and (ok or shift is not None):
            # Use the model as a search window. Paint only new, dark image pixels.
            roi=mask
            if shift is not None:
                dx,dy=shift
                roi=cv2.warpAffine(mask,np.float32([[1,0,dx],[0,1,dy]]),(mask.shape[1],mask.shape[0]))
            seen=(roi & delta.astype(np.uint8))
            contours=cv2.findContours(seen,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]
            for contour in contours:
                if cv2.contourArea(contour)>=30:
                    cv2.drawContours(overlay,[contour],-1,(70,220,100) if ok else (255,80,225),1)
    return results


def finger_text(tips):
    if len(tips) != 2:
        return '손끝 투영 미확인'
    visibility = ' / '.join(f"{t['visible']:.0%}" for t in tips)
    offsets = [t['shift_px'] for t in tips if t['shift_px'] is not None]
    diff = ' / '.join(f'{u:+d},{v:+d}' for u,v in offsets)
    extra = f' · 윤곽 Δxy {diff} px' if diff else ''
    return f"손끝 노출 추정 {visibility} · 영상 일치 {sum(t['ok'] for t in tips)}/2{extra}"


def tip_shift(mask, silhouette, dark, radius=32):
    """Match a visible finger and its exterior halo. Diagnostic pixels only."""
    x, y, w, h = cv2.boundingRect(mask)
    margin = 6
    h0, w0 = mask.shape
    if min(x, y, w0-x-w, h0-y-h) <= margin or w*h < 60:
        return None
    region = np.s_[y-margin:y+h+margin, x-margin:x+w+margin]
    tip = mask[region]
    near = cv2.dilate(tip, np.ones((13, 13), np.uint8))
    outside = near & (silhouette[region] == 0).astype(np.uint8)
    if tip.sum() < 60 or outside.sum() < 60:
        return None
    # Score the contrast between the predicted tip and the area outside the robot.
    template = (tip / tip.sum() - outside / outside.sum()).astype(np.float32)
    x0, y0 = max(0, x-margin-radius), max(0, y-margin-radius)
    crop = dark[y0:y+h+margin+radius, x0:x+w+margin+radius]
    scores = cv2.matchTemplate(crop.astype(np.float32), template, cv2.TM_CCORR)
    _, best, _, (i, j) = cv2.minMaxLoc(scores)
    if best < .55 or i in (0, scores.shape[1]-1) or j in (0, scores.shape[0]-1):
        return None
    scores[max(0,j-6):j+7,max(0,i-6):i+7] = -1
    if best - scores.max() < .08:
        return None
    return [x0+i-x+margin, y0+j-y+margin]


def calibration_zones(camera):
    """Project the XY calibration support at each material's observed height."""
    from test1_auto import project
    points=np.float32([xyz[:2] for xyz,_ in camera.get('pairs',[])])
    if len(points)<3:
        return {}
    hull=cv2.convexHull(points).reshape(-1,2)
    return {name:[np.rint(project([*point,14.35+height],camera)).astype(int).tolist()
                  for point in hull] for name,height in HEIGHT.items()}
