"""Mac-only view of pickup texture relative to the acquisition image. No actuator output."""
import base64
import json

import cv2
import numpy as np


def seed(field, trial, event, raw, camera=None):
    path = field/'.sort3.track'
    tmp = field/'.sort3.track.tmp'
    tmp.write_text(json.dumps(dict(trial=trial, camera=camera, profile=event.get('profile'), pixel=event['pixel'], material=event['material'],
                                   jpeg=base64.b64encode(raw).decode())))
    tmp.replace(path)


def sample(reference, current, point):
    # Always match to the original texture, never to a moving jaw in a later frame.
    x, y = map(round, point)
    h, w = reference.shape
    if min(x, y, w-1-x, h-1-y) < 11:
        return None
    patch = reference[y-11:y+12, x-11:x+12]
    if patch.std() < 6:
        return None
    left, top = max(0, x-35), max(0, y-35)
    roi = current[top:y+36, left:x+36]
    scores = cv2.matchTemplate(roi, patch, cv2.TM_CCOEFF_NORMED)
    _, best, _, (u, v) = cv2.minMaxLoc(scores)
    scores[max(0,v-5):v+6,max(0,u-5):u+6] = -1
    if best < .72 or best - scores.max() < .08:
        return None
    return [left+u+11-x, top+v+11-y]


def match(reference, current, point, material=None):
    shift = central_match(reference, current, point)
    if shift is not None or material not in ('paper','vinyl'):
        return shift
    # A jaw can cover the centre. Require agreement across distinct folds,
    # including patches near the original pickup, rather than the board alone.
    x,y = point
    matches = []
    for i in range(-20,21,10):
        for j in range(-20,21,10):
            delta = sample(reference,current,(x+i,y+j))
            if delta is not None:
                matches.append((i,j,*delta))
    if len(matches)<6:
        return None
    data=np.asarray(matches)
    center=np.rint(np.median(data[:,2:],axis=0)).astype(int)
    inliers=data[np.linalg.norm(data[:,2:]-center,axis=1)<=2,:2]
    if (len(inliers)>=max(6,.8*len(data)) and np.ptp(inliers,axis=0).min()>=20
            and (np.abs(inliers).max(axis=1)<=10).sum()>=2):
        return center.tolist()
    return None


def central_match(reference, current, point):
    # Require spatial agreement even when one part is shadowed by a finger.
    x,y = point
    votes = [sample(reference,current,(x+i,y+j)) for i,j in
             ((0,0),(-10,-10),(-10,10),(10,-10),(10,10))]
    offsets = np.array([v for v in votes if v is not None])
    if len(offsets) < 3:
        return None
    center = np.rint(np.median(offsets,axis=0)).astype(int)
    if (np.linalg.norm(offsets-center,axis=1) <= 2).sum() >= 3:
        return center.tolist()
    return None


def describe(reference, current, pixel, material):
    name = {'paper':'종이', 'vinyl':'비닐', 'plastic':'페트병'}[material]
    delta = match(reference, current, pixel, material)
    if delta is None:
        return name+' · 상부 목표 무늬 불확실 (가림 또는 이탈)'
    return f'{name} · 상부 목표 무늬 이동 Δx {delta[0]:+d} / Δy {delta[1]:+d} px'


class Monitor:
    def __init__(self, field, trial):
        self.path = field/'.sort3.track'
        self.trial = trial
        self.version = None

    def update(self, image, meta=None):
        try:
            stat = self.path.stat()
            version = stat.st_ino, stat.st_mtime_ns
            if version != self.version:
                data = json.loads(self.path.read_text())
                if data['trial'] != self.trial:
                    return ''
                raw = base64.b64decode(data['jpeg'])
                ref = cv2.imdecode(np.frombuffer(raw,np.uint8), cv2.IMREAD_GRAYSCALE)
                if ref is None or ref.shape != image.shape[:2]:
                    return ''
                self.ref, self.data, self.version = ref, data, version
            current=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
            pixel,name=self.data['pixel'],self.data['material']
            message=describe(self.ref,current,pixel,name)
            camera=self.data.get('camera')
            if not camera or not meta:
                return message
            import approach_geometry as geo
            q,kind=geo.pose_at(meta)
            shift=match(self.ref,current,pixel,name)
            if q is None:
                return message+' · 상대 위치 미확인'
            tips=geo.visible_fingers(self.ref,current,camera,q,image)
            status=geo.finger_text(tips)
            if shift is None:
                return f'{message} · {kind} · {status}'
            row=geo.estimate(camera,q,np.add(pixel,shift),name)
            if self.data.get('profile')=='57':
                row['grip_px']=row['grip_plane_px']
            geo.draw(image,row)
            return f'{message} · {kind} · {geo.text(row)} · {status}'
        except (KeyError, OSError, TypeError, ValueError, cv2.error):
            return ''
