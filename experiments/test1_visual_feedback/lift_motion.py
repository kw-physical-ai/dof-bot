"""Mac-side temporal lift evidence. No actuator interface."""
import json
from pathlib import Path

import cv2
import numpy as np


def read_clip(root, lo, hi):
    if not 0 < lo < hi <= lo+300:
        raise ValueError("Invalid lift interval")
    with (root/'frames.jsonl').open() as index, (root/'frames.mjpeg').open('rb') as video:
        expected = lo
        for line in index:
            row = json.loads(line)
            if row['frame'] < lo:
                continue
            if row['frame'] != expected or not 0 < row['bytes'] <= 1024*1024:
                raise ValueError("Invalid lift frame index")
            video.seek(row['offset'])
            buf = video.read(row['bytes'])
            if len(buf) != row['bytes'] or not buf.endswith(b'\xff\xd9'):
                raise ValueError("Truncated lift clip")
            frame = cv2.imdecode(np.frombuffer(buf, np.uint8),cv2.IMREAD_GRAYSCALE)
            if frame is None or frame.shape != (480,640):
                raise ValueError("Invalid lift image")
            yield frame
            if expected == hi:
                return
            expected += 1
    raise ValueError("Missing lift frame")


def track(frames, pickup):
    """Forward/backward optical flow on initial object features outside dark jaw pixels."""
    it = iter(frames)
    start = prev = next(it)
    mask = np.zeros_like(start)
    cv2.circle(mask,tuple(map(round,pickup)),65,255,-1)
    mask[cv2.erode(start,np.ones((11,11),np.uint8)) <= 105] = 0
    initial = cv2.goodFeaturesToTrack(start,100,.004,4,mask=mask,blockSize=5)
    pts = np.empty((0,1,2),np.float32) if initial is None else initial
    origin = pts.copy()
    n = len(pts)
    history = []
    opts = dict(winSize=(15,15),maxLevel=2)
    for img in it:
        if len(pts):
            nxt, ok, err = cv2.calcOpticalFlowPyrLK(prev,img,pts,None,**opts)
            back, ok2, _ = cv2.calcOpticalFlowPyrLK(img,prev,nxt,None,**opts)
            good = ((ok & ok2).ravel()>0) & (err.ravel()<12)
            good &= np.linalg.norm(pts-back,axis=2).ravel()<1.5
            good &= ((nxt[:,0] >= 0) & (nxt[:,0] < [640,480])).all(1)
            pts,origin = nxt[good],origin[good]
        delta = (pts-origin).reshape(-1,2)
        length = np.linalg.norm(delta,axis=1)
        median = np.median(delta,axis=0) if len(pts) else np.zeros(2)
        history.append([len(pts),float(np.linalg.norm(median)),int((length<=3).sum()),
                        int((length>=10).sum()),float(np.median(length)) if len(pts) else 0.])
        prev = img
    count, shift, stationary, moving, travel = history[-1]
    return dict(initial=n, tracks=count, displacement=round(shift,2), still=stationary,
                moving=moving, travel=round(travel,2), frames=len(history)+1,
                max_displacement=round(max(row[1] for row in history),2))


def wrist_features(frames):
    """Compare lower wrist image and upper background throughout a lift."""
    it = iter(frames)
    def scaled(image):
        return cv2.resize(image,(160,120),interpolation=cv2.INTER_AREA)
    start = scaled(next(it))
    changes = []
    for frame in it:
        diff = cv2.absdiff(start,scaled(frame))
        changes.append([float((roi>18).mean()) for roi in (diff[:60],diff[80:])])
    return dict(wrist_frames=len(changes)+1, wrist_change=np.median(changes[-3:],axis=0).round(4).tolist())


def measure(root, pickup, grip, lift):
    root = Path(root)
    result = track(read_clip(root,grip['camera_frame'],lift['camera_frame']),pickup)
    if grip.get('wrist_frame') and lift.get('wrist_frame'):
        result.update(wrist_features(read_clip(root/'wrist',grip['wrist_frame'],lift['wrist_frame'])))
    return result


def descriptor(item):
    n = max(item['tracks'],1)
    return np.array([item['tracks']/max(item['initial'],1),item['still']/n,item['moving']/n,
                     min(item['travel']/30,2),min(item['displacement']/30,2),
                     *item['wrist_change']],dtype=float)


def fit(rows):
    x = np.stack([descriptor(r) for r in rows])
    y = np.array([1. if r['held'] else -1. for r in rows])
    if len(set(y))!=2:
        raise ValueError("Need both outcomes")
    # Equal class weights, ridge penalty on non-intercept terms only.
    weights = np.array([len(y)/(2*sum(y==v)) for v in y])
    xx = np.c_[x,np.ones(len(x))]
    w = np.linalg.solve(xx.T@(weights[:,None]*xx)+np.diag([1.]*x.shape[1]+[0.]),xx.T@(weights*y))
    return w.tolist()


def score(weights, item):
    return float(np.r_[descriptor(item),1.]@weights)


def validate(rows):
    out={}
    usable=[r for r in rows if 'wrist_change' in r]
    for name in ('paper','vinyl','plastic'):
        selected=[r for r in usable if r['material']==name]
        results=[]
        for r in selected:
            w=fit([a for a in selected if a['trial']!=r['trial']])
            results.append((score(w,r)>0,r['held']))
        out[name]=dict(n=len(results),correct=sum(p==y for p,y in results),
                       false_lifts=sum(p and not y for p,y in results),
                       missed=sum(not p and y for p,y in results),weights=fit(selected))
    return out


def extract(archive,dataset):
    rows=[]
    for row in map(json.loads,(dataset/'grasp-index.jsonl').read_text().splitlines()):
        root=archive/row['trial']
        if not (root/'frames.mjpeg').exists() or not (root/'wrist/frames.mjpeg').exists():
            continue
        log=list(map(json.loads,(root/'log.jsonl').read_text().splitlines()))
        frame=Path(row['grip_frame']['path']).name
        i=next(i for i,e in enumerate(log) if e['event']=='grip' and e['frame']==frame)
        ac=next(e for e in reversed(log[:i]) if e['event']=='acquire')
        lift=next(e for e in log[i:] if e.get('phase')=='lift' and e['event']=='visual_review')
        if log[i]['material']!=row['material'] or lift['material']!=row['material']:
            raise ValueError("Mismatched acquisition")
        feats=measure(root,ac['pixel'],log[i],lift)
        rows.append(dict(trial=row['trial'],material=row['material'],held=row['visually_lifted'],**feats))
    return rows


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('archive','dataset','output'):
        parser.add_argument(key,type=Path)
    args=parser.parse_args()
    rows=extract(args.archive,args.dataset)
    result=validate(rows)
    args.output.write_text(json.dumps(result,indent=2))
    print({name:{k:v for k,v in metrics.items() if k!='weights'} for name,metrics in result.items()})
