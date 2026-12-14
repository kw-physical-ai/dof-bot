"""Mac pre-close classifier. Train only on human-reviewed field runs."""
import json
from pathlib import Path
import cv2
import numpy as np


def feature(image, pixel, pose):
    crop = cv2.getRectSubPix(image,(136,136),tuple(map(float,pixel)))
    # Align the projected forearm using its actual direction from the acquisition point.
    yy,xx = np.mgrid[-68:68,-68:68]
    ring = (crop<70)&(xx**2+yy**2>48**2)&(xx**2+yy**2<67**2)
    if ring.sum()<80:
        return None
    angle = np.degrees(np.arctan2(yy[ring].mean(),xx[ring].mean()))
    rot = cv2.getRotationMatrix2D((68.,68.),angle-90,1)
    normalized = cv2.warpAffine(crop,rot,(136,136),borderValue=200)[20:-20,20:-20]
    maps=[]
    for channel in (normalized<70, (normalized>=70)&(normalized<145)):
        maps.append(cv2.resize(channel.astype(np.float32),(8,8),interpolation=cv2.INTER_AREA).flatten())
    return np.r_[*maps,(pose[0]-90)/45,(pose[4]-90)/45].astype(float)


def examples(archive):
    rows = []
    for label in map(json.loads,(archive/'dataset72/grasp-index.jsonl').read_text().splitlines()):
        name=label['material']
        if name not in ('paper','vinyl'):
            continue
        folder=archive/label['trial']
        if not (folder/'log.jsonl').exists():
            continue
        events=list(map(json.loads,(folder/'log.jsonl').read_text().splitlines()))
        end=next(i for i,e in enumerate(events) if e['event']=='grip' and e['frame']==Path(label['grip_frame']['path']).name)
        start=max((i for i in range(end) if events[i]['event']=='acquire'),default=-1)
        if start<0 or events[start]['material']!=name:
            continue
        px=events[start]['pixel']
        for i in range(start,end):
            r=events[i]
            if r['event']!='visual_decision' or r.get('phase')!='preclose' or r['action'] not in ('adjust','proceed'):
                continue
            review=next((e for e in reversed(events[start:i]) if e['event']=='visual_review' and e['frame']==r['frame']),None)
            if not review or not (folder/r['frame']).exists():
                continue
            x=feature(cv2.imread(str(folder/r['frame']),0),px,review['measured'])
            if x is None:
                continue
            held = r['action']=='proceed' and label['visually_lifted']
            rows.append((name,label['trial'],x,1 if held else -1))
    return rows


def fit(x,y):
    # Weighted kernel ridge with an unregularized intercept.
    k=np.exp(-np.sum((x[:,None]-x[None,:])**2,axis=2)/12.)
    n=len(x)
    scale=np.array([2*np.mean(y==v) for v in y])
    a=np.block([[k+.25*np.diag(scale),np.ones((n,1))],[np.ones((1,n)),np.zeros((1,1))]])
    return dict(x=x.tolist(),coef=np.linalg.solve(a,np.r_[y,0]).tolist())


def score(model,x):
    d=np.sum((np.asarray(model['x'])-x)**2,axis=1)
    return float(np.r_[np.exp(-d/12),1]@model['coef']), float(d.min())


def train(archive):
    rows=examples(archive)
    result={}
    for name in ('paper','vinyl'):
        _,trials,x,y=map(np.array,zip(*(r for r in rows if r[0]==name)))
        test=[]
        for i,t in enumerate(trials):
            mask=trials!=t
            value,d=score(fit(x[mask],y[mask]),x[i])
            test.append((value,d,int(y[i])))
        result[name]=dict(**fit(x,y),validation=test)
    return result


if __name__=='__main__':
    import sys
    result=train(Path(sys.argv[1]))
    Path(sys.argv[2]).write_text(json.dumps(result))
    for name,model in result.items():
        values=np.array(model['validation'])
        print(name,len(values),'positive',sum(values[:,2]>0))
        for cutoff in (0,.2,.4,.6):
            selected=values[(values[:,0]>cutoff)&(values[:,1]<10)]
            print(cutoff,len(selected),sum(selected[:,2]<0))


def advise(model_path, image, material, pixel, measured):
    if material not in ('paper','vinyl') or not model_path.is_file():
        return ''
    x=feature(image,pixel,measured)
    if x is None:
        return '집게 윤곽 불확실'
    model=json.loads(model_path.read_text())[material]
    vote,distance=score(model,x)
    if distance>10:
        return '학습 자세와 차이 큼'
    hint='위치 보정 검토' if vote<=0 else '들림 사례와 유사'
    return f'{hint} · 집기 전 점수 {vote:+.2f} (확률 아님)'
