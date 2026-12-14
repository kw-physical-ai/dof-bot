"""Offline DOFBOT recognition and lift scoring. Does not send motor commands."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent
if (ROOT / "runtime").is_dir():
    sys.path.insert(0, str(ROOT / "runtime"))
import argparse
import hashlib
import json
import cv2
import numpy as np
from PIL import Image
import torch
from torchvision import models
from torch.nn.functional import normalize
from learning.finetune_lift import transform
from learning.lift_crops import crops, last_lift_pose
from learning.train_visual_lift import wrist_pair
from scene_pickups import review, rim_center
from field_model import correction, features as describe_hog, fit as fit_hog
from test1_auto import JawClampedArm

NAMES = ('paper','vinyl','plastic')
PADS = dict(zip(NAMES, ('blue','red','green')))


def load(path):
    return json.loads(path.read_text())


def logs(folder):
    return list(map(json.loads,(folder/'log.jsonl').read_text().splitlines()))


def encoder(state=None):
    initial = models.MobileNet_V3_Small_Weights.IMAGENET1K_V1 if state is None else None
    model = models.mobilenet_v3_small(weights=initial).features.eval()
    if state is not None:
        model.load_state_dict(state)
    return model


@torch.no_grad()
def encode(net, paths, wrist, camera, material):
    folder = paths[0].parent
    events = logs(folder)
    i, = [i for i,e in enumerate(events) if e['event']=='grip' and e['frame']==paths[0].name]
    grip = events[i]
    if grip['material']!=material:
        raise ValueError("Material mismatch")
    lift = last_lift_pose(events[i+1:],material)
    for p in paths + list(wrist or []):
        with Image.open(p) as im:
            if im.size != (640,480):
                raise ValueError(f"Expected 640x480: {p.name}")
    views = crops(paths,folder,camera)
    for p in wrist or []:
        views.append(Image.open(p).convert('RGB').crop((80,160,560,480)))
    z = net(torch.stack([transform(v) for v in views])).mean((-2,-1))
    def pair(t):
        return torch.cat([normalize(t[1],dim=0),normalize(t[1]-t[0],dim=0)])
    top = pair(z[:2])
    hand = pair(z[2:]) if wrist else torch.zeros_like(top)
    error = torch.tensor([abs(grip['commanded']-e['measured'][5]) for e in (grip,lift)])
    aux = torch.tensor([float(material==m) for m in NAMES]+[float(bool(wrist)),1.])
    return torch.cat([top,hand,(error.float()-2).clamp(-2,4)/2,aux]).double()


def fit(x,y):
    return x.T @ torch.linalg.solve(x@x.T+.25*torch.eye(len(x),dtype=x.dtype),2*y-1)


def stats(y,s):
    truth, pred = y.bool(), s>0
    return dict(n=len(y),correct=int((truth==pred).sum()),tp=int((truth&pred).sum()),
                tn=int((~truth&~pred).sum()),fp=int((~truth&pred).sum()),fn=int((truth&~pred).sum()))


def train(dataset, output, *, encoder_state=None):
    net = encoder(encoder_state)
    rows = list(map(json.loads,(dataset/'grasp-index.jsonl').read_text().splitlines()))
    xx, paired, hog = [], [], []
    arm = JawClampedArm()
    for r in rows:
        def verified(k):
            p = dataset/r[k]['path']
            if hashlib.sha256(p.read_bytes()).hexdigest()!=r[k]['sha256']:
                raise ValueError(f'Changed sample: {p}')
            return p
        verified('log')
        paths = [verified(k) for k in ('grip_frame','lift_frame')]
        camera = load(verified('camera_calibration') if r.get('camera_calibration') else dataset/'fallback-camera.json')
        wrist = wrist_pair(r,dataset)
        paired.append(bool(wrist))
        hog.append(describe_hog(arm,camera,logs(paths[0].parent),*paths,wrist,final_pose=True))
        xx.append(encode(net,paths,wrist,camera,r['material']))
    x = torch.stack(xx)
    y = torch.tensor([r['visually_lifted'] for r in rows],dtype=x.dtype)
    groups = sorted({r['trial'] for r in rows})
    fold = torch.tensor([groups.index(r['trial'])%5 for r in rows])
    report = dict(groups=len(groups),fold=fold.tolist(),paired=paired)
    for name in ('fusion','without_wrist'):
        features = x.clone()
        if name=='without_wrist':
            features[:,1152:2304]=0
            features[:,-2]=0
        scores = torch.zeros_like(y)
        for k in range(5):
            mask = fold==k
            scores[mask]=features[mask]@fit(features[~mask],y[~mask])
        masks = {m:torch.tensor([r['material']==m for r in rows]) for m in NAMES}
        masks.update(all=torch.ones_like(y,dtype=torch.bool),dual=torch.tensor(paired),single=~torch.tensor(paired))
        report[name]={key:stats(y[idx],scores[idx]) for key,idx in masks.items()}
        print(name,report[name],flush=True)
        report[name]['scores']=scores.tolist()
    # Evaluate per-material HOG on the same group folds. PET has few
    # positive groups, so keep the shared model as an exploratory signal.
    desc = np.stack(hog)
    specialized = {}
    hybrid = torch.tensor(report['fusion']['scores'],dtype=y.dtype)
    for material in ('paper','vinyl'):
        subset = masks[material].numpy()
        for k in range(5):
            test = subset & (fold.numpy()==k)
            tr = subset & ~test
            if len(set(y.numpy()[tr])) != 2:
                raise ValueError("Insufficient training classes")
            hybrid[test]=torch.from_numpy(desc[test]@fit_hog(desc[tr],y.numpy()[tr]))
        specialized[material]=torch.from_numpy(fit_hog(desc[subset],y.numpy()[subset]))
    report['hybrid']={key:stats(y[idx],hybrid[idx]) for key,idx in masks.items()}
    print('hybrid',report['hybrid'])
    report['hybrid']['scores']=hybrid.tolist()
    torch.save(dict(encoder=net.state_dict(),weights=fit(x,y),specialized=specialized,version=2),output)
    output.with_suffix('.json').write_text(json.dumps(report,indent=2))


def evaluate(path,trial,attempt=1, *, cached=None):
    if cached is None:
        payload=torch.load(path,map_location='cpu',weights_only=True)
        net=encoder(payload['encoder'])
    else:
        payload,net=cached
    events=logs(trial)
    indices=[i for i,e in enumerate(events) if e['event']=='grip']
    if not 1<=attempt<=len(indices):
        raise ValueError('Grip attempt missing')
    start=indices[attempt-1]
    stop=indices[attempt] if attempt<len(indices) else len(events)
    grip=events[start]
    name=grip['material']
    end=next((e for e in events[start+1:stop] if e['event']=='visual_review'
              and e.get('phase')=='lift' and e.get('material')==name),None)
    if end is None:
        raise ValueError('No lift review for this attempt')
    paths=[trial/e['frame'] for e in (grip,end)]
    wrist=[trial/'wrist'/p.name for p in paths]
    camera=load(trial.parent/'plan.json')['camera_override']
    if not all(p.is_file() for p in wrist):
        wrist=None
    x=encode(net,paths,wrist,camera,name)
    score=float(x@payload['weights'])
    chosen=score
    evidence = {}
    check = payload.get('checks',{}).get(name)
    if name in payload['specialized'] or check is not None:
        hog=describe_hog(JawClampedArm(),camera,events,*paths,wrist,final_pose=True)
    if name in payload['specialized']:
        chosen=float(hog @ payload['specialized'][name].numpy())
    if name=='plastic' or not wrist or (chosen>0)!=(score>0) or abs(chosen)<.35:
        verdict='review'
    else:
        verdict='lift' if chosen>0 else 'miss'
    if check is not None:
        features = hog[:-3] if name == 'plastic' else hog
        extra = float(np.r_[features,1.] @ check.numpy())
        evidence['material_check'] = round(extra,5)
        if (extra>0) != (chosen>0) or abs(extra)<.15:
            verdict = 'review'
    if name == 'plastic':
        from pet_motion import motion
        acquisition = next((e for e in reversed(events[:start]) if e['event']=='acquire'), {})
        if acquisition.get('material') == name and acquisition.get('pixel') is not None:
            evidence['overhead_motion'] = motion(cv2.imread(str(paths[0]), 0),
                                                 cv2.imread(str(paths[1]), 0),
                                                 acquisition['pixel'])
    return dict(**evidence,material=name,shared_score=round(score,5),score=round(chosen,5),
                predicted_lift=chosen>0,verdict=verdict,
                wrist_used=bool(wrist),requires_review=True,motion_enabled=False)


def detect(bank,first,second):
    with np.load(bank,allow_pickle=False) as model:
        result=review(first,second,model)
        for name,row in result.items():
            row['destination']=PADS[name]
            if name=='plastic':
                centers=[rim_center(cv2.imread(str(p),0),row['pixel']) for p in (first,second)]
                if not all(centers) or np.linalg.norm(np.subtract(*centers))>3:
                    row['status']='unconfirmed'
                    continue
                row['rim_pixel']=np.mean(centers,axis=0).tolist()
                if row['status']=='candidate':
                    row['pixel']=row['rim_pixel']
            if row['status']!='candidate':
                continue
            row['correction']=correction(model,name,row['pixel'])
    return dict(tracks=result,motion_enabled=False)


if __name__=='__main__':
    torch.set_num_threads(4)
    p=argparse.ArgumentParser(description=__doc__)
    cmd=p.add_mutually_exclusive_group()
    cmd.add_argument('--train',type=Path)
    cmd.add_argument('--scene',nargs=2,type=Path)
    cmd.add_argument('--trial',type=Path)
    p.add_argument('--attempt',type=int,default=1)
    p.add_argument('--models',type=Path,default=ROOT/'models')
    args=p.parse_args()
    net=args.models/'fusion49.pt'
    bank=args.models/'sorter49.npz'
    if args.train:
        args.models.mkdir(parents=True,exist_ok=True)
        train(args.train,net)
    elif args.trial:
        print(json.dumps(evaluate(net,args.trial,args.attempt),indent=2))
    elif args.scene:
        print(json.dumps(detect(bank,*args.scene),indent=2))
    else:
        demo=ROOT/'example'
        print(json.dumps(dict(scene=detect(bank,demo/'first.jpg',demo/'second.jpg'),
                              separate_lift_trial=evaluate(net,demo/'results')),indent=2))
