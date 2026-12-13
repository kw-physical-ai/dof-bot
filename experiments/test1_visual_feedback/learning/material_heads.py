"""Fit additional material-specific lift checks from reviewed dual-camera descriptors."""
from pathlib import Path
import argparse
import json
import numpy as np
import torch

from fusion49 import JawClampedArm, describe_hog, load, logs, stats, wrist_pair
from scene_pickups import train


def fit_centered(x, y):
    if len(np.unique(y)) != 2:
        raise ValueError("Both outcomes required in each training split")
    mu = x.mean(0)
    z = x - mu
    w = z.T @ np.linalg.solve(z @ z.T + .25*np.eye(len(z)), y-y.mean())
    return np.r_[w, -mu@w]


def fit_checks(dataset, model, dest):
    rows = [json.loads(line) for line in (dataset/'grasp-index.jsonl').read_text().splitlines()]
    desc = []
    arm = JawClampedArm()
    for row in rows:
        paths = [dataset/row[k]['path'] for k in ('grip_frame','lift_frame')]
        cam = load(dataset/row['camera_calibration']['path'] if row.get('camera_calibration')
                   else dataset/'fallback-camera.json')
        desc.append(describe_hog(arm,cam,logs(paths[0].parent),*paths,
                                 wrist_pair(row,dataset),final_pose=True))
    x = np.stack(desc)
    materials = np.array([r['material'] for r in rows])
    group = np.unique([r['trial'] for r in rows],return_inverse=True)[1]
    y = np.array([r['visually_lifted'] for r in rows],int)*2-1
    payload = torch.load(model,map_location="cpu",weights_only=True)
    payload['checks'] = {}
    report = {}
    for name in ('vinyl','plastic'):
        subset = materials == name
        # PET jaw resistance can come from lip contact with no lift.
        features = x[:,:-3] if name == 'plastic' else x
        design = np.c_[features,np.ones(len(x))]
        report[name] = {}
        for key,fold in [('five',group%5),('leave_trial_out',group)]:
            scores = np.zeros(len(x))
            for k in np.unique(fold[subset]):
                test, tr = subset & (fold==k), subset & (fold!=k)
                scores[test] = design[test] @ fit_centered(features[tr],y[tr])
            report[name][key] = stats(torch.tensor(y[subset]>0),torch.tensor(scores[subset]))
        payload['checks'][name] = torch.from_numpy(fit_centered(features[subset],y[subset]))
    dest.mkdir(parents=True,exist_ok=True)
    torch.save(payload, dest/'fusion49.pt')
    (dest/'checks.json').write_text(json.dumps(report,indent=2))
    print(report)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('dataset','model','bank','reviewed_scene','dest'):
        p.add_argument(key,type=Path)
    args = p.parse_args()
    fit_checks(args.dataset,args.model,args.dest)
    with np.load(args.bank,allow_pickle=False) as data:
        bank = dict(data)
    for name,templates in train([args.reviewed_scene]).items():
        bank[name] = np.concatenate([bank[name],templates])
    np.savez_compressed(args.dest/'sorter49.npz',**bank)
