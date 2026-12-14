"""Offline Mac training using only archived field data and the frozen local encoder."""
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

from fusion49 import (JawClampedArm, NAMES, describe_hog, load, logs, train, wrist_pair)
from learning.material_heads import fit_centered, fit_checks
from grasp73 import combine, train_bias
import lift_motion


def compare(dataset, model, clips):
    rows = [json.loads(s) for s in (dataset/'grasp-index.jsonl').read_text().splitlines()]
    lookup = {(r['trial'],r['material']): r for r in clips}
    if len(lookup) != len(clips):
        raise ValueError('Ambiguous attempts in motion data')
    arm = JawClampedArm()
    results = {}
    for name in NAMES:
        ids = [i for i,r in enumerate(rows) if r['material']==name]
        y = np.array([1 if rows[i]['visually_lifted'] else -1 for i in ids])
        folds = np.array(model['fold'])[ids]
        features = []
        for i in ids:
            r = rows[i]
            paths = [dataset/r[k]['path'] for k in ('grip_frame','lift_frame')]
            cam = load(dataset/r['camera_calibration']['path'] if r.get('camera_calibration')
                       else dataset/'fallback-camera.json')
            h = describe_hog(arm,cam,logs(paths[0].parent),*paths,wrist_pair(r,dataset),final_pose=True)
            features.append(h[:-3] if name=='plastic' else h)
        x = np.stack(features)
        counts = dict(n=0, positives=0, baseline_fp=0, baseline_fn=0, tp=0, tn=0, fp=0, fn=0,
                      review_positive=0, review_negative=0)
        for j,i in enumerate(ids):
            item = lookup.get((rows[i]['trial'],name))
            if item is None:
                continue
            tr = folds != folds[j]
            pool = [lookup[rows[k]['trial'],name] for k in np.array(ids)[tr]
                    if (rows[k]['trial'],name) in lookup]
            if any(r['trial']==item['trial'] for r in pool):
                raise ValueError('Trial leakage')
            baseline = model['hybrid']['scores'][i]
            h = baseline if name=='paper' else np.r_[x[j],1.]@fit_centered(x[tr],y[tr])
            flow = lift_motion.score(lift_motion.fit(pool),item)
            verdict = combine(name,h,flow,item['tracks'])
            pos = bool(y[j]>0)
            counts['n']+=1
            counts['positives']+=int(pos)
            counts['baseline_fp']+=int(not pos and baseline>0)
            counts['baseline_fn']+=int(pos and baseline<=0)
            key = {('review',True):'review_positive', ('review',False):'review_negative',
                   ('lift',True):'tp',('lift',False):'fp',('miss',True):'fn',('miss',False):'tn'}
            counts[key[verdict,pos]]+=1
        results[name]=counts
    return results


def build(data, dest):
    src = Path(__file__).resolve().parent
    base = data/'research/build/DOFBOT-66'
    ds = data/'dataset72'
    models = dest/'models'
    models.mkdir()
    for name in ('runtime','learning'):
        shutil.copytree(base/name if name=='runtime' else src/name,dest/name,ignore=shutil.ignore_patterns('__pycache__'))
    for name in ('fusion49.py','pet_motion.py','field_model.py','scene_pickups.py'):
        shutil.copyfile(src/name,dest/name)
    (dest/'.venv').symlink_to((base/'.venv').resolve(),target_is_directory=True)
    shutil.copyfile(data/'return68/home.jpg',models/'registered_board.jpg')
    shutil.copyfile(data/'return68/candidate72.npz',models/'sorter49.npz')
    scene = models/'reference_scene'
    scene.mkdir()
    source = data.parent/'trials/host-20261214-100457-43495'
    for name in ('first.jpg','before.jpg'):
        shutil.copyfile(source/name,scene/name)
    (scene/'start.json').write_text(json.dumps(load(source/'plan.json')['start_joints']))
    w = models/'fusion49.pt'
    torch.set_num_threads(3)
    state = torch.load(base/'models/fusion49.pt',map_location='cpu',weights_only=True)
    train(ds,w,encoder_state=state['encoder'])
    fit_checks(ds,w,models)
    clips = lift_motion.extract(data,ds)
    (models/'motion.json').write_text(json.dumps(lift_motion.validate(clips),indent=2))
    bias = train_bias(data)
    (models/'bias.json').write_text(json.dumps(bias))
    result = compare(ds,load(w.with_suffix('.json')),clips)
    report = dict(version=73, evaluation='5 folds grouped by trial, dual camera clips only',
                  dual=result, bias={k:v for k,v in bias.items() if k!='trials'},
                  approach_trials=len(bias['trials']))
    (models/'evaluation.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))


if __name__ == '__main__':
    data = Path(os.environ['DATA'])
    dest = Path(sys.argv[1])
    if dest.exists():
        sys.exit('Choose a new model directory. Existing versions are preserved.')
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp)/'model'
        stage.mkdir()
        build(data,stage)
        stage.rename(dest)
