"""Reproducible sensitivity experiment. Synthetic actions are never sent to a Pi."""
import argparse
from collections import Counter
import json
import random
from pathlib import Path
from .sort_sim import NOISE, train, episode, ACTIONS


def evaluate(model, seeds, measurements, fixed_order=False):
    outcomes=Counter()
    complete=[]
    for seed in seeds:
        count, _, faults, _ = episode(model,seed,field_rules=True,on_complete=complete.append,
                                      measurements=measurements,min_clearance=6.,fixed_order=fixed_order)
        outcomes['three']+=int(count==3)
        outcomes['floor_veto']+=int(bool(faults['floor_margin']))
        outcomes['outside']+=int(bool(faults['outside_workspace']))
    return dict(episodes=len(seeds),**outcomes,within_sim_180=sum(t<=180 for t in complete))


def run(dest,n,tests,fixed_order=False):
    dest.mkdir(exist_ok=True,parents=True)
    rng=random.Random(496721)
    model=train(0,496721)
    profiles=((3,2),(6,4),(12,6))
    for _ in range(n):
        NOISE['pick_sigma_mm'],NOISE['z_sigma_mm']=rng.choice(profiles)
        episode(model,rng.getrandbits(64),training=True,field_rules=True,min_clearance=6.,fixed_order=fixed_order)
    model.update(episodes=n,noise=profiles,min_clearance_mm=6,simulation_only=True)
    (dest/'policy.json').write_text(json.dumps(model,indent=2))
    results=dict(train=n, test_per_setting=tests,
                 policy={k:ACTIONS[max(range(len(q)),key=q.__getitem__)] for k,q in model['values'].items()})
    for i,(xy,z) in enumerate(profiles):
        NOISE.update(pick_sigma_mm=xy,z_sigma_mm=z)
        test_rng=random.Random(976001+i)
        seeds=[test_rng.getrandbits(64) for _ in range(tests)]
        results[str(xy)]={str(k):evaluate(model,seeds,k,fixed_order) for k in (1,3)}
        print(xy,results[str(xy)],flush=True)
    (dest/'results.json').write_text(json.dumps(results,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest",type=Path)
    p.add_argument("--train",type=int,default=12000)
    p.add_argument("--test",type=int,default=2000)
    p.add_argument("--fixed-order",action="store_true",help="Require paper, vinyl, PET in sequence")
    args=p.parse_args()
    if min(args.train,args.test)<1:
        p.error("Positive training and test sizes required")
    run(args.dest,args.train,args.test,args.fixed_order)
