"""Write a standalone browser replay of simulated sorting episodes without hardware access."""
import argparse
import json
from pathlib import Path
import random

from .sort_sim import episode, NOISE, PADS


def scenes(model, n):
    rng=random.Random(976002)
    NOISE.update(pick_sigma_mm=6,z_sigma_mm=4)
    for _ in range(n):
        seed=rng.getrandbits(64)
        pair=[]
        for k in (1,3):
            count,seconds,fail,events=episode(model,seed,trace=True,field_rules=True,
                                             measurements=k,min_clearance=6)
            pair.append(dict(count=count,seconds=round(seconds,1),fail=fail,
                             events=[e for e in events if e['stage']!='observe']))
        yield pair


def build(root,n=40):
    model=json.loads((root/'policy.json').read_text())
    if model.get('simulation_only') is not True:
        raise ValueError("Requires a simulation policy")
    data=dict(pads=PADS,scenes=list(scenes(model,n)),stats=json.loads((root/'results.json').read_text()))
    template=Path(__file__).with_name('replay.html').read_text()
    (root/'replay.html').write_text(template.replace('/*DATA*/',json.dumps(data,allow_nan=False)))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    build(parser.parse_args().root)
