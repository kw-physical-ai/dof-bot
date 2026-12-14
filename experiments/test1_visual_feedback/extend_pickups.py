"""Extend a local pickup bank from a visually labelled overhead image."""
from pathlib import Path
import argparse
import numpy as np
import json
from scene_pickups import train, features


def extend(original, labelled, output):
    extra=train([labelled])
    with np.load(original,allow_pickle=False) as old:
        arrays={k:old[k] for k in old.files}
    arrays['vinyl']=np.concatenate([arrays['vinyl'],extra['vinyl']])
    arrays['paper_detail']=np.concatenate([arrays.get('paper_detail',extra['paper'][:0]),extra['paper']])
    labels=json.loads((labelled/'plan.json').read_text())['objects']
    # Avoid adding the green pad as part of a rim template near the border.
    px,py=labels['plastic']
    if min(px,py,639-px,479-py)>=60:
        arrays['plastic_detail']=np.concatenate([arrays.get('plastic_detail',extra['plastic'][:0]),extra['plastic']])
    x,y=[int(v/2) for v in labels['vinyl']]
    patch=features(labelled/'before.jpg')[y-32:y+33,x-32:x+33,0]
    if patch.shape!=(65,65):
        raise ValueError('Clipped knot')
    detail=patch[None,:,:]
    arrays['vinyl_detail']=np.concatenate([arrays.get('vinyl_detail',detail[:0]),detail])
    with output.open('xb') as file:
        np.savez_compressed(file,**arrays)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('original','labelled','output'):
        parser.add_argument(key,type=Path)
    args=parser.parse_args()
    extend(args.original,args.labelled,args.output)
