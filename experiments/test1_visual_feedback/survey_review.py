"""Compare detections from two settled arm poses without issuing motor commands."""
import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np

from rule_sort import board_offsets, check_board_offsets
from scene_pickups import review, rim_center
from sim.start_view import observed


def consensus(a,b):
    if any(item['status']!='candidate' for item in (a,b)):
        return None
    if math.dist(a['pixel'],b['pixel'])>5:
        return None
    return np.mean([a['pixel'],b['pixel']],axis=0).tolist()


def compare(root,bank):
    plan=json.loads((root/'plan.json').read_text())
    board=np.zeros((480,640),np.uint8)
    cv2.fillPoly(board,[np.int32(plan['workspace_polygon_px'])],1)
    hits=[]
    masks=[]
    reference=cv2.imread(str(root/'second.jpg'))
    for pose in ('center','side'):
        files=[next((root/'results').glob(f'???_{pose}_{i}.jpg')) for i in ('first','second')]
        images=[cv2.imread(str(f)) for f in files]
        for im in images:
            check_board_offsets(board_offsets(reference,im))
        masks.append(observed(cv2.cvtColor(images[-1],cv2.COLOR_BGR2GRAY),board))
        result=review(*files,bank,excluded=list(plan['known_pad_pixels'].values()))
        pet=result['plastic']
        if pet['status']=='candidate':
            rims=[rim_center(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY),pet['pixel']) for im in images]
            if None in rims or math.dist(*rims)>3:
                pet['status']='unconfirmed'
            else:
                pet['pixel']=np.mean(rims,axis=0).tolist()
        hits.append(result)
    return dict(dark_pixels=[int(m.sum()) for m in masks],common=int((masks[0]&masks[1]).sum()),
                agreement={k:consensus(hits[0][k],hits[1][k]) for k in hits[0]},
                observations=hits,motion_enabled=False)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('bank',type=Path)
    args=p.parse_args()
    with np.load(args.bank,allow_pickle=False) as bank:
        print(json.dumps(compare(args.root,bank),indent=2))
