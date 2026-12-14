"""Add rotations of a reviewed knot to a copy of a Mac pickup bank."""
import argparse
from pathlib import Path

import cv2
import numpy as np

from scene_pickups import features, knot_texture, RADII


def extend(bank, image, pixel):
    radius = RADII['vinyl']//2
    center = np.array(pixel,dtype=float)/2
    scene = knot_texture(features(image)[:,:,0])
    if not np.isfinite(center).all() or np.any(np.minimum(center,np.array(scene.shape[::-1])-1-center) < radius*2**.5):
        raise ValueError('Rotated knot patch would extend beyond the camera view')
    templates = []
    for angle in range(0,360,15):
        transform = cv2.getRotationMatrix2D(tuple(center),angle,1)
        transform[:,2] += radius-center
        templates.append(cv2.warpAffine(scene,transform,(2*radius+1,)*2))
    return dict(bank,vinyl=np.concatenate([bank['vinyl'],templates]))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('bank',type=Path)
    p.add_argument('image',type=Path)
    p.add_argument('pixel',nargs=2,type=float)
    p.add_argument('output',type=Path)
    args = p.parse_args()
    with np.load(args.bank,allow_pickle=False) as bank:
        result = extend(bank,args.image,args.pixel)
    with args.output.open('xb') as stream:
        np.savez_compressed(stream,**result)
