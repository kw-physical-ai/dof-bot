"""Apply a fixed session calibration, never align to a changing scene."""
from copy import deepcopy
import os
import cv2
import numpy as np


def session_shift():
    x=int(os.environ.get('SORT3_REFERENCE_X','0'))
    if abs(x)>3:
        raise ValueError("Session calibration exceeds 3 px")
    return x


def registered_image(image, x):
    if not x or image is None:
        return image
    return cv2.warpAffine(image,np.float32([[1,0,x],[0,1,0]]),(640,480),
                          flags=cv2.INTER_NEAREST,borderMode=cv2.BORDER_REPLICATE)


def registered_scene(base,x):
    if not x:
        return base
    scene=deepcopy(base)
    scene['camera_override']['camera_matrix'][0][2]+=x
    for pt in scene['known_pad_pixels'].values():
        pt[0]+=x
    for pt in scene.get('workspace_polygon_px',[]):
        pt[0]+=x
    return scene
