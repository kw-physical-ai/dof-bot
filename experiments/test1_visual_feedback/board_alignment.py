"""Inspect stopped hardware against the registered board. Never stage a motor plan."""
from argparse import Namespace
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from host_capture import remote_pair
from rule_sort import board_offsets, check_board_offsets, HOME, Stop


def compare(reference, photos, joints):
    if len(photos)!=2 or any(im is None or im.shape!=(480,640,3) for im in [reference,*photos]):
        raise ValueError("Expected 640x480 board reference and two captures")
    if len(joints)!=6 or not all(type(q) is int for q in joints):
        raise ValueError("Invalid joint readback")
    offsets=[board_offsets(reference,photo) for photo in photos]
    errors=[]
    for sample in offsets:
        try:
            check_board_offsets(sample)
        except Stop as error:
            errors.append(str(error))
    if set(offsets[0]) != set(offsets[1]) or any(
            np.linalg.norm(np.subtract(delta,offsets[1][k]))>2 for k,delta in offsets[0].items()):
        errors.append("Landmark estimates unstable")
    home=max(abs(q-v) for q,v in zip(joints,HOME))<=3
    return dict(offsets_px=offsets,joints=joints,home=home,board_matches=not errors,
                concerns=sorted(set(errors)),motion_enabled=False)


def inspect(settings,bundle,output,joints):
    args=Namespace(pi_bundle=settings['RELEASE'],pi_host=settings['PI'],host_key_alias=settings['KEY_ALIAS'])
    ref=cv2.imread(str(bundle/'models/registered_board.jpg'))
    from live_registration import registered_image, session_shift
    ref=registered_image(ref,session_shift())
    if ref is None:
        raise ValueError("Missing registered board")
    with TemporaryDirectory() as scratch:
        first,last,q=remote_pair(args,Path(scratch),joints)
        photos=[cv2.imread(str(path)) for path in (first,last)]
        result=compare(ref,photos,q)
    output.mkdir(parents=True,exist_ok=True)
    panels=[]
    for label,photo in (("REFERENCE",ref),("STOPPED VIEW",photos[-1])):
        view=photo.copy()
        cv2.rectangle(view,(0,0),(639,34),(38,31,20),-1)
        cv2.putText(view,label,(15,24),0,.6,(255,255,255),1,cv2.LINE_AA)
        panels.append(view)
    footer=np.full((74,1280,3),(38,31,20),dtype=np.uint8)
    shifts='    '.join(f"{k} ({x:+.1f}, {y:+.1f})" for k,(x,y) in result['offsets_px'][1].items())
    cv2.putText(footer,'Offset px    '+shifts,(15,26),0,.63,(235,235,235),1,cv2.LINE_AA)
    state="Board matches" if result['board_matches'] else "CHECK BOARD / CAMERA"
    cv2.putText(footer,f"{state}    Home: {result['home']}    No motion",(15,57),0,.64,(112,216,255),1,cv2.LINE_AA)
    if not cv2.imwrite(str(output/'comparison.jpg'),np.vstack([np.hstack(panels),footer])):
        raise OSError("Cannot save board comparison")
    (output/'reading.json').write_text(json.dumps(result,indent=2))
    return result
