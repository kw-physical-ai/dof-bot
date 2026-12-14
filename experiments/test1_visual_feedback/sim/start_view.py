"""Screen folded observation poses in the calibrated overhead view. No motor I/O."""
import argparse
import json
from pathlib import Path
from itertools import product

import cv2
import numpy as np

from .camera_layout import JawClampedArm, links, project
from .pet_contact_sweep import views


def occupancy(arm, camera, pose):
    mask = np.zeros((480,640),np.uint8)
    for _, mesh in links(arm,pose):
        pixels = project(mesh,camera)[1].astype(np.int32)
        cv2.fillConvexPoly(mask,cv2.convexHull(pixels),1)
    return mask


def observed(gray, board):
    # A proxy for the black fingers only, restricted to bottom-edge components.
    count, labels, stats, _ = cv2.connectedComponentsWithStats((gray<75).astype('uint8'))
    select = [i for i in range(1,count) if stats[i,1]>320 and
              stats[i,1]+stats[i,3]==480 and stats[i,4]>200]
    return np.isin(labels,select) & (board>0)


def sweep(plan):
    arm = JawClampedArm()
    camera = views(plan['camera_override'])[0]
    board = np.zeros((480,640),np.uint8)
    cv2.fillPoly(board,[np.int32(plan['workspace_polygon_px'])],1)
    rows = []
    for yaw,shoulder in product([48,90,99,110,120,130,140,150],[150,144,139,134]):
        mask = occupancy(arm,camera,[yaw,shoulder,0,0,90,30])
        rows.append(dict(yaw=yaw,shoulder=shoulder,hidden_px=int((board & mask).sum()),
                         in_frame_px=int(mask.sum())))
    return board,rows


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('plan',type=Path)
    parser.add_argument('--replay',type=Path,nargs=2,metavar=('HOME','SIDE'))
    args=parser.parse_args()
    board,rows=sweep(json.loads(args.plan.read_text()))
    report=dict(workspace_px=int(board.sum()),simulation=rows)
    if args.replay:
        photos=[cv2.imread(str(f)) for f in args.replay]
        if any(im is None or im.shape!=(480,640,3) for im in photos):
            raise ValueError("Expected two overhead photos")
        from rule_sort import board_offsets,check_board_offsets
        check_board_offsets(board_offsets(*photos))
        a,b=[observed(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY),board) for im in photos]
        report['dark_pixels']=dict(home=int(a.sum()),side=int(b.sum()),both=int((a&b).sum()))
    print(json.dumps(report,indent=2))
