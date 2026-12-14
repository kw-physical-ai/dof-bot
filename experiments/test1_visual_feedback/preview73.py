"""Observation only. Never write a plan, infer a reachable pose or approve motion."""
from pathlib import Path
import json
import cv2
import numpy as np
from scene_pickups import review, rim_center


def pads(image):
    hsv=cv2.cvtColor(image,cv2.COLOR_BGR2HSV)
    h,s,v=cv2.split(hsv)
    result={}
    for color,band in [('blue',(h>=95)&(h<=135)),('red',(h<=10)|(h>=168)),('green',(h>=35)&(h<=85))]:
        mask=(band & (s>=85) & (v>=(100 if color=="red" else 40))).astype('uint8')
        _,_,stats,centers=cv2.connectedComponentsWithStats(mask)
        choices=[i for i,(_,_,w,b,area) in enumerate(stats) if i and
                 1200<=area<=9500 and 25<=w<=115 and 30<=b<=115 and area>w*b*.55]
        if len(choices)==1:
            result[color]=centers[choices[0]].round().astype(int).tolist()
    return result


def preview(folder,model,pickup_name='sorter49.npz',shift=0):
    folder=Path(folder)
    photos=[folder/name for name in ('first.jpg','second.jpg')]
    images=[cv2.imread(str(f)) for f in photos]
    if any(im is None or im.shape!=(480,640,3) for im in images):
        raise ValueError("Two overhead images required")
    im=images[-1].copy()
    colors=pads(im)
    with np.load(model/pickup_name,allow_pickle=False) as bank:
        # Use the execution search domain for every candidate. Reflected border
        # textures can otherwise become artificial runners-up near the camera edge.
        tracks=review(*photos,bank,excluded=tuple(colors.values()))
        if any(t['status']!='candidate' for t in tracks.values()):
            edge=review(*photos,bank,excluded=tuple(colors.values()),preview=True)
            from scene_pickups import RADII
            for name, t in edge.items():
                x,y=t['pixel']
                if tracks[name]['status']!='candidate' and min(x,y,639-x,479-y)<RADII[name]:
                    tracks[name]=dict(t,status='unconfirmed')
    if not 40 <= tracks['plastic']['pixel'][0] < 600 or not 40 <= tracks['plastic']['pixel'][1] < 440:
        tracks['plastic']['status']='unconfirmed'
        rim=[None,None]
    else:
        rim=[rim_center(cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY),tracks['plastic']['pixel']) for frame in images]
    if any(r is None for r in rim) or np.linalg.norm(np.subtract(*rim))>3:
        tracks['plastic']['status']='unconfirmed'
    else:
        tracks['plastic']['pixel']=np.mean(rim,axis=0).tolist()
    for key,t in tracks.items():
        x,y=np.rint(t['pixel']).astype(int)
        ok=t['status']=='candidate'
        color=(10,140,0) if ok else (0,90,255)
        cv2.drawMarker(im,(x,y),color,cv2.MARKER_CROSS,22,2)
        cv2.putText(im,key+('' if ok else '?'),(max(0,min(x-28,560)),max(y-16,18)),0,.55,color,2)
    cv2.putText(im,'PREVIEW ONLY / NO MOTION',(12,30),0,.6,(0,0,180),2)
    from live_registration import registered_image
    reference=pads(registered_image(cv2.imread(str(model/'registered_board.jpg')),shift))
    delta={k:np.subtract(v,colors[k]).tolist() for k,v in reference.items() if k in colors}
    out=dict(motion_enabled=False,pads=colors,tracks=tracks,
             target_minus_current_px=delta,missing_pads=sorted(set(reference)-set(colors)))
    (folder/'observation.json').write_text(json.dumps(out,indent=2))
    if not cv2.imwrite(str(folder/'preview.jpg'),im):
        raise OSError("Cannot save preview")
    return out


def capture(data,bundle,remote,decode,wrist_count=0,pickup_name='sorter49.npz',shift=0):
    folder=data/'preview73'
    folder.mkdir(exist_ok=True)
    for name in ('first.jpg','second.jpg'):
        raw=remote('rpicam-still -n -t 850 --width 640 --height 480 -o - 2>/dev/null')
        decode(raw)
        (folder/name).write_bytes(raw)
    if wrist_count == 1:
        cmd = ("set -- /dev/v4l/by-id/*Sonix*video-index0; test \"$#\" -eq 1 && "
               "timeout 6 ffmpeg -nostdin -loglevel error -f v4l2 -video_size 640x480 -framerate 15 "
               "-i \"$1\" -ss 0.45 -frames:v 1 -f image2pipe -c:v mjpeg -")
        raw=remote(cmd)
        decode(raw)
        (folder/'wrist.jpg').write_bytes(raw)
    result=preview(folder,bundle/'models',pickup_name,shift)
    print('관찰 전용. 주황색 ?는 미확정 후보입니다.',result,folder/'preview.jpg')
