"""Measure two separate jaw patches in an open/partial-close pair from this pickup."""
import math
from pathlib import Path

import cv2
import numpy as np

from approach_geometry import geometry
from sim.camera_layout import links
from test1_auto import project


def centers(cam,q):
    fingers=dict(links(geometry(),q))
    return np.array([project(fingers[name].mean(axis=0),cam)
                     for name in ('Rlink2_Link','Llink2_Link')])


def pulse_bias(segment):
    """Compare the second bias with the correction applied before that measurement."""
    pulses=[(i,r) for i,r in enumerate(segment) if r['event']=='fingers']
    if not pulses:
        return None
    i,pulse=pulses[-1]
    bias=np.asarray(pulse['correction_mm'],float)
    if bias.shape!=(2,) or not np.isfinite(bias).all():
        return None
    updates=[(k,r) for k,r in enumerate(segment) if r['event']=='hover_correction']
    if not updates:
        return bias if np.linalg.norm(bias)<=4 else None
    k,update=updates[-1]
    if len(pulses)!=2 or not pulses[0][0]<k<i or len(updates)!=1:
        return None
    applied=np.asarray(update['offset_mm'],float)
    if (not np.array_equal(applied,pulses[0][1]['correction_mm'])
            or max(np.linalg.norm(applied),np.linalg.norm(bias))>10
            or np.linalg.norm(bias-applied)>4):
        return None
    return bias


def track(folder, segment, camera, ref, current, alignment):
    """Local image evidence only. Never sends a servo correction or changes the camera fit."""
    ac,e=segment[0],segment[-1]
    if (ac['material'] not in ('paper','vinyl') or e['phase'] not in ('descent','preclose')
            or not 35<=e['measured'][5]<=42 or alignment.get('lateral_mm',math.inf)>8
            or math.dist(alignment['target_px'],ac['pixel'])>3):
        return None
    pulse=next((r for r in reversed(segment) if r['event']=='fingers'),None)
    bias=pulse_bias(segment)
    if not pulse or bias is None:
        return None
    q=pulse.get('measured')
    if not q:
        return None
    now=e['measured']
    if abs(q[0]-now[0])>2 or abs(q[4]-now[4])>3 or abs(q[5]-now[5])>2:
        return None
    xyz=geometry().measure(q)['gripping_point_mm']
    if math.dist(xyz[:2]+bias,alignment['target_mm'][:2])>6:
        return None
    names=pulse['frames']
    if len(names)!=2 or any(Path(n).name!=n for n in names):
        return None
    opened,closed=[cv2.imread(str(folder/n),0) for n in names]
    if any(im is None or im.shape!=ref.shape for im in (opened,closed)):
        return None
    # A finger must appear against the original background and move out of
    # the patch when the jaws approach one another. Stationary shadows do not count.
    moved=((opened<85)&(closed.astype(float)-opened>45)&(ref.astype(float)-opened>45))
    moved=cv2.morphologyEx(moved.astype('uint8'),cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
    initial=centers(camera,q)
    predicted=centers(camera,now)
    result=[]
    for start,goal in zip(initial,predicted):
        yy,xx=np.nonzero(moved)
        use=(xx-start[0])**2+(yy-start[1])**2<=24**2
        if use.sum()<60:
            return None
        x,y=np.rint([np.median(xx[use]),np.median(yy[use])]).astype(int)
        u,v=np.rint([x,y]+(goal-start)).astype(int)
        if min(x,y,639-x,479-y)<15 or min(u,v,639-u,479-v)<26:
            return None
        patch=opened[y-15:y+16,x-15:x+16]
        scene=current[v-26:v+27,u-26:u+27]
        scores=cv2.matchTemplate(scene,patch,cv2.TM_CCOEFF_NORMED)
        _,score,_,(i,j)=cv2.minMaxLoc(scores)
        scores[max(j-4,0):j+5,max(i-4,0):i+5]=-1
        delta=np.array([i-11,j-11])
        obs=np.array([u,v])+delta
        if score<.8 or score-scores.max()<.06 or current[obs[1],obs[0]]>=85:
            return None
        if np.linalg.norm(delta)>7:
            # A change of wrist pitch moves the visible patch relative to the link centre.
            # Require a second scale and a unique reverse match for a vinyl observation.
            if (ac['material']!='vinyl' or e['phase']!='descent' or score<.92
                    or np.linalg.norm(delta)>13 or alignment['lateral_mm']>4
                    or min(x,y,639-x,479-y)<22 or i in (0,22) or j in (0,22)):
                return None
            ox,oy=obs
            for texture,area,expected in (
                (opened[y-11:y+12,x-11:x+12],current[v-22:v+23,u-22:u+23],delta),
                (current[oy-11:oy+12,ox-11:ox+12],opened[y-22:y+23,x-22:x+23],(0,0))):
                votes=cv2.matchTemplate(area,texture,cv2.TM_CCOEFF_NORMED)
                _,peak,_,(a,b)=cv2.minMaxLoc(votes)
                votes[max(b-4,0):b+5,max(a-4,0):a+5]=-1
                if peak<.9 or peak-votes.max()<.06 or math.dist((a-11,b-11),expected)>2:
                    return None
        result.append(dict(xy=obs.tolist(),delta=delta.tolist(),score=round(score,3)))
    if math.dist(result[0]['delta'],result[1]['delta'])>5:
        return None
    spread=np.subtract(result[0]['xy'],result[1]['xy'])
    if np.linalg.norm(spread-(predicted[0]-predicted[1]))>15:
        return None
    return result


def follow_to_close(folder, segment, camera, current, alignment):
    """Follow two previously measured jaw patches into the last stationary frame."""
    ac,e=segment[0],segment[-1]
    if (e.get('phase')!='preclose' or ac['material'] not in ('paper','vinyl')
            or e['material']!=ac['material'] or alignment.get('lateral_mm',math.inf)>4
            or e.get('full_close_gap_mm',0)<6 or not 35<=e['measured'][5]<=42):
        return None
    decisions=[(i,r) for i,r in enumerate(segment) if r['event']=='visual_decision' and r['phase']=='descent']
    if not decisions:
        return None
    i,decision=decisions[-1]
    tips=decision.get('local_tips')
    if decision.get('action')!='proceed' or not tips or len(tips)!=2:
        return None
    prior=next(r for r in reversed(segment[:i]) if r['event']=='visual_review')
    if (prior['frame']!=decision['frame'] or prior['material']!=ac['material']
            or prior['phase']!='descent' or Path(prior['frame']).name!=prior['frame']
            or any(r['event'] in ('contact','grip','acquire','fingers') for r in segment[i+1:])):
        return None
    q,now=prior['measured'],e['measured']
    if (max(abs(q[j]-now[j]) for j in (0,4,5))>2 or
            max(abs(a-b) for a,b in zip(prior['proposed'][:5],now[:5]))>3):
        return None
    old=cv2.imread(str(folder/prior['frame']),0)
    if old is None or old.shape!=current.shape:
        return None
    src,dst=centers(camera,q),centers(camera,now)
    result=[]
    for start,goal,tip in zip(src,dst,tips):
        x,y=tip['xy']
        u,v=np.rint([x,y]+(goal-start)).astype(int)
        if min(x,y,639-x,479-y)<11 or min(u,v,639-u,479-v)<22:
            return None
        offsets=[]
        for radius in (9,11):
            pad=radius+11
            patch=old[y-radius:y+radius+1,x-radius:x+radius+1]
            scene=current[v-pad:v+pad+1,u-pad:u+pad+1]
            scores=cv2.matchTemplate(scene,patch,cv2.TM_CCOEFF_NORMED)
            _,score,_,(j,k)=cv2.minMaxLoc(scores)
            scores[max(k-4,0):k+5,max(j-4,0):j+5]=-1
            delta=np.array([j-11,k-11])
            obs=np.array([u,v])+delta
            if (score<.8 or score-scores.max()<.06 or np.linalg.norm(delta)>7
                    or current[obs[1],obs[0]]>=85):
                return None
            offsets.append(delta)
        if math.dist(*offsets)>2:
            return None
        result.append(dict(xy=obs.tolist(),delta=delta.tolist(),score=round(score,3)))
    if math.dist(result[0]['delta'],result[1]['delta'])>5:
        return None
    # Compare the axis of closure at finger height, not the apparent width on the board.
    observed=np.array([t['xy'] for t in result])
    spread=observed[0]-observed[1]
    if np.linalg.norm(spread-(dst[0]-dst[1]))>15 or np.linalg.norm(spread)<35:
        return None
    center=np.asarray(alignment['grip_px'])
    side=(observed-center) @ (spread/np.linalg.norm(spread))
    if side[0]<15 or side[1]>-15:
        return None
    return result


def descent_interval(segment):
    start=next((r for r in reversed(segment) if r['event']=='visual_decision'
                and r.get('phase')=='descent' and r.get('action')=='proceed'),None)
    if not start or not start.get('local_tips'):
        return None
    lo,hi=start['camera_frame'],segment[-1]['overhead_image_index']
    if 0<lo<hi<=lo+300:
        return lo,hi


def follow_clip(folder, segment, camera, current, alignment):
    """Use the actual intervening frames for verified paper and vinyl descents."""
    from lift_motion import read_clip
    interval=descent_interval(segment)
    if not interval or segment[0]['material'] not in ('paper','vinyl'):
        return None
    lateral=alignment.get('lateral_mm',math.inf)
    if not math.isfinite(lateral) or lateral>8:
        return None
    if lateral>6:
        # Compare the measured grip with the planned radial trim as well as the raw pickup.
        planned=next((r['target_xyz'][:2] for r in reversed(segment) if r['event']=='grasp_height'),None)
        if segment[0]['material']!='paper' or not planned:
            return None
        target=np.asarray(alignment['target_mm'][:2])
        radial=target/max(1.,np.linalg.norm(target))
        if (math.dist(planned,target+5*radial)>1.5
                or math.dist(planned,alignment['grip_mm'][:2])>6):
            return None
    e=segment[-1]
    midway=e['phase']=='descent' and e.get('midway') and e['material']=='paper'
    if not 35<=e['measured'][5]<=42 or e['material']!=segment[0]['material']:
        return None
    if not midway and (e['phase']!='preclose' or e.get('full_close_gap_mm',0)<6):
        return None
    i=max(i for i,r in enumerate(segment) if r['event']=='visual_decision' and r.get('phase')=='descent')
    start=segment[i]
    prior=next(r for r in reversed(segment[:i]) if r['event']=='visual_review')
    goal=prior['proposed']
    if midway:
        route=next(r['waypoints'] for r in reversed(segment[i+1:]) if r['event']=='vertical_route')
        if len(route)<4 or route[-1]!=goal or e['proposed']!=goal:
            return None
        goal=route[len(route)//2-1]
    if (start['frame']!=prior['frame'] or start.get('action')!='proceed' or
            any(r['event'] in ('contact','grip','acquire','fingers') for r in segment[i+1:])
            or max(abs(a-b) for a,b in zip(goal[:5],e['measured'][:5]))>3):
        return None
    root=folder/'descent'/e['frame']
    if not root.is_dir():
        return None
    prev=cv2.imread(str(folder/prior['frame']),0)
    tips=np.float32([t['xy'] for t in start['local_tips']])
    if prev is None or tips.shape!=(2,2):
        return None
    initial=tips.copy()
    count=0
    for frame in read_clip(root,*interval):
        # A highlight may obscure one sample. Require a majority on each jaw
        # to agree on the same movement in both directions.
        grid=np.float32([(x,y) for x in (-4,0,4) for y in (-4,0,4)])
        points=(tips[:,None,:]+grid).reshape(-1,2)
        steps=None
        for size in (21,15,27,35,43,11):
            opts=dict(winSize=(size,size),maxLevel=2)
            nxt,ok,err=cv2.calcOpticalFlowPyrLK(prev,frame,points,None,**opts)
            if not np.isfinite(nxt).all():
                return None
            back,rev,_=cv2.calcOpticalFlowPyrLK(frame,prev,nxt,None,**opts)
            good=(ok & rev).ravel().astype(bool) & (err.ravel()<16)
            good &= np.linalg.norm(points-back,axis=1)<1.5
            moves=(nxt-points).reshape(2,9,2)
            candidates=[]
            for index,use in enumerate(good.reshape(2,9)):
                if use.sum()<5:
                    break
                step=np.median(moves[index,use],axis=0)
                if np.linalg.norm(step)>10 or (np.linalg.norm(moves[index,use]-step,axis=1)<1.5).sum()<5:
                    break
                candidates.append(step)
            if len(candidates)==2:
                steps=np.asarray(candidates)
                break
        if steps is None:
            return None
        tips+=steps
        if np.any(tips<16) or np.any(tips>np.array([623,463])):
            return None
        prev=frame
        count+=1
    if count<4 or count!=interval[1]-interval[0]+1 or cv2.absdiff(prev,current).mean()>2:
        return None
    dst=centers(camera,e['measured'])
    src=centers(camera,prior['measured'])
    actual=tips-initial
    expected=dst-src
    spread=tips[0]-tips[1]
    # Optical flow follows a patch fixed on each finger, not necessarily the link centre.
    residual=np.linalg.norm(actual-expected,axis=1)
    anchored=(np.max(np.linalg.norm(initial-src,axis=1))<=12 and np.max(residual)<=7
              and alignment['lateral_mm']<=4 and count>=20)
    if (np.linalg.norm(spread)<35 or (not anchored and np.linalg.norm(spread-(dst[0]-dst[1]))>15)
            or (not anchored and np.linalg.norm(actual[0]-actual[1]-(expected[0]-expected[1]))>10)
            or np.any(np.sum(actual*expected,axis=1)<=0)
            or np.any(np.linalg.norm(actual-expected,axis=1)>20)):
        return None
    side=(tips-np.array(alignment['grip_px']))@(spread/np.linalg.norm(spread))
    if side[0]<15 or side[1]>-15:
        return None
    for x,y in np.rint(tips).astype(int):
        if current[y,x]>=85 or (current[y-5:y+6,x-5:x+6]<85).sum()<45:
            return None
    return dict(frames=count,xy=tips.round(1).tolist())
