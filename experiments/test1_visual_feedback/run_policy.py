"""Evidence for one operator-started cycle. No servo or network access."""
import math
import json
import cv2
import numpy as np
from approach_view import match


def flanks(gray, pixel):
    """Look for two opposed groups of dark pixels on the target perimeter."""
    x,y = map(round,pixel)
    if not 44<=x<596 or not 44<=y<436:
        return False
    patch = gray[y-44:y+45,x-44:x+45]
    yy,xx = np.nonzero(patch<70)
    z = np.c_[xx-44,yy-44]
    radii = np.linalg.norm(z,axis=1)
    band = z[(radii>=20)&(radii<=44)]
    if len(band)<60 or (patch[37:52,37:52]<70).mean()>.18:
        return False
    for angle in np.arange(0,np.pi,np.pi/36):
        axis = np.array([np.cos(angle),np.sin(angle)])
        along = band@axis
        near = np.abs(band@np.array([-axis[1],axis[0]]))<=9
        if min((near & (along>0)).sum(),(near & (along<0)).sum())>=30:
            return True
    return False


def exterior_neck(ref, image, pixel, tips):
    """Require two observed, opposed finger patches outside a stationary rim."""
    from scene_pickups import rim_center
    if len(tips)!=2 or any(not t['ok'] or t.get('observed_px') is None or
                           t.get('shift_px') is None or math.hypot(*t['shift_px'])>4 for t in tips):
        return False
    before, now = rim_center(ref,pixel), rim_center(image,pixel)
    if before is None or now is None or math.dist(before,now)>3 or math.dist(now,pixel)>3:
        return False
    offsets=np.array([t['observed_px'] for t in tips],float)-now
    radii=np.linalg.norm(offsets,axis=1)
    if not np.all((radii>=20)&(radii<=44)) or abs(radii[0]-radii[1])>6:
        return False
    unit=offsets/radii[:,None]
    return bool(unit[0]@unit[1] <= -.9 and flanks(image,now))


def empty_after_miss(folder, e, gray):
    import time
    log=max(folder.parents[1].glob('host-*/results/log.jsonl'),key=lambda f:f.stat().st_mtime,default=None)
    if not log or time.time()-log.stat().st_mtime>900:
        return False
    rows=[json.loads(line) for line in log.read_text().splitlines()]
    last=lambda name:next(r for r in reversed(rows) if r['event']==name)
    grip,move=last('grip'),last('moved')
    pred=json.loads((log.parent/'predictions.jsonl').read_text().splitlines()[-1])
    if not (rows[-1]['event']=='stopped' and rows[-1]['reason']==grip['material']+': stopped at lift review'
            and move['tag']==grip['material']+'_lift' and last('feedback')['measured']==move['measured']
            and max(abs(a-b) for a,b in zip(e['measured'],move['measured']))<=2
            and grip['resisted'] is False and grip['commanded']==175 and grip['measured'][5]>=173
            and pred['frame']==last('grasp_verdict')['frame'] and pred['wrist_used']
            and pred['verdict']=='miss' and pred['shared_score']<0 and pred['score']<0
            and grip.get('resisted_on_first_contact') is False):
        return False
    if pred['flow_tracks']<8:
        if (grip['material']!='paper' or pred['shared_score']>-.4 or pred['score']>-.4
                or move['measured'][5]<173 or move['fk_gap_mm']<55):
            return False
        closed=gray(log.parent/'wrist'/grip['frame'])
        raised=gray(log.parent/'wrist'/pred['frame'])
        # A retained textured fold should stay close to its position in the wrist image.
        scores=[]
        for y in range(210,411,60):
            for x in range(120,581,60):
                patch=closed[y-35:y+35,x-35:x+35]
                if patch.std()>=12:
                    scores.append(cv2.matchTemplate(raised[y-45:y+45,x-45:x+45],patch,cv2.TM_CCOEFF_NORMED).max())
        if len(scores)<8 or max(scores)>.70 or np.median(scores)>.35:
            return False
    elif pred['flow_score']>-.15:
        return False
    for camera in ('','wrist'):
        a=gray(log.parent/camera/pred['frame'])
        b=gray(folder/camera/e['frame'])
        if cv2.matchTemplate(a,b,cv2.TM_CCOEFF_NORMED)[0,0]<.90:
            return False
    return True


def jaw_center(camera, event, alignment, tips, segment, decision):
    from local_jaws import centers
    from test1_metric_plan import camera_point
    from test1_auto import project
    q=event["measured"]
    if not 35<=q[5]<=42 or event.get("full_close_gap_mm",0)<6:
        return None
    seen=np.asarray(tips,float)
    expected=centers(camera,q)
    if seen.shape!=(2,2) or not np.isfinite(seen).all():
        return None
    # Carry the observed midpoint residual onto the calibrated closing point.
    residual=seen.mean(axis=0)-expected.mean(axis=0)
    z=alignment["grip_mm"][2]
    src=np.asarray(alignment["grip_px"])+residual
    dst=project([*alignment["target_mm"][:2],z],camera)
    delta=camera_point(dst,z,camera)[:2]-camera_point(src,z,camera)[:2]
    distance=float(np.linalg.norm(delta))
    if not math.isfinite(distance) or distance>12:
        return None
    decision["center_error_mm"]=round(distance,2)
    if distance<=4:
        return decision
    if any(r["event"]=="visual_target" for r in segment):
        return None
    return dict(action="adjust",reason="jaw center offset",center_error_mm=round(distance,2),
                fingers=src.tolist(),pickup=np.asarray(dst).tolist())


def assess(events,folder,plan,prediction):
    e = events[-1]
    phase, name = e['phase'], e.get('material')
    if e.get('return_only') or e.get('retreat_requested'):
        return None
    def gray(file):
        image = cv2.imread(str(file),0)
        if image is None or image.shape!=(480,640) or image.std()<5:
            raise ValueError('Camera unavailable')
        return image
    image = gray(folder/e['frame'])
    gray(folder/'wrist'/e['frame'])
    def passed(reason,**fields):
        return dict(action='proceed', reason='One cycle: '+reason, **fields)
    if phase=="demo":
        if (plan.get("sort3_model")=="57" and name in plan["routes"][0]["order"]
                and (27<=e["measured"][5]<=42 or e.get("missed") and 173<=e["measured"][5]<=177)
                and e["material"] in plan["objects"]):
            return passed("empty demonstration only")
        return None
    if phase=='home':
        if (plan['routes'][0]['order']==['home'] and len(plan['start_joints'])==len(e['measured'])==6
                and max(abs(a-b) for a,b in zip(plan['start_joints'][:5],e['measured'][:5]))<=2
                and (27<=plan['start_joints'][5]<=42 and 27<=e['measured'][5]<=42
                     or plan['start_joints'][1]>=150 and e['measured'][1]>=150
                     and 14<=plan['start_joints'][5]<27 and 14<=e['measured'][5]<27
                     and abs(plan['start_joints'][5]-e['measured'][5])<=2
                     or 173<=plan['start_joints'][5]<=177 and 173<=e['measured'][5]<=177
                     and empty_after_miss(folder,e,gray))):
            return passed('empty return selected, path checked',empty_and_clear=True)
        return None
    if phase=='prestart':
        if e.get('ordered')==plan['routes'][0]['order'] and all(
                k in plan['objects'] for k in e['ordered']):
            return passed('start selected, paired preflight verified',work_area_clear=True)
        return None
    if phase=='wrist_center':
        from wrist_center import trial_observation
        hit=trial_observation(folder)
        if 'center' not in hit:
            return None
        x,y=hit['center']
        if not (math.isfinite(x) and math.isfinite(y)):
            return None
        return dict(action='proceed' if abs(x-319.5)<=10 and abs(y-239.5)<=12 else 'adjust',
                    reason='Paired wrist measurement',frame_id=e['frame'],center=[x,y])
    start=max(i for i,v in enumerate(events) if v['event']=='acquire')
    ac=events[start]
    if ac['material']!=name:
        return None
    segment=events[start:]
    def latest(kind):
        return next(v for v in reversed(segment) if v['event']==kind)
    if phase in ('descent','preclose'):
        ref=gray(folder/ac['frame'])
        point=ac['pixel']
        shift=match(ref,image,point,name)
        if shift is None or math.hypot(*shift)>4:
            return None
        from approach_geometry import check_alignment
        alignment=check_alignment(ref,image,plan['camera_override'],ac,e)
        local=None
        if (phase=='preclose' or e.get('midway')) and name in ('paper','vinyl'):
            from local_jaws import follow_clip
            clip=follow_clip(folder,segment,plan['camera_override'],image,alignment)
            if clip:
                decision=passed('both jaw patches tracked through descent',texture_delta=shift,trajectory=clip,
                              local_tips=[dict(xy=np.rint(pt).astype(int).tolist()) for pt in clip['xy']])
                if phase=="preclose" and (name=="paper" or plan.get("sort3_model")=="57"):
                    return jaw_center(plan['camera_override'],e,alignment,clip['xy'],segment,decision)
                return decision
        if phase=='preclose' and name in ('paper','vinyl'):
            from local_jaws import follow_to_close
            tracked=follow_to_close(folder,segment,plan['camera_override'],image,alignment)
            if tracked:
                decision=passed('two jaw patches followed through descent with stable target',
                              texture_delta=shift,local_tips=tracked)
                if name=="paper" or plan.get("sort3_model")=="57":
                    return jaw_center(plan['camera_override'],e,alignment,[t['xy'] for t in tracked],segment,decision)
                return decision
        if not alignment['aligned']:
            from local_jaws import track
            local=track(folder,segment,plan['camera_override'],ref,image,alignment)
            if not local:
                return None
        if phase=='descent':
            if 'proposed' in e and e['measured'][5]<=42:
                return passed('paired jaw motion and stable target' if local else 'pickup stable before descent',
                              texture_delta=shift,local_tips=local)
        elif (name=='plastic' and e.get('requires_exterior_sides') is True
              and e.get('full_close_gap_mm',0)>=6 and 27<=e['measured'][5]<=42
              and exterior_neck(ref,image,point,alignment['tips'])):
            return passed('stationary rim between two exterior tips',exterior_sides_confirmed=True)
        elif name in ('paper','vinyl') and e['full_close_gap_mm']>=6 and e['measured'][5]<=42:
            if flanks(image,np.add(point,shift)):
                return passed('stable texture with opposing dark edges',texture_delta=shift,local_tips=local)
        return None
    if phase=='lift':
        grip=latest("grip")
        if (plan.get("sort3_model")=="57" and prediction and prediction.get("frame")==e["frame"]
                and prediction.get("material")==name and prediction.get("wrist_used")
                and prediction.get("verdict")=="miss" and prediction["score"]<0 and prediction["shared_score"]<0
                and not e.get("jaw_resistance",True) and grip["commanded"]==175 and grip["measured"][5]>=173
                and not grip.get("resisted_on_first_contact",True)
                and (e.get("paper_lift_evidence",{}).get("stop_before_carry")
                     or prediction.get("flow_tracks",0)>=8 and prediction["flow_score"]<=-.15)):
            return dict(action="stop",lift_outcome="missed",reason="verified empty jaw")
        if e.get('capture_attempt',1)>1:
            grip=latest('grip')
            pose=e.get('lift_recheck')
            if not pose or grip['commanded']-pose[5]<3:
                return None
            if name=='paper':
                from rule_sort import paper_lift_evidence
                source=paper_lift_evidence(cv2.imread(str(folder/ac['frame'])),cv2.imread(str(folder/e['frame'])),
                                           ac['pixel'],True,grip['commanded'],pose[5])
                if source['source_visible'] or len(source['source_scores'])!=2:
                    return None
        if (prediction and prediction.get('frame')==e['frame'] and prediction.get('material')==name
                and prediction.get('advisory')=='lift' and prediction.get('wrist_used')
                and prediction.get('flow_tracks',0)>=8 and prediction.get('flow_score',0)>=.15
                and e.get('jaw_resistance') and not e.get('paper_lift_evidence',{}).get('source_visible')):
            return passed('dual camera lift and jaw resistance')
    if phase in ('carry','before_release'):
        grip=latest('grip')
        q=latest('feedback')['measured']
        if not latest('grasp_verdict')['confirmed'] or grip['commanded']-q[5]<3:
            return None
        if phase=='carry':
            if max(abs(a-b) for a,b in zip(q[1:5],[150,0,0,90]))<=3:
                return passed('raised pose with sustained jaw load',retained_after_motion=True)
        elif latest('carry_verdict')['retained_after_motion'] and grip['commanded']-e['measured'][5]>=3:
            command=next(row for row in reversed(segment) if row['event'] in
                         ('fixed_placement','drop_target') and row.get('material')==name)
            target=(command['target'] if command['event']=='drop_target'
                    else command['holding_targets'][-1])
            if max(abs(a-b) for a,b in zip(e['measured'][:5],target[:5]))<=3:
                return passed('verified fixed release pose')
    if phase=='placement':
        outcome=e.get('final_image',{})
        if outcome.get('verified') and outcome.get('covered_fraction',0)>=.35:
            return passed('destination covered after release and source changed',final_coverage=True)
    return None


def evaluate(events,folder,plan,prediction):
    try:
        result=assess(events,folder,plan,prediction)
    except (KeyError,ValueError,IndexError,TypeError,StopIteration,cv2.error,OSError):
        result=None
    with (folder/'cycle.jsonl').open('a') as out:
        print(json.dumps(dict(phase=events[-1]['phase'],frame=events[-1]['frame'],result=result)),file=out)
    return result
