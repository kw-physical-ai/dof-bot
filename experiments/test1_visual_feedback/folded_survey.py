"""Supervised, open-gripper observation sweep. Never descends or grasps."""
import time
from argparse import Namespace
from pathlib import Path

import cv2
from rule_sort import (Rig, FrameStream, STOP, Stop, make_runner, HOME,
                       board_offsets, check_board_offsets, review_scene_delta)


def verify(q, target):
    if (len(q)!=6 or max(abs(a-b) for a,b in zip(q,target))>2 or
            not 28<=q[5]<=32 or any(abs(a-b)>2 for a,b in zip(q[1:],HOME[1:]))):
        raise Stop(f"Folded pose required: {q}")


def run(root, high=False):
    out=root/'results'
    out.mkdir()
    (out/'wrist').mkdir()
    ref=cv2.imread(str(root/'second.jpg'))
    args=Namespace(annotations=root/'plan.json',canvas_map=root/'canvas_map_probe2.json',out=out)
    marker=STOP.stat().st_mtime_ns
    with Rig() as rig, FrameStream(out,ref,(320,240),(320,240)) as top, FrameStream(
            out/'wrist',ref,(320,240),(320,240),True) as wrist:
        rig.capture=top.capture
        runner=make_runner(args,rig,write_ok=True)
        runner.stream,runner.wrist=top,wrist
        runner.frames_by_name={}
        runner.deadline=time.monotonic()+155
        runner.closure_reference=ref
        start=rig.read()
        verify(start,HOME)
        if min(runner.finger_gap([i,*start[1:]]) for i in range(46,153))<88:
            raise Stop("Insufficient modeled clearance")
        time.sleep(4)
        if min(top.index,wrist.index)<40:
            raise Stop("Camera warm-up failed")
        stages = [('center',150)] if high else [('center',48),('side',90)]
        for label,yaw in stages:
            measured=rig.read()
            verify(measured,start)
            runner.check_registration()
            before,_=runner.frame(label+'_first')
            time.sleep(.35)
            after,frame=runner.frame(label+'_second')
            check_board_offsets(board_offsets(before,after))
            if review_scene_delta(before,after)['changed']:
                raise Stop('Unstable survey pair')
            choice=runner.visual_gate('prestart',frame,stopped=True,measured=measured,
                                      next_yaw=yaw,observation_only=True)
            if choice['action']!='proceed' or choice.get('work_area_clear') is not True:
                raise Stop('Review declined')
            verify(rig.read(),measured)
            runner.check_registration()
            if STOP.stat().st_mtime_ns!=marker:
                raise Stop('Stop changed')
            start=[150,150,1,1,90,30] if high else [yaw,*start[1:]]
            STOP.unlink()
            try:
                runner.goto(start,min_gap=88,chunk=4,tag='observation_yaw')
            finally:
                STOP.touch()
            marker=STOP.stat().st_mtime_ns
            time.sleep(.7)
            verify(rig.read(),start)
        runner.check_registration()
        runner.log('result',survey=True,measured=rig.read(),frame=runner.frame('high' if high else 'returned')[1])


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--high',action='store_true',help='Stop at folded high view for fresh detection')
    run(Path(__file__).resolve().parent, parser.parse_args().high)
