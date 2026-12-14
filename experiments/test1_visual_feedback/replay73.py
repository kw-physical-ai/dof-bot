"""Replay the host's last reviewed field scene and real lift clips without SSH."""
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace

import cv2

import lift_motion
from grasp73 import combine


def replay(data, bundle, worker, response):
    sys.path.extend(os.environ["PYTHONPATH"].split(os.pathsep))
    from watch_scene import observe
    from rule_sort import board_offsets, check_board_offsets, SORT_ORDER
    from sim.blue_clearance import blue_interference

    model = bundle/'models'
    report = json.loads((model/'evaluation.json').read_text())
    print('DOFBOT-73 오프라인 재생 | 저장 영상 전용, Pi 접속 및 모터 제어 없음')
    scene = model/'reference_scene'
    cal = data/'night-scene.reviewed'
    base = cal/'renewed-three-materials'
    args = SimpleNamespace(camera=cal/'camera_fit.json',canvas_map=cal/'canvas_map_probe2.json',
        reference=base/'reference.jpg',annotations=base/'annotations.json',
        pad_reference=model/'registered_board.jpg',pickup_bank=model/'sorter49.npz',
        learn_pickups=True,relocation_root=data,rim_height_mm=80)
    with tempfile.TemporaryDirectory() as tmp:
        args.out = Path(tmp)
        check_board_offsets(board_offsets(cv2.imread(str(args.pad_reference)),cv2.imread(str(scene/'before.jpg'))))
        plan = observe(args,scene/'first.jpg',scene/'before.jpg',
                       json.loads((scene/'start.json').read_text()),Path(tmp))['proposal']
        route=plan['routes'][0]
        if route['order'] != list(SORT_ORDER):
            raise ValueError('Incomplete replay')
        print('검출 위치(px)',plan['objects'],'경로(mm)',route['distance_mm'])
        blocked = blue_interference(plan)
        if blocked:
            print('기록된 배치에서 종이 하강 경로와 병 간섭 예상. 실행 보류:',blocked)
    stats = report['dual']
    weights = json.loads((model/'motion.json').read_text())
    print('저장된 5분할 검증 결과 (정답 / 오답 / 보류)')
    for name,r in stats.items():
        print(name,r['tp']+r['tn'],r['fp']+r['fn'],r['review_positive']+r['review_negative'])
    print('학습에 포함된 실물 영상으로 실행 경로 검사')
    with worker(bundle) as proc:
        if response(proc) != 'ready':
            raise RuntimeError('Offline worker did not start')
        for trial, attempt in [('hpd5w3',1),('q1uCR5',1),('H1F50w',1),('wWmxj8',1)]:
            folder=data/('rule-sort.'+trial)/'results'
            records=list(map(json.loads,(folder/'log.jsonl').read_text().splitlines()))
            start=[i for i,e in enumerate(records) if e['event']=='grip'][attempt-1]
            ac=next(e for e in reversed(records[:start]) if e['event']=='acquire')
            lift=next(e for e in records[start:] if e['event']=='visual_review' and e['phase']=='lift')
            print(json.dumps([str(folder),attempt]),file=proc.stdin,flush=True)
            clip=lift_motion.measure(folder,ac['pixel'],records[start],lift)
            result=json.loads(response(proc))
            name=result['material']
            if not result['wrist_used'] or result['motion_enabled'] or name!=ac['material']:
                raise ValueError('Replay material/camera mismatch')
            flow=lift_motion.score(weights[name]['weights'],clip)
            image=result.get('material_check',result['score'])
            print(trial,name,combine(name,image,flow,clip['tracks']),round(image,2),round(flow,2))
