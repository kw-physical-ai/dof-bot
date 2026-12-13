"""Workstation entry point for a supervised Test1 run, with live lift inference."""
import argparse
import json
import os
from pathlib import Path
import re
import runpy
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def infer(package, results, attempt):
    raw = subprocess.check_output([package/'run.command', '--trial', results,
                                   '--attempt', str(attempt)], timeout=25)
    return json.loads(raw)


def monitor(lines, dest, package, fetch):
    remote = None
    events = []
    attempt = 0
    results = dest/'results'
    (results/'wrist').mkdir(parents=True)
    for line in lines:
        print(line.rstrip(), flush=True)
        if line.startswith('Pi trial: '):
            remote = line.strip().split()[-1]
            if not re.fullmatch(r'/home/pi/test1-work-runtime/rule-sort\.[a-zA-Z0-9]+', remote):
                raise ValueError('Unexpected trial path')
            continue
        if not line.startswith('{'):
            continue
        row = json.loads(line)
        events.append(row)
        with (results/'log.jsonl').open('a') as log:
            log.write(line.rstrip()+'\n')
        if row.get('event') == 'grip':
            attempt += 1
        if row.get('event') not in ('grip', 'visual_review'):
            continue
        frame = row['frame']
        if not remote or not re.fullmatch(r'[A-Za-z0-9_-]+\.jpg', frame):
            raise ValueError('Invalid frame reference')
        for name in (frame, 'wrist/'+frame):
            (results/name).write_bytes(fetch(remote+'/results/'+name))
        print('Local review:', results/frame, results/'wrist'/frame, flush=True)
        if row.get('phase') == 'lift' and row['event'] == 'visual_review':
            # A second review after scene change cannot reuse the initial prediction.
            grip = max(i for i,e in enumerate(events) if e.get('event')=='grip')
            if any(e.get('phase')=='lift' and e['event']=='visual_review' for e in events[grip+1:-1]):
                print('Changed lift scene. Discard prior prediction.', flush=True)
                continue
            score = infer(package, results, attempt)
            with (results/'predictions.jsonl').open('a') as out:
                out.write(json.dumps(dict(frame=frame, **score))+'\n')
            print('Lift model (advisory only):', score, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--material', choices=['batch','plastic','paper','vinyl'], default='batch')
    parser.add_argument('--supervised-run', action='store_true')
    args = parser.parse_args()
    data = Path(os.environ['DATA'])
    field = Path(os.environ['FIELD'])
    package = Path(os.environ.get('MODEL49_DIR',data/'research/build/DOFBOT-49'))
    host = os.environ['PI']
    alias = os.environ.get('KEY_ALIAS') or host.split('@')[-1]
    launcher = field/'test1.py'
    config = runpy.run_path(str(launcher))
    cfg = config['DEFAULTS'].copy()
    if config['CONFIG'].exists():
        cfg.update(json.loads(config['CONFIG'].read_text()))
    if cfg['pi_host'] != host or cfg['pi_runtime_root'] != '/home/pi/test1-work-runtime':
        sys.exit('Test1 and observation targets differ')
    # Warm up the workstation environment before capturing the time-limited scene.
    if infer(package, package/'example/results', 1)['verdict'] != 'lift':
        sys.exit('Model self-test failed')
    env = dict(os.environ, MODEL=str(package/'models/sorter49.npz'))
    command = ['bash', ROOT/'host_cycle.sh', args.material]
    with subprocess.Popen(command, env=env, stdout=subprocess.PIPE, text=True) as proc:
        plans = []
        for line in proc.stdout:
            print(line.rstrip(), flush=True)
            if line.startswith('PLAN='):
                plans.append(Path(line.strip()[5:]))
    if proc.returncode or len(plans) != 1:
        sys.exit('No verified plan. Motion disabled.')
    plan, = plans
    spec = json.loads(plan.read_text())
    order = spec['routes'][0]['order']
    if not spec.get('camera_override') or (set(order) !=
            ({'plastic','paper','vinyl'} if args.material=='batch' else {args.material})):
        sys.exit('Missing calibration or wrong route')
    if not args.supervised_run:
        return
    cmd = [sys.executable, launcher, 'run', '--rule-plan', plan,
           '--rule-release', os.environ['RELEASE'], '--rule-limit', str(len(order)),
           '--pi-host-key-alias', alias]
    def fetch(path):
        return subprocess.check_output(['ssh','-oBatchMode=yes','-oStrictHostKeyChecking=yes',
                                        '-oHostKeyAlias='+alias,'--',host,'cat '+path],timeout=5)
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True) as proc:
        monitor(proc.stdout, plan.parent, package, fetch)
    return proc.returncode


if __name__ == '__main__':
    sys.exit(main())
