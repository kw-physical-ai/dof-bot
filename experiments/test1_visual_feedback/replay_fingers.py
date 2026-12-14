"""Offline, trial-held-out evaluation of the jaw motion centroid. No device I/O."""
from collections import Counter
from pathlib import Path
import argparse
import json

import numpy as np

from live_registration import registered_scene
from pickup_memory import registration_delta
from rule_sort import finger_change_point, project
from test1_auto import JawClampedArm


def samples(archive, trials, shift):
    path = archive / 'night-scene.reviewed/renewed-three-materials/annotations.json'
    camera = registered_scene(json.loads(path.read_text()), shift)['camera_override']
    arm = JawClampedArm()
    seen = set()
    skipped = Counter()
    rows = []
    logs = sorted(archive.glob('rule-sort.*/results/log.jsonl'))
    logs += sorted(trials.glob('host-*/results/log.jsonl'))
    for log in logs:
        plan = log.parents[1] / 'plan.json'
        if not plan.is_file():
            continue
        cam = json.loads(plan.read_text()).get('camera_override') or {}
        dx = registration_delta(cam, camera, shift)
        if dx is None:
            continue
        raw = log.read_bytes()
        if raw in seen:
            continue
        seen.add(raw)
        q = None
        for line in raw.splitlines():
            e = json.loads(line)
            if e['event'] == 'command':
                q = e['target']
            if e['event'] != 'fingers':
                continue
            if not q or q[5] >= 95 or e['changed_px'] < 150:
                skipped['pose_or_area'] += 1
                continue
            uv = project(finger_change_point(arm, q), cam)
            if np.linalg.norm(uv-e['predicted_px']) > 1:
                skipped['projection'] += 1
                continue
            error = e['correction_mm']
            if np.linalg.norm(error) > 25:
                skipped['over_limit'] += 1
                continue
            rows.append((len(seen), *[round(float(x), 2) for x in
                        (uv[0]+dx, uv[1], q[4], *error)]))
    return rows, dict(skipped)


def predict(rows):
    group, u, v, roll = rows[:, :4].T
    x = np.column_stack([np.ones(len(group)), (u-320)/160, (v-240)/120, (roll-90)/45])
    y = rows[:, 4:]
    out = np.zeros_like(y)
    if len(np.unique(group)) < 2:
        raise ValueError('Need at least two independent trials')
    for g in np.unique(group):
        train = group != g
        a = x[train]
        weights = np.linalg.solve(a.T @ a + np.diag([0., 1., 1., 1.]), a.T @ y[train])
        out[~train] = x[~train] @ weights
    return out


def evaluate(rows):
    data = np.array(rows, float)
    u = data[:, 1]
    prediction = predict(data)
    result = {}
    for zone, use in [('all', u >= -np.inf), ('left', u < 160),
                      ('middle', (u >= 160) & (u < 480)), ('right', u >= 480)]:
        if use.any():
            def stats(delta):
                return np.percentile(np.linalg.norm(delta[use], axis=1), [50, 95]).round(2).tolist()
            error = data[:, 4:]
            result[zone] = dict(n=int(use.sum()), trials=len(set(data[use, 0])),
                                raw=stats(error), held_out=stats(error-prediction))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('trials', type=Path)
    parser.add_argument('--shift', type=int, choices=range(-3, 4), default=0)
    args = parser.parse_args()
    rows, skipped = samples(args.archive, args.trials, args.shift)
    print(json.dumps(dict(excluded=skipped, summary=evaluate(rows), rows=rows), indent=2))
