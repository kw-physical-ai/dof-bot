"""Host-only grasp evidence. Nothing in this module issues servo commands."""
import json

import numpy as np


def combine(material, image, temporal, tracks):
    """Use temporal corroboration only when both cameras have valid evidence."""
    if material not in ('paper','vinyl','plastic') or not np.isfinite([image, temporal]).all():
        return 'review'
    if material == 'paper':
        return 'lift' if image > 0 else 'miss'
    if (tracks < 8 or
            abs(temporal) < .15 or abs(image) < .05 or (image > 0) != (temporal > 0)):
        return 'review'
    return 'lift' if image > 0 else 'miss'


def residual(samples, target):
    """Median servo error in similar open PET descents, equal weight per trial."""
    q = np.asarray(target, float)
    if q.shape != (6,) or not np.isfinite(q).all() or q[5] != 30:
        return None
    values = []
    for poses in samples.values():
        rows = np.asarray(poses)
        distance = np.max(np.abs(rows[:, :5]-q[:5]), axis=1)
        if distance.min() <= 5:
            values.append(rows[distance.argmin(), 5:])
    if len(values) < 3:
        return None
    return np.median(values, axis=0)


def train_bias(archive):
    trials = {}
    for p in sorted(archive.glob('rule-sort.*/results/log.jsonl')):
        rows = []
        for e in map(json.loads, p.read_text().splitlines()):
            if e.get('event') != 'moved' or e.get('tag') != 'neck_view_lower':
                continue
            q, actual = np.asarray(e['target']), np.asarray(e['measured'])
            if q[5] == 30 and np.max(abs(actual[:5]-q[:5])) <= 3:
                rows.append([*q[:5].tolist(), *(actual[:5]-q[:5]).tolist()])
        if rows:
            trials[p.parent.parent.name] = rows
    errors = []
    for key, rows in trials.items():
        other = {k:v for k,v in trials.items() if k != key}
        for r in rows:
            bias = residual(other, r[:5]+[30])
            if bias is not None:
                errors.append([abs(np.array(r[5:])), abs(r[5:]-bias)])
    if not errors:
        raise ValueError('No repeated PET trajectories')
    before, after = np.mean(errors,axis=0)
    return dict(trials=trials, count=sum(map(len,trials.values())), supported=len(errors),
                raw_mae=before.tolist(), corrected_mae=after.tolist(),
                enabled=(after < before).tolist())


def approach_hint(model, proposed):
    bias = residual(model['trials'], proposed)
    if bias is None:
        return 'PET: no similar open descent'
    delta = np.where(model['enabled'], bias, 0)
    return 'PET predicted joint error (deg): ' + ' '.join(f'{x:+.1f}' for x in delta)
