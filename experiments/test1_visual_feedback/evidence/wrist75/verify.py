"""Check the published measurements without private images, Pi or motors."""
import csv
import json
from pathlib import Path
from wrist_audit import evaluate

root = Path(__file__).parent


def rows(name):
    with (root/name).open() as f:
        return list(csv.DictReader(f))


def verify():
    attempts = rows('attempts.csv')
    assert len(attempts)==64 and len({r['trial'] for r in attempts})==60
    assert len(rows('approaches.csv'))==35
    for material,counts in zip(('paper','vinyl','plastic'),((28,19,14),(23,17,11),(13,3,1))):
        group = [r for r in attempts if r['material']==material]
        assert (len(group),sum(int(r['lifted']) for r in group),sum(r['placed']=='1' for r in group))==counts
    clips = list(map(json.loads,(root/'motion.jsonl').read_text().splitlines()))
    assert len(clips)==49
    labels = {(r['trial'],r['material']):int(r['lifted']) for r in attempts}
    assert all(labels[c['trial'],c['material']]==c['held'] for c in clips)
    result = evaluate(clips)
    assert result==json.loads((root/'ablation.json').read_text())
    assert [sum(v[k]['correct'] for v in result.values()) for k in ('top','wrist','both')]==[40,29,42]
    trace = rows('trace.csv')
    assert len(trace)==1100 and sum(bool(r['dx']) for r in trace)==1055
    events = rows('events.csv')
    assert len(events)==35622 and len({r['sequence'] for r in events})==207
    case = [r for r in events if r['sequence']=='f86845d05220' and r['event']=='command']
    assert [(r['top'],r['wrist']) for r in case[-2:]]==[('1222','1158')]*2
    print('Verified 64 attempts, 49 paired clips, 1100 trace rows and 35622 events.')


if __name__ == '__main__':
    verify()
