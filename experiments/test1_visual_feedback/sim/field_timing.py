"""Resample completed field segments. An optimistic timing screen excludes failed attempts."""
from collections import defaultdict
import itertools
import json
from pathlib import Path


def segments(events):
    start = 0.
    waiting = None
    windows = []
    for e in events:
        if e['event']=='visual_review' and waiting is None:
            waiting=e['t']
        elif e['event']=='visual_decision' and waiting is not None:
            windows.append((waiting,e['t']))
            waiting=None
        elif e['event']=='transfer_complete' and 'contact_seconds' in e:
            end=e['t']
            contact=e['contact_seconds']
            if not start<contact<=end or waiting is not None:
                raise ValueError("Invalid contact timeline")
            def time_pair(limit):
                delay=sum(max(0,min(b,limit)-a) for a,b in windows)
                return [round(limit-start,4),round(limit-start-delay,4)]
            yield dict(material=e['material'],total=time_pair(end),contact=time_pair(contact))
            start=end
            windows=[]


def timing(archive):
    samples=defaultdict(list)
    for p in sorted(Path(archive).glob("rule-sort.*/results/log.jsonl")):
        for row in segments(map(json.loads,p.read_text().splitlines())):
            samples[row['material']].append(row)
    if set(samples)!={'paper','vinyl','plastic'}:
        raise ValueError("Need field segments for each material")
    results={}
    for order in itertools.permutations(sorted(samples)):
        spans=[]
        for rows in itertools.product(*(samples[m] for m in order)):
            spans.append([sum(e['total' if i<2 else 'contact'][j] for i,e in enumerate(rows)) for j in range(2)])
        results['-'.join(order)]=dict(combinations=len(spans),
             fastest_s=[round(min(x[i] for x in spans),2) for i in range(2)],
             within_180=[sum(x[i]<=180 for x in spans) for i in range(2)])
    return dict(counts={k:len(v) for k,v in samples.items()},columns=['recorded','subtract_review_windows'],
                orders=results)


if __name__=='__main__':
    import sys
    print(json.dumps(timing(sys.argv[1]),indent=2))
