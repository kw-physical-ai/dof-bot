"""Export anonymous measurement tables from the field archive. Run from experiment root."""
import csv
from itertools import groupby
import hashlib
import json
import re
import sys
from pathlib import Path

import lift_motion
from wrist_audit import evaluate

OUT = Path(__file__).parent


def table(name, header, rows):
    with (OUT/name).open('w', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(header.split())
        writer.writerows(rows)


def code(text):
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def logs(field):
    seen = set()
    skipped = 0
    for file in sorted(field.rglob('log.jsonl')):
        rows = []
        for line in file.read_text(errors='replace').splitlines():
            try:
                r = json.loads(line)
            except ValueError:
                skipped += 1
                continue
            if not isinstance(r,dict) or not re.fullmatch('[a-zA-Z0-9_]{1,64}',str(r.get('event',''))):
                continue
            values = []
            for k in ('t','event','material','phase','camera_frame','wrist_frame','target','measured','pixel','action'):
                value = r.get(k)
                if isinstance(value,list) and len(value)<=6 and all(type(v) in (float,int) for v in value):
                    value = ' '.join(map(str,value))
                elif not (type(value) in (float,int) or (isinstance(value,str) and re.fullmatch('[a-zA-Z0-9_]{1,64}',value))):
                    value = ''
                values.append(value)
            rows.append(values)
        if not rows:
            continue
        signature = code(json.dumps(rows))
        if signature in seen:
            continue
        seen.add(signature)
        for n,row in enumerate(rows,1):
            yield [signature,n,*row]
    print('Log sequences',len(seen),'invalid lines',skipped)


def index():
    def groups():
        with (OUT/'events.csv').open() as f:
            for key, data in groupby(csv.DictReader(f), key=lambda r:r['sequence']):
                rows = list(data)
                yield [key, len(rows), rows[-1]['t'], rows[-1]['event'],
                       ' '.join(dict.fromkeys(r['material'] for r in rows if r['material'])),
                       *(sum(r['event']==kind for r in rows) for kind in
                         ('command','visual_review','grip','transfer_complete'))]
    table('index.csv','sequence rows last_t last_event materials commands reviews grips transfers',groups())


def main(archive):
    ds = archive/'dataset72'
    rows = list(map(json.loads,(ds/'grasp-index.jsonl').read_text().splitlines()))
    table('attempts.csv','trial material lifted placed jaw_error_deg gap_mm measured_deg grip_sha256 lift_sha256',
          ([code(r['trial']),r['material'],int(r['visually_lifted']),
            int(r['verified_placement']) if r['visually_lifted'] and r['verified_placement'] is not None else '',
            r['jaw_error_deg'],r['preclose_gap_mm'],' '.join(map(str,r['measured_joints'])),
            r['grip_frame']['sha256'],r['lift_frame']['sha256']] for r in rows))
    aborted = json.loads((ds/'aborted-approaches.json').read_text())
    table('approaches.csv','trial material phase x y frame_sha256',
          ([code(r['trial']),r['material'],r['phase'],*(r.get('pickup_px') or ['','']),r['sha256']] for r in aborted))
    clips = lift_motion.extract(archive,ds)
    for r in clips:
        r['trial'] = code(r['trial'])
    (OUT/'motion.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in clips))
    (OUT/'ablation.json').write_text(json.dumps(evaluate(clips),indent=2)+'\n')
    table('events.csv','sequence row t event material phase top wrist target_deg measured_deg pixel action',logs(archive.parent))
    index()


if __name__ == '__main__':
    main(Path(sys.argv[1]))
