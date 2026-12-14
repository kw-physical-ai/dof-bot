"""Compare lift-motion sensors on identical trials, holding out each complete run."""
import json
from pathlib import Path
import lift_motion as motion


def evaluate(rows):
    result = {}
    for material in ('paper', 'vinyl', 'plastic'):
        clips = [r for r in rows if r['material'] == material and 'wrist_change' in r]
        result[material] = {}
        for variant in ('top', 'wrist', 'both'):
            masked = []
            for row in clips:
                item = row.copy()
                if variant == 'top':
                    item['wrist_change'] = [0., 0.]
                if variant == 'wrist':
                    item.update(tracks=0, still=0, moving=0, travel=0, displacement=0)
                masked.append(item)
            fp = fn = 0
            for item in masked:
                weights = motion.fit([r for r in masked if r['trial'] != item['trial']])
                predicted = motion.score(weights, item) > 0
                fp += int(predicted and not item['held'])
                fn += int(not predicted and item['held'])
            result[material][variant] = dict(n=len(clips), correct=len(clips)-fp-fn, fp=fp, fn=fn)
    return result


if __name__ == '__main__':
    import sys
    archive = Path(sys.argv[1])
    clips = motion.extract(archive, archive/'dataset72')
    print(json.dumps(evaluate(clips), indent=2))
