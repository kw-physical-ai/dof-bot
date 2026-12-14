"""Recompute the fixed-order timing and distance without robot dependencies."""
import itertools
import json
import math
from pathlib import Path

from sim.field_timing import segments


def main():
    root = Path(__file__).parent
    order = ("paper", "vinyl", "plastic")
    xy = json.loads((root / "xy.json").read_text())
    here = xy["start"]
    total = 0
    for name in order:
        pickup, pad = xy["points"][name], xy["pads"][name]
        total += math.dist(here, pickup) + math.dist(pickup, pad)
        here = pad
    assert round(total, 1) == 1247.0
    samples = {m: [] for m in order}
    for trial in json.loads((root / "segments.json").read_text()).values():
        for row in segments(trial):
            m = row["material"]
            samples[m].append(row["contact" if m == order[-1] else "total"])
    assert [len(samples[m]) for m in order] == [9, 7, 1]
    for j, fastest in enumerate((427.1252, 216.4752)):
        times = [sum(t[j] for t in combo) for combo in itertools.product(*samples.values())]
        assert len(times) == 63 and round(min(times), 4) == fastest
        print(("recorded", "without review waits")[j], min(times), "s")
    print(round(total, 1), "mm")


if __name__ == "__main__":
    main()
