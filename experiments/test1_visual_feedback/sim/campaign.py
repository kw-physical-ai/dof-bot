"""Train in newly randomized scenes and evaluate on separate fixed scenes."""
import argparse
import json
from pathlib import Path
import random
import time

from sort_sim import ACTIONS, NOISE, episode, evaluate, train


PROFILES = {
    "low": {"pick_sigma_mm": 3., "z_sigma_mm": 2.},
    "medium": {"pick_sigma_mm": 6., "z_sigma_mm": 4.},
    "high": {"pick_sigma_mm": 12., "z_sigma_mm": 6.},
}


def atomic_json(path, value):
    partial = path.with_suffix(".tmp")
    partial.write_text(json.dumps(value, indent=2) + "\n")
    partial.replace(path)


def compare(model, baseline, evaluation_episodes):
    scores = {}
    for index, (label, noise) in enumerate(PROFILES.items()):
        NOISE.update(noise)
        seed = 17560 + index
        scores[label] = {name: evaluate(policy, evaluation_episodes, seed, field_rules=True)
                         for name, policy in (("candidate", model), ("initial", baseline))}
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=int, required=True)
    parser.add_argument("--batch", type=int, default=1200)
    parser.add_argument("--evaluation-episodes", type=int, default=160)
    parser.add_argument("--seed", type=int, default=3621)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.seconds, args.batch, args.evaluation_episodes) < 1:
        parser.error("duration, batch and evaluation size must be positive")
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + args.seconds
    rng = random.Random(args.seed)
    model = train(0, args.seed)
    initial = train(args.batch, args.seed + 1, field_rules=True)
    print(json.dumps({"event": "started", "seed": args.seed, "duration_seconds": args.seconds}),
          flush=True)
    total = 0
    with (out / "batches.jsonl").open("a", buffering=1) as log:
        while time.monotonic() < deadline:
            steps = 0
            interval = args.batch if total else min(100, args.batch)
            while steps < interval and time.monotonic() < deadline:
                NOISE.update(rng.choice(list(PROFILES.values())))
                episode(model, rng.getrandbits(64), training=True, field_rules=True)
                steps += 1
            total += steps
            model["episodes"] = total
            model["noise"] = PROFILES["medium"]
            atomic_json(out / "candidate.json", model)
            if steps:
                summary = {"event": "batch", "trained_episodes": total,
                           "selected_actions": {name: ACTIONS[max(range(len(values)), key=values.__getitem__)]
                                                for name, values in model["values"].items()},
                           "held_out": compare(model, initial, args.evaluation_episodes)}
                log.write(json.dumps(summary) + "\n")
                print(json.dumps({"event": "batch", "trained_episodes": total}), flush=True)
    print(json.dumps({"event": "finished", "trained_episodes": total}), flush=True)


if __name__ == "__main__":
    main()
