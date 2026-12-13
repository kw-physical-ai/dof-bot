"""Prepare one fresh test from the camera plan and completed trial history."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import time


def completed_attempts(runtime):
    attempts = []
    for log in runtime.glob("rule-sort.*/results/log.jsonl"):
        try:
            events = [json.loads(line) for line in log.read_text().splitlines()]
        except (OSError, ValueError):
            continue
        if not events or events[-1]["event"] not in ("result", "stopped"):
            continue
        finished = events[-1]
        acquired = next((row for row in events if row["event"] == "acquire"), None)
        if acquired is None:
            preflight = next((row for row in events if row["event"] == "visual_review"
                              and row.get("phase") == "prestart"), None)
            declined = any(row["event"] == "visual_decision" and row.get("phase") == "prestart"
                           and row.get("action") == "stop" for row in events)
            expired = finished.get("reason") == "prestart: visual review timed out"
            if preflight and (declined or expired):
                attempts.append({"material": preflight["material"], "pixel": preflight["pickup_px"],
                                 "outcome": "preflight_declined" if declined else "preflight_timeout",
                                 "time": log.stat().st_mtime})
            continue
        material = acquired["material"]
        outcome = "stopped"
        landing = None
        if (material == "plastic" and finished["event"] == "stopped"
                and not any(row["event"] == "grip" for row in events)
                and any(row["event"] == "visual_decision" and row.get("phase") == "preclose"
                        and row.get("action") == "stop"
                        and (row.get("reason") == "wrist_rim_clipped_and_overhead_far_tip_occluded"
                             or finished.get("reason") == "Both exterior neck sides were not verified")
                        for row in events)):
            outcome = "bottle_view_unverified"
        if material in finished.get("relocated", ()):
            position = next((row for row in reversed(events) if row["event"] == "relocation_result"
                             and row.get("confirmed") is True and row.get("material") == material), None)
            if position is None:
                continue
            outcome = "relocated"
            landing = position.get("next_pickup_px") or position.get("expected_px")
        elif material in finished.get("placed", ()):
            outcome = "placed"
            placement = next((row for row in reversed(events) if row["event"] == "verify"
                              and row.get("placement_confirmed") is True and row.get("material") == material), {})
            landing = (placement.get("resting_pickup") or {}).get("next_pickup_px") or acquired.get("pad")
        elif finished["event"] != "stopped":
            continue
        attempts.append({"material": material, "pixel": acquired["pixel"], "outcome": outcome,
                         "landing": landing, "time": log.stat().st_mtime})
    return sorted(attempts, key=lambda attempt: attempt["time"])


def next_trial(observation, attempts, maximum=2):
    sort = observation.get("plan")
    if observation["status"] != "route_available" or not sort:
        return {"status": "waiting_for_pickup"}

    deferred = {}
    sort_choices = set()
    relocation_choices = set()
    sorted_sites = set()
    retries = {}
    for material, pixel in sort["objects"].items():
        history = [a for a in attempts if a["material"] == material]
        same_site = [a for a in history if math.dist(a["pixel"], pixel) <= 12]
        latest = max((i for i, a in enumerate(same_site)
                      if a["outcome"] in {"placed", "relocated"}), default=-1)
        since_success = same_site[latest+1:]
        if any(a["outcome"] == "preflight_declined" and math.dist(a["pixel"], pixel) <= 8
               for a in since_success):
            deferred[material] = "prestart_review_declined"
            continue
        if sum(a["outcome"] == "preflight_timeout" and math.dist(a["pixel"], pixel) <= 8
               for a in since_success) >= maximum:
            deferred[material] = "prestart_reviews_expired"
            continue
        view_failures = sum(a["outcome"] == "bottle_view_unverified" for a in since_success)
        failures = sum(a["outcome"] == "stopped" for a in since_success) + view_failures
        if failures >= maximum:
            deferred[material] = ("bottle_grasp_view_unverified" if view_failures >= maximum
                                  else "failed_pickup_site")
            continue
        retries[material] = failures
        origin = observation.get("tracks", {}).get(material, {}).get("pickup_origin")
        if origin == "relocated":
            sort_choices.add(material)
            continue
        if origin == "placed":
            sorted_sites.add(material)
            relocation_choices.add(material)
            continue
        last_success = next((a for a in reversed(history) if a["outcome"] in {"placed", "relocated"}), None)
        if last_success and last_success["landing"] and math.dist(last_success["landing"], pixel) <= 30:
            if last_success["outcome"] == "relocated":
                sort_choices.add(material)
                continue
            sorted_sites.add(material)
        relocation_choices.add(material)
    sort_routes = sorted(sort["routes"], key=lambda route: retries.get(route["order"][0], maximum))
    for route in sort_routes:
        material = route["order"][0]
        if material in sort_choices:
            return {"status": "ready", "action": "sort", "material": material,
                    "plan": dict(sort, routes=[route]), "deferred": deferred}
    relocation = observation.get("relocation_plan")
    if relocation and relocation.get("relocation") and relocation["routes"]:
        options = relocation.get("relocation_options") or [
            {"route": relocation["routes"][0], "landing": relocation["relocation"]}
        ]
        options = sorted(options, key=lambda option: retries.get(option["route"]["order"][0], maximum))
        for option in options:
            route = option["route"]
            material = route["order"][0]
            if material in relocation_choices:
                chosen = dict(relocation, routes=[route], relocation=option["landing"])
                chosen.pop("relocation_options", None)
                return {"status": "ready", "action": "relocate", "material": material,
                        "plan": chosen, "deferred": deferred}
    for route in sort_routes:
        material = route["order"][0]
        if material in relocation_choices and material not in sorted_sites:
            chosen = dict(sort, routes=[route])
            return {"status": "ready", "action": "sort", "material": material, "plan": chosen,
                    "deferred": deferred}
    deferred.update(dict.fromkeys(sorted_sites, "already_on_destination_pad"))
    return {"status": "no_remaining_candidate", "deferred": deferred}


def refresh(args):
    observation = json.loads((args.observations / "latest.json").read_text())
    elapsed = time.time() - observation["observed_unix_s"]
    if not 0 <= elapsed <= args.max_age:
        return {"status": "waiting_for_fresh_observation"}
    job = next_trial(observation, completed_attempts(args.runtime))
    if job["status"] != "ready":
        return job
    photo = (args.observations / "latest.jpg").read_bytes()
    digest = hashlib.sha256(photo).hexdigest()
    if digest != observation["camera_frame_sha256"]:
        return {"status": "waiting_for_matching_photo"}
    plan_path = args.out / "plan.tmp"
    staged = dict(job.pop("plan"), require_prestart_review=True,
                  queue_expires_unix_s=observation["observed_unix_s"] + args.max_age,
                  queue_photo_sha256=digest)
    plan_path.write_text(json.dumps(staged, indent=2) + "\n")
    photo_path = args.out / "before.next.jpg"
    photo_path.write_bytes(photo)
    photo_path.replace(args.out / "before.jpg")
    job["plan_sha256"] = hashlib.sha256(plan_path.read_bytes()).hexdigest()
    plan_path.replace(args.out / "plan.json")
    job.update(observed_unix_s=observation["observed_unix_s"], camera_frame_sha256=digest,
               runner_sha256=hashlib.sha256((args.out / "rule_sort.py").read_bytes()).hexdigest())
    return job


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--observations", type=Path, required=True)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--runner", type=Path, default=Path(__file__).with_name("rule_sort.py"))
    parser.add_argument("--seconds", type=int, default=0)
    parser.add_argument("--interval", type=int, default=10)
    parser.add_argument("--max-age", type=int, default=50)
    args = parser.parse_args()
    if args.seconds < 0 or min(args.interval, args.max_age) < 1:
        parser.error("Duration must be nonnegative and interval and maximum age must be positive.")
    args.out.mkdir(parents=True, exist_ok=True)
    runner = args.out / "runner.tmp"
    runner.write_bytes(args.runner.read_bytes())
    runner.replace(args.out / "rule_sort.py")
    deadline = time.monotonic() + args.seconds
    previous = None
    while True:
        try:
            result = refresh(args)
        except (OSError, ValueError) as error:
            result = {"status": "waiting_for_observation", "reason": str(error)}
        temporary = args.out / "ready.tmp"
        temporary.write_text(json.dumps(result, indent=2) + "\n")
        temporary.replace(args.out / "ready.json")
        summary = {key: result[key] for key in ("status", "action", "material", "deferred") if key in result}
        if summary != previous:
            print(json.dumps(summary), flush=True)
            previous = summary
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        time.sleep(min(args.interval, remaining))


if __name__ == "__main__":
    main()
