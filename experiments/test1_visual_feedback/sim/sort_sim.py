"""Portable synthetic camera + Cartesian pick-and-place simulator. No hardware I/O."""
import argparse
from collections import Counter
import itertools
import json
import math
from pathlib import Path
import random

ROOT = Path(__file__).resolve().parent
MATERIALS = ("paper", "vinyl", "plastic")
# Millimetres in a tabletop frame. Virtual pad centers do not calibrate the robot.
PADS = {"paper": (0, 260), "vinyl": (245, 100), "plastic": (-245, 100)}
COLORS = {"paper": "blue", "vinyl": "red", "plastic": "green"}
SPECS = {"paper": (25, 45, 104, 125), "vinyl": (7, 22, 155, 179),
         "plastic": (32, 60, 114, 133)}
ACTIONS = [(d, g) for d in (3, 6, 9, 13) for g in (109, 117, 124, 131, 160, 170, 177)]
SCALE = 5  # mm per synthetic orthographic camera pixel
PAD_HALF = 20
# Residual errors after the field runner's corrections (hover image correction in xy,
# probed canvas map in z). Defaults match v1; v2 trains with --pick-sigma 6 --z-sigma 4.
NOISE = {"pick_sigma_mm": 3.0, "z_sigma_mm": 2.0}


def on_pad(xy, kind):
    return max(abs(a-b) for a, b in zip(xy, PADS[kind])) <= PAD_HALF


def spawn(rng, allow_outliers=False):
    items = []
    for kind in MATERIALS:
        while True:
            r = rng.uniform(245, 270) if allow_outliers and rng.random() < .10 else 230 * math.sqrt(rng.random())
            theta = rng.uniform(0, math.pi)
            xy = (r*math.cos(theta), r*math.sin(theta))
            if all(math.dist(xy, o["xy"]) > 48 for o in items):
                break
        lo, hi, _, _ = SPECS[kind]
        items.append(dict(kind=kind, xy=xy, h=rng.uniform(lo, hi),
                          size=rng.uniform(.85, 1.18), rot=rng.uniform(0, math.pi),
                          offset=rng.uniform(-4, 4)))
    rng.shuffle(items)
    return items


def paint(image, obj, rng, illumination):
    # Sparse raster: absent pixels are the white canvas. Rotation and texture
    # are sampled before segmentation. The observation contains no object IDs.
    cx, cy = [round(v/SCALE) for v in obj["xy"]]
    c, s = math.cos(obj["rot"]), math.sin(obj["rot"])
    for dy in range(-6, 7):
        for dx in range(-6, 7):
            u = (c*dx+s*dy)/obj["size"]
            v = (-s*dx+c*dy)/obj["size"]
            if obj["kind"] == "paper":
                if u*u + v*v > 11: continue
                tone = rng.choice((95, 140, 188, 206))
            elif obj["kind"] == "vinyl":
                if abs(u)>5 or abs(v)>.85+.34*abs(u): continue
                tone = rng.choice((177, 202, 216))
            else:
                if (u/4.4)**2+(v/2.4)**2 > 1: continue
                tone = 152 if abs(u+2)<.9 else 201
            image[cx+dx, cy+dy] = round(tone+illumination+rng.uniform(-5, 5))


def observe(items, rng):
    pixels = {}
    illumination = rng.uniform(-9, 9)
    for obj in items:
        paint(pixels, obj, rng, illumination)
    pending = {p for p, value in pixels.items() if value < 226}
    components = []
    while pending:
        stack = [pending.pop()]
        group = []
        while stack:
            x, y = stack.pop()
            group.append((x, y))
            for p in ((x-1,y),(x+1,y),(x,y-1),(x,y+1)):
                if p in pending:
                    pending.remove(p)
                    stack.append(p)
        if len(group)<8: continue
        n = len(group)
        x = sum(p[0] for p in group)/n
        y = sum(p[1] for p in group)/n
        vals = [pixels[p] for p in group]
        mean = sum(vals)/n
        xx = sum((a-x)**2 for a,b in group)/n
        yy = sum((b-y)**2 for a,b in group)/n
        xy = sum((a-x)*(b-y) for a,b in group)/n
        ecc = math.hypot(xx-yy,2*xy)/max(.01,xx+yy)
        features = [mean/30, math.sqrt(sum((v-mean)**2 for v in vals)/n)/15, 3*ecc]
        components.append(dict(xy=(x*SCALE,y*SCALE),features=features))
    return components


def fit_camera(rng):
    samples = {k: [] for k in MATERIALS}
    for _ in range(180):
        for obj in spawn(rng):
            blobs = observe([obj], rng)
            if blobs:
                samples[obj["kind"]].append(max(blobs,key=lambda b:len(b["features"]))["features"])
    return {k:[sum(column)/len(column) for column in zip(*rows)] for k,rows in samples.items()}


def inspect(items, rng, centers):
    blobs = observe(items,rng)
    for b in blobs:
        b["label"] = min(centers,key=lambda k: math.dist(centers[k],b["features"]))
    return blobs


def next_candidate(todo, origin):
    def distance(order):
        current = origin
        total = 0.
        for item in order:
            destination = PADS[item["label"]]
            total += math.dist(current, item["xy"]) + math.dist(item["xy"], destination)
            current = destination
        return total

    return min(itertools.permutations(todo), key=distance)[0]


def episode(model, seed, training=False, baseline=False, trace=False, field_rules=False, *, on_complete=None, measurements=1, min_clearance=2., fixed_order=False):
    if measurements < 1 or min_clearance < 2:
        raise ValueError("Invalid simulation settings")
    rng = random.Random(seed)
    items = spawn(rng, allow_outliers=field_rules)
    canvas = rng.uniform(8,12)
    clock = 0.
    events = []
    def event(stage, **data):
        if trace:
            events.append(dict(t=round(clock,2),stage=stage,**data))
    event("start", objects=[dict(o) for o in items], canvas_mm=canvas)
    failures = Counter()
    recent = []
    credited, expected, skipped = set(), set(), set()
    origin = (0, 0)
    for turn in range(10):
        seen = inspect(items,rng,model["centers"])
        event("observe", detections=seen)
        todo = [b for b in seen if not on_pad(b["xy"],b["label"])]
        if field_rules:
            in_range = []
            for blob in todo:
                label, xy = blob["label"], blob["xy"]
                if label in expected:
                    continue
                if math.hypot(*xy) > 230 or xy[1] < 0:
                    if label not in skipped:
                        event("skip", label=label, reason="outside_workspace", xy=xy)
                        skipped.add(label)
                        failures["outside_workspace"] += 1
                    continue
                if sum(math.dist(xy, p) < 20 for p in recent) < 2:
                    in_range.append(blob)
            if fixed_order:
                target = next((m for m in MATERIALS if m not in expected), None)
                todo = [b for b in in_range if b["label"] == target]
            else:
                todo = in_range
        if not todo: break
        def priority(b):
            retries=sum(math.dist(b["xy"],p)<20 for p in recent)
            return retries, math.dist(b["xy"],(0,0))
        b = next_candidate(todo, origin) if field_rules else min(todo, key=priority)
        xy, label = b["xy"], b["label"]
        recent.append(xy)
        q=model["values"][label]
        if baseline or (training and rng.random()<.30):
            action=rng.randrange(len(ACTIONS))
        else:
            action=max(range(len(q)),key=q.__getitem__)
        depth, grip=ACTIONS[action]
        event("select", classified=label, target=xy, depth_mm=depth, grip_deg=grip)
        # The policy has only a material height prior; true surface height is
        # used by the environment to evaluate contact, never to plan a grasp.
        h_est=model["height_priors"][label]
        # Idealized independent measurements reduce random noise, never systematic bias.
        scale=math.sqrt(measurements)
        z=10+h_est-depth+rng.gauss(0,NOISE["z_sigma_mm"]/scale)
        pick=(xy[0]+rng.gauss(0,NOISE["pick_sigma_mm"]/scale),xy[1]+rng.gauss(0,NOISE["pick_sigma_mm"]/scale))
        obj=min(items,key=lambda o:math.dist(pick,o["xy"]))
        duration=7+math.dist(pick,(0,0))/60
        clock+=duration
        event("approach", xy=pick, commanded_tip_z=z)
        lo,hi=SPECS[obj["kind"]][2:]
        penetration=canvas+obj["h"]-z
        if z < canvas+min_clearance:
            outcome="floor_margin"
        elif math.dist(pick,obj["xy"])>9 or not 1.5<=penetration<=.85*obj["h"]:
            outcome="miss"
        elif not lo+obj["offset"]<=grip<=hi+obj["offset"]:
            outcome="grip_miss"
        else:
            outcome="held"
        event("grasp",result=outcome)
        reward=-1.
        if outcome=="held":
            clock+=3
            event("lift",tip_z=100)
            dest=PADS[label]
            clock+=math.dist(pick,dest)/45+3
            event("transport", target=dest, color=COLORS[label])
            # Fixed pad release followed by material-dependent settling.
            spread={"paper":7,"vinyl":10,"plastic":12}[obj["kind"]]
            if field_rules:
                contact = (dest[0] + rng.gauss(0, spread * .65),
                           dest[1] + rng.gauss(0, spread * .65))
                obj["xy"] = contact
                event("first_contact", xy=contact, observed_inside=on_pad(contact, label))
                verified = any(d["label"] == label and on_pad(d["xy"], label)
                               for d in inspect(items, rng, model["centers"]))
                if on_pad(contact, obj["kind"]) and obj["kind"] not in credited:
                    credited.add(obj["kind"])
                    if len(credited) == 3 and on_complete is not None:
                        on_complete(clock)
                if verified:
                    expected.add(label)
                obj["xy"] = (contact[0] + rng.gauss(0, spread), contact[1] + rng.gauss(0, spread))
                origin = dest
            else:
                obj["xy"] = (dest[0] + rng.gauss(0, spread), dest[1] + rng.gauss(0, spread))
            event("release", settled_xy=obj["xy"])
            clock+=4
            if not field_rules:
                verified = any(d["label"] == label and on_pad(d["xy"], label)
                               for d in inspect(items, rng, model["centers"]))
            event("verify",observed_on_pad=verified)
            # Only the identity and grasp outcome train the pickup policy.
            reward = 2. if obj["kind"] == label else -1.
        else:
            failures[outcome]+=1
            if outcome=="floor_margin": reward=-5.
            if field_rules and outcome in ("miss", "grip_miss") and math.dist(pick, obj["xy"]) <= 14:
                obj["xy"] = (obj["xy"][0] + rng.gauss(0, 6), obj["xy"][1] + rng.gauss(0, 6))
                if trace:
                    events[-1]["displaced"] = dict(kind=obj["kind"],xy=obj["xy"])
        if training:
            model["visits"][label][action]+=1
            q[action]+=(reward-q[action])/model["visits"][label][action]
        if outcome=="floor_margin" or clock>=360: break
    count = len(credited) if field_rules else sum(on_pad(o["xy"], o["kind"]) for o in items)
    event("end",sorted=count,elapsed_sim_s=round(clock,2),objects=items)
    return count,clock,failures,events


def train(n, seed, field_rules=False):
    rng=random.Random(seed)
    model=dict(centers=fit_camera(rng),height_priors={k:(s[0]+s[1])/2 for k,s in SPECS.items()},
               values={k:[0.]*len(ACTIONS) for k in MATERIALS},
               visits={k:[0]*len(ACTIONS) for k in MATERIALS},train_seed=seed,episodes=n,noise=dict(NOISE))
    for _ in range(n):
        episode(model, rng.getrandbits(64), training=True, field_rules=field_rules)
    return model


def evaluate(model, n, seed, baseline=False, field_rules=False):
    rng=random.Random(seed)
    counts=Counter()
    faults=Counter()
    times=[]
    completion_times = []
    for _ in range(n):
        count, t, fail, _ = episode(model, rng.getrandbits(64), baseline=baseline, field_rules=field_rules,
                                    on_complete=completion_times.append)
        counts[count]+=1
        faults.update(fail)
        if count==3: times.append(t)
    return dict(episodes=n, sorted_counts={i:counts[i] for i in range(4)},
                all_three_by_180=sum(t <= 180 for t in completion_times) if field_rules else None,
                all_three_under_360=sum(t<=360 for t in times),
                mean_success_sim_s=round(sum(times)/len(times),2) if times else None,
                failures=dict(faults))


def save(name,data):
    (ROOT/name).write_text(json.dumps(data,indent=2),encoding="utf-8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("train","evaluate","demo"))
    p.add_argument("--episodes",type=int,default=None)
    p.add_argument("--seed",type=int)
    p.add_argument("--pick-sigma",type=float)
    p.add_argument("--z-sigma",type=float)
    p.add_argument("--field-rules", action="store_true")
    a=p.parse_args()
    if a.pick_sigma is not None: NOISE["pick_sigma_mm"]=a.pick_sigma
    if a.z_sigma is not None: NOISE["z_sigma_mm"]=a.z_sigma
    if a.episodes is not None and a.episodes<1: p.error("episodes must be positive")
    seed=a.seed if a.seed is not None else {"train":77,"evaluate":177,"demo":277}[a.mode]
    if a.mode=="train":
        model=train(a.episodes or 3000,seed,field_rules=a.field_rules)
        save("model.json",model)
        print("Saved model.json")
    else:
        model=json.loads((ROOT/"model.json").read_text(encoding="utf-8"))
        if a.pick_sigma is None and a.z_sigma is None: NOISE.update(model.get("noise",{}))
        if a.mode=="evaluate":
            scores={k:evaluate(model,a.episodes or 500,seed,k=="random_action",a.field_rules)
                    for k in ("trained","random_action")}
            save("evaluation.json",dict(seed=seed,**scores))
            print(json.dumps(scores))
        else:
            count,t,_,events=episode(model,seed,trace=True,field_rules=a.field_rules)
            record = dict(seed=seed,events=events)
            save("episode.json",record)
            template = (ROOT/"replay_template.html").read_text(encoding="utf-8-sig")
            (ROOT/"replay.html").write_text(template.replace("EPISODE_DATA",json.dumps(record)),encoding="utf-8")
            print(f"{count}/3, {t:.1f} simulated seconds")
