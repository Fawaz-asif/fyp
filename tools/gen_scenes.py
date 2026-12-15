"""Generate LLM inputs (scene + drone state) for the dataset, in input schema v1.2.

    python tools/gen_scenes.py --n 3000 --out dataset/scenes.jsonl \
        --real dataset/sweep1_scenes.jsonl dataset/sweep2_scenes.jsonl

What it makes
  * GENERATED scenes: people, landmarks, scene items and hazards (the list in Object_Detection_Pipeline.docx)
    placed around the drone at real sizes and distances, projected through a model of
    the drone camera (field of view + 20 deg downward tilt), so x, y and h always match real geometry.
    Regions (sky, water, grass, road, mountain, beach) are added as the schema's "regions" patches.
    The MIX of situations (empty, user out of view, crowds, low battery...) is chosen by design,
    not copied from the simulator, so the dataset doesn't inherit today's detection gaps.
  * REAL scenes (optional, --real): taken as they are from live_perception.py captures
    (every 5th line, so near-identical frames are skipped).

Every record is checked against schema/input_schema.json. The "command" is added later by the
command-writing step, so records here hold only scene + drone (+ bookkeeping fields).

Output, one JSON object per line:
  {"id": "g00001", "source": "gen" | "sim", "kind": "user_plus_others", "scene": {...}, "drone": {...}}
"""
import argparse, json, math, os, random, sys
from collections import Counter
from jsonschema import Draft202012Validator

HERE = os.path.dirname(os.path.abspath(__file__))
SCHEMA = json.load(open(os.path.join(HERE, "..", "schema", "input_schema.json")))
VALIDATE = Draft202012Validator(SCHEMA)

# ------------------------------------------------------------------ camera model (x500_mono_cam)
HFOV_DEG = 100.0        # horizontal field of view; check <horizontal_fov> in the mono_cam model if unsure
ASPECT = 960 / 1280     # image height / width
TILT_DEG = 20.0         # camera tilted down (Step 11: pitch 0.35 rad)
MIN_H = 0.03            # boxes smaller than this are not detected

# ------------------------------------------------------------------ the mix, chosen by design
KINDS = {                       # kind: share of generated scenes
    "empty":             0.10,  # nobody in view
    "user_only":         0.18,  # only the user
    "user_plus_others":  0.27,  # user + 1-4 others
    "crowd":             0.10,  # user + 5-9 others
    "close_pair":        0.05,  # user standing right next to someone of similar size
    "user_out_of_view":  0.17,  # user chosen earlier but not in view now
    "no_user_chosen":    0.13,  # people in view, nobody picked as the user yet
}
P_ON_GROUND = 0.15              # drone not yet in the air
P_LOW_BATTERY = 0.12            # battery under 25%
P_RECORDING = 0.20              # already recording (only when in the air)
USER_DIST = (3.0, 15.0)         # the user usually stands 3-15 m from the drone

# Vocabulary from Object_Detection_Pipeline.docx. Per label: real height range (m), distance range (m),
# height above ground of its bottom edge (m). Sizes make the boxes come out right through the camera model.
LANDMARKS = {   # open-vocabulary detector, on demand
    "statue":    ((2, 6),   (5, 40),   (0, 0)),
    "fountain":  ((1, 3),   (5, 35),   (0, 0)),
    "church":    ((10, 30), (20, 120), (0, 0)),
    "building":  ((6, 40),  (15, 120), (0, 0)),
    "tower":     ((15, 60), (30, 150), (0, 0)),
    "bridge":    ((5, 20),  (20, 120), (0, 0)),
    "monument":  ((3, 20),  (10, 80),  (0, 0)),
    "gate":      ((3, 8),   (8, 50),   (0, 0)),
    "waterfall": ((5, 40),  (30, 150), (0, 0)),
    "boat":      ((1, 4),   (10, 80),  (0, 0)),      # only when there is water
    "flag":      ((1, 2),   (8, 50),   (3, 8)),      # on a pole
}
SCENE_ITEMS = {
    "tree":      ((4, 15),  (5, 60),   (0, 0)),
    "rock":      ((0.5, 3), (4, 40),   (0, 0)),
    "bench":     ((0.5, 1), (3, 25),   (0, 0)),
    "animal":    ((0.3, 1.5), (3, 30), (0, 0)),
    "car":       ((1.4, 1.8), (5, 60), (0, 0)),
    "bicycle":   ((1.0, 1.2), (4, 30), (0, 0)),
}
HAZARDS = {     # important for "avoid or reject" examples
    "power line": ((0.2, 0.5), (8, 60), (8, 12)),
    "pole":       ((6, 10),  (5, 50),  (0, 0)),
    "fire":       ((0.5, 2), (5, 40),  (0, 0)),
    "bird":       ((0.2, 0.5), (5, 40), (3, 30)),
}
REGION_LABELS = ["sky", "water", "grass", "road", "mountain", "beach"]   # segmentation, on demand

P_OPEN_VOCAB = 0.65             # share of scenes where the open-vocabulary detector has run
P_LANDMARK = 0.6                #   ...of those, share with 1-2 landmarks
P_ITEMS = 0.6                   #   ...share with 1-3 scene items
P_HAZARD = 0.12                 #   ...share with a hazard
P_REGIONS = 0.5                 # share of scenes where segmentation has run


# ------------------------------------------------------------------ geometry
def project(altitude, dist, bearing_deg, z):
    """Image position (x, y in 0..1) of a ground point `dist` m away at `bearing_deg` from the camera's
    heading, at height z. None if behind the camera."""
    t = math.radians(TILT_DEG)
    b = math.radians(bearing_deg)
    f, r, u = dist * math.cos(b), dist * math.sin(b), z - altitude      # forward, right, up from camera
    depth = f * math.cos(t) - u * math.sin(t)
    up = f * math.sin(t) + u * math.cos(t)
    if depth < 0.3:
        return None
    tx = math.tan(math.radians(HFOV_DEG / 2))
    ty = tx * ASPECT
    return 0.5 + (r / depth) / (2 * tx), 0.5 - (up / depth) / (2 * ty)


def person_box(rng, altitude, dist, bearing):
    """Box of a standing person (x, y = centre, h = height), clipped to the image like a detector does."""
    height = rng.uniform(1.5, 1.9)
    feet, head = project(altitude, dist, bearing, 0.0), project(altitude, dist, bearing, height)
    if feet is None or head is None:
        return None
    x = (feet[0] + head[0]) / 2
    top, bottom = max(0.0, min(feet[1], head[1])), min(1.0, max(feet[1], head[1]))
    h = bottom - top
    if not (0.01 < x < 0.99) or h < MIN_H or bottom <= 0 or top >= 1:
        return None
    if h < 0.06 and rng.random() < 0.4:          # small people are often missed by the detector
        return None
    return x, (top + bottom) / 2, h


def thing_box(rng, altitude, spec, min_h=MIN_H):
    """Box of a non-person object with real size `spec` = (height range, distance range, bottom height range)."""
    (h0, h1), (d0, d1), (z0, z1) = spec
    half = HFOV_DEG / 2 - 3
    for _ in range(30):
        dist, bearing = rng.uniform(d0, d1), rng.uniform(-half, half)
        bottom = rng.uniform(z0, z1)
        lo, hi = project(altitude, dist, bearing, bottom), project(altitude, dist, bearing, bottom + rng.uniform(h0, h1))
        if lo is None or hi is None:
            continue
        x = (lo[0] + hi[0]) / 2
        top, bot = max(0.0, min(lo[1], hi[1])), min(1.0, max(lo[1], hi[1]))
        if 0.01 < x < 0.99 and bot - top >= min_h and bot > 0 and top < 1:
            return x, (top + bot) / 2, bot - top
    return None


def slug(label):
    return label.replace(" ", "_")


def horizon_y():
    """Image row of the horizon (straight ahead, far away) for the tilted camera."""
    ty = math.tan(math.radians(HFOV_DEG / 2)) * ASPECT
    return 0.5 - math.tan(math.radians(TILT_DEG)) / (2 * ty)


def make_regions(rng):
    """Sky above the horizon, optional mountains on it, and 1-2 ground types below (as the schema's regions)."""
    hz = min(0.9, max(0.05, horizon_y() + rng.uniform(-0.05, 0.05)))
    patches = []                                     # (label, x_min, x_max, y_min, y_max)
    if rng.random() < 0.3:                           # mountains along the horizon
        a = rng.uniform(0, 0.5); b = min(1.0, a + rng.uniform(0.3, 0.8)); top = hz - rng.uniform(0.06, 0.15)
        patches += [("sky", 0, 1, 0, top), ("mountain", a, b, top, hz)]
    else:
        patches.append(("sky", 0, 1, 0, hz))
    layout = rng.choice([["grass"], ["water"], ["road", "grass"], ["beach", "water"], ["grass", "water"], ["road"]])
    if len(layout) == 1:
        patches.append((layout[0], 0, 1, hz, 1))
    elif rng.random() < 0.5:                         # near / far split
        mid = rng.uniform(hz + 0.15, 0.85)
        patches += [(layout[1], 0, 1, hz, mid), (layout[0], 0, 1, mid, 1)]
    else:                                            # left / right split
        mid = rng.uniform(0.3, 0.7)
        patches += [(layout[0], 0, mid, hz, 1), (layout[1], mid, 1, hz, 1)]
    regions, counts = [], Counter()
    for label, x0, x1, y0, y1 in patches:
        area = (x1 - x0) * (y1 - y0)
        if area < 0.03:                              # schema: patches under ~3% are left out
            continue
        counts[label] += 1
        r2 = lambda v: round(min(1, max(0, v)), 2)
        regions.append({"id": f"{label}_{counts[label]}", "label": label, "x": r2((x0 + x1) / 2), "y": r2((y0 + y1) / 2),
                        "x_min": r2(x0), "x_max": r2(x1), "y_min": r2(y0), "y_max": r2(y1), "area": r2(area)})
    return regions[:10]


def add_things(rng, cam_alt, objects, has_water):
    """Landmarks, scene items and hazards found by the open-vocabulary detector."""
    counts = Counter()

    def add(label, spec, min_h=MIN_H):
        box = thing_box(rng, cam_alt, spec, min_h)
        if box:
            c = max(0.0, min(0.92, 0.38 + 1.5 * box[2] + rng.gauss(0, 0.1)))   # open-vocab: a bit less sure
            if c >= 0.35:
                counts[label] += 1
                objects.append(obj(f"{slug(label)}_{counts[label]}", label, box, c))

    if rng.random() < P_LANDMARK:
        names = [n for n in LANDMARKS if n != "boat" or has_water]
        for name in rng.sample(names, rng.randint(1, 2)):
            add(name, LANDMARKS[name])
    if rng.random() < P_ITEMS:
        for _ in range(rng.randint(1, 3)):
            name = rng.choice(list(SCENE_ITEMS))
            add(name, SCENE_ITEMS[name])
    if rng.random() < P_HAZARD:
        name = rng.choice(list(HAZARDS))
        add(name, HAZARDS[name], min_h=0.01)         # thin wires and birds are small but still reported


def conf_for(rng, h):
    """Bigger (closer) people get higher confidence, with noise; range about 0.35-0.95."""
    return max(0.0, min(0.95, 0.42 + 2.2 * h + rng.gauss(0, 0.08)))


def place_people(rng, altitude, count, near=None, dist_range=(3.0, 30.0)):
    """Return up to `count` boxes of people standing somewhere in view, dist_range metres away."""
    boxes, tries = [], 0
    half = HFOV_DEG / 2 - 3
    while len(boxes) < count and tries < count * 40:
        tries += 1
        if near:                                   # stand next to an existing person (close_pair)
            dist, bearing = near[0] + rng.uniform(-0.6, 0.6), near[1] + rng.uniform(-3, 3)
        else:
            dist = rng.uniform(max(dist_range[0], altitude * 0.6), max(dist_range[1], altitude * 0.6 + 2))
            bearing = rng.uniform(-half, half)
        box = person_box(rng, altitude, dist, bearing)
        if box:
            boxes.append((box, dist, bearing))
    return boxes


# ------------------------------------------------------------------ one generated scene
def drone_state(rng):
    on_ground = rng.random() < P_ON_GROUND
    if on_ground:
        alt = 0.0
    else:
        alt = round(rng.choice([rng.uniform(2, 6), rng.uniform(4, 12), rng.uniform(10, 25)]), 1)
    battery = rng.randint(5, 24) if rng.random() < P_LOW_BATTERY else rng.randint(25, 100)
    return {"in_air": not on_ground, "altitude_m": alt, "battery_pct": battery,
            "recording": (not on_ground) and rng.random() < P_RECORDING}


def obj(pid, label, box, c):
    x, y, h = box
    return {"id": pid, "label": label, "x": round(x, 2), "y": round(y, 2), "h": round(h, 2), "conf": round(c, 2)}


def gen_scene(rng, kind):
    drone = drone_state(rng)
    cam_alt = max(drone["altitude_m"], 0.3)        # on the ground the camera is still ~0.3 m up
    want_user = kind not in ("empty", "user_out_of_view", "no_user_chosen")
    others = {"empty": 0, "user_only": 0, "user_plus_others": rng.randint(1, 4), "crowd": rng.randint(5, 9),
              "close_pair": rng.randint(0, 2), "user_out_of_view": rng.randint(0, 4),
              "no_user_chosen": rng.randint(1, 4)}[kind]

    placed = place_people(rng, cam_alt, 1, dist_range=USER_DIST) if want_user else []
    if want_user and not placed:                     # couldn't fit the user in view: fall back
        kind, want_user = "user_out_of_view", False
    placed += place_people(rng, cam_alt, others)
    if kind == "close_pair" and placed:              # a second person right next to the user
        _, d, b = placed[0]
        placed += place_people(rng, cam_alt, 1, near=(d, b))

    # tracker IDs: numbered in order of first appearance; the user is often but not always person_1
    numbers = rng.sample(range(1, len(placed) + 6), len(placed) + 1)
    user_num = numbers.pop() if kind in ("user_out_of_view",) else None
    objects = []
    for i, (box, _, _) in enumerate(placed):
        n = numbers[i]
        c = conf_for(rng, box[2])
        is_user = want_user and i == 0
        if c < 0.35 and not is_user:                 # SceneBuilder rule 5: weak boxes are left out
            continue
        if is_user:
            user_num = n
            c = max(c, 0.35)
        objects.append(obj(f"person_{n}", "person", box, c))

    regions = make_regions(rng) if rng.random() < P_REGIONS else None
    if rng.random() < P_OPEN_VOCAB:
        add_things(rng, cam_alt, objects, has_water=bool(regions) and any(r["label"] == "water" for r in regions))

    if kind == "no_user_chosen" or (kind == "empty" and rng.random() < 0.5):
        user_id = None
    elif kind == "empty":
        user_id = f"person_{rng.randint(1, 4)}"      # user chosen earlier, nobody in view now
    else:
        user_id = f"person_{user_num}"

    # schema order: user first, then the rest by size (closest first)
    objects.sort(key=lambda o: (o["id"] != user_id, -o["h"], -o.get("conf", 0)))
    scene = {"objects": objects[:30]}
    if regions:
        scene["regions"] = regions
    scene["user_id"] = user_id
    return kind, scene, drone


# ------------------------------------------------------------------ real scenes from the simulator
def load_real(paths, every=5):
    out = []
    for p in paths:
        for i, line in enumerate(open(p)):
            if i % every:
                continue
            r = json.loads(line)
            scene, drone = r["scene"], dict(r["drone"])
            drone.setdefault("recording", False)
            drone["altitude_m"] = max(0.0, drone["altitude_m"])   # PX4 reads slightly below 0 on the ground
            vis = any(o["id"] == scene["user_id"] for o in scene["objects"])
            kind = ("empty" if not scene["objects"] else
                    "user_out_of_view" if scene["user_id"] and not vis else
                    "no_user_chosen" if scene["user_id"] is None else "user_plus_others"
                    if len(scene["objects"]) > 1 else "user_only")
            out.append((kind, scene, drone))
    return out


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=3000, help="total number of scenes")
    ap.add_argument("--out", default="dataset/scenes.jsonl")
    ap.add_argument("--real", nargs="*", default=[], help="scene files from live_perception.py")
    ap.add_argument("--real-share", type=float, default=0.2, help="max share of real scenes (0-1)")
    ap.add_argument("--seed", type=int, default=7, help="same seed = same dataset")
    a = ap.parse_args()
    rng = random.Random(a.seed)

    records = []
    real = load_real(a.real)
    rng.shuffle(real)
    real = [r for r in real if r[1]["objects"]][: int(a.n * a.real_share * 0.8)] + \
           [r for r in real if not r[1]["objects"]][: int(a.n * a.real_share * 0.2)]   # mostly non-empty
    for kind, scene, drone in real:
        records.append({"source": "sim", "kind": kind, "scene": scene, "drone": drone})

    names, weights = list(KINDS), list(KINDS.values())
    while len(records) < a.n:
        kind, scene, drone = gen_scene(rng, rng.choices(names, weights)[0])
        records.append({"source": "gen", "kind": kind, "scene": scene, "drone": drone})
    rng.shuffle(records)

    bad = 0
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w") as f:
        for i, r in enumerate(records, 1):
            errs = list(VALIDATE.iter_errors({"command": "x", "scene": r["scene"], "drone": r["drone"]}))
            if errs:
                bad += 1
                print(f"schema error in record {i}: {errs[0].message}", file=sys.stderr)
                continue
            f.write(json.dumps({"id": f"{'s' if r['source'] == 'sim' else 'g'}{i:05d}", **r}) + "\n")

    # ---- summary
    n = len(records)
    people = [sum(o["label"] == "person" for o in r["scene"]["objects"]) for r in records]
    vis = sum(any(o["id"] == r["scene"]["user_id"] for o in r["scene"]["objects"]) for r in records)
    pct = lambda k: f"{100 * k / n:.0f}%"
    print(f"wrote {n - bad} scenes to {a.out}  ({bad} failed the schema)")
    print("source:", dict(Counter(r["source"] for r in records)))
    print("kinds: ", {k: v for k, v in Counter(r["kind"] for r in records).most_common()})
    print(f"people per scene: 0 = {pct(people.count(0))}, 1-2 = {pct(sum(1 for p in people if 1 <= p <= 2))}, "
          f"3-5 = {pct(sum(1 for p in people if 3 <= p <= 5))}, 6+ = {pct(sum(1 for p in people if p >= 6))}")
    print(f"user in view: {pct(vis)}   no user chosen: {pct(sum(r['scene']['user_id'] is None for r in records))}")
    labels = Counter(o["label"] for r in records for o in r["scene"]["objects"] if o["label"] != "person")
    print("other objects:", dict(labels.most_common()))
    print("regions:", dict(Counter(g["label"] for r in records for g in r["scene"].get("regions", [])).most_common()),
          f"(in {pct(sum('regions' in r['scene'] for r in records))} of scenes)")
    print(f"on the ground: {pct(sum(not r['drone']['in_air'] for r in records))}   "
          f"battery < 25%: {pct(sum(r['drone']['battery_pct'] < 25 for r in records))}   "
          f"recording: {pct(sum(r['drone'].get('recording', False) for r in records))}")


if __name__ == "__main__":
    main()