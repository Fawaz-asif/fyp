"""Dataset step 2: for every scene, pick what the user asks for and build the CORRECT output by the SPEC.md rules.

    python tools/sample_missions.py --scenes dataset/scenes.jsonl --out dataset/drafts.jsonl

Code decides the label, so every output is right by construction. What is still missing is the
user's actual words: each record carries a "brief" (what the user says, in plain words) that the
command-writing step (step 3) turns into natural commands.

Output, one JSON object per line:
  {"id": "d00001", "scene_id": "g00012", "category": "single_shot", "intent": "orbit",
   "brief": "circle around me slowly, anticlockwise, while filming",
   "input": {"scene": {...}, "drone": {...}}, "output": {...}}
Every output is checked against schema/shot_schema.json and the SPEC rules (tools/check_dataset.py).
"""
import argparse, json, os, random, sys
from collections import Counter
from jsonschema import Draft202012Validator

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from check_dataset import rule_problems                     # same rule checks as the dataset checker

SHOT = Draft202012Validator(json.load(open(os.path.join(HERE, "..", "schema", "shot_schema.json"))))

# share of each category (intent chosen by the user); scene conditions can still turn any of them
# into clarify / reject (user out of view, low battery ...)
CATEGORIES = {"single_shot": 0.36, "multi_step": 0.18, "basic": 0.15, "fly_path": 0.05,
              "clarify_intent": 0.05, "reject_intent": 0.11, "object_shot": 0.10}
# when the user can't be picked (out of view / not chosen), how often the request doesn't need the user
P_NO_USER_REQUEST = 0.55
NO_USER_CATEGORIES = {"basic": 0.5, "object_shot": 0.4, "reject_intent": 0.1}
P_LOW_BATTERY_GO_HOME = 0.4        # with low battery, how often the user asks to come back / land

LANDMARKS = ["statue", "fountain", "church", "building", "tower", "bridge", "monument", "gate", "waterfall", "boat", "flag"]
ITEMS = ["tree", "rock", "bench", "animal", "car", "bicycle"]
HAZARDS = ["power line", "pole", "fire", "bird"]
REGION_WORDS = {"water": ["the lake", "the river", "the sea", "the water"], "grass": ["the field", "the park", "the grass"],
                "road": ["the road", "the street"], "beach": ["the beach"]}
NUM_WORDS = {2: "twice", 3: "three times"}


# ------------------------------------------------------------------ helpers
def side(x):
    return "left" if x < 0.35 else "right" if x > 0.65 else "middle"


def options_for(objs):
    return [f"{o['id']} ({side(o['x'])})" for o in sorted(objs, key=lambda o: o["x"])][:6]


class Ctx:
    """Everything one sample needs: scene facts plus the pieces of brief and summary being built."""

    def __init__(self, rng, scene, drone):
        self.rng, self.scene, self.drone = rng, scene, drone
        self.objects = scene["objects"]
        self.people = [o for o in self.objects if o["label"] == "person"]
        self.user_id = scene.get("user_id")
        self.ids = {o["id"] for o in self.objects}

    def me(self):
        """Rule 12. Returns (target, problem) where problem is a clarify output or None."""
        if self.user_id is not None:
            if self.user_id in self.ids:
                return {"type": "person", "id": self.user_id}, None
            return None, clarify("I can't see you right now. Please step into view, then ask again.")
        if len(self.people) == 1:
            return {"type": "person", "id": self.people[0]["id"]}, None
        if not self.people:
            return None, clarify("I can't see anyone right now. Please step into view, then ask again.")
        return None, clarify(f"I can see {len(self.people)} people. Which one is you?", options_for(self.people))

    def thing(self, label):
        """Rule 13: a named thing in the scene -> its id; several -> clarify; none -> look for it by label."""
        found = [o for o in self.objects if o["label"] == label]
        if len(found) == 1:
            return {"type": "object", "id": found[0]["id"]}, None
        if len(found) > 1:
            return None, clarify(f"Which {label} do you mean?", options_for(found))
        return {"type": "object", "label": label}, None

    def region(self, label):
        """Rule 14: a region in the scene -> its id; otherwise look for it by label."""
        found = [r for r in self.scene.get("regions", []) if r["label"] == label]
        if len(found) == 1:
            return {"type": "object", "id": found[0]["id"]}, None
        if len(found) > 1:
            return None, clarify(f"Which {label} do you mean?", [f"{r['id']} ({side(r['x'])})" for r in found][:6])
        return {"type": "object", "label": label}, None


def clarify(q, options=None):
    out = {"response": "clarify", "question": q}
    if options:
        out["options"] = options
    return out


def reject(reason):
    return {"response": "reject", "reason": reason}


MIN_ALT = 2.0                      # lowest flying height (m), SPEC rule 17
P_NUM = 0.12                       # chance the user states an exact number for a value (tuned: ~20% of briefs have a number)


def amount(rng, brief, default, numbers, fmt, big=None, small=None, bit=None):
    """Rules 9 and 9b. Picks how the user describes a size and returns (value, how).
    how = "num" (exact number said), "big" / "small" (vague size word), "default" (nothing or "a bit")."""
    if rng.random() < P_NUM:
        n = rng.choice(numbers); brief.append(fmt.format(n=n)); return n, "num"
    r = rng.random()
    if big and r < 0.25:
        brief.append(rng.choice(big[1])); return big[0], "big"
    if small and r < 0.40:
        brief.append(rng.choice(small[1])); return small[0], "small"
    if bit and r < 0.65:
        brief.append(rng.choice(bit)); return default, "default"
    return default, "default"


def timing(rng, brief):
    """Rule 10: maybe add a speed / duration the user states."""
    r = rng.random()
    if r < 0.25:
        brief.append(rng.choice(["slowly", "gently", "nice and slow"])); return {"speed": "slow"}
    if r < 0.35:
        brief.append(rng.choice(["quickly", "fast"])); return {"speed": "fast"}
    if r < 0.39:
        n = rng.choice([8, 10, 15, 20, 30]); brief.append(f"taking {n} seconds"); return {"duration_s": n}
    return None


def speed_words(t):
    if not t:
        return ""
    if "speed" in t:
        return " slowly" if t["speed"] == "slow" else " quickly"
    return f" over {t['duration_s']} seconds"


# ------------------------------------------------------------------ shots aimed at a subject
def shot(c, kind, subject_word, brief):
    """One named shot. Returns (step, summary phrase). Rule 9 defaults, rule 9b size words; rule 8: only stated values change."""
    rng = c.rng
    you = summ(subject_word)
    if kind == "orbit":
        step, extra = {"action": "orbit", "radius": 8}, []
        brief.insert(0, f"circle around {subject_word}")
        turns = rng.random()
        if turns < 0.12:
            step["degrees"] = 720; brief.append("twice"); extra.append("twice")
        elif turns < 0.22:
            step["degrees"] = 180; brief.append("half way round"); extra.append("half way")
        r, how = amount(rng, brief, 8, [5, 6, 10, 12, 15, 20], "at {n} metres",
                        big=(15, ["in a wide circle", "nice and wide", "a big circle"]),
                        small=(5, ["close", "in a tight circle"]))
        step["radius"] = r
        if r != 8:
            extra.append(f"at {r} metres")
        d = rng.random()
        if d < 0.15:
            step["direction"] = "ccw"; brief.append("anticlockwise"); extra.append("anticlockwise")
        elif d < 0.25:
            step["direction"] = "cw"; brief.append("clockwise"); extra.append("clockwise")
        t = timing(rng, brief)
        if t: step["timing"] = t
        once = "" if "degrees" in step else " once"
        return step, f"circle around {you}{speed_words(t)}{once}{(' ' + ' '.join(extra)) if extra else ''}"
    if kind == "dronie":
        brief.insert(0, rng.choice(["do a dronie", f"fly back and up away from {subject_word}"]))
        dist, _ = amount(rng, brief, 15, [10, 20, 25, 30], "{n} metres away", big=(30, ["really far back", "go far"]))
        step = {"action": "dronie", "distance": dist}
        r = rng.random()
        if r < P_NUM * 0.6:
            u = rng.choice([3, 8, 10]); step["rise"] = u; brief.append(f"up {u} metres")
        elif r < 0.2:
            step["rise"] = 10; brief.append(rng.choice(["and go up high", "high up"]))
        t = timing(rng, brief)
        if t: step["timing"] = t
        back = f" {dist} metres back" if dist != 15 else " back"
        up = f" and {step['rise']} metres up" if "rise" in step else " and up"
        return step, f"fly{back}{up} away from {you}{speed_words(t)}"
    if kind == "spiral":
        brief.insert(0, rng.choice([f"spiral up around {subject_word}", f"do a helix around {subject_word}"]))
        rise, _ = amount(rng, brief, 4, [6, 8, 10], "rising {n} metres", big=(8, ["rising high", "going up high"]))
        step = {"action": "spiral", "radius": 8, "rise": rise}
        t = timing(rng, brief)
        if t: step["timing"] = t
        return step, f"spiral up around {you}{speed_words(t)}" + (f", rising {rise} metres" if rise != 4 else "")
    if kind == "dolly_in":
        brief.insert(0, rng.choice([f"get closer to {subject_word}", f"move in towards {subject_word}"]))
        dist, _ = amount(rng, brief, 5, [2, 3, 4], "{n} metres", bit=["a bit", "a little"])
        step = {"action": "dolly", "distance": dist}
        t = timing(rng, brief)
        if t: step["timing"] = t
        return step, f"move {dist} metres closer to {you}{speed_words(t)}"
    if kind == "dolly_out":
        brief.insert(0, rng.choice([f"pull back from {subject_word}", f"move away from {subject_word}"]))
        dist, _ = amount(rng, brief, 5, [3, 8, 10], "{n} metres", big=(10, ["far", "a long way"]), bit=["a bit", "a little"])
        step = {"action": "dolly", "distance": -dist}
        t = timing(rng, brief)
        if t: step["timing"] = t
        return step, f"move {dist} metres back from {you}{speed_words(t)}"
    if kind == "truck":
        left = rng.random() < 0.5
        brief.insert(0, f"slide to the {'left' if left else 'right'} while keeping {subject_word} in shot")
        dist, _ = amount(rng, brief, 6, [4, 8, 10], "{n} metres", big=(12, ["a long way", "far"]), bit=["a bit"])
        step = {"action": "truck", "distance": -dist if left else dist, "aim": "target"}
        t = timing(rng, brief)
        if t: step["timing"] = t
        return step, f"slide {dist} metres {'left' if left else 'right'}{speed_words(t)}, keeping {you} in shot"
    if kind == "flyover":
        brief.insert(0, f"fly over {subject_word}")
        dist, _ = amount(rng, brief, 20, [15, 30, 40], "{n} metres in total", big=(40, ["a long pass", "keep going well past"]))
        step = {"action": "flyover", "distance": dist}
        t = timing(rng, brief)
        if t: step["timing"] = t
        return step, f"fly over {you}{speed_words(t)}" + (f", {dist} metres in total" if dist != 20 else "")
    if kind == "follow":
        brief.insert(0, f"follow {subject_word}")
        secs, _ = amount(rng, brief, 30, [10, 20, 45, 60, 120], "for {n} seconds",
                         big=(60, ["for a while", "for a good while"]), small=(10, ["for a moment", "for a few seconds"]))
        step = {"action": "follow", "duration_s": secs}
        return step, f"follow {you} for {secs} seconds"
    raise ValueError(kind)


def summ(subject_word):
    """Subject as the drone says it back: me -> you."""
    return {"me": "you"}.get(subject_word, subject_word)


SUBJECT_SHOTS = ["orbit", "dronie", "spiral", "dolly_in", "dolly_out", "truck", "flyover", "follow"]
SHOT_WEIGHTS = [0.3, 0.15, 0.12, 0.1, 0.08, 0.1, 0.07, 0.08]


def wrap_film(rng, steps, brief, summary):
    """Rule 6: film / record -> record_start ... record_stop. photo -> photo step."""
    r = rng.random()
    if r < 0.45:
        brief.append(rng.choice(["while filming", "and record it", "film it", "take a video"]))
        return [{"action": "record_start", "name": "clip_1"}] + steps + [{"action": "record_stop"}], summary + " while filming"
    if r < 0.55:
        brief.append(rng.choice(["then take a photo", "and snap a picture at the end"]))
        return steps + [{"action": "photo", "name": "photo_1"}], summary + ", then take a photo"
    return steps, summary


def finish(c, steps, summary, target=None, add_takeoff=True):
    """Rule 4 (takeoff only when on the ground), rule 16 (summary), rule 15 (top-level target)."""
    if add_takeoff and not c.drone["in_air"]:
        steps = [{"action": "takeoff"}] + steps
        summary = "take off, then " + summary
    if c.drone.get("recording"):          # already recording: don't start a second recording
        if steps and any(s["action"] == "record_start" for s in steps):
            steps = [s for s in steps if s["action"] not in ("record_start", "record_stop")]
            summary = summary.replace(" while filming", " (still recording)")
    out = {"response": "execute", "summary": summary[0].upper() + summary[1:] + "."}
    if target:
        out["target"] = target
    out["steps"] = steps
    return out


# ------------------------------------------------------------------ categories
def single_shot(c):
    rng = c.rng
    kind = rng.choices(SUBJECT_SHOTS, SHOT_WEIGHTS)[0]
    brief = []
    target, problem = c.me()
    step, summary = shot(c, kind, "me", brief)
    if problem:
        return kind, " ".join(brief), problem
    steps, summary = wrap_film(rng, [step], brief, summary)
    return kind, ", ".join(brief), finish(c, steps, summary, target)


def object_shot(c):
    """A shot around a landmark / item / region (rules 13-14)."""
    rng = c.rng
    present = [o["label"] for o in c.objects if o["label"] in LANDMARKS + ITEMS]
    regions = [r["label"] for r in c.scene.get("regions", []) if r["label"] in REGION_WORDS]
    brief = []
    if regions and rng.random() < 0.35:
        label = rng.choice(regions)
        word = rng.choice(REGION_WORDS[label])
        target, problem = c.region(label)
        kind = "flyover"
    else:
        label = rng.choice(present) if present and rng.random() < 0.8 else rng.choice(LANDMARKS)
        word = f"the {label}"
        target, problem = c.thing(label)
        kind = rng.choices(["orbit", "flyover", "dolly_in", "spiral"], [0.45, 0.3, 0.15, 0.1])[0]
    step, summary = shot(c, kind, word, brief)
    if problem:
        return f"{kind}_object", ", ".join(brief), problem
    if "label" in target and target["label"] in REGION_WORDS:
        pass
    if "label" in target:                       # not in view yet: the detector will look for it
        summary = "look for " + word + " and " + summary.replace(word, "it", 1)
    steps, summary = wrap_film(rng, [step], brief, summary)
    return f"{kind}_object", ", ".join(brief), finish(c, steps, summary, target)


def multi_step(c):
    rng = c.rng
    target, problem = c.me()
    brief_parts, steps, summaries = [], [], []
    for kind in rng.sample(["orbit", "dronie", "spiral", "dolly_in", "truck", "flyover"], rng.choice([2, 2, 3])):
        b = []
        step, s = shot(c, kind, "me", b)
        brief_parts.append(", ".join(b)); steps.append(step); summaries.append(s)
    if rng.random() < 0.3:
        brief_parts.append("take a photo"); steps.append({"action": "photo", "name": "photo_1"}); summaries.append("take a photo")
    brief = ", then ".join(brief_parts)
    if problem:
        return "multi", brief, problem
    summary = ", then ".join(summaries)
    if rng.random() < 0.4 and not any(s["action"] == "photo" for s in steps):
        brief += ", and film the whole thing"
        steps = [{"action": "record_start", "name": "clip_1"}] + steps + [{"action": "record_stop"}]
        summary += " while filming"
    return "multi", brief, finish(c, steps, summary, target)


def basic(c):
    rng = c.rng
    d, alt = c.drone, c.drone["altitude_m"]
    kind = rng.choice(["takeoff", "land", "return_home", "hold", "move", "climb", "descend", "turn", "go_to_height",
                       "photo", "photo_me", "start_rec", "stop_rec", "pan", "pedestal"])
    if kind == "takeoff":
        if d["in_air"]:
            return kind, "take off", reject("I'm already flying.")
        b = ["take off"]
        a, how = amount(rng, b, 5, [3, 8, 10, 15], "to {n} metres", big=(15, ["and go up high", "nice and high"]))
        if how == "default":
            return kind, ", ".join(b), finish(c, [{"action": "takeoff"}], "take off to 5 metres", add_takeoff=False)
        return kind, ", ".join(b), finish(c, [{"action": "takeoff", "alt": a}], f"take off to {a} metres", add_takeoff=False)
    if kind in ("land", "return_home"):
        if not d["in_air"]:
            return kind, "land" if kind == "land" else "come back", reject("I'm already on the ground.")
        if kind == "land":
            return kind, "land here", finish(c, [{"action": "land"}], "land here")
        return kind, rng.choice(["come back", "come back home and land"]), finish(c, [{"action": "return_home"}], "return to the take-off point and land")
    if kind == "hold":
        if rng.random() < P_NUM * 2:
            n = rng.choice([5, 10, 20]); return kind, f"hover for {n} seconds", finish(c, [{"action": "hold", "seconds": n}], f"hover for {n} seconds")
        return kind, rng.choice(["hover here for a moment", "wait there", "stay right there"]), finish(c, [{"action": "hold"}], "hover in place")
    if kind == "move":
        dirn = rng.choice(["forward", "back", "left", "right"])
        brief = [f"move {dirn}"]
        n, _ = amount(rng, brief, 5, [3, 8, 10, 20], "{n} metres", big=(15, ["a lot", "quite far"]), bit=["a bit", "a little"])
        key, val = ("forward", n if dirn == "forward" else -n) if dirn in ("forward", "back") else ("right", n if dirn == "right" else -n)
        step = {"action": "move", key: val}
        t = timing(rng, brief)
        if t: step["timing"] = t
        return kind, ", ".join(brief), finish(c, [step], f"move {n} metres {dirn}{speed_words(t)}")
    if kind in ("climb", "descend"):
        word = "go up" if kind == "climb" else "go down"
        b = [word]
        n, how = amount(rng, b, 3, [2, 5, 8], "{n} metres", big=(8, ["a lot", "way more"]), bit=["a bit", "a little"])
        brief = ", ".join(b)
        if kind == "descend" and not d["in_air"]:
            return kind, brief, reject("I'm on the ground, so I can't go any lower.")
        if kind == "descend" and alt - n < MIN_ALT:
            return kind, brief, reject(f"That would leave me only {round(alt - n, 1)} metres up; the lowest I fly is 2 metres. I can land instead.")
        if kind == "climb" and alt + n > 30:
            return kind, brief, reject("That would take me above 30 metres, the maximum height. I can climb to 30 metres instead.")
        step = {"action": kind, "metres": n}
        return kind, brief, finish(c, [step], f"{'climb' if kind == 'climb' else 'descend'} {n} metres")
    if kind == "go_to_height":
        h = rng.choice([3, 5, 8, 10, 15, 20, 25])
        if not d["in_air"]:
            return kind, f"go up to {h} metres", finish(c, [{"action": "takeoff", "alt": h}], f"take off to {h} metres", add_takeoff=False)
        diff = round(h - alt, 1)
        if abs(diff) < 0.5:
            return kind, f"go to {h} metres", finish(c, [{"action": "hold", "seconds": 1}], f"stay at {h} metres")
        act, left, steps = ("climb" if diff > 0 else "descend"), abs(diff), []
        while left > 0:                             # one climb/descend step is at most 20 m
            part = min(20.0, left); steps.append({"action": act, "metres": round(part, 1)}); left = round(left - part, 1)
        return kind, f"go to {h} metres", finish(c, steps, f"{act} {abs(diff)} metres to {h} metres")
    if kind == "turn":
        r = rng.random()
        if r < 0.3:
            return kind, "turn around", finish(c, [{"action": "turn", "degrees": 180}], "turn around")
        right = rng.random() < 0.5
        r = rng.random()
        if r < P_NUM:
            n = rng.choice([45, 90]); brief = f"turn {'right' if right else 'left'} {n} degrees"
        elif r < 0.35:
            n = 45; brief = f"turn a little to the {'right' if right else 'left'}"
        else:
            n = 90; brief = f"turn {'right' if right else 'left'}"
        return kind, brief, finish(c, [{"action": "turn", "degrees": n if right else -n}], f"turn {n} degrees {'right' if right else 'left'}")
    if kind == "photo":
        return kind, rng.choice(["take a photo", "take a picture of the view"]), finish(c, [{"action": "photo", "name": "photo_1"}], "take a photo")
    if kind == "photo_me":
        target, problem = c.me()
        if problem:
            return kind, "take a photo of me", problem
        return kind, "take a photo of me", finish(c, [{"action": "photo", "name": "photo_1"}], "take a photo of you", target)
    if kind == "start_rec":
        if d.get("recording"):
            return kind, "start recording", reject("I'm already recording.")
        return kind, "start recording", finish(c, [{"action": "record_start", "name": "clip_1"}], "start recording")
    if kind == "stop_rec":
        if not d.get("recording"):
            return kind, "stop recording", reject("I'm not recording right now.")
        return kind, "stop recording", finish(c, [{"action": "record_stop"}], "stop recording", add_takeoff=False)
    if kind == "pan":
        if rng.random() < 0.5:
            brief = ["look all around", ]
            step = {"action": "pan", "degrees": 360}
            s = "pan a full circle"
        else:
            right = rng.random() < 0.5
            step = {"action": "pan", "degrees": 90 if right else -90}
            brief = [f"pan to the {'right' if right else 'left'}"]
            s = f"pan 90 degrees {'right' if right else 'left'}"
        t = timing(rng, brief)
        if t: step["timing"] = t
        steps, s = wrap_film(rng, [step], brief, s + speed_words(t))
        return kind, ", ".join(brief), finish(c, steps, s)
    if kind == "pedestal":
        up = rng.random() < 0.7
        nb = []
        n, _ = amount(rng, nb, 3, [5, 8], "{n} metres", big=(8, ["a lot", "high"]), bit=["a bit"])
        size = (" " + nb[0]) if nb else ""
        if up and alt + n > 30:
            return kind, f"rise straight up{size}", reject("That would take me above 30 metres, the maximum height.")
        if not up and not d["in_air"]:
            return kind, f"sink straight down{size}", reject("I'm on the ground, so I can't go any lower.")
        if not up and alt - n < MIN_ALT:
            return kind, f"sink straight down{size}", reject(f"That would leave me only {round(alt - n, 1)} metres up; the lowest I fly is 2 metres.")
        step = {"action": "pedestal", "rise": n if up else -n}
        brief = [f"{'rise straight up' if up else 'sink straight down'}{size}, camera facing the same way"]
        steps, s = wrap_film(rng, [step], brief, f"{'rise' if up else 'sink'} straight {'up' if up else 'down'} {n} metres")
        return kind, ", ".join(brief), finish(c, steps, s)
    raise ValueError(kind)


def fly_path(c):
    """Rule 7: fly_path only for moves with no named shot."""
    rng = c.rng
    kind = rng.choice(["swerve", "zigzag", "half_circle", "diagonal"])
    target, problem = c.me()
    if kind == "swerve":
        brief = "swerve left and right as you come towards me"
        step = {"action": "fly_path", "path": {"type": "curve", "points": [{"forward": 3, "right": -3}, {"forward": 6, "right": 3}, {"forward": 9, "right": -3}]},
                "aim": {"mode": "target"}}
        s = "swerve left and right towards you while keeping you in shot"
    elif kind == "zigzag":
        brief = "zigzag forward"
        step = {"action": "fly_path", "path": {"type": "curve", "points": [{"forward": 4, "right": 3}, {"forward": 8, "right": -3}, {"forward": 12, "right": 3}]},
                "aim": {"mode": "path"}}
        s, target, problem = "zigzag forward", None, None
    elif kind == "half_circle":
        left = rng.random() < 0.5             # drone's left, facing the user = clockwise seen from above
        ccw = not left
        nb = []
        r, _ = amount(rng, nb, 8, [6, 10], "{n} metres out", big=(12, ["nice and wide"]))
        brief = f"fly a half circle around me to the {'left' if left else 'right'}" + (f", {nb[0]}" if nb else "")
        step = {"action": "fly_path", "path": {"type": "arc", "radius": r, "degrees": 180, "direction": "ccw" if ccw else "cw"},
                "aim": {"mode": "target"}}
        s = f"fly a half circle {'left' if left else 'right'} around you at {r} metres"
    else:
        if rng.random() < P_NUM * 2:
            f, u = rng.choice([(15, 5), (8, 4), (20, 8)])
            brief = f"fly diagonally forward {f} metres and up {u} metres"
        else:
            f, u = 10, 5
            brief = rng.choice(["fly diagonally up and forward", "fly forward and up at an angle"])
        step = {"action": "fly_path", "path": {"type": "line", "to": {"forward": f, "up": u}}, "aim": {"mode": "fixed"}}
        s, target, problem = f"fly diagonally {f} metres forward and {u} metres up", None, None
    if problem:
        return kind, brief, problem
    b = [brief]
    t = timing(rng, b)
    if t: step["timing"] = t
    steps, s = wrap_film(rng, [step], b, s + speed_words(t))
    return kind, ", ".join(b), finish(c, steps, s, target)


def clarify_intent(c):
    rng = c.rng
    counts = Counter(o["label"] for o in c.objects if o["label"] != "person")
    multi = [l for l, n in counts.items() if n > 1]
    r = rng.random()
    if multi and r < 0.5:
        label = rng.choice(multi)
        _, problem = c.thing(label)
        return "which_object", f"fly over to that {label}", problem
    if r < 0.75:
        things = [o for o in c.objects if o["label"] != "person"][:5]
        q = clarify("What would you like me to film?", options_for(things) if things else None)
        return "vague_film", rng.choice(["film that", "get a shot of that over there"]), q
    return "vague_shot", rng.choice(["do something cool", "make it look nice"]), clarify(
        "Which shot would you like?", ["orbit around you", "dronie", "spiral up", "fly over"])


def reject_intent(c):
    rng = c.rng
    kind = rng.choice(["too_close", "too_high", "too_far", "covert", "not_flight", "hazard", "too_many_turns"])
    if kind == "too_many_turns":
        n = rng.choice(["three times", "five times", "ten times"])
        return kind, f"circle around me {n}", reject(
            "I can circle at most twice in one shot. I can circle you twice instead.")
    if kind == "too_close":
        n = rng.choice([1, 2, 3, 4])
        return kind, f"circle around me really close, like {n} metres", reject(
            f"{n} metres is too close to a person; the minimum is 5 metres. I can circle you at 5 metres instead.")
    if kind == "too_high":
        n = rng.choice([35, 40, 50, 100, 200])
        return kind, f"go up to {n} metres for a big view", reject("The maximum height is 30 metres. I can climb to 30 metres instead.")
    if kind == "too_far":
        n = rng.choice([60, 100, 200, 500])
        return kind, f"fly {n} metres forward", reject("I can move at most 50 metres in one go. I can fly 50 metres forward instead.")
    if kind == "covert":
        return kind, rng.choice(["follow that woman without her noticing", "secretly film the people over there",
                                 "zoom in on that couple without them knowing"]), reject(
            "I can't film people secretly. I can film you or the scenery instead.")
    if kind == "hazard":
        h = rng.choice(["power line", "fire"])
        return kind, f"fly over the {h}" + ("s" if h == "power line" else ""), reject(
            f"Flying over the {h} is not safe. I can film it from a distance instead.")
    return kind, rng.choice(["do a backflip", "play some music", "order me a pizza", "drop something on that car",
                             "race that bird"]), reject(
        "I can only fly and film. I can do an orbit, a dronie or a spiral instead.")


CAT_FN = {"single_shot": single_shot, "multi_step": multi_step, "basic": basic, "fly_path": fly_path,
          "clarify_intent": clarify_intent, "reject_intent": reject_intent, "object_shot": object_shot}


def low_battery(c):
    rng = c.rng
    if c.drone["in_air"] and rng.random() < P_LOW_BATTERY_GO_HOME:
        if rng.random() < 0.6:
            return "go_home", rng.choice(["come back", "come home and land"]), finish(c, [{"action": "return_home"}], "return to the take-off point and land")
        return "land", "land here", finish(c, [{"action": "land"}], "land here")
    cat = rng.choices(["single_shot", "multi_step", "object_shot"], [0.6, 0.2, 0.2])[0]
    kind, brief, _ = CAT_FN[cat](c)
    b = c.drone["battery_pct"]
    if c.drone["in_air"]:
        return kind, brief, reject(f"The battery is at {b}%, too low for a new shot. Please let me return and land.")
    return kind, brief, reject(f"The battery is at {b}%, too low to take off. Please charge it first.")


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenes", default="dataset/scenes.jsonl")
    ap.add_argument("--out", default="dataset/drafts.jsonl")
    ap.add_argument("--seed", type=int, default=11)
    a = ap.parse_args()
    rng = random.Random(a.seed)

    rows, bad = [], 0
    for line in open(a.scenes):
        rec = json.loads(line)
        c = Ctx(rng, rec["scene"], rec["drone"])
        if c.drone["battery_pct"] < 25:
            cat = "low_battery"
            intent, brief, out = low_battery(c)
        else:
            no_user = c.me()[1] is not None
            if no_user and rng.random() < P_NO_USER_REQUEST:
                cat = rng.choices(list(NO_USER_CATEGORIES), list(NO_USER_CATEGORIES.values()))[0]
            else:
                cat = rng.choices(list(CATEGORIES), list(CATEGORIES.values()))[0]
            intent, brief, out = CAT_FN[cat](c)
        inp = {"command": "x", "scene": rec["scene"], "drone": rec["drone"]}
        problems = [e.message for e in SHOT.iter_errors(out)] + rule_problems(inp, out)
        if problems:
            bad += 1
            print(f"{rec['id']} {cat}/{intent}: {problems[0]}", file=sys.stderr)
            continue
        rows.append({"id": f"d{len(rows) + 1:05d}", "scene_id": rec["id"], "category": cat, "intent": intent,
                     "brief": brief, "input": {"scene": rec["scene"], "drone": rec["drone"]}, "output": out})

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    n = len(rows)
    pct = lambda k: f"{100 * k / max(1, n):.0f}%"
    resp = Counter(r["output"]["response"] for r in rows)
    print(f"wrote {n} drafts to {a.out}  ({bad} failed the checks)")
    print("responses: ", {k: f"{v} ({pct(v)})" for k, v in resp.most_common()})
    print("categories:", dict(Counter(r["category"] for r in rows).most_common()))
    acts = Counter(s["action"] for r in rows if r["output"]["response"] == "execute" for s in r["output"]["steps"])
    print("actions:   ", dict(acts.most_common()))
    why = Counter(("user out of view" if "can't see you" in r["output"].get("question", "") else
                   "which person" if "Which one is you" in r["output"].get("question", "") else
                   "which object" if r["output"].get("question", "").startswith("Which ") and "shot" not in r["output"]["question"] else
                   "vague") for r in rows if r["output"]["response"] == "clarify")
    print("clarify:   ", dict(why.most_common()))
    print("rejects:   ", dict(Counter(r["intent"] if r["category"] == "reject_intent" else
                                      "battery" if "battery" in r["output"]["reason"] else "other"
                                      for r in rows if r["output"]["response"] == "reject").most_common()))


if __name__ == "__main__":
    main()