"""Check a dataset of (input, output) pairs against the schemas (input v1.2, output v1.0) and the SPEC.md rules.

    python3 tools/check_dataset.py dataset/pairs.jsonl          # report problems
    python3 tools/check_dataset.py dataset/pairs.jsonl --fix    # also rewrite valid lines in canonical form
"""
import json, os, sys
from collections import Counter
from jsonschema import Draft202012Validator

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IN_V = Draft202012Validator(json.load(open(os.path.join(ROOT, "schema", "input_schema.json"))))
OUT_V = Draft202012Validator(json.load(open(os.path.join(ROOT, "schema", "shot_schema.json"))))

# Fixed key order for canonical form. Keys not listed go last, alphabetically.
KEY_ORDER = ["input", "output", "command", "scene", "drone", "objects", "user_id", "in_air", "altitude_m", "battery_pct",
             "recording", "mission_running", "regions", "response", "summary", "question", "options", "reason", "action", "type", "id", "label", "x", "y",
             "h", "x_min", "x_max", "y_min", "y_max", "area", "conf", "point", "to", "center", "points", "alt", "forward", "right", "up", "metres", "degrees", "radius",
             "distance", "rise", "direction", "seconds", "name", "aim", "mode", "pitch_deg", "path", "tilt_from", "tilt_to",
             "height", "duration_s", "speed", "easing", "target", "timing", "framing", "position", "subject_size",
             "lost_target", "steps"]
RANK = {k: i for i, k in enumerate(KEY_ORDER)}


def canon(obj):
    if isinstance(obj, dict):
        return {k: canon(obj[k]) for k in sorted(obj, key=lambda k: (RANK.get(k, len(RANK)), k))}
    if isinstance(obj, list):
        return [canon(v) for v in obj]
    return obj


def dumps(obj):
    return json.dumps(canon(obj), separators=(",", ":"), ensure_ascii=False)


def schema_problem(validator, obj):
    def leaves(errs):
        for x in errs:
            yield from (leaves(x.context) if x.context else [x])
    errs = list(validator.iter_errors(obj))
    if errs and isinstance(obj, dict) and obj.get("response") in ("execute", "clarify", "reject"):
        # check against the branch the output claims to be, so the message names the real problem
        branch = {"$ref": f"#/$defs/{obj['response']}", "$defs": validator.schema["$defs"]}
        errs = list(Draft202012Validator(branch).iter_errors(obj)) or errs
    if not errs:
        return None
    e = max(leaves(errs), key=lambda x: len(x.absolute_path))
    return f"{'/'.join(map(str, e.absolute_path)) or 'top'}: {e.message[:120]}"


def rule_problems(inp, out):
    """Automatic checks for the SPEC.md rules that can be checked by code."""
    p = []
    scene, drone = inp["scene"], inp["drone"]
    if drone.get("mission_running"):
        p.append("mission_running is true, but its behaviour is not decided yet: use false or leave it out")
    if out["response"] != "execute":
        return p
    steps = out["steps"]
    has_takeoff = steps[0]["action"] == "takeoff"
    if inp["drone"]["in_air"] and any(s["action"] == "takeoff" for s in steps):
        p.append("rule 4: takeoff while already in the air")
    if not inp["drone"]["in_air"] and not has_takeoff:
        p.append("rule 4: drone is on the ground but first step is not takeoff")
    if any(s["action"] == "takeoff" for s in steps[1:]):
        p.append("rule 4: takeoff must be the first step")
    obj_ids = {o["id"] for o in scene["objects"]}
    ids = obj_ids | {r["id"] for r in scene.get("regions", [])}
    user = scene.get("user_id")
    for t in [out.get("target")] + [s.get("target") for s in steps]:
        if t and "id" in t and t["id"] not in ids:
            if t["id"] == user:
                p.append(f"rule 12: user {user} is out of view (not in objects) -> should be clarify")
            else:
                p.append(f"rule 13/14: target id {t['id']} is not in the scene")
    rec = [s["action"] for s in steps if s["action"] in ("record_start", "record_stop")]
    already = 1 if drone.get("recording") else 0          # "stop recording" may stop a recording started earlier
    if rec and not (rec.count("record_start") + already == rec.count("record_stop")
                    or rec == ["record_start"] and not already):
        p.append("rule 6: record_start and record_stop don't pair up")
    if drone.get("recording") and rec[:1] == ["record_start"]:
        p.append("rule 6: already recording, record_start not allowed")
    alt, in_air = drone["altitude_m"], drone["in_air"]          # rule 17: never below 2 m while flying
    for s in steps:
        a = s["action"]
        if a == "takeoff": alt, in_air = s.get("alt", 5.0), True
        elif a == "climb": alt += s["metres"]
        elif a == "descend": alt -= s["metres"]
        elif a == "pedestal": alt += s.get("rise", 3.0)
        elif a in ("land", "return_home"): in_air = False
        if in_air and a in ("descend", "pedestal") and alt < 2.0:
            p.append(f"rule 17: {a} would leave the drone at {alt:.1f} m (minimum 2 m)")
            break
    safe = {"return_home", "land", "hold", "record_stop"}   # going home / landing is always allowed
    if inp["drone"]["battery_pct"] < 25 and not all(s["action"] in safe for s in steps):
        p.append("rule 3: battery below 25% should be a reject (only return_home / land allowed)")
    return p


def main(path, fix=False):
    lines = open(path, encoding="utf-8").read().splitlines()
    out_lines, bad, stats = [], 0, Counter()
    for n, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            pair = json.loads(line)
            problems = []
            if set(pair) != {"input", "output"}:
                problems.append("line must have exactly 'input' and 'output'")
            else:
                for name, v, obj in (("input", IN_V, pair["input"]), ("output", OUT_V, pair["output"])):
                    pr = schema_problem(v, obj)
                    if pr:
                        problems.append(f"{name} schema: {pr}")
                if not problems:
                    problems += rule_problems(pair["input"], pair["output"])
        except json.JSONDecodeError as e:
            problems, pair = [f"not valid JSON: {e}"], None
        if problems:
            bad += 1
            print(f"line {n}: " + "; ".join(problems))
            out_lines.append(line)
            continue
        o = pair["output"]
        stats["response:" + o["response"]] += 1
        for s in o.get("steps", []):
            stats["action:" + s["action"]] += 1
        out_lines.append(dumps(pair))
    total = len([l for l in lines if l.strip()])
    print(f"\n{total - bad}/{total} pairs valid")
    print("responses:", {k[9:]: v for k, v in sorted(stats.items()) if k.startswith("response:")})
    print("actions:  ", {k[7:]: v for k, v in sorted(stats.items(), key=lambda kv: -kv[1]) if k.startswith("action:")})
    if fix:
        open(path, "w", encoding="utf-8").write("\n".join(out_lines) + "\n")
        print(f"rewrote {path} in canonical form (invalid lines left unchanged)")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main(sys.argv[1], "--fix" in sys.argv)