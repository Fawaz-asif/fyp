"""Fix review findings in existing drafts without re-running the sampler (so the AI-written commands still match).

    python tools/patch_drafts.py --drafts dataset/drafts.jsonl

  1. Half circles: "left" was mapped to ccw. Facing the user, the drone's left is CLOCKWISE seen from above.
     -> flips the arc direction of every half_circle draft.
  2. Minimum height 2 m (SPEC rule 17): a descend / pedestal-down that would leave the drone below 2 m
     -> becomes a reject.
Writes the file in place and keeps a backup as drafts.jsonl.bak.
"""
import argparse, json, shutil

MIN_ALT = 2.0

ap = argparse.ArgumentParser()
ap.add_argument("--drafts", default="dataset/drafts.jsonl")
a = ap.parse_args()

shutil.copy(a.drafts, a.drafts + ".bak")
rows = [json.loads(l) for l in open(a.drafts)]
flipped = too_low = 0

for r in rows:
    out = r["output"]
    if out["response"] != "execute":
        continue
    # 1. half-circle direction
    if r["intent"] == "half_circle":
        for s in out["steps"]:
            if s["action"] == "fly_path" and s["path"]["type"] == "arc":
                s["path"]["direction"] = "cw" if s["path"]["direction"] == "ccw" else "ccw"
                flipped += 1
    # 2. minimum height: follow the altitude through the steps
    d = r["input"]["drone"]
    alt, in_air, low = d["altitude_m"], d["in_air"], None
    for s in out["steps"]:
        act = s["action"]
        if act == "takeoff":
            alt, in_air = s.get("alt", 5.0), True
        elif act == "climb":
            alt += s["metres"]
        elif act == "descend":
            alt -= s["metres"]
        elif act == "pedestal":
            alt += s.get("rise", 3.0)
        elif act == "spiral":
            alt += s.get("rise", 4.0)
        elif act in ("land", "return_home"):
            in_air = False
        if in_air and act in ("descend", "pedestal") and alt < MIN_ALT:
            low = alt
            break
    if low is not None:
        r["output"] = {"response": "reject",
                       "reason": f"That would leave me only {round(max(low, 0), 1)} metres up; the lowest I fly is 2 metres. I can land instead."}
        too_low += 1

with open(a.drafts, "w") as f:
    for r in rows:
        f.write(json.dumps(r) + "\n")
print(f"half circles flipped: {flipped}   too-low descents turned into rejects: {too_low}")
print(f"backup: {a.drafts}.bak")