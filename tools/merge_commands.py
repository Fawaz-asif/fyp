"""Dataset step 3c: put the AI-written commands back onto the drafts and build the finished training pairs.

    python tools/merge_commands.py --drafts dataset/drafts.jsonl --briefs dataset/briefs \
        --out dataset/pairs_generated.jsonl --per-draft 1

For each draft, takes the phrasings written for its brief (answers_XX.json), drops any phrasing that lost or
changed a fact (numbers, film / photo, clockwise / anticlockwise), and makes `--per-draft` pairs:
  {"input": {"command": "...", "scene": {...}, "drone": {...}}, "output": {...}}
Then run:  python tools/check_dataset.py dataset/pairs_generated.jsonl --fix
"""
import argparse, glob, json, os, random, re, sys
from collections import Counter

NUM_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
             "ten": 10, "twelve": 12, "fifteen": 15, "twenty": 20, "twenty five": 25, "twenty-five": 25, "thirty": 30,
             "thirty five": 35, "thirty-five": 35, "forty": 40, "forty five": 45, "forty-five": 45, "fifty": 50,
             "sixty": 60, "hundred": 100, "a hundred": 100, "one hundred": 100, "two hundred": 200,
             "five hundred": 500, "ninety": 90, "a hundred and twenty": 120, "hundred and twenty": 120,
             "one hundred and twenty": 120, "one twenty": 120, "eighty": 80, "seventy": 70, "forty-five": 45, "one eighty": 180, "a hundred and eighty": 180}
FILM = ("film", "record", "video", "shoot", "clip", "footage", "vid")
PHOTO = ("photo", "picture", "pic", "snap", "shot", "selfie")


def numbers(text):
    t = text.lower()
    found = {float(n) for n in re.findall(r"\d+(?:\.\d+)?", t)}
    for w, n in sorted(NUM_WORDS.items(), key=lambda kv: -len(kv[0])):
        if re.search(rf"\b{re.escape(w)}\b", t):
            found.add(float(n))
    return found


def problems(brief, cmd):
    """Facts from the brief that the command lost or changed (simple word checks)."""
    b, c = brief.lower(), cmd.lower()
    p = []
    missing = numbers(b) - numbers(c)
    if missing:
        p.append(f"number(s) {sorted(missing)} missing")
    if any(w in b for w in ("filming", "film it", "record it", "take a video", "film the whole")) and not any(w in c for w in FILM):
        p.append("filming missing")
    if ("photo" in b or "picture" in b) and not any(w in c for w in PHOTO):
        p.append("photo missing")
    if "anticlockwise" in b and not any(w in c for w in ("anticlockwise", "anti-clockwise", "counterclockwise", "counter-clockwise", "counter clockwise", "anti clockwise")):
        p.append("anticlockwise missing")
    if re.search(r"\bclockwise\b", b) and "anti" not in b and not re.search(r"(?<!anti)(?<!anti-)(?<!counter)(?<!counter-)(?<!counter )clockwise", c):
        p.append("clockwise missing")
    # don't add a destination the brief didn't have: "come back" must not become "come back to me / here"
    # ("for me" / "film it for me" is only filler and is fine)
    if not re.search(r"\b(me|my|here)\b", b) and re.search(r"\b(to me|towards me|back to me|here)\b", c):
        p.append("added 'me/here'")
    for d in ("left", "right"):
        if re.search(rf"\b{d}\b", b) and not re.search(rf"\b{d}\b", c):
            p.append(f"'{d}' missing")
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--drafts", default="dataset/drafts.jsonl")
    ap.add_argument("--briefs", default="dataset/briefs", help="folder with index.json and answers_XX.json")
    ap.add_argument("--out", default="dataset/pairs_generated.jsonl")
    ap.add_argument("--per-draft", type=int, default=1, help="pairs per draft (different phrasings)")
    ap.add_argument("--seed", type=int, default=5)
    a = ap.parse_args()
    rng = random.Random(a.seed)

    index = json.load(open(os.path.join(a.briefs, "index.json")))
    answers = {}
    for f in sorted(glob.glob(os.path.join(a.briefs, "answers_*.json"))):
        answers.update(json.load(open(f)))

    good, dropped, why = {}, 0, Counter()
    for brief, bid in index.items():
        keep = []
        for cmd in answers.get(bid, []):
            p = problems(brief, cmd)
            if p:
                dropped += 1
                why.update(x.split(" [")[0] for x in p)
                if dropped <= 10:
                    print(f"dropped ({'; '.join(p)}): {brief!r} -> {cmd!r}", file=sys.stderr)
            elif cmd.strip():
                keep.append(cmd.strip())
        good[brief] = keep

    pairs, no_cmd = [], 0
    for line in open(a.drafts):
        d = json.loads(line)
        cmds = good.get(d["brief"], [])
        if not cmds:
            no_cmd += 1
            continue
        for cmd in rng.sample(cmds, min(a.per_draft, len(cmds))):
            pairs.append({"input": {"command": cmd, "scene": d["input"]["scene"], "drone": d["input"]["drone"]},
                          "output": d["output"]})
    rng.shuffle(pairs)

    with open(a.out, "w") as f:
        for p in pairs:
            f.write(json.dumps(p) + "\n")

    have = sum(1 for b in index.values() if b in answers)
    print(f"briefs with answers: {have}/{len(index)}   phrasings dropped by the fact check: {dropped} {dict(why)}")
    print(f"drafts without a usable command (skipped): {no_cmd}")
    print(f"wrote {len(pairs)} pairs to {a.out}")
    print(f"next: python tools/check_dataset.py {a.out} --fix")


if __name__ == "__main__":
    main()