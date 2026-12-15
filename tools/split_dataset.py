"""Dataset step 4b: split the pairs into training and validation files.

    python tools/split_dataset.py --pairs dataset/pairs_generated.jsonl --briefs dataset/briefs --val 0.1

The split is BY BRIEF: all phrasings of one brief (e.g. every way of saying "circle around me slowly")
go into the same file. So validation commands are never near-copies of training commands, and the
validation score shows how well the model handles wordings it has not seen.

Writes dataset/train.jsonl and dataset/val.jsonl and prints the mix of both.
"""
import argparse, glob, json, os, random
from collections import Counter, defaultdict

ap = argparse.ArgumentParser()
ap.add_argument("--pairs", default="dataset/pairs_generated.jsonl")
ap.add_argument("--briefs", default="dataset/briefs", help="folder with answers_XX.json (to know which brief a command came from)")
ap.add_argument("--val", type=float, default=0.1, help="share of briefs that go to validation")
ap.add_argument("--outdir", default="dataset")
ap.add_argument("--seed", type=int, default=13)
a = ap.parse_args()
rng = random.Random(a.seed)

# which brief each command was written for
brief_of = {}
for f in glob.glob(os.path.join(a.briefs, "answers_*.json")):
    for bid, cmds in json.load(open(f, encoding="utf-8")).items():
        for c in cmds:
            brief_of[c.strip()] = bid

pairs = [json.loads(l) for l in open(a.pairs, encoding="utf-8")]
groups = defaultdict(list)
for p in pairs:
    groups[brief_of.get(p["input"]["command"], "cmd:" + p["input"]["command"])].append(p)

# split per response type, so clarify and reject are fairly represented in validation too
by_resp = defaultdict(list)
for g, ps in groups.items():
    by_resp[Counter(p["output"]["response"] for p in ps).most_common(1)[0][0]].append(g)
val_groups = set()
for resp, gs in by_resp.items():
    rng.shuffle(gs)
    val_groups.update(gs[: round(len(gs) * a.val)])

train = [p for g, ps in groups.items() if g not in val_groups for p in ps]
val = [p for g, ps in groups.items() if g in val_groups for p in ps]
rng.shuffle(train); rng.shuffle(val)

for name, rows in (("train", train), ("val", val)):
    with open(os.path.join(a.outdir, f"{name}.jsonl"), "w", encoding="utf-8") as f:
        for p in rows:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    mix = Counter(p["output"]["response"] for p in rows)
    print(f"{name}: {len(rows)} pairs  " + ", ".join(f"{k} {100 * v / len(rows):.0f}%" for k, v in mix.most_common()))

shared = {p["input"]["command"] for p in train} & {p["input"]["command"] for p in val}
print(f"briefs: {len(groups) - len(val_groups)} train / {len(val_groups)} val   commands in both files: {len(shared)}")