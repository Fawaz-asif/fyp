"""Dataset step 3a: collect the unique briefs from the drafts and split them into small files for the AI.

    python tools/export_briefs.py --drafts dataset/drafts.jsonl --outdir dataset/briefs --batch 200

Writes
  dataset/briefs/briefs_01.json, briefs_02.json, ...   {"b0001": "circle around me slowly, while filming", ...}
  dataset/briefs/index.json                              {"circle around me slowly, while filming": "b0001", ...}
Upload the briefs_XX.json files one by one to a new Claude chat together with PROMPT_commands.md, and save
each answer as dataset/briefs/answers_XX.json.
"""
import argparse, json, os

ap = argparse.ArgumentParser()
ap.add_argument("--drafts", default="dataset/drafts.jsonl")
ap.add_argument("--outdir", default="dataset/briefs")
ap.add_argument("--batch", type=int, default=200, help="briefs per file")
a = ap.parse_args()

briefs = []
seen = set()
for line in open(a.drafts):
    b = json.loads(line)["brief"]
    if b not in seen:
        seen.add(b)
        briefs.append(b)

os.makedirs(a.outdir, exist_ok=True)
index = {b: f"b{i:04d}" for i, b in enumerate(briefs, 1)}
json.dump(index, open(os.path.join(a.outdir, "index.json"), "w"), indent=1)

files = 0
for start in range(0, len(briefs), a.batch):
    files += 1
    chunk = {index[b]: b for b in briefs[start:start + a.batch]}
    json.dump(chunk, open(os.path.join(a.outdir, f"briefs_{files:02d}.json"), "w"), indent=1)

print(f"{len(briefs)} unique briefs -> {files} files of up to {a.batch} in {a.outdir}/")
print("next: upload briefs_01.json with PROMPT_commands.md to a new chat, save the answer as answers_01.json")