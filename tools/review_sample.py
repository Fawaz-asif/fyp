"""Dataset step 4a: pick a sample of pairs and write them as a spreadsheet for a human check.

    python tools/review_sample.py --pairs dataset/pairs_generated.jsonl --n 200 --out dataset/review_200.csv

Open the CSV in Excel / Google Sheets / LibreOffice. For each row, read the command and the mission and put
"y" (matches) or "n" (wrong) in the "ok" column, with a short note when it's wrong. Then:
    python tools/review_sample.py --score dataset/review_200.csv
prints the error rate and the wrong rows, grouped by reason.
"""
import argparse, csv, json, random, sys
from collections import Counter


def scene_text(inp):
    sc, d = inp["scene"], inp["drone"]
    people = [o for o in sc["objects"] if o["label"] == "person"]
    uid = sc.get("user_id")
    user = "none chosen" if uid is None else ("in view" if any(o["id"] == uid for o in sc["objects"]) else "OUT OF VIEW")
    things = Counter(o["label"] for o in sc["objects"] if o["label"] != "person")
    regions = ", ".join(sorted({r["label"] for r in sc.get("regions", [])}))
    return (f"{len(people)} people, user {user}" + (f" ({uid})" if uid else ""),
            ", ".join(f"{n}x {l}" if n > 1 else l for l, n in things.items()) or "-",
            regions or "-",
            f"{'in air ' + str(d['altitude_m']) + ' m' if d['in_air'] else 'ON GROUND'}, battery {d['battery_pct']}%"
            + (", RECORDING" if d.get("recording") else ""))


def mission_text(out):
    if out["response"] == "clarify":
        return out["question"] + (("  options: " + "; ".join(out["options"])) if out.get("options") else "")
    if out["response"] == "reject":
        return out["reason"]
    steps = []
    for s in out["steps"]:
        args = ", ".join(f"{k}={json.dumps(v)}" for k, v in s.items() if k not in ("action", "name"))
        steps.append(f"{s['action']}({args})" if args else s["action"])
    tgt = out.get("target")
    t = (" | target: " + (tgt.get("id") or "label " + tgt.get("label", ""))) if tgt else ""
    return " -> ".join(steps) + t


def make(a):
    rows = [json.loads(l) for l in open(a.pairs)]
    rng = random.Random(a.seed)
    by = {"execute": [], "clarify": [], "reject": []}
    for r in rows:
        by[r["output"]["response"]].append(r)
    # at least 25% clarify + reject each, so the rarer answers get checked properly
    want = {"clarify": a.n // 4, "reject": a.n // 4}
    want["execute"] = a.n - want["clarify"] - want["reject"]
    sample = []
    for k, n in want.items():
        sample += rng.sample(by[k], min(n, len(by[k])))
    rng.shuffle(sample)
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["n", "command", "people / user", "objects", "regions", "drone", "response", "mission / answer", "ok (y/n)", "note"])
        for i, r in enumerate(sample, 1):
            w.writerow([i, r["input"]["command"], *scene_text(r["input"]), r["output"]["response"],
                        mission_text(r["output"]), "", ""])
    print(f"wrote {len(sample)} rows to {a.out}  (execute {want['execute']}, clarify {want['clarify']}, reject {want['reject']})")


def score(path):
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    done = [r for r in rows if r["ok (y/n)"].strip().lower() in ("y", "n")]
    bad = [r for r in done if r["ok (y/n)"].strip().lower() == "n"]
    if not done:
        sys.exit("no rows marked yet")
    print(f"checked {len(done)}/{len(rows)}, wrong {len(bad)} = {100 * len(bad) / len(done):.1f}%")
    print("by response:", dict(Counter(r["response"] for r in bad)))
    for r in bad:
        print(f"  #{r['n']} [{r['response']}] {r['command']!r} -> {r['mission / answer'][:80]}  NOTE: {r['note']}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default="dataset/pairs_generated.jsonl")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--out", default="dataset/review_200.csv")
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--score", help="a filled-in review CSV to score")
    a = ap.parse_args()
    score(a.score) if a.score else make(a)