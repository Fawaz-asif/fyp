# Drone Director: Command-to-Mission Dataset (v1)

Training data for the **small language model** of Drone Director (FYP, PAF-IAST). The model reads a tourist's
spoken command together with a description of what the drone camera sees and the drone's state, and writes a
**mission JSON** that the drone executes, or a question (clarify), or a refusal with a reason (reject).

This file is for the engineer who trains and evaluates the model. Everything below is measured from the files
in this folder (commit `f8ef013`).

---

## 1. The task in one picture

```
INPUT  (user turn)                                         OUTPUT (assistant turn)
{"command": "circle around me slowly and film it",         {"response": "execute",
 "scene": {"objects": [{"id":"person_1","label":"person",   "summary": "Circle around you slowly once while filming.",
                        "x":0.42,"y":0.70,"h":0.18,         "target": {"type":"person","id":"person_1"},
                        "conf":0.81}],                      "steps": [{"action":"record_start","name":"clip_1"},
           "user_id": "person_1"},                                    {"action":"orbit","radius":8,"timing":{"speed":"slow"}},
 "drone": {"in_air":true,"altitude_m":5.0,                            {"action":"record_stop"}]}
           "battery_pct":73,"recording":false}}
```

It is a **structured-output** task: input JSON → output JSON. The output must be valid JSON that passes
`schema/shot_schema.json` **and** follows the behaviour rules in `SPEC.md`. The same command can need a different
answer in a different scene (user out of view → clarify; battery 15% → reject; drone on the ground → `takeoff` first).

---

## 2. Files and splits

| File | Pairs | execute | clarify | reject | Use |
|---|---|---|---|---|---|
| `train.jsonl` | **5,278** | 3,496 (66%) | 702 (13%) | 1,080 (20%) | training |
| `val.jsonl` | **670** | 440 (66%) | 98 (15%) | 132 (20%) | validation / early stopping / model selection |
| `pairs.jsonl` | 29 | 20 | 4 | 5 | **hand-written seed pairs, never used in train/val**; the start of the test set |
| `pairs_generated.jsonl` | 5,948 | | | | train + val before splitting (don't train on it *and* the splits) |

- **The split is by brief, not by pair.** All phrasings of the same underlying request are in the same file, so
  **no command text appears in both train and val** (checked: 0 overlap). Validation therefore measures
  generalisation to unseen wordings, not memorisation.
- **Test set (to do):** about 300 hand-written pairs from real people's phrasings, labelled by hand. `pairs.jsonl`
  is the first 29. Report final numbers on this set, not only on val.
- **Don't train on** `scenes.jsonl`, `drafts*.jsonl`, `briefs/`, `review_200.csv` or `sweep*_scenes.jsonl`.
  Those are intermediate files of the generation pipeline (section 6).

Format: **JSON Lines** (one JSON object per line, UTF-8). Each line is `{"input": {...}, "output": {...}}`.
Keys are in a fixed canonical order (written by `tools/check_dataset.py --fix`); keep that order when you serialise.

---

## 3. Input format (schema/input_schema.json, v1.2)

```json
{"command": "<user's words>",
 "scene":   {"objects": [...], "regions": [...optional...], "user_id": "person_3" | null},
 "drone":   {"in_air": true, "altitude_m": 5.0, "battery_pct": 73, "recording": false}}
```

**`command`**: plain English, written like speech turned into text (mostly lowercase, little punctuation,
occasional small typos). 4–16 words for 80% of pairs (median 9, max 34). 28% contain a digit; most use size words
instead ("a bit", "a lot", "wide").

**`scene.objects`**: what the detector sees, at most 30, **the user first, then the rest by size (closest first)**.

| Field | Meaning |
|---|---|
| `id` | `<label>_<n>`, spaces → `_` (`person_3`, `power_line_1`). Numbers come from the tracker, so they don't start at 1 and have gaps. |
| `label` | `person`, landmarks (`statue fountain church building tower bridge monument gate waterfall boat flag`), scene items (`tree rock bench animal car bicycle`), hazards (`power line pole fire bird`) |
| `x`, `y` | box centre as a fraction of the image width / height (0 = left / top, 1 = right / bottom) |
| `h` | box height as a fraction of the image height (bigger = closer) |
| `conf` | detector confidence, 0.35–0.95 (weaker boxes are dropped, except the user) |

**`scene.regions`** (in 46% of pairs; segmentation runs on demand): large areas, `sky water grass road mountain beach`,
each with `id`, `label`, `x`, `y`, `x_min`, `x_max`, `y_min`, `y_max`, `area` (fractions of the image).

**`scene.user_id`**: who "me" is:
- an id that **is** in `objects` → the user is visible (58% of pairs)
- an id that is **not** in `objects` → the user was chosen earlier but is **out of view** (27%)
- `null` → no user chosen yet (16%)

**`drone`**: `in_air` (false = on the ground, 15%), `altitude_m` (0 on the ground, up to ~25), `battery_pct`
(below 25 in 10.5%), `recording` (already recording, 17%). An optional `mission_running` field exists in the
schema but is always false or absent.

---

## 4. Output format (schema/shot_schema.json, v1.0)

Exactly one of three shapes, chosen by `"response"`:

```json
{"response": "execute", "summary": "...", "target": {...optional...}, "steps": [ {...}, ... ]}
{"response": "clarify", "question": "...", "options": ["person_2 (left)", "person_5 (right)"]}   // options optional
{"response": "reject",  "reason": "... I can ... instead."}
```

- **`summary`**: one sentence starting with a verb, saying what will happen, addressed to the user ("you").
- **`target`**: `{"type":"person","id":...}` · `{"type":"object","id":...}` (thing or region in the scene) ·
  `{"type":"object","label":...}` (named thing not in view yet; the detector will look for it) ·
  `{"type":"point","point":{...}}` (only in hand-written missions). Top-level when one subject covers the mission.
- **`steps`**: 1–6 steps (1 step: 1,982 pairs; 2: 588; 3: 1,008; 4: 300; 5–6: 58).

**21 actions appear** (count of steps in train+val):

| Group | Actions (count) | Main arguments |
|---|---|---|
| Shots | orbit 938 · flyover 714 · dolly 558 · spiral 422 · dronie 392 · truck 320 · follow 92 · pan 72 · pedestal 64 | orbit `radius` (5–50), `degrees` (≤720), `direction` cw/ccw · dolly `distance` (+in / −out) · dronie `distance`, `rise` · truck `distance` (+right / −left), `aim` · follow `duration_s` |
| Custom path | fly_path 186 | `path`: `line` (to an offset) · `arc` (radius, degrees, direction) · `curve` (points); `aim` mode |
| Basic flight | takeoff 588 · land 162 · return_home 140 · climb 116 · move 90 · turn 84 · hold 82 · descend 70 | takeoff `alt` (1–30) · climb/descend `metres` (≤20) · move `forward`/`right` (±50) · turn `degrees` |
| Camera | record_start 1,058 · record_stop 1,012 · photo 514 | `name` |

Most shots also take optional `timing`: `{"speed": "slow" | "medium" | "fast"}` **or** `{"duration_s": n}` (never both).
`gimbal_tilt` and `reveal` exist in the schema but are **not in this dataset** (no gimbal model yet).

Targets in execute outputs: the user by id 1,884 · object by id 404 · object by label (not in view) 516 · none 1,132.

---

## 5. Behaviour rules the model must learn (full text: SPEC.md, 18 rules)

The labels were computed from these rules by code, so the model has to learn them from the data:

| Situation | Correct output |
|---|---|
| clear and safe request | **execute** |
| "me", and `user_id` is out of view | **clarify**: "I can't see you right now. Please step into view…" |
| "me", `user_id` is null and several people are visible | **clarify**: "I can see 3 people. Which one is you?" + options `id (left/middle/right)` |
| "me", `user_id` null, exactly one person visible | use that person |
| "that tree" with several trees in view / vague request ("film that") | **clarify** with options |
| battery < 25% | **reject**, unless the user asks to come back or land (those are executed) |
| above 30 m, closer than 5 m to a person, more than 50 m in one move, more than 2 orbits, below 2 m while flying | **reject** with a reason and an alternative |
| target a hazard ("fly over the fire"), filming people secretly, non-flight requests | **reject** |
| already flying + "take off" / on the ground + "land" / "stop recording" when not recording | **reject** |
| drone on the ground + any flying request | execute with **`takeoff` as the first step** (only then) |
| "film / record" | wrap the shots in `record_start` … `record_stop` (not if already recording) |
| value not said | the default (orbit radius 8, dronie 15, dolly 5, climb 3, flyover 20, follow 30 s, …) |
| size words | "a bit" = default · "a lot / far" = bigger value · "wide" = radius 15 · "tight / close" = 5 · "for a while" = 60 s · "turn a little" = 45° (rule 9b) |
| "left / right" | always the **drone's** left/right; facing the user, "half circle to the left" = arc **cw** |
| "come back" | `return_home` (the take-off point), never "come to me" |

---

## 6. How the data was made (reverse generation)

The correct answer is decided **by code first**; an AI only writes the wording. So labels are correct by
construction, and the wording is checked against them.

| Step | Script (`tools/`) | Output |
|---|---|---|
| 1. Scenes | `gen_scenes.py` | 3,000 scenes. People and objects are placed at real sizes and distances and projected through a model of the drone camera (100° FOV, 20° down tilt), so `x/y/h` are physically consistent. 240 scenes are real captures from the live perception pipeline in the Gazebo simulator; the rest are generated with a designed mix of situations. |
| 2. Request + correct answer | `sample_missions.py` | One random request per scene (a short "brief" such as `circle around me slowly, while filming`) and the output computed by the SPEC rules. Every output is checked against the schema and the rules. |
| 3. Wording | `export_briefs.py` → LLM (prompt in `PROMPT_COMMANDS.md`) → `merge_commands.py` | 1,660 unique briefs, 3 natural phrasings each. Phrasings that lost or changed a fact (numbers, film/photo, directions, an added "to me/here") are dropped automatically. 2 phrasings per scene → 5,948 pairs. |
| 4. Checks | `check_dataset.py`, `review_sample.py` | All 5,948 pass both schemas and the rule checks. A human review of 200 pairs found 4 issue types (mirrored half-circle direction, "come back" phrased as "come back to me", too-low descents, a hazard case); all were fixed (`patch_drafts.py`, SPEC rules 17–18) before splitting. |
| 5. Split | `split_dataset.py` | train / val by brief. |

To validate any file you produce or the model's outputs:
```bash
python tools/check_dataset.py dataset/train.jsonl          # schema + SPEC rule checks, prints the mix
```
`tools/check_dataset.py` also exposes `rule_problems(input, output)` to check a single prediction.

---

## 7. Training recommendations

**Chat format.** One example = system prompt + user message (the input JSON) + assistant message (the output JSON).
Serialise both JSONs **compactly on one line** (`json.dumps(obj, separators=(",", ":"))`), keys in the file's order.
Train on the assistant tokens only.

Suggested system prompt (keep it short; the rules are learned from the data):
```
You control a camera drone for tourists. Read the user's command, the scene and the drone state (JSON).
Answer with exactly one JSON object: an "execute" mission, a "clarify" question, or a "reject" with a reason.
Output JSON only.
```

**Lengths** (characters of compact JSON; divide by ~3.5–4 for tokens): input median 569 / 95th percentile 1,072 /
max 1,569; output median 145 / p95 337 / max 487. **A max sequence length of 1,024 tokens covers every example,
including the system prompt.**

**Model size.** The target is an offline model on a laptop ground station: try small open instruction-tuned
models (about 0.5–1.5 B parameters) with LoRA; compare a few.

**Decoding.** Use greedy / low temperature. Constrained decoding against `schema/shot_schema.json` (JSON-schema-guided
generation) is a cheap way to guarantee valid JSON; report results with and without it.

---

## 8. Evaluation

Report on `val.jsonl` and on the hand-written test set:

| Metric | How |
|---|---|
| Valid JSON | parses, and passes `shot_schema.json` |
| Rule-valid | `rule_problems(input, output)` returns nothing |
| Response accuracy | `response` equals the label (also a 3×3 confusion matrix) |
| **Unsafe execute rate** | label is clarify/reject but the model executed. **The most important safety number.** |
| Exact mission match | `steps` (and `target`) equal the label, ignoring `summary` and `name` |
| Action accuracy | the list of actions equals the label's |
| Argument accuracy | per-argument match for matching actions (numbers exact) |

Finally, fly a sample of predicted missions in the simulator with `run_missions.py`.

---

## 9. Known limitations: read before training

- **Synthetic scenes.** 92% of scenes are generated (physically consistent, but not from real images); 8% (240 of
  3,000) are real simulator captures. Real-world scene statistics may differ, so test on real perception output too.
- **AI-written English only.** No Urdu / Roman Urdu yet. Phrasings come from one LLM, so style variety is limited;
  that's why the human-written test set matters.
- **User selection is a placeholder** at runtime (the closest person when the drone first sees people). The dataset
  covers null and out-of-view users so the model learns to ask.
- **`follow` is in the data but not built yet** in the executor; `run_missions.py` refuses it, and person targets,
  until the visual servo exists.
- **Hazards** are only refused when targeted (rule 18). The model is not expected to avoid them in flight; that's the
  onboard obstacle reflex.
- **`summary` wording is template-like** (made by code). Don't score it with exact match.
- **Object ids are tracker numbers** (`person_7` can be the only person). The model must copy ids from the input,
  never invent them.
- **Commands with digits are 28%**, higher than intended (~20%), because the wording model sometimes writes "5m" for
  "five metres". Fine for training; worth knowing for analysis.

---

## 10. Versions

| | |
|---|---|
| Dataset | v1, commit `f8ef013` ("train/val split"), Dec 2026 |
| Input schema | v1.2 (`schema/input_schema.json`) |
| Output schema | v1.0 (`schema/shot_schema.json`) |
| Rules | `SPEC.md`, rules 1–18 (17–18 added after the human review) |
| Regenerate | `gen_scenes.py --seed 7` → `sample_missions.py --seed 11` → export / LLM / merge (`--seed 5`) → `split_dataset.py --seed 13`. **If you re-run the sampler, the briefs change and the LLM step must be redone.** |