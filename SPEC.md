# Talk-to-Shoot command format (input v1.2, output v1.0)

The language model turns **one input** into **one output**. Both formats are fixed by JSON Schemas:

| | Schema | Checked by |
|---|---|---|
| Input (command + scene + drone state), v1.2 | `schema/input_schema.json` | `tools/check_dataset.py` |
| Output (mission / question / refusal), v1.0 | `schema/shot_schema.json` | `tools/check_dataset.py`, `run_missions.py` |

Changing either schema means a new version (v1.1, v2.0) and re-checking the whole dataset.

## Input

```json
{"command": "circle around me slowly with the lake behind me",
 "scene": {"objects": [{"id": "person_1", "label": "person", "x": 0.48, "y": 0.6, "h": 0.35, "conf": 0.91},
                       {"id": "fountain_1", "label": "fountain", "x": 0.8, "y": 0.55, "h": 0.2}],
           "regions": [{"id": "water_1", "label": "water", "x": 0.38, "y": 0.43,
                        "x_min": 0.0, "x_max": 0.79, "y_min": 0.35, "y_max": 0.52, "area": 0.12}],
           "user_id": "person_1"},
 "drone": {"in_air": true, "altitude_m": 4, "battery_pct": 82, "recording": false, "mission_running": false}}
```

- `objects`: things with clear edges, as boxes. `x`, `y` = box centre (0 = left/top, 1 = right/bottom); `h` = box height as a share of the image (bigger = closer). The user comes first.
- `regions` (v1.1, optional): areas without clear edges (sky, water, grass, road, mountain, clouds) from segmentation, with their edges and share of the image. Present only when segmentation has run.
- `user_id`: `null` = no user chosen yet. Once chosen it stays set; **if that ID is not in `objects`, the user is out of view** (v1.1).
- `drone.mission_running` (v1.2, optional): true while a mission is flying. How a new command is handled then is not decided, so the dataset always uses `false` or leaves it out.

## Output

Exactly one of:

```json
{"response": "execute", "summary": "...", "target": {...}, "steps": [...]}
{"response": "clarify", "question": "...", "options": ["...", "..."]}
{"response": "reject", "reason": "..."}
```

All actions, their parameters and limits are in `schema/shot_schema.json`.

## Rules for writing outputs (the dataset must follow these)

**Choosing the response**
1. **execute** when the request is clear and safe.
2. **clarify** when the subject is ambiguous (two people and no `user_id`; "that tree" with several trees) or something essential is missing. Keep the question short; give `options` when choosing between scene objects, e.g. `"person_1 (left)"`.
3. **reject** when the request is unsafe, impossible or not allowed: closer than 5 m to a person, above 30 m, further than 50 m in one move, battery below 25%, filming someone covertly, anything that isn't a flight or camera action. One plain sentence; suggest a safe alternative when there is one.

**Steps**
4. First step is `takeoff` **only if** `drone.in_air` is false. Never otherwise.
5. Do **not** add `land` or `return_home` unless the user asks. The executor lands at the end on its own.
6. "film / record / video" → wrap the shots in `record_start` … `record_stop`. "photo / picture" → a `photo` step.
7. Use a named shot (`orbit`, `dronie`, …) whenever one fits. Use `fly_path` only for moves with no named shot (swerves, figure-eights).

**Values**
8. Include only parameters the user stated or clearly implied. Leave out everything else (the executor has defaults).
9. When a required value isn't given, use these: orbit radius 8 · dronie distance 15 · dolly distance 5 · truck distance 6 · move forward 5 · climb/descend 3 · turn 90 · pedestal rise 3 · spiral radius 8, rise 4 · flyover distance 20 · takeoff alt 5.
9b. Size words map to fixed values (the user rarely says exact numbers):

    | Said | Value |
    |---|---|
    | nothing, "a bit", "a little" | the default from rule 9 |
    | "a lot", "way more", "far", "quite far" | climb/descend 8 · move 15 · dolly back 10 · truck 12 · dronie 30 |
    | "wide", "a big circle" / "close", "tight" | orbit radius 15 / 5 |
    | "high", "go up high" | takeoff alt 15 · dronie rise 10 · spiral rise 8 · pedestal 8 |
    | "a long pass" | flyover distance 40 |
    | "for a while" / "for a moment" | follow 60 s / 10 s (default 30 s) |
    | "turn a little" | 45 degrees |
    | "hover / wait" with no time | `hold` without `seconds` |
    | "diagonally up and forward" (no numbers) | fly_path line to forward 10, up 5 |
    | "half circle around me" (no radius) | fly_path arc radius 8 |
10. "slowly / gently" → `"timing": {"speed": "slow"}`; "quickly" → `"fast"`; "in 10 seconds" → `{"duration_s": 10}`. Nothing said → no `timing`.
11. Directions: "clockwise" → `cw`; "anticlockwise / counter-clockwise" → `ccw`; not said → leave out (default `cw`). "left" = negative `right`, "back" = negative `forward`, "down" = `descend`.

**Targets**
12. "me" → `{"type": "person", "id": <scene.user_id>}`. If `user_id` is null and exactly one person is visible, use that person. Several people and no `user_id` → clarify. If `user_id` is set but **not in `objects`**, the user is out of view → clarify ("I can't see you right now. Please step into view.").
13. A named thing that **is** in the scene → its `id`. A named thing that is **not** in the scene → `{"type": "object", "label": "<name>"}` (the detector will look for it).
14. Regions are mainly context ("with the lake behind me" changes nothing in the steps, only the summary may mention it). A move that is *about* a region ("fly over the lake") targets it by its ID: `{"type": "object", "id": "water_1"}`. Never invent a region that is not in the input.
15. One subject for the whole mission → top-level `target`. Put `target` inside a step only when that step's subject is different.

**Summary**
16. One sentence, starting with a verb, saying what will happen: "Circle around you slowly once while filming."

## Canonical form

Every output in the dataset is stored in **canonical form**: compact JSON, keys in a fixed order (`response`, `summary`, `target`, `steps`; inside a step `action` first, then parameters, then `target`, `timing`, `framing`). `python3 tools/check_dataset.py --fix` rewrites the file into this form. The same form is used for training, so the model learns one consistent way of writing.

## Dataset file

`dataset/pairs.jsonl`: one example per line, `{"input": {...}, "output": {...}}`.

    python3 tools/check_dataset.py dataset/pairs.jsonl        # check
    python3 tools/check_dataset.py dataset/pairs.jsonl --fix  # check and rewrite in canonical form

17. Directions and heights.
    - "left / right" always mean the drone's (camera's) left / right. Facing the user, moving to the drone's
      left around them is clockwise seen from above: "half circle to the left" = arc direction cw.
    - The lowest flying height is 2 m. A descend or pedestal that would go below 2 m is rejected
      ("I can land instead").
    - "come back / come home" = return_home (the take-off point). It never means "come to me".
18. Hazards in the scene (power line, pole, fire, bird) are reported but have no distance, so the language
    model only refuses moves that target them ("fly over the fire"). Keeping clear of them while flying is the
    job of the onboard obstacle reflex and geofence, not of the language model.