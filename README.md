# Talk-to-Shoot: drone mission executor

Run a mission (sim running in another tab, `myenv` active):

    PX4_GZ_WORLD=default python3 run_missions.py missions/orbit.json

| File | What it does |
|---|---|
| `run_missions.py` | Checks a mission against the schema, refuses unsafe or not-yet-built parts, flies it, always lands |
| `drone_actions.py` | Every drone action and shot (takeoff, move, climb, orbit, dronie, record ...) |
| `paths.py` | Path maths: lines, arcs, curves, speeds, easing. No drone code |
| `schema/shot_schema.json` | The mission format: every action, its parameters and limits |
| `schema/input_schema.json` | What the LLM receives: command + scene + drone state (v1.2: adds `regions`, out-of-view `user_id`, `mission_running`) |
| `SPEC.md` | The format (input v1.2, output v1.0) and the rules for writing dataset outputs |
| `dataset/pairs.jsonl` | Training/test pairs (input -> output), one per line |
| `tools/check_dataset.py` | Checks the dataset against both schemas and the SPEC rules (`--fix` = canonical form) |
| `mission.json`, `missions/` | Example missions |

Not built yet (refused before takeoff): `gimbal_tilt`, `reveal` (need gimbal model), `follow` and person/object targets (need the detector).
