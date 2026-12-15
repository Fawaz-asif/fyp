"""Run a mission file: python3 run_missions.py <mission.json> [--live NAME]

--live NAME  also runs live perception during the flight and saves NAME_scenes.jsonl
             (scene JSON + drone state per frame) and NAME_live.mp4 (boxes drawn).

1. Check the file against schema/shot_schema.json (structure, names, limits).
2. If the response is "clarify" or "reject", print it and stop (nothing flies).
3. Refuse actions and targets that are not built yet, before takeoff.
4. Fly each step in order. On any error, print it, then land. Always exit cleanly.
"""
import asyncio, json, os, sys, traceback
from jsonschema import Draft202012Validator

HERE = os.path.dirname(os.path.abspath(__file__))
SCHEMA = json.load(open(os.path.join(HERE, "schema", "shot_schema.json")))
NOT_YET = {"gimbal_tilt": "needs the gimbal drone model",
           "reveal": "needs the gimbal drone model",
           "follow": "needs the person detector and tracker"}


def validation_errors(mission):
    """Return a list of readable problems; empty list = valid."""
    def leaves(errs):                                   # dig into oneOf/anyOf sub-errors
        for x in errs:
            yield from (leaves(x.context) if x.context else [x])
    errors = list(Draft202012Validator(SCHEMA).iter_errors(mission))
    if not errors:
        return []
    if isinstance(mission, dict) and mission.get("response") in ("execute", "clarify", "reject"):
        branch = {"$ref": f"#/$defs/{mission['response']}", "$defs": SCHEMA["$defs"]}
        errors = list(Draft202012Validator(branch).iter_errors(mission)) or errors
    e = max(leaves(errors), key=lambda x: len(x.absolute_path))   # deepest = most specific
    where = "/".join(str(p) for p in e.absolute_path) or "top level"
    return [f"{where}: {e.message}"]


def not_built_yet(mission):
    """Problems with actions/targets the schema allows but the drone can't do yet."""
    problems = []
    targets = [mission.get("target")] + [s.get("target") for s in mission["steps"]]
    for i, s in enumerate(mission["steps"]):
        if s["action"] in NOT_YET:
            problems.append(f"step {i + 1} '{s['action']}' {NOT_YET[s['action']]}")
    for t in targets:
        if t and t["type"] != "point":
            problems.append(f"target type '{t['type']}' needs the detector, which is not connected yet")
            break
    return problems


async def fly(mission, live=None):
    from drone_actions import Drone                    # imported here so checking works without a simulator
    drone = Drone()
    drone.default_target = mission.get("target")
    await drone.connect()
    perception = None
    if live:
        from live_perception import LivePerception
        perception = LivePerception(drone, live)
        await perception.start()
    try:
        for i, s in enumerate(mission["steps"], 1):
            args = {k: v for k, v in s.items() if k not in ("action", "framing")}   # framing: for the servo, later
            print(f"-> step {i}: {s}")
            await getattr(drone, s["action"])(**args)
    except Exception:
        print("ERROR during mission:")
        traceback.print_exc()
    finally:
        await drone.land()                             # always land (skipped if already landed)
        if perception:
            await perception.stop()


def main(path, live=None):
    mission = json.load(open(path))
    problems = validation_errors(mission)
    if problems:
        print("Mission rejected by the schema:", *problems, sep="\n  ")
        return
    if mission["response"] == "clarify":
        print("Need clarification:", mission["question"], mission.get("options", ""))
        return
    if mission["response"] == "reject":
        print("Request rejected:", mission["reason"])
        return
    problems = not_built_yet(mission)
    if problems:
        print("Mission uses features that are not built yet:", *problems, sep="\n  ")
        return
    if any("framing" in s for s in mission["steps"]):
        print("Note: 'framing' is accepted but ignored until the visual servo is built.")
    if mission.get("summary"):
        print("Mission:", mission["summary"])
    asyncio.run(fly(mission, live))


if __name__ == "__main__":
    try:
        args = sys.argv[1:]
        live = None
        if "--live" in args:
            i = args.index("--live")
            live = args[i + 1] if i + 1 < len(args) else "capture"
            del args[i:i + 2]
        main(args[0], live)
    except BaseException:
        traceback.print_exc()
    finally:
        os._exit(0)   # force exit; background threads (camera, MAVSDK) otherwise keep Python running
