import asyncio, json, os, sys
from drone_actions import Drone

ALLOWED = {"takeoff", "move", "turn", "photo", "hold", "land"}

async def main(path):
    steps = json.load(open(path))["steps"]
    for s in steps:                                  # check everything before flying
        if s["action"] not in ALLOWED:
            raise SystemExit(f"unknown action: {s['action']}")
    drone = Drone()
    await drone.connect()
    try:
        for s in steps:
            args = {k: v for k, v in s.items() if k != "action"}
            print("->", s)
            await getattr(drone, s["action"])(**args)
    finally:
        await drone.land()                           # always land at the end or on error

try:
    asyncio.run(main(sys.argv[1]))
finally:
    os._exit(0)   # force exit; background threads (camera, MAVSDK) otherwise keep Python running