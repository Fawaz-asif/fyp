"""Everything the drone can do. run_missions.py calls these by action name.

How it flies: every movement is turned into a path (paths.py) and flown with PX4 position setpoints.
A "carrot" point moves along the path; it only moves on while the drone is close to it, so paths stay
accurate even when the simulator runs slower than real time.
"""
import asyncio, json, math, os, time
import numpy as np
import cv2
from gz.transport13 import Node
from gz.msgs10.image_pb2 import Image
from mavsdk_grpc import System
from mavsdk_grpc.offboard import PositionNedYaw
import paths as P

WORLD = os.environ.get("PX4_GZ_WORLD", "default")   # same variable PX4 uses; "default" if not set
TOPIC = f"/world/{WORLD}/model/x500_mono_cam_0/link/camera_link/sensor/camera/image"

CARROT_GAP = 1.5     # m: carrot waits if the drone falls further behind than this
ARRIVE_TOL = 0.4     # m: "arrived" at the end of a path
YAW_TOL = 4.0        # deg: "arrived" at a heading
LOOP_DT = 0.1        # s: setpoint update period (10 Hz)

NOT_YET = {
    "gimbal_tilt": "needs the gimbal drone model",
    "reveal": "needs the gimbal drone model",
    "follow": "needs the person detector and tracker",
}


class Drone:
    def __init__(self):
        self.d = System()
        self.node = Node()
        self.latest = {}                 # newest camera frame (filled by Gazebo's thread)
        self.pose = None                 # (north, east, down) in metres
        self.heading = None              # degrees
        self.offboard_on = False
        self.default_target = None       # set by run_missions.py from the mission's top-level "target"
        self._points = {}                # resolved point targets, so they stay fixed for the whole mission
        self._rec = None                 # recording task
        self.landed = False
        self.battery = None              # percent 0-100
        self.in_air = False

    # ------------------------------------------------------------ setup
    def _on_image(self, msg):
        self.latest["img"] = (msg.width, msg.height, msg.data)

    async def _track_pose(self):
        async for pv in self.d.telemetry.position_velocity_ned():
            self.pose = (pv.position.north_m, pv.position.east_m, pv.position.down_m)

    async def _track_heading(self):
        async for h in self.d.telemetry.heading():
            self.heading = h.heading_deg

    async def _track_battery(self):
        async for b in self.d.telemetry.battery():
            pct = b.remaining_percent
            self.battery = round(pct * 100 if pct <= 1.0 else pct, 1)   # some MAVSDK versions give 0-1, others 0-100

    async def _track_in_air(self):
        async for a in self.d.telemetry.in_air():
            self.in_air = a

    def state(self):
        """Drone state in the input-schema format (plus heading/pose, which the scene JSON doesn't use)."""
        n, e, d = self.pose
        return {"in_air": self.in_air, "altitude_m": max(0.0, round(-d, 1)),
                "battery_pct": self.battery if self.battery is not None else 100.0,
                "heading_deg": round(self.heading, 1), "ned": [round(n, 2), round(e, 2), round(d, 2)]}

    async def connect(self):
        if not self.node.subscribe(Image, TOPIC, self._on_image):
            raise RuntimeError("camera topic not found")
        print("camera topic:", TOPIC)
        await self.d.connect(system_address="udpin://0.0.0.0:14540")
        print("waiting for link to PX4...")
        async for s in self.d.core.connection_state():
            if s.is_connected: break
        print("link ok, waiting for position estimate...")
        async for h in self.d.telemetry.health():
            if h.is_global_position_ok and h.is_local_position_ok: break
        asyncio.create_task(self._track_pose())          # keep pose and heading updated in the background
        asyncio.create_task(self._track_heading())
        asyncio.create_task(self._track_battery())
        asyncio.create_task(self._track_in_air())
        while self.pose is None or self.heading is None:
            await asyncio.sleep(0.1)
        print("connected")

    # ------------------------------------------------------------ low-level helpers
    async def _setpoint(self, ned, yaw):
        await self.d.offboard.set_position_ned(PositionNedYaw(float(ned[0]), float(ned[1]), float(ned[2]), float(yaw % 360)))
        if not self.offboard_on:
            await self.d.offboard.start()
            self.offboard_on = True

    def _target_point(self, target):
        """NED point of a target. Point targets are fixed the first time they are used."""
        target = target or self.default_target
        if target is None:
            return None
        if target["type"] != "point":
            raise RuntimeError(f"{target['type']} targets need the detector, which is not connected yet")
        key = repr(target["point"])
        if key not in self._points:
            self._points[key] = P.offset_to_ned(self.pose, self.heading, target["point"])
        return self._points[key]

    async def _fly(self, points, aim="fixed", face=None, timing=None, default_speed="medium"):
        """Fly along a polyline. aim: 'fixed' (keep heading), 'target' (face the NED point `face`),
        'path' (face the direction of travel)."""
        path = P.Polyline(points)
        speed, easing = P.resolve_speed(timing, path.length, default_speed)
        tgt = face
        if aim == "target" and tgt is None:
            aim = "fixed"
        yaw_fixed = self.heading
        s, last_yaw = 0.0, self.heading
        while True:
            carrot, travel = path.at(s)
            if aim == "target" and math.dist(carrot[:2], tgt[:2]) > 0.5:
                yaw = P.heading_to(carrot, tgt)
            elif aim == "path" and travel is not None:
                yaw = travel
            elif aim == "fixed":
                yaw = yaw_fixed
            else:
                yaw = last_yaw
            last_yaw = yaw
            await self._setpoint(carrot, yaw)
            if s >= path.length:
                break
            if math.dist(self.pose, carrot) < CARROT_GAP:        # only advance while the drone keeps up
                s += speed * P.ease_factor(easing, s / path.length if path.length else 1) * LOOP_DT
            await asyncio.sleep(LOOP_DT)
        end, _ = path.at(path.length)                         # wait until settled at the end
        for _ in range(100):
            if math.dist(self.pose, end) < ARRIVE_TOL and abs(P.angle_diff(self.heading, last_yaw)) < YAW_TOL:
                break
            await asyncio.sleep(LOOP_DT)

    async def _yaw_to(self, degrees, timing=None, default="medium"):
        """Turn on the spot by `degrees` (positive = clockwise), at a steady rate."""
        timing = timing or {}
        if "duration_s" in timing:
            rate = abs(degrees) / timing["duration_s"]
        else:
            sp = timing.get("speed", default)
            rate = P.YAW_RATE_WORDS[sp] if isinstance(sp, str) else float(sp) * 10   # a number n means n x 10 deg/s
        here, start = self.pose, self.heading
        done, step = 0.0, rate * LOOP_DT
        while abs(done) < abs(degrees):
            done = min(abs(degrees), abs(done) + step) * (1 if degrees >= 0 else -1)
            await self._setpoint(here, start + done)
            while abs(P.angle_diff(self.heading, start + done)) > 15:       # wait if the drone lags
                await asyncio.sleep(LOOP_DT)
            await asyncio.sleep(LOOP_DT)
        for _ in range(100):
            if abs(P.angle_diff(self.heading, start + degrees)) < YAW_TOL: break
            await asyncio.sleep(LOOP_DT)

    def _rel(self, offset):
        return P.offset_to_ned(self.pose, self.heading, offset)

    # ------------------------------------------------------------ basic flight
    async def _ready_to_arm(self):
        """Make a second run work without restarting the simulator: wait until a previous landing has
        finished, then leave Land mode (PX4 refuses to arm in Land mode)."""
        for _ in range(60):                       # up to 30 s for the last landing to finish
            if not self.in_air: break
            await asyncio.sleep(0.5)
        try:
            await self.d.action.hold()            # switch to Hold, a mode that allows arming
        except Exception:
            pass                                  # already in a good mode: nothing to do

    async def takeoff(self, alt=5.0):
        await self._ready_to_arm()
        await self.d.action.set_takeoff_altitude(alt)
        for attempt in range(1, 4):               # PX4 sometimes needs a moment after a mode change
            try:
                await self.d.action.arm()
                break
            except Exception as e:
                if attempt == 3:
                    raise RuntimeError(f"arming refused 3 times ({e}). In the PX4 terminal run "
                                       f"'commander check' to see why, or restart the simulator.") from None
                print(f"arming refused ({e}), retrying...")
                await asyncio.sleep(2)
        await self.d.action.takeoff()
        async for p in self.d.telemetry.position():
            if p.relative_altitude_m > alt - 0.3: break
        print(f"took off to {alt} m")

    async def hold(self, seconds=1.0):
        await self._setpoint(self.pose, self.heading)
        await asyncio.sleep(seconds)

    async def move(self, forward=0.0, right=0.0, timing=None):
        await self._fly(P.line(self.pose, self._rel({"forward": forward, "right": right})), "fixed", timing=timing)
        print(f"moved forward {forward} m, right {right} m")

    async def climb(self, metres, timing=None):
        await self._fly(P.line(self.pose, self._rel({"up": metres})), "fixed", timing=timing, default_speed="slow")
        print(f"climbed {metres} m")

    async def descend(self, metres, timing=None):
        await self._fly(P.line(self.pose, self._rel({"up": -metres})), "fixed", timing=timing, default_speed="slow")
        print(f"descended {metres} m")

    async def turn(self, degrees, timing=None):
        await self._yaw_to(degrees, timing, default="medium")
        print(f"turned {degrees} deg")

    async def return_home(self):
        await self.d.action.return_to_launch()
        print("returning home and landing...")
        async for air in self.d.telemetry.in_air():
            if not air: break
        self.landed = True
        self.offboard_on = False
        print("landed at home")

    async def land(self):
        await self.stop_recording()
        if self.landed:
            return
        await self.d.action.land()
        self.landed = True
        print("landing...")
        for _ in range(120):                      # wait up to 60 s until PX4 reports it is on the ground
            if not self.in_air: break
            await asyncio.sleep(0.5)
        print("landed" if not self.in_air else "still landing (timed out waiting)")

    # ------------------------------------------------------------ camera
    async def _frame(self):
        self.latest.clear()
        for _ in range(100):                     # wait up to 10 s for a fresh frame
            if "img" in self.latest: break
            await asyncio.sleep(0.1)
        else:
            raise RuntimeError(f"no camera frame on {TOPIC} - wrong world name?")
        w, h, data = self.latest["img"]
        return cv2.cvtColor(np.frombuffer(data, dtype=np.uint8).reshape(h, w, 3), cv2.COLOR_RGB2BGR)

    async def photo(self, name="shot"):
        cv2.imwrite(f"{name}.jpg", await self._frame())
        print(f"saved {name}.jpg")

    async def record_start(self, name="clip", fps=15):
        """Record video to <name>.mp4 and, next to it, <name>_state.jsonl:
        one line per video frame with the drone state at that moment (frame number = line number)."""
        await self.stop_recording()
        first = await self._frame()
        h, w = first.shape[:2]
        writer = cv2.VideoWriter(f"{name}.mp4", cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        log = open(f"{name}_state.jsonl", "w")

        async def loop():
            frame_no, t0 = 0, time.time()
            try:
                while True:
                    if "img" in self.latest:
                        fw, fh, data = self.latest["img"]
                        writer.write(cv2.cvtColor(np.frombuffer(data, dtype=np.uint8).reshape(fh, fw, 3), cv2.COLOR_RGB2BGR))
                        log.write(json.dumps({"frame": frame_no, "t": round(time.time() - t0, 2), **self.state()}) + "\n")
                        frame_no += 1
                    await asyncio.sleep(1 / fps)
            finally:
                writer.release()
                log.close()

        self._rec = (asyncio.create_task(loop()), name)
        print(f"recording {name}.mp4 (+ {name}_state.jsonl)")

    async def stop_recording(self):
        if self._rec:
            task, name = self._rec
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
            self._rec = None
            print(f"saved {name}.mp4")

    async def record_stop(self):
        await self.stop_recording()

    # ------------------------------------------------------------ cinematic shots
    def _target_or_ahead(self, target, distance):
        """Target point, or a point `distance` m straight ahead if no target is given."""
        tgt = self._target_point(target)
        return tgt if tgt is not None else self._rel({"forward": distance})

    async def orbit(self, radius, degrees=360, direction="cw", target=None, timing=None):
        c = self._target_or_ahead(target, radius)
        await self._fly(P.arc(self.pose, c, radius, degrees, direction), "target", face=c,
                        timing=timing, default_speed="slow")
        print(f"orbited {degrees} deg at {radius} m")

    async def spiral(self, radius, rise, degrees=360, direction="cw", target=None, timing=None):
        c = self._target_or_ahead(target, radius)
        await self._fly(P.arc(self.pose, c, radius, degrees, direction, rise), "target", face=c,
                        timing=timing, default_speed="slow")
        print(f"spiralled {degrees} deg, rise {rise} m")

    async def dolly(self, distance, target=None, timing=None):
        tgt = self._target_point(target)
        if tgt is None:
            await self._fly(P.line(self.pose, self._rel({"forward": distance})), "fixed", timing=timing, default_speed="slow")
        else:
            h = math.radians(P.heading_to(self.pose, tgt))
            end = (self.pose[0] + distance * math.cos(h), self.pose[1] + distance * math.sin(h), self.pose[2])
            await self._fly(P.line(self.pose, end), "target", face=tgt, timing=timing, default_speed="slow")
        print(f"dolly {'in' if distance > 0 else 'out'} {abs(distance)} m")

    async def dronie(self, distance, rise=5.0, target=None, timing=None):
        tgt = self._target_point(target)
        if tgt is None:                                         # subject assumed straight ahead
            await self._fly(P.line(self.pose, self._rel({"forward": -distance, "up": rise})), "fixed",
                            timing=timing, default_speed="slow")
        else:
            h = math.radians(P.heading_to(tgt, self.pose))      # away from the subject
            end = (self.pose[0] + distance * math.cos(h), self.pose[1] + distance * math.sin(h), self.pose[2] - rise)
            await self._fly(P.line(self.pose, end), "target", face=tgt, timing=timing, default_speed="slow")
        print(f"dronie {distance} m back, {rise} m up")

    async def truck(self, distance, aim="fixed", target=None, timing=None):
        end = self._rel({"right": distance})
        tgt = self._target_point(target) if aim == "target" else None
        if tgt is not None:
            await self._fly(P.line(self.pose, end), "target", face=tgt, timing=timing, default_speed="slow")
        else:
            await self._fly(P.line(self.pose, end), "fixed", timing=timing, default_speed="slow")
        print(f"truck {'right' if distance > 0 else 'left'} {abs(distance)} m")

    async def pedestal(self, rise, timing=None):
        await self._fly(P.line(self.pose, self._rel({"up": rise})), "fixed", timing=timing, default_speed="slow")
        print(f"pedestal {'up' if rise > 0 else 'down'} {abs(rise)} m")

    async def pan(self, degrees, timing=None):
        await self._yaw_to(degrees, timing, default="slow")
        print(f"panned {degrees} deg")

    async def flyover(self, distance, target=None, timing=None):
        tgt = self._target_point(target)
        if tgt is None:
            end = self._rel({"forward": distance})
        else:
            h = math.radians(P.heading_to(self.pose, tgt))
            end = (self.pose[0] + distance * math.cos(h), self.pose[1] + distance * math.sin(h), self.pose[2])
        await self._fly(P.line(self.pose, end), "path", timing=timing, default_speed="medium")
        print(f"flew over, {distance} m")

    async def fly_path(self, path, aim, target=None, timing=None):
        kind = path["type"]
        if kind == "line":
            pts = P.line(self.pose, self._rel(path["to"]))
        elif kind == "arc":
            c = path.get("center", "target")
            if c == "target":
                c = self._target_or_ahead(target, path["radius"])
            else:
                c = self._rel(c)
            pts = P.arc(self.pose, c, path["radius"], path["degrees"], path.get("direction", "cw"), path.get("rise", 0.0))
        else:  # curve
            pts = P.curve(self.pose, [self._rel(p) for p in path["points"]])
        face = self._target_point(target) if aim["mode"] == "target" else None
        await self._fly(pts, aim["mode"], face=face, timing=timing)
        print(f"flew {kind} path, aim {aim['mode']}")

    # ------------------------------------------------------------ not available yet
    async def gimbal_tilt(self, **_):
        raise RuntimeError("gimbal_tilt " + NOT_YET["gimbal_tilt"])

    async def reveal(self, **_):
        raise RuntimeError("reveal " + NOT_YET["reveal"])

    async def follow(self, **_):
        raise RuntimeError("follow " + NOT_YET["follow"])