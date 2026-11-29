import asyncio, math, os
import numpy as np
import cv2
from gz.transport13 import Node
from gz.msgs10.image_pb2 import Image
from mavsdk_grpc import System
from mavsdk_grpc.offboard import VelocityBodyYawspeed

WORLD = os.environ.get("PX4_GZ_WORLD", "default")   # same variable PX4 uses; "default" if not set
TOPIC = f"/world/{WORLD}/model/x500_mono_cam_0/link/camera_link/sensor/camera/image"

class Drone:
    def __init__(self):
        self.d = System()
        self.latest = {}
        self.node = Node()
        self.offboard_on = False

    def _on_image(self, msg):
        self.latest["img"] = (msg.width, msg.height, msg.data)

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
            print("  gps ok:", h.is_global_position_ok, "| home ok:", h.is_home_position_ok,
                  "| local ok:", h.is_local_position_ok)
            if h.is_global_position_ok and h.is_local_position_ok: break
        print("connected")

    async def takeoff(self, alt=5.0):
        await self.d.action.set_takeoff_altitude(alt)
        await self.d.action.arm()
        await self.d.action.takeoff()
        async for p in self.d.telemetry.position():
            if p.relative_altitude_m > alt - 0.3: break
        print(f"took off to {alt} m")

    async def _offboard(self, fwd, right, down, yaw):
        v = VelocityBodyYawspeed(float(fwd), float(right), float(down), float(yaw))
        await self.d.offboard.set_velocity_body(v)
        if not self.offboard_on:
            await self.d.offboard.start()
            self.offboard_on = True

    async def hold(self, seconds=1.0):
        await self._offboard(0, 0, 0, 0)
        await asyncio.sleep(seconds)

    async def move(self, forward=0.0, right=0.0, speed=1.0):
        dist = math.hypot(forward, right)
        if dist == 0: return
        start = (await anext(self.d.telemetry.position_velocity_ned())).position
        await self._offboard(forward / dist * speed, right / dist * speed, 0, 0)
        async for pv in self.d.telemetry.position_velocity_ned():
            if math.hypot(pv.position.north_m - start.north_m,
                          pv.position.east_m - start.east_m) >= dist: break
        await self.hold(1.5)
        print(f"moved forward {forward} m, right {right} m")

    async def turn(self, degrees, rate=20.0):
        start = (await anext(self.d.telemetry.heading())).heading_deg
        target = (start + degrees) % 360
        await self._offboard(0, 0, 0, rate if degrees > 0 else -rate)
        async for h in self.d.telemetry.heading():
            err = (target - h.heading_deg + 540) % 360 - 180   # shortest signed angle
            if abs(err) < 3: break
        await self.hold(1.5)
        print(f"turned {degrees} deg")

    async def photo(self, name="shot"):
        self.latest.clear()
        for _ in range(100):                     # wait up to 10 s for a fresh frame
            if "img" in self.latest: break
            await asyncio.sleep(0.1)
        else:
            raise RuntimeError(f"no camera frame on {TOPIC} - wrong world name?")
        w, h, data = self.latest["img"]
        rgb = np.frombuffer(data, dtype=np.uint8).reshape(h, w, 3)
        cv2.imwrite(f"{name}.jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        print(f"saved {name}.jpg")

    async def land(self):
        await self.d.action.land()
        print("landing")
