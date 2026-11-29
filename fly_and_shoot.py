import asyncio, math
import numpy as np
import cv2
from gz.transport13 import Node
from gz.msgs10.image_pb2 import Image
from mavsdk_grpc import System
from mavsdk_grpc.offboard import VelocityBodyYawspeed

TOPIC = "/world/default/model/x500_mono_cam_0/link/camera_link/sensor/camera/image"
ALTITUDE = 5.0   # metres
DISTANCE = 10.0  # metres to fly forward
SPEED = 1.0      # m/s

latest = {}  # the camera callback keeps the newest frame here

def on_image(msg):  # Gazebo calls this for every frame, in the background
    latest["img"] = (msg.width, msg.height, msg.data)  # store raw, convert only when saving

async def main():
    # 1. camera
    node = Node()
    if not node.subscribe(Image, TOPIC, on_image):
        raise SystemExit("could not subscribe to camera topic")

    # 2. connect and wait until PX4 is ready
    drone = System()
    await drone.connect(system_address="udpin://0.0.0.0:14540")
    print("waiting for PX4...")
    async for s in drone.core.connection_state():
        if s.is_connected:
            break
    async for h in drone.telemetry.health():
        if h.is_global_position_ok and h.is_home_position_ok:
            break
    print("connected, position ok")

    try:
        # 3. take off and wait until at height
        await drone.action.set_takeoff_altitude(ALTITUDE)
        await drone.action.arm()
        await drone.action.takeoff()
        async for p in drone.telemetry.position():
            if p.relative_altitude_m > ALTITUDE - 0.3:
                break
        print("at altitude")

        # 4. offboard: hold, then fly forward until DISTANCE metres covered
        await drone.offboard.set_velocity_body(VelocityBodyYawspeed(0.0, 0.0, 0.0, 0.0))
        await drone.offboard.start()
        start = (await anext(drone.telemetry.position_velocity_ned())).position
        await drone.offboard.set_velocity_body(VelocityBodyYawspeed(SPEED, 0.0, 0.0, 0.0))
        async for pv in drone.telemetry.position_velocity_ned():
            d = math.hypot(pv.position.north_m - start.north_m,
                           pv.position.east_m - start.east_m)
            if d >= DISTANCE:
                break
        await drone.offboard.set_velocity_body(VelocityBodyYawspeed(0.0, 0.0, 0.0, 0.0))
        print(f"flew {d:.1f} m, stopping")
        await asyncio.sleep(2)  # let it settle so the picture isn't tilted

        # 5. take a fresh picture
        latest.clear()
        while "img" not in latest:
            await asyncio.sleep(0.1)
        w, h, data = latest["img"]
        rgb = np.frombuffer(data, dtype=np.uint8).reshape(h, w, 3)
        cv2.imwrite("shot.jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        print("saved shot.jpg")
    finally:
        # 6. always land, even if something above failed
        await drone.action.land()
        print("landing")

asyncio.run(main())