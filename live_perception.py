"""Live perception: the Step 3 notebook pipeline, run on the drone camera while it flies.

Per processed frame (same steps as section 8 of Step3_Scene_JSON.ipynb):
    1. detect + track     YOLO26n + my_botsort.yaml (people only)
    2. fingerprint        color_fp() on every person box at least 40 px tall
    3. user re-ID         UserReID.update()
    4. build the scene    SceneBuilder.build()
    5. add the drone state from PX4 (drone.state()) and save one line in <name>_scenes.jsonl

The only differences from the notebook:
    - frames come from the Gazebo camera, not a video file
    - the drone state is real (altitude, battery, in_air), not the fixed DRONE placeholder
    - the user is picked automatically: the first frame with confident people (conf >= 0.5),
      USER_PICK decides which one ("largest" = closest person)
    - USE_REID can switch re-ID off (simulator people all look the same, so re-ID jumps between them)

Started and stopped by run_missions.py when you pass  --live <name>.
YOLO runs in a worker thread, so the flight control loop is never blocked.
"""
import asyncio, json, os, time
import cv2
import numpy as np
from perception import color_fp, UserReID, SceneBuilder      # your file from the Step 3 notebook

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.environ.get("YOLO_MODEL", "yolo26n.pt")            # downloaded automatically the first time
TRACKER = os.path.join(HERE, "my_botsort.yaml")
RATE_HZ = float(os.environ.get("RATE_HZ", "3"))   # frames processed per second (lower = lighter on the CPU)
THREADS = int(os.environ.get("YOLO_THREADS", "2"))  # CPU cores YOLO may use; the rest stay free for PX4 and Gazebo
USER_PICK = "largest"   # who becomes the user in the first frame with people: "largest" or a number (left to right)
USE_REID = os.environ.get("REID", "0") == "1"   # off by default in the simulator; REID=1 turns it on


class LivePerception:
    def __init__(self, drone, name, save_video=True, model=None):
        self.drone = drone                 # Drone from drone_actions.py (camera frames + state())
        self.name = name
        self.save_video = save_video
        self.model = model                 # tests pass a fake model; normally loaded in start()
        self.reid = UserReID(thresh=0.90, confirm=3)
        self.builder = SceneBuilder(max_objects=30, min_conf=0.35)
        self.task = self.out = self.video = None
        self.count = 0
        self.last_ms = 0.0

    # ------------------------------------------------------------ start / stop
    async def start(self):
        import torch
        torch.set_num_threads(THREADS)          # by default PyTorch takes every core and starves the simulator
        if self.model is None:
            from ultralytics import YOLO
            print(f"perception: loading {MODEL} ...")
            self.model = YOLO(MODEL)
        self.out = open(f"{self.name}_scenes.jsonl", "w")
        self.task = asyncio.create_task(self._loop())
        print(f"perception: live, writing {self.name}_scenes.jsonl (re-ID {'on' if USE_REID else 'off'}, "
              f"{RATE_HZ} frames/s, {THREADS} CPU threads)")

    async def stop(self):
        if self.task:
            self.task.cancel()
            try:
                await self.task
            except asyncio.CancelledError:
                pass
            self.task = None
        if self.out:
            self.out.close()
        if self.video:
            self.video.release()
        if USE_REID and self.reid.events:
            print("perception: re-ID events (frame, old tracker ID -> new, score):", self.reid.events)
        print(f"perception: stopped, {self.count} scenes saved")

    # ------------------------------------------------------------ main loop
    async def _loop(self):
        last_data, t0 = None, time.time()
        while True:
            started = time.time()
            img = self.drone.latest.get("img")
            if img is not None and img[2] is not last_data:          # only new camera frames
                last_data = img[2]
                w, h, data = img
                frame = cv2.cvtColor(np.frombuffer(data, dtype=np.uint8).reshape(h, w, 3), cv2.COLOR_RGB2BGR)
                state = self.drone.state()                            # drone state at the moment of this frame
                t1 = time.time()
                scene, drawn = await asyncio.to_thread(self._process, frame)
                self.last_ms = (time.time() - t1) * 1000
                self._write(frame, scene, drawn, state, round(time.time() - t0, 2))
            await asyncio.sleep(max(0.0, 1 / RATE_HZ - (time.time() - started)))

    # ------------------------------------------------------------ one frame -> scene (notebook section 8)
    def _process(self, frame):
        r = self.model.track(frame, persist=True, tracker=TRACKER, classes=[0],
                             conf=0.1, imgsz=640, device="cpu", verbose=False)[0]
        dets = []
        if r.boxes.id is not None:
            for (x1, y1, x2, y2), rid, c in zip(r.boxes.xyxy.int().tolist(),
                                                r.boxes.id.int().tolist(), r.boxes.conf.tolist()):
                x1, y1 = max(x1, 0), max(y1, 0)
                crop = frame[y1:y2, x1:x2]
                fp = color_fp(crop) if crop.shape[0] >= 40 and crop.shape[1] >= 10 else None
                dets.append({"raw_id": rid, "label": "person", "box": (x1, y1, x2, y2), "conf": c, "fp": fp})

        # choose the user once, in the first frame that has confident people
        if self.reid.user_raw is None:
            cands = sorted([d for d in dets if d["conf"] >= 0.5], key=lambda d: d["box"][0] + d["box"][2])
            if cands:
                if USER_PICK == "largest":
                    pick = max(cands, key=lambda d: d["box"][3] - d["box"][1])
                else:
                    pick = cands[min(int(USER_PICK), len(cands)) - 1]
                self.reid.set_user(pick["raw_id"])
                print(f"perception: user picked (tracker ID {pick['raw_id']})")

        if USE_REID:
            user_raw = self.reid.update(dets, self.count)
        else:                                                         # no re-ID: the user is only their first track
            ids_now = {d["raw_id"] for d in dets}
            user_raw = self.reid.user_raw if self.reid.user_raw in ids_now else None

        return self.builder.build(dets, user_raw, frame.shape[1], frame.shape[0])

    # ------------------------------------------------------------ save
    def _write(self, frame, scene, drawn, state, t):
        drone = {"in_air": state["in_air"], "altitude_m": state["altitude_m"],
                 "battery_pct": state["battery_pct"], "recording": False}
        extra = {"heading_deg": state["heading_deg"], "ned": state["ned"]}   # not sent to the LLM; for checks
        self.out.write(json.dumps({"frame": self.count, "t": t, "scene": scene, "drone": drone, "extra": extra}) + "\n")
        self.out.flush()                                              # nothing lost if the run crashes

        seen = any(is_user for _, _, is_user in drawn)
        if self.save_video:                                           # same drawing as notebook section 11
            for pid, (x1, y1, x2, y2), is_user in drawn:
                color, thick, size = ((0, 215, 255), 6, 1.1) if is_user else ((180, 180, 180), 2, 0.8)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, thick)
                cv2.putText(frame, f"USER {pid}" if is_user else pid, (x1, max(y1 - 10, 30)),
                            cv2.FONT_HERSHEY_SIMPLEX, size, color, 3 if is_user else 2, cv2.LINE_AA)
            cv2.putText(frame, f"scene {self.count}  alt {drone['altitude_m']} m  user_id={scene['user_id']} "
                               f"({'in view' if seen else 'OUT OF VIEW'})",
                        (15, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
            if self.video is None:
                fh, fw = frame.shape[:2]
                self.video = cv2.VideoWriter(f"{self.name}_live.mp4", cv2.VideoWriter_fourcc(*"mp4v"), max(1, round(RATE_HZ)), (fw, fh))
            self.video.write(frame)

        if self.count % max(1, int(RATE_HZ)) == 0:                    # print about once a second
            print(f"  scene {self.count}: {self.last_ms:.0f} ms, alt {drone['altitude_m']} m, {len(scene['objects'])} people, "
                  f"user {scene['user_id']} ({'in view' if seen else 'out of view'})")
        self.count += 1