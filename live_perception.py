"""The one tracker: the Step 3 notebook pipeline, run on the drone camera while it flies.

Per processed frame (same steps as section 8 of Step3_Scene_JSON.ipynb):
    1. detect + track     YOLO26n + my_botsort.yaml (people only)
    2. fingerprint        color_fp() on every person box at least 40 px tall
    3. user re-ID         UserReID.update()
    4. build the scene    SceneBuilder.build()
    5. publish `latest`   tracks with their scene ids + the drone state at that frame (used by the servo),
                          and `raw`: every confident YOLO box of the frame, taken before BoT-SORT names it.
                          BoT-SORT only reports a NEW id after ~2 frames; when it gives the target a new id
                          (fast turns), the drone re-matches the target from `raw` by position at once.
    6. optionally save    NAME_scenes.jsonl and NAME_live.mp4 (only with --live NAME)
                          NAME_raw/FRAME.jpg: clean frames, no boxes drawn (only with --live NAME and RAW=1)

run_missions.py starts it when the mission has a person target, or when --live is given.
YOLO runs in a worker thread, so the flight control loop is never blocked.
Differences from the notebook:
    - frames come from the Gazebo camera, not a video file
    - the drone state is real (altitude, battery, in_air), not the fixed DRONE placeholder
    - the user is picked automatically: the first frame with confident people (conf >= 0.5),
      USER_PICK decides which one ("largest" = closest person)
    - USE_REID can switch re-ID off (simulator people all look the same, so re-ID jumps between them)
"""
import asyncio, json, os, threading, time
import cv2
import numpy as np
from perception import color_fp, UserReID, SceneBuilder      # your file from the Step 3 notebook

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.environ.get("YOLO_MODEL", os.path.join(HERE, "yolo26n.pt"))
TRACKER = os.path.join(HERE, "my_botsort.yaml")
RATE_HZ = float(os.environ.get("RATE_HZ", "3"))   # frames processed per second (lower = lighter on the CPU)
THREADS = int(os.environ.get("YOLO_THREADS", "2"))  # CPU cores YOLO may use; the rest stay free for PX4 and Gazebo
USER_PICK = "largest"   # who becomes the user in the first frame with people: "largest" or a number (left to right)
USE_REID = os.environ.get("REID", "0") == "1"   # off by default in the simulator; REID=1 turns it on
TRACK_CONF = 0.35       # tracks below this confidence are not published (the user always is)
SAVE_RAW = os.environ.get("RAW", "0") == "1"    # RAW=1 saves clean frames for detection tests (needs --live NAME)
RAW_EVERY = int(os.environ.get("RAW_EVERY", "3"))   # save every n-th processed frame (3 = about one per second)


class Tracker:
    def __init__(self, drone, name=None, model=None):
        self.drone = drone                # Drone from drone_actions.py (camera frames + state())
        self.name = name                  # None = don't save scenes/video
        self.model = model                # tests pass a fake model; normally loaded in start()
        self.reid = UserReID(thresh=0.90, confirm=3)
        self.builder = SceneBuilder(max_objects=30, min_conf=TRACK_CONF)
        self.task = self.out = self.video = None
        self.count = 0
        self.last_ms = 0.0
        self.lock = threading.Lock()
        self._latest = {"t": 0.0, "frame": -1, "drone": None, "tracks": [], "user_id": None}
        self.listeners = []               # functions called with every new `latest` (the drone's target update)

    @property
    def latest(self):
        with self.lock:
            return self._latest

    # ------------------------------------------------------------ start / stop
    async def start(self):
        import torch
        torch.set_num_threads(THREADS)          # by default PyTorch takes every core and starves the simulator
        if self.model is None:
            from ultralytics import YOLO
            print(f"tracker: loading {os.path.basename(MODEL)} ...")
            self.model = YOLO(MODEL)
        self._raw = []
        self._yolo = []
        if hasattr(self.model, "callbacks"):     # copy YOLO's boxes before the tracker callback (added later) filters them
            self.model.callbacks["on_predict_postprocess_end"].insert(0, self._keep_raw)
        if self.name:
            self.out = open(f"{self.name}_scenes.jsonl", "w")
            if SAVE_RAW:
                os.makedirs(f"{self.name}_raw", exist_ok=True)
        self.task = asyncio.create_task(self._loop())
        print(f"tracker: running ({RATE_HZ} frames/s, {THREADS} CPU threads, re-ID {'on' if USE_REID else 'off'}"
              + (f", writing {self.name}_scenes.jsonl" if self.name else "")
              + (f", clean frames in {self.name}_raw/" if self.name and SAVE_RAW else "") + ")")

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
            print("tracker: re-ID events (frame, old tracker ID -> new, score):", self.reid.events)
        print(f"tracker: stopped after {self.count} frames")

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
                t_frame = time.time()
                state = self.drone.state()                           # drone state at the moment of this frame
                try:
                    (scene, drawn), tracks, raw = await asyncio.to_thread(self._process, frame)
                except Exception as e:                               # never let one bad frame stop tracking
                    print(f"tracker: frame skipped ({e})")
                    await asyncio.sleep(0.2)
                    continue
                self.last_ms = (time.time() - t_frame) * 1000
                latest = {"t": t_frame, "frame": self.count, "drone": state, "tracks": tracks,
                          "raw": raw, "user_id": scene["user_id"]}
                with self.lock:
                    self._latest = latest
                for fn in self.listeners:
                    fn(latest)
                self._write(frame, scene, drawn, state, round(t_frame - t0, 2), raw)
                self.count += 1
            await asyncio.sleep(max(0.0, 1 / RATE_HZ - (time.time() - started)))

    # ------------------------------------------------------------ one frame -> scene + tracks (notebook section 8)
    def _keep_raw(self, predictor):
        """Ultralytics callback, run before the tracker's: keep this frame's raw person boxes."""
        try:
            b = predictor.results[0].boxes
            people = [(xyxy, c) for xyxy, c, k in zip(b.xyxy.tolist(), b.conf.tolist(), b.cls.tolist())
                      if int(k) == 0]
            self._yolo = people                                      # weak boxes too (0.10+): only logged, never flown on
            self._raw = [(xyxy, c) for xyxy, c in people if c >= TRACK_CONF]
        except Exception:
            self._raw = []
            self._yolo = []

    def _process(self, frame):
        self._raw = []
        self._yolo = []
        r = self.model.track(frame, persist=True, tracker=TRACKER, classes=[0],
                             conf=0.1, imgsz=640, device="cpu", verbose=False)[0]
        fh, fw = frame.shape[:2]
        raw = [{"box_px": tuple(int(v) for v in (x1, y1, x2, y2)), "conf": round(c, 2),
                "x": (x1 + x2) / 2 / fw, "y": (y1 + y2) / 2 / fh, "h": (y2 - y1) / fh,
                "y_top": max(y1, 0) / fh, "y_bot": y2 / fh} for (x1, y1, x2, y2), c in self._raw]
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
                print(f"tracker: user picked (tracker ID {pick['raw_id']})")

        if USE_REID:
            user_raw = self.reid.update(dets, self.count)
        else:                                                        # no re-ID: the user is only their first track
            ids_now = {d["raw_id"] for d in dets}
            user_raw = self.reid.user_raw if self.reid.user_raw in ids_now else None

        scene, drawn = self.builder.build(dets, user_raw, fw, fh)
        conf = {o["id"]: o["conf"] for o in scene["objects"]}
        tracks = []
        for pid, (x1, y1, x2, y2), is_user in drawn:                 # same ids as the scene JSON
            tracks.append({"id": pid, "label": "person", "box_px": (x1, y1, x2, y2), "is_user": is_user,
                           "x": (x1 + x2) / 2 / fw, "y": (y1 + y2) / 2 / fh, "h": (y2 - y1) / fh,
                           "y_top": y1 / fh, "y_bot": y2 / fh, "conf": conf.get(pid, 0.0)})
        return (scene, drawn), tracks, raw

    # ------------------------------------------------------------ save (only with --live NAME)
    def _write(self, frame, scene, drawn, state, t, raw=()):
        drone = {"in_air": state["in_air"], "altitude_m": state["altitude_m"],
                 "battery_pct": state["battery_pct"], "recording": False}
        seen = any(is_user for _, _, is_user in drawn)
        if self.out:
            if SAVE_RAW and self.count % RAW_EVERY == 0:             # before anything is drawn on the frame
                cv2.imwrite(f"{self.name}_raw/{self.count:05d}.jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
            extra = {"heading_deg": state["heading_deg"], "ned": state["ned"],           # not sent to the LLM; for checks
                     "tilt_deg": state.get("tilt_deg"),
                     "yolo": [[int(v) for v in xyxy] + [round(c, 2)] for xyxy, c in self._yolo]}   # all boxes, conf 0.10+
            self.out.write(json.dumps({"frame": self.count, "t": t, "scene": scene, "drone": drone, "extra": extra}) + "\n")
            self.out.flush()                                         # nothing lost if the run crashes
            for d in raw:                                            # every YOLO box, thin cyan (named or not)
                cv2.rectangle(frame, d["box_px"][:2], d["box_px"][2:], (255, 255, 0), 1)
            for pid, (x1, y1, x2, y2), is_user in drawn:             # same drawing as notebook section 11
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

        if self.count % max(1, int(RATE_HZ * 2)) == 0:               # print about every 2 s
            print(f"  tracker frame {self.count}: {self.last_ms:.0f} ms, alt {drone['altitude_m']} m, "
                  f"{len(scene['objects'])} people, user {scene['user_id']} ({'in view' if seen else 'out of view'})")


LivePerception = Tracker      # old name, kept so older notes and scripts still work
