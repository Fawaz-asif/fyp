"""Talk-to-Shoot perception helpers: user re-identification + scene JSON builder.

No Colab or Ultralytics imports here, so the same file runs in Colab and on the VM.
Inputs per frame: a list of tracked detections, each a dict with
    raw_id (int, from the tracker), label (str), box (x1, y1, x2, y2 in pixels), conf (float),
    fp (colour fingerprint from color_fp(), or None if the box was too small).
"""
import re
import numpy as np
import cv2


# ---------------------------------------------------------------- fingerprint
def color_fp(crop):
    """Colour fingerprint: HSV hue/saturation histograms of upper body and legs."""
    h, w = crop.shape[:2]
    crop = crop[:, int(0.2 * w):max(int(0.8 * w), int(0.2 * w) + 1)]
    feats = []
    for top, bottom in ((0.15, 0.55), (0.55, 0.95)):
        part = crop[int(top * h):max(int(bottom * h), int(top * h) + 1)]
        hsv = cv2.cvtColor(part, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256]).flatten()
        feats.append(hist / (hist.sum() + 1e-9))
    v = np.sqrt(np.concatenate(feats))
    return v / (np.linalg.norm(v) + 1e-9)


# ---------------------------------------------------------------- user re-ID
class UserReID:
    """Keeps track of which tracker ID is the user, across exits and re-entries (step 2c logic)."""

    def __init__(self, thresh=0.90, confirm=3, gallery_size=30, min_conf=0.5):
        self.thresh, self.confirm = thresh, confirm
        self.gallery_size, self.min_conf = gallery_size, min_conf
        self.user_raw = None          # tracker ID currently known to be the user
        self.gallery = []             # the user's recent fingerprints
        self.not_user = set()         # IDs seen at the same time as the user
        self.cand = {}                # candidate ID -> list of scores
        self.events = []

    def set_user(self, raw_id):
        self.user_raw = raw_id
        self.gallery, self.not_user, self.cand = [], set(), {}

    def _score(self, fp):
        sims = sorted((float(fp @ g) for g in self.gallery), reverse=True)
        return float(np.mean(sims[:5]))

    def update(self, dets, frame_no=None):
        """Returns the user's tracker ID if the user is visible in this frame, else None."""
        if self.user_raw is None:
            return None
        ids_now = {d["raw_id"] for d in dets}
        me = next((d for d in dets if d["raw_id"] == self.user_raw), None)

        if me is not None:
            self.not_user |= ids_now - {self.user_raw}
            if me["conf"] >= self.min_conf and me["fp"] is not None:
                self.gallery = (self.gallery + [me["fp"]])[-self.gallery_size:]
            return self.user_raw

        if not self.gallery:
            return None
        for d in dets:
            rid = d["raw_id"]
            if rid in self.not_user or d["fp"] is None:
                continue
            scores = self.cand.setdefault(rid, [])
            scores.append(self._score(d["fp"]))
            recent = scores[-self.confirm:]
            if len(recent) == self.confirm and np.mean(recent) >= self.thresh:
                self.events.append((frame_no, self.user_raw, rid, round(float(np.mean(recent)), 2)))
                self.user_raw = rid
                self.not_user |= ids_now - {rid}
                self.cand = {}
                return rid
        return None


# ---------------------------------------------------------------- scene builder
def _slug(label):
    s = re.sub(r"[^a-z_]", "", label.strip().lower().replace(" ", "_").replace("-", "_"))
    return s or "object"


class SceneBuilder:
    """Turns tracked detections into the 'scene' part of input schema v1.0.

    Rules:
      1. IDs are '<label with underscores>_<n>', numbered per label in order of first appearance.
      2. At most max_objects: the user first, then the closest (largest h), then the most confident.
      3. The user is always reported under their FIRST ID, even after re-ID gives them a new tracker ID.
      4. user_id stays set once a user is chosen; if that ID is missing from objects, the user is out of view.
      5. Only tracks with conf >= min_conf are listed (the user is listed whenever tracked).
      6. x, y, h, conf are rounded to 2 decimals.
    """

    def __init__(self, max_objects=30, min_conf=0.35, decimals=2):
        self.max_objects, self.min_conf, self.decimals = max_objects, min_conf, decimals
        self.public = {}              # (label, raw_id) -> public ID
        self.counters = {}            # label slug -> last number used
        self.user_public = None

    def _public_id(self, label, raw_id):
        key = (label, raw_id)
        if key not in self.public:
            slug = _slug(label)
            self.counters[slug] = self.counters.get(slug, 0) + 1
            self.public[key] = f"{slug}_{self.counters[slug]}"
        return self.public[key]

    def build(self, dets, user_raw, img_w, img_h):
        """Returns (scene_dict, drawn) where drawn lists (public_id, box, is_user) for debugging."""
        r = lambda v: round(min(max(float(v), 0.0), 1.0), self.decimals)
        user_obj, others, drawn = None, [], []

        for d in dets:
            is_user = user_raw is not None and d["raw_id"] == user_raw
            if is_user:
                if self.user_public is None:
                    self.user_public = self._public_id(d["label"], d["raw_id"])
                pid = self.user_public
            else:
                if d["conf"] < self.min_conf:
                    continue
                pid = self._public_id(d["label"], d["raw_id"])
            x1, y1, x2, y2 = d["box"]
            obj = {"id": pid, "label": d["label"],
                   "x": r((x1 + x2) / 2 / img_w), "y": r((y1 + y2) / 2 / img_h),
                   "h": r((y2 - y1) / img_h), "conf": r(d["conf"])}
            if is_user:
                user_obj = obj
            else:
                others.append(obj)
            drawn.append((pid, d["box"], is_user))

        others.sort(key=lambda o: (o["h"], o["conf"]), reverse=True)
        objects = ([user_obj] if user_obj else []) + others
        objects = objects[:self.max_objects]
        kept = {o["id"] for o in objects}
        drawn = [t for t in drawn if t[0] in kept]
        return {"objects": objects, "user_id": self.user_public}, drawn