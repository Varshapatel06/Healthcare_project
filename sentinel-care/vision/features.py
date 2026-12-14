"""
Pure feature math for the vision module (no camera, no MediaPipe imports).
Kept separate so it can be unit-tested without a webcam.

Face features   (V6)  : brow, eye_squeeze, mouth_stretch, grimace   -> 0..1
Movement features (V8): motion_energy, hand_motion, head_motion     -> shoulder-widths per second
Quality (V11)         : ok | no_face | no_body | low_light
"""
from __future__ import annotations

import math

# ---------------------------------------------------------------- tunables
LOW_LIGHT_BRIGHTNESS = 45      # mean grey level 0..255 below this = low_light
MIN_FOUND_RATIO = 0.5          # face/body must be found in at least half the frames of a second
POSE_VISIBILITY = 0.5          # MediaPipe pose point counts as visible above this
MAX_RATE = 5.0                 # cap per-frame speed (shoulder widths / s) to ignore tracking glitches
MAX_GAP_S = 0.5                # if frames are further apart than this, don't measure motion across the gap

FACE_FEATURES = ("brow", "eye_squeeze", "mouth_stretch", "grimace")
MOVE_FEATURES = ("motion_energy", "hand_motion", "head_motion")

# MediaPipe Pose indices
UPPER_BODY = list(range(0, 25))          # face points, shoulders, elbows, wrists, hands, hips
HANDS = [15, 16, 17, 18, 19, 20, 21, 22]  # wrists + pinky/index/thumb
HEAD = [0, 7, 8]                          # nose + left/right ear
L_SHOULDER, R_SHOULDER = 11, 12


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def face_features(bs: dict[str, float]) -> dict[str, float]:
    """bs = {blendshape_name: score 0..1} from MediaPipe Face Landmarker (V5).
    Every feature averages left + right, so values stay in 0..1."""
    g = lambda *names: _mean([bs.get(n, 0.0) for n in names])
    brow = g("browDownLeft", "browDownRight")                                        # AU4
    eye_squeeze = g("eyeSquintLeft", "eyeSquintRight", "eyeBlinkLeft", "eyeBlinkRight")  # AU6/7 + AU43
    mouth_stretch = g("mouthStretchLeft", "mouthStretchRight",
                      "mouthUpperUpLeft", "mouthUpperUpRight")                        # AU20 + AU10
    cheek = g("cheekSquintLeft", "cheekSquintRight")                                  # AU6
    nose = g("noseSneerLeft", "noseSneerRight")                                       # AU9
    grimace = (brow + eye_squeeze + mouth_stretch + cheek + nose) / 5
    return {"brow": brow, "eye_squeeze": eye_squeeze,
            "mouth_stretch": mouth_stretch, "grimace": grimace}


class MotionTracker:
    """Turns consecutive pose frames into movement speeds (V8),
    divided by shoulder width so near and far give similar numbers (V9)."""

    def __init__(self):
        self.prev = None
        self.prev_t = None
        self.shoulder_w = None

    def reset(self):
        self.prev = self.prev_t = None

    def update(self, pts, t: float):
        """pts = list of 33 (x, y, visibility) in normalised image coords. t = seconds.
        Returns {motion_energy, hand_motion, head_motion} or None (first frame / gap)."""
        ls, rs = pts[L_SHOULDER], pts[R_SHOULDER]
        if ls[2] > POSE_VISIBILITY and rs[2] > POSE_VISIBILITY:
            sw = math.hypot(ls[0] - rs[0], ls[1] - rs[1])
            if sw > 0.02:
                self.shoulder_w = sw
        prev, prev_t = self.prev, self.prev_t
        self.prev, self.prev_t = pts, t
        if prev is None or self.shoulder_w is None:
            return None
        dt = t - prev_t
        if dt <= 0 or dt > MAX_GAP_S:
            return None

        def speed(group):
            v = []
            for i in group:
                a, b = prev[i], pts[i]
                if a[2] > POSE_VISIBILITY and b[2] > POSE_VISIBILITY:
                    d = math.hypot(b[0] - a[0], b[1] - a[1]) / self.shoulder_w / dt
                    v.append(min(d, MAX_RATE))
            return _mean(v)

        return {"motion_energy": speed(UPPER_BODY),
                "hand_motion": speed(HANDS),
                "head_motion": speed(HEAD)}


class SecondAggregator:
    """Collects one second of frames and produces one face + one movement result (V10, V11)."""

    def __init__(self):
        self.clear()

    def clear(self):
        self.frames = 0
        self.bright = []
        self.face = []       # per-frame face feature dicts (frames where a face was found)
        self.pose_found = 0
        self.move = []       # per-frame movement dicts

    def add(self, brightness: float, face: dict | None, pose_found: bool, move: dict | None):
        self.frames += 1
        self.bright.append(brightness)
        if face is not None:
            self.face.append(face)
        if pose_found:
            self.pose_found += 1
        if move is not None:
            self.move.append(move)

    def flush(self):
        """Returns ((face_features|None, face_quality), (move_features|None, move_quality)).
        Features are None when quality != ok -- never fake zeros."""
        n = max(self.frames, 1)
        low = (_mean(self.bright) or 0) < LOW_LIGHT_BRIGHTNESS

        if low:
            fq = "low_light"
        elif len(self.face) / n < MIN_FOUND_RATIO:
            fq = "no_face"
        else:
            fq = "ok"
        ff = {k: _mean([f[k] for f in self.face]) for k in FACE_FEATURES} if fq == "ok" else None

        if low:
            mq = "low_light"
        elif self.pose_found / n < MIN_FOUND_RATIO or not self.move:
            mq = "no_body"
        else:
            mq = "ok"
        mf = None
        if mq == "ok":
            mf = {k: _mean([m.get(k) for m in self.move]) for k in MOVE_FEATURES}
            # a group with no visible points all second (e.g. hands out of frame) -> 0.0 would lie,
            # so mark the whole message unavailable only if the main signal is missing
            if mf["motion_energy"] is None:
                mf, mq = None, "no_body"
            else:
                mf = {k: (v if v is not None else 0.0) for k, v in mf.items()}
                # hands/head not visible but body is: treated as "not moving" for that part
        self.clear()
        return (ff, fq), (mf, mq)
