#!/usr/bin/env python3
"""
Sentinel Care - Vision module (M1).

Watches a patient through the webcam (or a video file), and every second sends
two messages to the engine:
  face:     grimace, brow, eye_squeeze, mouth_stretch      (0..1, averaged over the second)
  movement: motion_energy, hand_motion, head_motion        (shoulder-widths travelled per second)

It never sends fake zeros: when it cannot see, the message carries a quality
flag (no_face / no_body / low_light) and no feature values.

Examples:
  python vision/run_vision.py --patient P1
  python vision/run_vision.py --patient P2 --camera 1
  python vision/run_vision.py --patient P2 --video demo_clips/p2_distress.mp4 --loop
  python vision/run_vision.py --print --no-send          (test without the engine)
Press q in the preview window to quit.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.request

import cv2
import numpy as np
import requests

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "shared"))
from contract import make_feature_message, ENGINE_URL, INGEST_PATH  # noqa: E402

# ---------------------------------------------------------------------------
# Models (downloaded once into vision/models/)
# ---------------------------------------------------------------------------
MODEL_DIR = os.path.join(HERE, "models")
MODELS = {
    "face": ("face_landmarker.task",
             "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
             "face_landmarker/float16/1/face_landmarker.task"),
    "pose": ("pose_landmarker_lite.task",
             "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
             "pose_landmarker_lite/float16/1/pose_landmarker_lite.task"),
}

# ---------------------------------------------------------------------------
# Face: PSPI pain movements -> MediaPipe blendshapes
# ---------------------------------------------------------------------------
FACE_GROUPS = {
    "brow": ("browDownLeft", "browDownRight"),                              # brow lowering
    "eye_squeeze": ("eyeSquintLeft", "eyeSquintRight",
                    "eyeBlinkLeft", "eyeBlinkRight"),                       # eyes tightening/closing
    "mouth_stretch": ("mouthStretchLeft", "mouthStretchRight",
                      "mouthUpperUpLeft", "mouthUpperUpRight"),             # mouth stretch, upper lip raise
    "cheek": ("cheekSquintLeft", "cheekSquintRight"),                       # cheek raising
    "nose": ("noseSneerLeft", "noseSneerRight"),                            # nose wrinkling
}

# ---------------------------------------------------------------------------
# Body: MediaPipe Pose landmark numbers
# ---------------------------------------------------------------------------
NOSE, LEFT_EAR, RIGHT_EAR = 0, 7, 8
LEFT_SHOULDER, RIGHT_SHOULDER = 11, 12
HAND_POINTS = (15, 16, 17, 18, 19, 20, 21, 22)      # wrists, pinkies, index fingers, thumbs
HEAD_POINTS = (NOSE, LEFT_EAR, RIGHT_EAR)
BODY_POINTS = tuple(range(25))                      # head, arms, torso, hips (legs are often under a blanket)
VISIBLE = 0.5                                       # landmark visibility needed to use a point

LOW_LIGHT_LEVEL = 40        # mean grey value 0..255 below this = too dark
MIN_SEEN_FRACTION = 0.5     # face/body must be found in at least half the frames of the second


# ===========================================================================
# Pure feature functions (easy to test without a camera)
# ===========================================================================
def face_features(blendshapes: dict) -> dict:
    """blendshapes = {name: score 0..1} for ONE frame -> the 4 face features."""
    def avg(names):
        return float(np.mean([blendshapes.get(n, 0.0) for n in names]))
    g = {k: avg(v) for k, v in FACE_GROUPS.items()}
    grimace = float(np.mean([g["brow"], g["eye_squeeze"], g["mouth_stretch"], g["cheek"], g["nose"]]))
    return {"grimace": grimace, "brow": g["brow"],
            "eye_squeeze": g["eye_squeeze"], "mouth_stretch": g["mouth_stretch"]}


def shoulder_width(points: np.ndarray, vis: np.ndarray) -> float | None:
    """Distance between the shoulders in pixels, or None if a shoulder is not visible."""
    if vis[LEFT_SHOULDER] < VISIBLE or vis[RIGHT_SHOULDER] < VISIBLE:
        return None
    return float(np.linalg.norm(points[LEFT_SHOULDER] - points[RIGHT_SHOULDER]))


def group_motion(prev: np.ndarray, cur: np.ndarray, prev_vis: np.ndarray, cur_vis: np.ndarray,
                 idx: tuple, scale: float) -> float | None:
    """Average distance moved by the points in idx between two frames, in shoulder widths."""
    ids = [i for i in idx if prev_vis[i] >= VISIBLE and cur_vis[i] >= VISIBLE]
    if not ids:
        return None
    d = np.linalg.norm(cur[ids] - prev[ids], axis=1)
    return float(np.mean(d) / scale)


class SecondWindow:
    """Collects one second of frames and turns them into the two messages."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.frames = 0
        self.face_frames = 0
        self.pose_frames = 0
        self.brightness = []
        self.face = []                                    # list of per-frame face feature dicts
        self.motion = {"motion_energy": [], "hand_motion": [], "head_motion": []}
        self.motion_pairs = 0                             # frame pairs where motion was measured

    def add(self, brightness: float, face: dict | None, motion: dict | None, pose_seen: bool):
        self.frames += 1
        self.brightness.append(brightness)
        if face is not None:
            self.face_frames += 1
            self.face.append(face)
        if pose_seen:
            self.pose_frames += 1
        if motion is not None:
            self.motion_pairs += 1
            for k, v in motion.items():
                if v is not None:
                    self.motion[k].append(v)

    def build(self, patient: str, now: float) -> tuple[dict, dict]:
        dark = self.frames > 0 and float(np.mean(self.brightness)) < LOW_LIGHT_LEVEL

        # ---- face ----
        if self.frames == 0 or dark:
            fq, ff = ("low_light" if dark else "no_face"), {}
        elif self.face_frames < MIN_SEEN_FRACTION * self.frames:
            fq, ff = "no_face", {}
        else:
            fq = "ok"
            ff = {k: round(float(np.mean([f[k] for f in self.face])), 4) for k in self.face[0]}

        # ---- movement ----
        if self.frames == 0 or dark:
            mq, mf = ("low_light" if dark else "no_body"), {}
        elif self.pose_frames < MIN_SEEN_FRACTION * self.frames or not self.motion["motion_energy"]:
            mq, mf = "no_body", {}
        else:
            mq = "ok"
            # Sum of per-frame movement = distance travelled this second. Scale up for
            # frames where the body was lost, so the value does not depend on fps.
            pairs_possible = max(self.frames - 1, 1)
            fill = pairs_possible / max(self.motion_pairs, 1)
            mf = {}
            for k, vals in self.motion.items():
                mf[k] = round(float(np.sum(vals)) * fill, 4) if vals else 0.0
        face_msg = make_feature_message(patient, "face", ff, quality=fq, timestamp=now)
        move_msg = make_feature_message(patient, "movement", mf, quality=mq, timestamp=now)
        return face_msg, move_msg


# ===========================================================================
# MediaPipe setup
# ===========================================================================
def ensure_models() -> dict:
    os.makedirs(MODEL_DIR, exist_ok=True)
    paths = {}
    for key, (fname, url) in MODELS.items():
        path = os.path.join(MODEL_DIR, fname)
        if not os.path.exists(path):
            print(f"[vision] downloading {fname} ...")
            urllib.request.urlretrieve(url, path)
        paths[key] = path
    return paths


def make_detectors(paths: dict):
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision

    face = mp_vision.FaceLandmarker.create_from_options(mp_vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=paths["face"]),
        running_mode=mp_vision.RunningMode.VIDEO,
        num_faces=1,
        output_face_blendshapes=True,
    ))
    pose = mp_vision.PoseLandmarker.create_from_options(mp_vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=paths["pose"]),
        running_mode=mp_vision.RunningMode.VIDEO,
        num_poses=1,
    ))
    return mp, face, pose


# ===========================================================================
# Sending
# ===========================================================================
class Sender:
    def __init__(self, enabled: bool, show: bool):
        self.enabled, self.show = enabled, show
        self.session = requests.Session()
        self.last_warning = 0.0

    def send(self, msg: dict):
        if self.show:
            print(json.dumps(msg))
        if not self.enabled:
            return
        try:
            self.session.post(ENGINE_URL + INGEST_PATH, json=msg, timeout=0.5)
        except requests.exceptions.RequestException:
            if time.time() - self.last_warning > 10:        # engine not running yet: warn, keep going
                print(f"[vision] engine not reachable at {ENGINE_URL} - still running")
                self.last_warning = time.time()


# ===========================================================================
# Preview drawing
# ===========================================================================
def draw_preview(frame, face_pts, pose_pts, pose_vis, last_face, last_move, patient, fps):
    h, w = frame.shape[:2]
    if face_pts is not None:
        for x, y in face_pts[::4]:                     # every 4th face point is enough to see it
            cv2.circle(frame, (int(x), int(y)), 1, (80, 220, 255), -1, cv2.LINE_AA)
    if pose_pts is not None:
        for i in BODY_POINTS:
            if pose_vis[i] >= VISIBLE:
                color = (60, 60, 255) if i in HAND_POINTS else (120, 255, 120)
                cv2.circle(frame, (int(pose_pts[i][0]), int(pose_pts[i][1])), 4, color, -1, cv2.LINE_AA)
    cv2.rectangle(frame, (0, 0), (w, 92), (0, 0, 0), -1)
    lines = [f"{patient}  {fps:4.1f} fps   face: {last_face.get('quality', '-')}   body: {last_move.get('quality', '-')}"]
    ff, mf = last_face.get("features", {}), last_move.get("features", {})
    lines.append("grimace %.2f  brow %.2f  eyes %.2f  mouth %.2f" % tuple(
        ff.get(k, 0) for k in ("grimace", "brow", "eye_squeeze", "mouth_stretch")) if ff else "face: not visible")
    lines.append("motion %.2f  hands %.2f  head %.2f" % tuple(
        mf.get(k, 0) for k in ("motion_energy", "hand_motion", "head_motion")) if mf else "body: not visible")
    for i, t in enumerate(lines):
        cv2.putText(frame, t, (10, 24 + i * 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)


# ===========================================================================
# Main loop
# ===========================================================================
def open_source(args):
    if args.video:
        cap = cv2.VideoCapture(args.video)
        if not cap.isOpened():
            sys.exit(f"[vision] cannot open video {args.video}")
        return cap, (cap.get(cv2.CAP_PROP_FPS) or 30.0)
    backend = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY     # DSHOW opens faster on Windows
    cap = cv2.VideoCapture(args.camera, backend)
    if not cap.isOpened():
        sys.exit(f"[vision] cannot open camera {args.camera} (try --camera 1)")
    return cap, None


def main():
    ap = argparse.ArgumentParser(description="Sentinel Care vision module")
    ap.add_argument("--patient", default="P1")
    ap.add_argument("--camera", type=int, default=0, help="webcam number (0, 1, ...)")
    ap.add_argument("--video", help="use a video file instead of the webcam")
    ap.add_argument("--loop", action="store_true", help="restart the video when it ends")
    ap.add_argument("--width", type=int, default=640, help="resize frames to this width")
    ap.add_argument("--no-preview", action="store_true")
    ap.add_argument("--print", action="store_true", help="print every message")
    ap.add_argument("--no-send", action="store_true", help="do not send to the engine")
    args = ap.parse_args()

    mp, face_det, pose_det = make_detectors(ensure_models())
    cap, video_fps = open_source(args)
    sender = Sender(enabled=not args.no_send, show=args.print)
    window = SecondWindow()
    window_start = time.time()
    last_ts_ms = 0
    prev_pose = prev_vis = None
    scale_hist = []                       # recent shoulder widths, for a steady scale
    last_face_msg, last_move_msg = {}, {}
    fps, fps_t, fps_n = 0.0, time.time(), 0
    video_t0, video_frame = time.time(), 0
    print(f"[vision] running for {args.patient}. Press q in the window to quit.")

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                if args.video and args.loop:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    video_t0, video_frame = time.time(), 0
                    continue
                print("[vision] no more frames")
                break

            # play video files at real speed, so 1 second of video = 1 second of messages
            if video_fps:
                video_frame += 1
                wait = video_t0 + video_frame / video_fps - time.time()
                if wait > 0:
                    time.sleep(wait)

            h, w = frame.shape[:2]
            if w != args.width:
                frame = cv2.resize(frame, (args.width, int(h * args.width / w)))
                h, w = frame.shape[:2]
            grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            brightness = float(grey.mean())

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            ts_ms = max(int(time.monotonic() * 1000), last_ts_ms + 1)     # must always increase
            last_ts_ms = ts_ms
            face_res = face_det.detect_for_video(image, ts_ms)
            pose_res = pose_det.detect_for_video(image, ts_ms)

            # ---- face ----
            face = face_pts = None
            if face_res.face_blendshapes:
                bs = {c.category_name: c.score for c in face_res.face_blendshapes[0]}
                face = face_features(bs)
                face_pts = np.array([(p.x * w, p.y * h) for p in face_res.face_landmarks[0]])

            # ---- body ----
            motion = None
            pose_pts = pose_vis = None
            if pose_res.pose_landmarks:
                lm = pose_res.pose_landmarks[0]
                pose_pts = np.array([(p.x * w, p.y * h) for p in lm])
                pose_vis = np.array([p.visibility for p in lm])
                sw = shoulder_width(pose_pts, pose_vis)
                if sw and sw > 0.05 * w:
                    scale_hist = (scale_hist + [sw])[-30:]
                if prev_pose is not None and scale_hist:
                    scale = float(np.median(scale_hist))
                    motion = {
                        "motion_energy": group_motion(prev_pose, pose_pts, prev_vis, pose_vis, BODY_POINTS, scale),
                        "hand_motion": group_motion(prev_pose, pose_pts, prev_vis, pose_vis, HAND_POINTS, scale),
                        "head_motion": group_motion(prev_pose, pose_pts, prev_vis, pose_vis, HEAD_POINTS, scale),
                    }
                    if motion["motion_energy"] is None:
                        motion = None
                prev_pose, prev_vis = pose_pts, pose_vis
            else:
                prev_pose = prev_vis = None         # body lost: do not count the jump when it comes back

            window.add(brightness, face, motion, pose_res.pose_landmarks != [])

            # ---- every second: build + send ----
            now = time.time()
            if now - window_start >= 1.0:
                last_face_msg, last_move_msg = window.build(args.patient, now)
                sender.send(last_face_msg)
                sender.send(last_move_msg)
                window.reset()
                window_start = now

            # ---- preview ----
            fps_n += 1
            if now - fps_t >= 1.0:
                fps, fps_t, fps_n = fps_n / (now - fps_t), now, 0
            if not args.no_preview:
                draw_preview(frame, face_pts, pose_pts, pose_vis, last_face_msg, last_move_msg, args.patient, fps)
                cv2.imshow(f"Sentinel Care vision - {args.patient}", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        cv2.destroyAllWindows()
        face_det.close()
        pose_det.close()


if __name__ == "__main__":
    main()
