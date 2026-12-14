"""
Sentinel Care · M1 Vision module

Watches the patient through a webcam (or a video file) and sends the engine
2 messages every second: one "face" and one "movement".

  python vision/run_vision.py                          # webcam 0, patient P1
  python vision/run_vision.py --patient P2 --camera 1  # second bed
  python vision/run_vision.py --video demo_clips/p1_calm.mp4   # backup demo (loops)
  python vision/run_vision.py --log calm_p1.csv        # save numbers, print calm ranges on exit

Keys in the preview window:  q = quit,  m = mirror on/off
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import time
import urllib.request

import cv2
import numpy as np
import requests

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from features import (FACE_FEATURES, MOVE_FEATURES, MotionTracker,  # noqa: E402
                      SecondAggregator, face_features)

# ---------------------------------------------------------------- contract (S4, frozen, from M3)
try:
    from shared.contract import ENGINE_URL, INGEST_PATH, make_feature_message
    CONTRACT = "shared/contract.py"
except ImportError:
    # Temporary stand-in until M3's shared/contract.py exists. Delete once it does.
    ENGINE_URL, INGEST_PATH = "http://127.0.0.1:8000", "/ingest"

    def make_feature_message(patient_id, modality, features, quality, timestamp=None):
        return {"type": "feature", "patient_id": patient_id, "modality": modality,
                "timestamp": timestamp if timestamp is not None else time.time(),
                "features": features, "quality": quality}
    CONTRACT = "built-in stand-in (shared/contract.py not found)"


def build_message(patient, modality, feats, quality, ts):
    """The ONLY place that calls the contract. If M3's make_feature_message has a
    different signature, change just this function."""
    if feats is None:
        # Can't see -> send NO numbers (empty features) and let quality say why.
        # Never zeros: zero would mean "calm". contract.check_feature_message accepts {},
        # and the engine treats quality not in AVAILABLE_QUALITY as unavailable.
        feats = {}
    else:
        feats = {k: round(float(v), 4) for k, v in feats.items()}
    return make_feature_message(patient_id=patient, modality=modality,
                                features=feats, quality=quality, timestamp=ts)


# ---------------------------------------------------------------- models (V14)
MODELS = {
    "face_landmarker.task": "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
                            "face_landmarker/float16/1/face_landmarker.task",
    "pose_landmarker_lite.task": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
                                 "pose_landmarker_lite/float16/1/pose_landmarker_lite.task",
}


def ensure_models():
    d = os.path.join(HERE, "models")
    os.makedirs(d, exist_ok=True)
    paths = {}
    for name, url in MODELS.items():
        p = os.path.join(d, name)
        if not os.path.exists(p) or os.path.getsize(p) < 1000:
            print(f"[vision] downloading {name} ...", flush=True)
            tmp = p + ".part"
            urllib.request.urlretrieve(url, tmp)
            os.replace(tmp, p)
        paths[name] = p
    return paths


def load_landmarkers(paths):
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision

    face = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=paths["face_landmarker.task"]),
        running_mode=vision.RunningMode.VIDEO, num_faces=1,
        output_face_blendshapes=True))                                            # V5
    pose = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=paths["pose_landmarker_lite.task"]),
        running_mode=vision.RunningMode.VIDEO, num_poses=1))                     # V7
    return mp, face, pose


# ---------------------------------------------------------------- sending (V12)
class Sender:
    def __init__(self, url, enabled=True):
        self.url, self.enabled = url, enabled
        self.ok = None          # last result, for the preview
        self.warned = False

    def post(self, msg):
        if not self.enabled:
            return
        try:
            r = requests.post(self.url, json=msg, timeout=0.5)
            self.ok = r.status_code < 300
            if not self.ok and not self.warned:
                print(f"[vision] engine refused message ({r.status_code}): {r.text[:200]}", flush=True)
                self.warned = True
        except Exception:
            if self.ok is not False and not self.warned:
                print(f"[vision] engine not reachable at {self.url}. Carrying on, will keep trying.", flush=True)
                self.warned = True
            self.ok = False
        else:
            if self.ok:
                self.warned = False


# ---------------------------------------------------------------- preview (V13)
POSE_LINES = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24),
              (15, 17), (15, 19), (16, 18), (16, 20), (0, 7), (0, 8)]
FACE_DOTS = [70, 63, 105, 66, 107, 336, 296, 334, 293, 300,      # brows
             33, 159, 133, 145, 362, 386, 263, 374,              # eyes
             61, 291, 0, 17, 13, 14, 1, 4, 98, 327]              # mouth + nose
ORANGE, CREAM, GREY, RED, GREEN = (31, 90, 255), (232, 239, 242), (130, 130, 130), (60, 60, 230), (120, 200, 90)


def draw_preview(img, face_lm, pose_pts, last, sender, patient, fps, mirror):
    h, w = img.shape[:2]
    if pose_pts:
        for a, b in POSE_LINES:
            pa, pb = pose_pts[a], pose_pts[b]
            if pa[2] > .5 and pb[2] > .5:
                cv2.line(img, (int(pa[0]*w), int(pa[1]*h)), (int(pb[0]*w), int(pb[1]*h)), CREAM, 2, cv2.LINE_AA)
        for i in (15, 16, 0):
            p = pose_pts[i]
            if p[2] > .5:
                cv2.circle(img, (int(p[0]*w), int(p[1]*h)), 5, ORANGE, -1, cv2.LINE_AA)
    if face_lm:
        for i in FACE_DOTS:
            p = face_lm[i]
            cv2.circle(img, (int(p.x*w), int(p.y*h)), 2, ORANGE, -1, cv2.LINE_AA)
    if mirror:
        img = cv2.flip(img, 1)

    # side panel with live numbers
    panel = np.full((h, 300, 3), 22, np.uint8)
    y = 30

    def put(text, color=CREAM, scale=.55, bold=1):
        nonlocal y
        cv2.putText(panel, text, (16, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, bold, cv2.LINE_AA)
        y += int(28 * scale / .55)

    def bar(name, v, vmax):
        nonlocal y
        cv2.putText(panel, name, (16, y), cv2.FONT_HERSHEY_SIMPLEX, .45, GREY, 1, cv2.LINE_AA)
        txt = "--" if v is None else f"{v:.3f}"
        cv2.putText(panel, txt, (220, y), cv2.FONT_HERSHEY_SIMPLEX, .45, CREAM, 1, cv2.LINE_AA)
        y += 8
        cv2.rectangle(panel, (16, y), (284, y + 6), (50, 50, 50), -1)
        if v is not None:
            cv2.rectangle(panel, (16, y), (16 + int(268 * min(v / vmax, 1)), y + 6), ORANGE, -1)
        y += 22

    put(f"SENTINEL CARE  {patient}", ORANGE, .6, 2)
    eng = "engine off" if not sender.enabled else ("engine connected" if sender.ok else "engine not reachable")
    put(f"{fps:4.1f} fps  |  {eng}", GREEN if sender.ok else GREY, .45)
    y += 6
    (ff, fq), (mf, mq) = last
    put(f"FACE  [{fq}]", GREEN if fq == "ok" else RED, .55, 2)
    for k in FACE_FEATURES:
        bar(k, None if ff is None else ff[k], 1.0)
    y += 6
    put(f"MOVEMENT  [{mq}]", GREEN if mq == "ok" else RED, .55, 2)
    for k in MOVE_FEATURES:
        bar(k, None if mf is None else mf[k], 2.0)
    return np.hstack([img, panel])


# ---------------------------------------------------------------- calm-range log (testing step)
class Logger:
    def __init__(self, path):
        self.path = path
        self.rows = []
        self.f = open(path, "w", newline="")
        self.w = csv.writer(self.f)
        self.w.writerow(["time", "face_quality", *FACE_FEATURES, "move_quality", *MOVE_FEATURES])

    def add(self, ts, ff, fq, mf, mq):
        row = [round(ts, 2), fq, *[None if ff is None else round(ff[k], 4) for k in FACE_FEATURES],
               mq, *[None if mf is None else round(mf[k], 4) for k in MOVE_FEATURES]]
        self.w.writerow(row)
        self.f.flush()
        self.rows.append((ff, mf))

    def summary(self):
        self.f.close()
        print(f"\n[vision] saved {len(self.rows)} seconds to {self.path}")
        print(f"{'feature':15s} {'n':>5s} {'min':>8s} {'mean':>8s} {'p95':>8s} {'max':>8s}")
        for group, names in ((0, FACE_FEATURES), (1, MOVE_FEATURES)):
            for k in names:
                v = np.array([r[group][k] for r in self.rows if r[group] is not None])
                if len(v):
                    print(f"{k:15s} {len(v):5d} {v.min():8.3f} {v.mean():8.3f} "
                          f"{np.percentile(v, 95):8.3f} {v.max():8.3f}")
                else:
                    print(f"{k:15s}     0  (never seen)")


# ---------------------------------------------------------------- main loop
def main():
    ap = argparse.ArgumentParser(description="Sentinel Care vision module (M1)")
    ap.add_argument("--patient", default="P1", help="patient id, e.g. P1 or P2 (V3)")
    ap.add_argument("--camera", type=int, default=0, help="webcam index (V1)")
    ap.add_argument("--video", help="video file instead of webcam; plays at real speed and loops (V2)")
    ap.add_argument("--width", type=int, default=640, help="resize frames to this width (V4)")
    ap.add_argument("--engine", default=None, help="override ENGINE_URL, e.g. http://192.168.1.5:8000")
    ap.add_argument("--no-send", action="store_true", help="don't POST, just compute + show")
    ap.add_argument("--no-preview", action="store_true", help="no window (headless)")
    ap.add_argument("--mirror", action="store_true", help="mirror the preview (selfie view)")
    ap.add_argument("--print", action="store_true", help="print both messages every second")
    ap.add_argument("--log", help="save per-second numbers to CSV and print calm ranges on exit")
    args = ap.parse_args()

    url = (args.engine or ENGINE_URL).rstrip("/") + INGEST_PATH
    print(f"[vision] patient={args.patient}  source={'video ' + args.video if args.video else 'camera ' + str(args.camera)}")
    print(f"[vision] contract: {CONTRACT}")
    print(f"[vision] sending to {url}" + ("  (disabled)" if args.no_send else ""))

    mp, face_lmk, pose_lmk = load_landmarkers(ensure_models())
    cap = cv2.VideoCapture(args.video if args.video else args.camera)
    if not cap.isOpened():
        sys.exit(f"[vision] could not open {'video ' + args.video if args.video else 'camera ' + str(args.camera)}")
    if not args.video:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    vid_fps = cap.get(cv2.CAP_PROP_FPS) if args.video else 0
    vid_fps = vid_fps if 1 < vid_fps < 120 else 25

    sender = Sender(url, enabled=not args.no_send)
    logger = Logger(args.log) if args.log else None
    tracker, agg = MotionTracker(), SecondAggregator()
    last = ((None, "no_face"), (None, "no_body"))
    t_start = time.monotonic()
    sec_end = t_start + 1.0
    last_ts_ms = -1
    fps, fps_n, fps_t = 0.0, 0, t_start
    frame_i = 0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                if args.video:                          # loop the backup clip (V2)
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    tracker.reset()
                    continue
                print("[vision] camera frame failed, retrying ...", flush=True)
                time.sleep(0.2)
                continue
            frame_i += 1
            now = time.monotonic()
            if args.video:                              # play at real speed
                due = t_start + frame_i / vid_fps
                if due > now:
                    time.sleep(due - now)
                    now = time.monotonic()

            h, w = frame.shape[:2]                      # V4 resize
            if w != args.width:
                frame = cv2.resize(frame, (args.width, int(h * args.width / w)), interpolation=cv2.INTER_AREA)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            brightness = float(gray.mean())             # V11 low_light

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            ts_ms = max(int((now - t_start) * 1000), last_ts_ms + 1)   # must strictly increase
            last_ts_ms = ts_ms

            fr = face_lmk.detect_for_video(img, ts_ms)
            ff, face_lm = None, None
            if fr.face_blendshapes:
                ff = face_features({c.category_name: c.score for c in fr.face_blendshapes[0]})
                face_lm = fr.face_landmarks[0]

            pr = pose_lmk.detect_for_video(img, ts_ms)
            pose_pts, mv = None, None
            if pr.pose_landmarks:
                pose_pts = [(p.x, p.y, p.visibility if p.visibility is not None else 1.0)
                            for p in pr.pose_landmarks[0]]
                mv = tracker.update(pose_pts, now)
            else:
                tracker.reset()

            agg.add(brightness, ff, pose_pts is not None, mv)

            if now >= sec_end:                          # V10: once per second
                ts = time.time()
                last = agg.flush()
                (f_feats, fq), (m_feats, mq) = last
                fmsg = build_message(args.patient, "face", f_feats, fq, ts)
                mmsg = build_message(args.patient, "movement", m_feats, mq, ts)
                sender.post(fmsg)
                sender.post(mmsg)
                if args.print:
                    print(fmsg, "\n", mmsg, flush=True)
                if logger:
                    logger.add(ts, f_feats, fq, m_feats, mq)
                sec_end += 1.0
                if sec_end < now:                       # fell behind (slow laptop): resync
                    sec_end = now + 1.0

            fps_n += 1
            if now - fps_t >= 1.0:
                fps, fps_n, fps_t = fps_n / (now - fps_t), 0, now

            if not args.no_preview:
                view = draw_preview(frame.copy(), face_lm, pose_pts, last, sender,
                                    args.patient, fps, args.mirror)
                cv2.imshow(f"Sentinel Care · vision · {args.patient}", view)
                k = cv2.waitKey(1) & 0xFF
                if k == ord("q"):
                    break
                if k == ord("m"):
                    args.mirror = not args.mirror
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        cv2.destroyAllWindows()
        if logger:
            logger.summary()


if __name__ == "__main__":
    main()
