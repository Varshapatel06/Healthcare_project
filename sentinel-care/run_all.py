#!/usr/bin/env python3
"""
Sentinel Care - start everything with one command (M3).

  python run_all.py                       engine + vision P1 + audio P1 (live camera + mic)
  python run_all.py --two                 also vision/audio for P2 (second camera = --camera2)
  python run_all.py --sim                 engine + fake-signal simulator (no camera/mic needed)
  python run_all.py --video demo_clips/p2_distress.mp4 --wav demo_clips/p2_distress.wav --patient P2
                                          engine + backup clips
  python run_all.py --engine-only

Then open the dashboard (M4), or http://127.0.0.1:8000/monitor to test.
Ctrl+C stops everything.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
import urllib.request

ROOT = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable


def wait_for_engine(timeout: float = 20) -> bool:
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=1)
            return True
        except Exception:
            time.sleep(0.5)
    return False


def main():
    ap = argparse.ArgumentParser(description="Start Sentinel Care")
    ap.add_argument("--patient", default="P1")
    ap.add_argument("--two", action="store_true", help="also run P2 (vision on --camera2, audio on default mic is skipped)")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--camera2", type=int, default=1)
    ap.add_argument("--video", help="backup video file instead of the camera")
    ap.add_argument("--wav", help="backup audio file instead of the mic")
    ap.add_argument("--sim", action="store_true", help="use the fake-signal simulator")
    ap.add_argument("--sim-auto", action="store_true", help="simulator runs the demo story by itself")
    ap.add_argument("--engine-only", action="store_true")
    args = ap.parse_args()

    procs = []

    def start(name, cmd):
        print(f"[run_all] starting {name}: {' '.join(cmd)}")
        procs.append((name, subprocess.Popen(cmd, cwd=ROOT)))

    start("engine", [PY, "-m", "uvicorn", "engine.server:app", "--host", "127.0.0.1", "--port", "8000"])
    if not wait_for_engine():
        print("[run_all] engine did not start - check the error above")
    else:
        print("[run_all] engine is up: http://127.0.0.1:8000/monitor")

    vision = os.path.join(ROOT, "vision", "run_vision.py")
    audio = os.path.join(ROOT, "audio", "run_audio.py")

    if args.sim or args.sim_auto:
        start("simulator", [PY, os.path.join(ROOT, "tools", "simulate.py")] + (["--auto"] if args.sim_auto else []))
    elif not args.engine_only:
        if os.path.exists(vision):
            cmd = [PY, vision, "--patient", args.patient]
            cmd += ["--video", args.video, "--loop"] if args.video else ["--camera", str(args.camera)]
            start(f"vision {args.patient}", cmd)
            if args.two:
                start("vision P2", [PY, vision, "--patient", "P2", "--camera", str(args.camera2)])
        else:
            print("[run_all] vision/run_vision.py not found - skipping vision")
        if os.path.exists(audio):
            cmd = [PY, audio, "--patient", args.patient]
            if args.wav:
                cmd += ["--wav", args.wav]
            start(f"audio {args.patient}", cmd)
        else:
            print("[run_all] audio/run_audio.py not found - skipping audio")

    print("[run_all] all started. Ctrl+C to stop.")
    try:
        while True:
            time.sleep(1)
            for name, p in procs:
                if p.poll() is not None and name == "engine":
                    print("[run_all] engine stopped - stopping everything")
                    raise KeyboardInterrupt
    except KeyboardInterrupt:
        pass
    finally:
        for name, p in reversed(procs):
            if p.poll() is None:
                p.terminate()
        for name, p in procs:
            try:
                p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                p.kill()
        print("[run_all] stopped")


if __name__ == "__main__":
    main()
