#!/usr/bin/env python3
"""
Sentinel Care - fake-signal simulator (M3).

Sends realistic face / movement / voice messages to the engine, so the engine
and dashboard can be tested without a camera or microphone. Also a last-resort
demo if both the live camera and the backup clips fail.

Personas: "still" patients barely move; "fidgety" patients move a lot even when calm.

  python tools/simulate.py                          interactive: type commands
  python tools/simulate.py --auto                   run the whole demo story by itself
  python tools/simulate.py --auto --baseline 20     shorter baselines (testing)

Interactive commands (type and press Enter):
  P1 calm | P1 restless | P1 grimace | P1 moan | P1 distress | P1 hide
  baseline P1 60        start a 60 s baseline for P1
  quit
"""

from __future__ import annotations

import argparse
import os
import random
import sys
import threading
import time

import requests

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "shared"))
from contract import make_feature_message, ENGINE_URL, INGEST_PATH  # noqa: E402

# calm levels per persona: (mean, noise) for each feature
PERSONAS = {
    "still": {"grimace": (0.08, 0.02), "brow": (0.05, 0.02), "eye_squeeze": (0.15, 0.04),
              "mouth_stretch": (0.04, 0.015), "motion_energy": (0.10, 0.03),
              "hand_motion": (0.12, 0.04), "head_motion": (0.06, 0.02)},
    "fidgety": {"grimace": (0.08, 0.02), "brow": (0.05, 0.02), "eye_squeeze": (0.15, 0.04),
                "mouth_stretch": (0.04, 0.015), "motion_energy": (0.60, 0.25),
                "hand_motion": (0.90, 0.35), "head_motion": (0.30, 0.12)},
}
VOICE_CALM = {"loudness": (0.004, 0.0015), "pitch": (0.0, 0.0), "moan_prob": (0.02, 0.01), "voiced": (0.02, 0.02)}

# What each state looks like, as ABSOLUTE values (the same movement for every
# patient). A fidgety patient's normal already includes this much movement,
# so the same restlessness is normal for P1 and unusual for P2.
RESTLESS = {"motion_energy": 0.75, "hand_motion": 1.05, "head_motion": 0.35}
GRIMACE = {"grimace": 0.38, "brow": 0.45, "eye_squeeze": 0.55, "mouth_stretch": 0.35}
MOAN = {"loudness": 0.05, "pitch": 180.0, "moan_prob": 0.7, "voiced": 0.85}
STATES = {
    "calm": {},
    "restless": RESTLESS,
    "grimace": GRIMACE,
    "moan": MOAN,
    "distress": {**RESTLESS, **GRIMACE, **MOAN},
    "hide": {},      # face not visible
}


class SimPatient:
    def __init__(self, pid: str, persona: str):
        self.pid, self.persona, self.state = pid, persona, "calm"

    def messages(self) -> list[dict]:
        calm = PERSONAS[self.persona]
        extra = STATES[self.state]

        def val(name, base):
            if name in extra:                       # acting: same absolute level for everyone
                target = extra[name]
                return max(0.0, random.gauss(target, 0.1 * target))
            mean, noise = base[name]
            return max(0.0, random.gauss(mean, noise))

        face = {k: min(1.0, val(k, calm)) for k in ("grimace", "brow", "eye_squeeze", "mouth_stretch")}
        move = {k: val(k, calm) for k in ("motion_energy", "hand_motion", "head_motion")}
        voice = {k: val(k, VOICE_CALM) for k in VOICE_CALM}
        voice["voiced"] = min(1.0, voice["voiced"])
        voice["moan_prob"] = min(1.0, voice["moan_prob"])
        voiced_now = "voiced" in extra
        if not voiced_now:
            voice["pitch"] = 0.0
        vq = "ok" if voiced_now else "silent"
        if self.state == "hide":
            return [make_feature_message(self.pid, "face", {}, quality="no_face"),
                    make_feature_message(self.pid, "movement", move),
                    make_feature_message(self.pid, "voice", voice, quality=vq)]
        return [make_feature_message(self.pid, "face", face),
                make_feature_message(self.pid, "movement", move),
                make_feature_message(self.pid, "voice", voice, quality=vq)]


def sender(sim: dict, stop: threading.Event):
    s = requests.Session()
    warned = 0.0
    while not stop.is_set():
        t0 = time.time()
        for p in list(sim.values()):
            for m in p.messages():
                try:
                    s.post(ENGINE_URL + INGEST_PATH, json=m, timeout=0.5)
                except requests.exceptions.RequestException:
                    if time.time() - warned > 10:
                        print(f"[sim] engine not reachable at {ENGINE_URL}")
                        warned = time.time()
        stop.wait(max(0.0, 1.0 - (time.time() - t0)))


def start_baseline(pid: str, seconds: int):
    try:
        r = requests.post(ENGINE_URL + "/baseline", json={"patient_id": pid, "seconds": seconds}, timeout=2)
        print(f"[sim] baseline {pid} {seconds} s -> {r.status_code}")
    except requests.exceptions.RequestException as e:
        print(f"[sim] baseline failed: {e}")


def auto_demo(sim: dict, baseline_s: int):
    """The guide's demo story: P1 fidgety, P2 still."""
    def say(t):
        print(f"\n[demo] {t}")
    say(f"recording both baselines ({baseline_s} s), everyone calm")
    for pid in sim:
        sim[pid].state = "calm"
        start_baseline(pid, baseline_s)
    time.sleep(baseline_s + 3)
    say("same restless movement for both: P1 (fidgety) should stay Normal, P2 (still) should go Watch")
    for p in sim.values():
        p.state = "restless"
    time.sleep(12)
    say("P2 adds grimacing + moaning: P2 should go Alert with reasons")
    sim["P1"].state = "calm"
    sim["P2"].state = "distress"
    time.sleep(15)
    say("caregiver clicks Comfortable for P2: its triggered thresholds rise by 0.25")
    try:
        r = requests.post(ENGINE_URL + "/feedback", json={"patient_id": "P2", "feedback": "comfortable"}, timeout=2)
        print("[demo] feedback ->", r.json())
    except requests.exceptions.RequestException as e:
        print(f"[demo] feedback failed: {e}")
    say("everyone calm again")
    for p in sim.values():
        p.state = "calm"
    time.sleep(8)
    say("done")


def main():
    ap = argparse.ArgumentParser(description="Sentinel Care fake-signal simulator")
    ap.add_argument("--auto", action="store_true", help="run the demo story by itself")
    ap.add_argument("--baseline", type=int, default=60, help="baseline seconds for --auto")
    args = ap.parse_args()

    sim = {"P1": SimPatient("P1", "fidgety"), "P2": SimPatient("P2", "still")}
    stop = threading.Event()
    threading.Thread(target=sender, args=(sim, stop), daemon=True).start()
    print(f"[sim] sending P1 (fidgety) and P2 (still) to {ENGINE_URL}")

    try:
        if args.auto:
            auto_demo(sim, args.baseline)
            return
        print(__doc__.split("Interactive commands")[1])
        while True:
            parts = input("> ").strip().split()
            if not parts:
                continue
            if parts[0] == "quit":
                break
            if parts[0] == "baseline" and len(parts) >= 2:
                start_baseline(parts[1], int(parts[2]) if len(parts) > 2 else 60)
            elif len(parts) == 2 and parts[0] in sim and parts[1] in STATES:
                sim[parts[0]].state = parts[1]
                print(f"[sim] {parts[0]} -> {parts[1]}")
            else:
                print("commands: P1 calm|restless|grimace|moan|distress|hide, baseline P1 60, quit")
    except (KeyboardInterrupt, EOFError):
        pass
    finally:
        stop.set()


if __name__ == "__main__":
    main()
