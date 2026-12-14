"""
Sentinel Care - shared message contract.

Every part of the project (vision, audio, engine, dashboard) agrees on the
message formats defined here. Keep ONE copy of this file and never change a
field name without telling the whole team.

Run `python shared/contract.py` to print example messages.
"""

from __future__ import annotations

import json
import time

# ---------------------------------------------------------------------------
# Where the engine lives
# ---------------------------------------------------------------------------
ENGINE_HOST = "127.0.0.1"
ENGINE_PORT = 8000
ENGINE_URL = f"http://{ENGINE_HOST}:{ENGINE_PORT}"
INGEST_PATH = "/ingest"
WS_URL = f"ws://{ENGINE_HOST}:{ENGINE_PORT}/ws"

# ---------------------------------------------------------------------------
# Modalities and their features
# ---------------------------------------------------------------------------
MODALITIES = ("face", "movement", "voice")

FEATURES = {
    "face": ("grimace", "brow", "eye_squeeze", "mouth_stretch"),
    "movement": ("motion_energy", "hand_motion", "head_motion"),
    # "voiced" = fraction of the second that contains voice (sustained
    # vocalising such as moaning). Works even without YAMNet.
    "voice": ("loudness", "pitch", "moan_prob", "voiced"),
}

# Features where BOTH a rise and a drop are unusual (absolute z-score).
TWO_SIDED_FEATURES = {"pitch"}

# Smallest std we allow per feature, so a perfectly still baseline does not
# make tiny changes look huge (and we never divide by zero).
MIN_STD = {
    "grimace": 0.03, "brow": 0.04, "eye_squeeze": 0.05, "mouth_stretch": 0.04,
    "motion_energy": 0.05, "hand_motion": 0.08, "head_motion": 0.05,
    "loudness": 0.004, "pitch": 15.0, "moan_prob": 0.05, "voiced": 0.08,
}

# Quality values. "silent" is normal for audio (nothing happening), so it
# still counts as available. Everything else in BAD_QUALITY = unavailable.
QUALITY_OK = "ok"
QUALITY_VALUES = ("ok", "no_face", "no_body", "low_light", "silent", "noisy")
AVAILABLE_QUALITY = {"ok", "silent"}

# ---------------------------------------------------------------------------
# Levels and fusion settings
# ---------------------------------------------------------------------------
LEVELS = ("no_baseline", "normal", "watch", "alert")
DEFAULT_THRESHOLD = 2.0
THRESHOLD_STEP = 0.25
THRESHOLD_MAX = 3.5
WINDOW_SECONDS = 5          # look at the last 5 seconds
SECONDS_NEEDED = 3          # 2+ modalities high in at least 3 of them
STALE_AFTER = 3.0           # a modality with no message for 3 s = unavailable

FEEDBACK_OPTIONS = {
    "confirmed": "Discomfort confirmed",
    "comfortable": "Comfortable",
    "other_reason": "Restless for another reason",
    "needs_assessment": "Needs clinical assessment",
}
FEEDBACK_RAISES_THRESHOLD = {"comfortable", "other_reason"}

ALERT_LABEL = "Potential distress signal, not a pain diagnosis"
ALERT_ACTION = ("Check comfort, positioning and possible sources of discomfort. "
                "Perform a clinical assessment.")


# ---------------------------------------------------------------------------
# Feature message: vision / audio -> engine (POST /ingest), once per second
# ---------------------------------------------------------------------------
def make_feature_message(patient_id: str, modality: str, features: dict,
                         quality: str = QUALITY_OK, timestamp: float | None = None) -> dict:
    return {
        "type": "feature",
        "patient_id": patient_id,
        "modality": modality,
        "timestamp": time.time() if timestamp is None else timestamp,
        "features": {k: float(v) for k, v in features.items()},
        "quality": quality,
    }


def check_feature_message(msg: dict) -> tuple[bool, str]:
    """Return (ok, error_text). Used by the engine on every /ingest."""
    if not isinstance(msg, dict):
        return False, "message must be a JSON object"
    if msg.get("type") != "feature":
        return False, "type must be 'feature'"
    if not isinstance(msg.get("patient_id"), str) or not msg["patient_id"]:
        return False, "patient_id missing"
    mod = msg.get("modality")
    if mod not in MODALITIES:
        return False, f"modality must be one of {MODALITIES}"
    if msg.get("quality") not in QUALITY_VALUES:
        return False, f"quality must be one of {QUALITY_VALUES}"
    feats = msg.get("features")
    if not isinstance(feats, dict):
        return False, "features must be an object"
    for name, value in feats.items():
        if name not in FEATURES[mod]:
            return False, f"unknown feature '{name}' for modality '{mod}'"
        if not isinstance(value, (int, float)) or value != value:  # NaN check
            return False, f"feature '{name}' must be a number"
    if not isinstance(msg.get("timestamp"), (int, float)):
        return False, "timestamp must be a number (unix seconds)"
    return True, ""


# ---------------------------------------------------------------------------
# Result message: engine -> dashboard (WebSocket /ws), once per second
# ---------------------------------------------------------------------------
EXAMPLE_RESULT = {
    "type": "result",
    "patient_id": "P2",
    "name": "Patient 2",
    "bed": "Bed 02",
    "timestamp": 1765800000.0,
    "level": "alert",
    "scores": {"face": 2.8, "movement": 3.1, "voice": 2.4},
    "thresholds": {"face": 2.0, "movement": 2.0, "voice": 2.0},
    "available": {"face": True, "movement": True, "voice": True},
    "quality": {"face": "ok", "movement": "ok", "voice": "ok"},
    "reasons": [
        "Facial grimacing 2.8x above this patient's normal.",
        "Restless hand movement 3.1x above normal.",
        "Moaning-like sound detected.",
    ],
    "sustained_s": 7,
    "label": ALERT_LABEL,
    "action": ALERT_ACTION,
    "baseline": {"status": "ready", "seconds_left": 0},
}


if __name__ == "__main__":
    face = make_feature_message("P1", "face", {"grimace": 0.12, "brow": 0.08,
                                               "eye_squeeze": 0.2, "mouth_stretch": 0.05})
    move = make_feature_message("P1", "movement", {"motion_energy": 0.3, "hand_motion": 0.4,
                                                   "head_motion": 0.1})
    voice = make_feature_message("P1", "voice", {"loudness": 0.01, "pitch": 0.0,
                                                 "moan_prob": 0.0, "voiced": 0.0}, quality="silent")
    for m in (face, move, voice):
        print("FEATURE", json.dumps(m))
        print("  valid:", check_feature_message(m))
    print("RESULT", json.dumps(EXAMPLE_RESULT, indent=2))
