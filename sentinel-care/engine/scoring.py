"""
Sentinel Care - the brain (Person 3).

Pure logic, no web server and no database here, so it is easy to test:
  Step A  baseline: learn each patient's normal (mean + std per feature)
  Step B  z-score:  how unusual is this second, for THIS patient
  Step C  fusion:   normal / watch / alert with the "3 of the last 5 s" rule
  Step D  reasons:  plain sentences for every alert
  Step E  feedback: caregiver feedback raises thresholds slowly, within limits
"""

from __future__ import annotations

import sys
import os
import time
from collections import deque

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "shared"))
from contract import (  # noqa: E402
    MODALITIES, FEATURES, TWO_SIDED_FEATURES, MIN_STD, AVAILABLE_QUALITY,
    DEFAULT_THRESHOLD, THRESHOLD_STEP, THRESHOLD_MAX, WINDOW_SECONDS, SECONDS_NEEDED,
    STALE_AFTER, ALERT_LABEL, ALERT_ACTION, FEEDBACK_RAISES_THRESHOLD,
)

MIN_BASELINE_SAMPLES = 10   # need at least 10 good seconds per modality

FEATURE_TEXT = {
    "grimace": "Facial grimacing",
    "brow": "Brow lowering",
    "eye_squeeze": "Eye tightening",
    "mouth_stretch": "Mouth stretching",
    "motion_energy": "Restless body movement",
    "hand_motion": "Restless hand movement",
    "head_motion": "Head turning or rocking",
    "loudness": "Louder vocal sounds",
    "pitch": "Unusual voice pitch",
    "moan_prob": "Moaning-like sound detected",
    "voiced": "Sustained moaning-like vocal sound",
}


# ---------------------------------------------------------------------------
# Step A: baseline
# ---------------------------------------------------------------------------
def compute_baseline(samples: dict) -> dict:
    """samples = {modality: {feature: [values...]}} -> {modality: {feature: (mean, std)}}.

    Pitch is learned only from voiced seconds (pitch > 0). A modality with too
    few good seconds gets no baseline (it will show as unavailable)."""
    out: dict = {}
    for mod, feats in samples.items():
        stats = {}
        for feat, values in feats.items():
            vals = np.asarray(values, dtype=float)
            if feat == "pitch":
                vals = vals[vals > 0]
            if len(vals) < (5 if feat == "pitch" else MIN_BASELINE_SAMPLES):
                continue
            mean = float(np.mean(vals))
            std = max(float(np.std(vals)), MIN_STD.get(feat, 0.05))
            stats[feat] = (mean, std)
        if stats:
            out[mod] = stats
    return out


# ---------------------------------------------------------------------------
# Step B: z-scores
# ---------------------------------------------------------------------------
def feature_z(feat: str, value: float, mean: float, std: float) -> float | None:
    if feat == "pitch":
        if value <= 0:          # no voice this second: pitch says nothing
            return None
        return abs(value - mean) / std
    return max(0.0, (value - mean) / std)   # only increases count


def modality_score(features: dict, baseline: dict) -> tuple[float | None, dict]:
    """Return (highest z, {feature: z}). None if nothing could be scored."""
    zs = {}
    for feat, value in features.items():
        if feat not in baseline:
            continue
        mean, std = baseline[feat]
        z = feature_z(feat, value, mean, std)
        if z is not None:
            zs[feat] = round(z, 2)
    if not zs:
        return None, {}
    return max(zs.values()), zs


# ---------------------------------------------------------------------------
# Patient state: Steps C, D, E live here
# ---------------------------------------------------------------------------
class PatientState:
    def __init__(self, pid: str, name: str, bed: str,
                 baseline: dict | None = None, thresholds: dict | None = None):
        self.pid, self.name, self.bed = pid, name, bed
        self.baseline: dict = baseline or {}
        self.thresholds = {m: DEFAULT_THRESHOLD for m in MODALITIES}
        self.thresholds.update(thresholds or {})
        self.latest: dict = {}                    # modality -> (message, received_at)
        self.window: deque = deque(maxlen=WINDOW_SECONDS)   # sets of modalities above threshold
        self.streak = 0                           # seconds with 2+ signals unusual (1-s gaps forgiven)
        self.quiet = 0
        self.last_alert_reasons: list = []        # reasons from the last second with 2+ signals high
        self.level = "no_baseline"
        self.current_alert_ts: float | None = None
        self.current_alert_triggered: set = set()
        # baseline recording
        self.recording_until: float | None = None
        self.recording_total = 0
        self.samples: dict = {}

    # ---- input ------------------------------------------------------------
    def ingest(self, msg: dict, now: float | None = None) -> None:
        now = time.time() if now is None else now
        self.latest[msg["modality"]] = (msg, now)
        if self.recording_until is not None and msg["quality"] in AVAILABLE_QUALITY:
            bucket = self.samples.setdefault(msg["modality"], {})
            for f, v in msg["features"].items():
                bucket.setdefault(f, []).append(v)

    # ---- Step A trigger -----------------------------------------------------
    def start_baseline(self, seconds: int, now: float | None = None) -> None:
        now = time.time() if now is None else now
        self.recording_until = now + seconds
        self.recording_total = seconds
        self.samples = {}

    def baseline_status(self, now: float) -> dict:
        if self.recording_until is not None:
            return {"status": "recording", "seconds_left": max(0, int(round(self.recording_until - now))),
                    "total": self.recording_total}
        return {"status": "ready" if self.baseline else "none", "seconds_left": 0,
                "modalities": sorted(self.baseline)}

    def maybe_finish_baseline(self, now: float) -> dict | None:
        """If recording has ended, compute the baseline and return it (to save)."""
        if self.recording_until is None or now < self.recording_until:
            return None
        self.recording_until = None
        self.baseline = compute_baseline(self.samples)
        self.samples = {}
        self.window.clear()
        self.streak = 0
        self.current_alert_ts = None
        return self.baseline

    # ---- Steps B, C, D: one tick per second -----------------------------------
    def tick(self, now: float | None = None) -> dict:
        now = time.time() if now is None else now
        scores, available, quality, details, raw = {}, {}, {}, {}, {}
        for mod in MODALITIES:
            entry = self.latest.get(mod)
            if entry is None or now - entry[1] > STALE_AFTER:
                quality[mod] = "no_signal"
                available[mod] = False
                scores[mod] = None
                continue
            msg = entry[0]
            quality[mod] = msg["quality"]
            raw[mod] = msg["features"]
            if msg["quality"] not in AVAILABLE_QUALITY or mod not in self.baseline:
                available[mod] = False      # never treated as normal
                scores[mod] = None
                continue
            score, zs = modality_score(msg["features"], self.baseline[mod])
            available[mod] = score is not None
            scores[mod] = None if score is None else round(score, 2)
            details[mod] = zs

        result = {
            "type": "result", "patient_id": self.pid, "name": self.name, "bed": self.bed,
            "timestamp": now, "scores": scores, "thresholds": dict(self.thresholds),
            "available": available, "quality": quality, "details": details, "features": raw,
            "baseline": self.baseline_status(now), "reasons": [], "sustained_s": 0,
            "label": "", "action": "", "new_alert": False, "triggered": [],
        }

        if self.recording_until is not None or not self.baseline:
            self.level = "no_baseline"
            result["level"] = self.level
            return result

        above = {m for m in MODALITIES
                 if scores[m] is not None and scores[m] >= self.thresholds[m]}
        self.window.append(above)
        multi_seconds = sum(1 for s in self.window if len(s) >= 2)

        if multi_seconds >= SECONDS_NEEDED:
            level = "alert"
        elif above:
            level = "watch"
        else:
            level = "normal"

        # how long have 2+ signals been unusual together (1-second gaps are forgiven)
        if len(above) >= 2:
            self.streak += 1 + self.quiet
            self.quiet = 0
        elif self.streak:
            self.quiet += 1
            if self.quiet >= 2:
                self.streak, self.quiet = 0, 0

        if level == "alert":
            triggered = set().union(*[s for s in self.window if len(s) >= 2])
            if self.level != "alert":
                self.current_alert_ts = now
                self.current_alert_triggered = set()
                result["new_alert"] = True
            self.current_alert_triggered |= triggered
            result["triggered"] = sorted(self.current_alert_triggered)
            result["alert_timestamp"] = self.current_alert_ts
            if len(above) >= 2:
                reasons = self.reasons(above, scores, details)
                self.last_alert_reasons = reasons
            else:
                # still in alert from the last few seconds, but signals are dropping:
                # repeat what caused it instead of showing low, confusing numbers
                reasons = list(self.last_alert_reasons) + ["Signals are easing now."]
            result["reasons"] = reasons
            result["sustained_s"] = max(self.streak, SECONDS_NEEDED)
            result["reasons"].append(f"Sustained for {result['sustained_s']} seconds.")
            result["label"] = ALERT_LABEL
            result["action"] = ALERT_ACTION
        elif level == "watch":
            result["reasons"] = self.reasons(above, scores, details)

        self.level = level
        result["level"] = level
        return result

    # ---- Step D ---------------------------------------------------------------
    @staticmethod
    def reasons(mods: set, scores: dict, details: dict) -> list[str]:
        out = []
        for mod in MODALITIES:
            if mod not in mods or not details.get(mod):
                continue
            feat, z = max(details[mod].items(), key=lambda kv: kv[1])
            text = FEATURE_TEXT.get(feat, feat)
            if feat in ("moan_prob", "voiced"):
                out.append(f"{text} ({z:.1f}σ above this patient's normal).")
            else:
                out.append(f"{text} {z:.1f}σ above this patient's normal.")
        return out

    # ---- Step E ---------------------------------------------------------------
    def apply_feedback(self, feedback: str, triggered: list) -> list[tuple]:
        """Return list of (modality, old, new) threshold changes."""
        changes = []
        if feedback not in FEEDBACK_RAISES_THRESHOLD:
            return changes
        for mod in triggered:
            old = self.thresholds[mod]
            new = min(THRESHOLD_MAX, round(old + THRESHOLD_STEP, 2))
            if new != old:
                self.thresholds[mod] = new
                changes.append((mod, old, new))
        return changes
