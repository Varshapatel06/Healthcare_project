"""Engine tests (M3). Run from sentinel-care/:  python -m pytest -q tests"""
import os
import sys

import pytest

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(ROOT, "engine"))
sys.path.insert(0, os.path.join(ROOT, "shared"))

from scoring import PatientState, compute_baseline, feature_z, modality_score  # noqa: E402
from contract import make_feature_message, check_feature_message, MIN_STD  # noqa: E402


# ---------------------------------------------------------------- helpers
def feed(st, t, face=None, move=None, voice=None, fq="ok", mq="ok", vq="ok"):
    if face is not None or fq != "ok":
        st.ingest(make_feature_message(st.pid, "face", face or {}, quality=fq, timestamp=t), now=t)
    if move is not None or mq != "ok":
        st.ingest(make_feature_message(st.pid, "movement", move or {}, quality=mq, timestamp=t), now=t)
    if voice is not None or vq != "ok":
        st.ingest(make_feature_message(st.pid, "voice", voice or {}, quality=vq, timestamp=t), now=t)


CALM_FACE = {"grimace": 0.10, "brow": 0.05, "eye_squeeze": 0.15, "mouth_stretch": 0.04}
CALM_MOVE = {"motion_energy": 0.10, "hand_motion": 0.12, "head_motion": 0.06}
CALM_VOICE = {"loudness": 0.004, "pitch": 0.0, "moan_prob": 0.0, "voiced": 0.0}
HIGH_FACE = {"grimace": 0.45, "brow": 0.5, "eye_squeeze": 0.6, "mouth_stretch": 0.4}
HIGH_MOVE = {"motion_energy": 0.9, "hand_motion": 1.2, "head_motion": 0.4}
HIGH_VOICE = {"loudness": 0.06, "pitch": 190.0, "moan_prob": 0.7, "voiced": 0.9}


def ready_patient(pid="P1"):
    """A patient with a 30-second calm baseline already recorded."""
    import random
    random.seed(1)
    st = PatientState(pid, "Test", "Bed 01")
    st.start_baseline(30, now=0)
    for t in range(30):
        j = lambda v, s: v + random.uniform(-s, s)  # noqa: E731
        feed(st, t, {k: j(v, 0.02) for k, v in CALM_FACE.items()},
             {k: j(v, 0.03) for k, v in CALM_MOVE.items()},
             CALM_VOICE, vq="silent")
    assert st.maybe_finish_baseline(30) is not None
    return st


def run(st, t0, seconds, face=None, move=None, voice=None, **q):
    levels = []
    for t in range(t0, t0 + seconds):
        feed(st, t, face or CALM_FACE, move or CALM_MOVE, voice or CALM_VOICE,
             vq=q.get("vq", "silent" if voice is None else "ok"), fq=q.get("fq", "ok"))
        levels.append(st.tick(now=t + 0.5))
    return levels


# ---------------------------------------------------------------- contract
def test_contract_messages_valid_and_invalid():
    ok, _ = check_feature_message(make_feature_message("P1", "face", CALM_FACE))
    assert ok
    assert not check_feature_message({"type": "feature"})[0]
    bad = make_feature_message("P1", "face", {"nonsense": 1.0})
    assert not check_feature_message(bad)[0]
    bad = make_feature_message("P1", "face", CALM_FACE, quality="blurry")
    assert not check_feature_message(bad)[0]


# ---------------------------------------------------------------- Step A + B
def test_guide_worked_example_z_is_4():
    assert feature_z("grimace", 0.30, 0.10, 0.05) == pytest.approx(4.0)


def test_same_value_different_meaning():
    a = modality_score({"grimace": 0.30}, {"grimace": (0.10, 0.05)})[0]
    b = modality_score({"grimace": 0.30}, {"grimace": (0.25, 0.08)})[0]
    assert a == pytest.approx(4.0) and b == pytest.approx(0.62, abs=0.01)


def test_only_increases_count_but_pitch_both_ways():
    assert feature_z("grimace", 0.0, 0.10, 0.05) == 0.0
    assert feature_z("pitch", 100, 200, 20) == pytest.approx(5.0)
    assert feature_z("pitch", 300, 200, 20) == pytest.approx(5.0)
    assert feature_z("pitch", 0, 200, 20) is None          # no voice: pitch says nothing


def test_min_std_protects_still_patient():
    base = compute_baseline({"face": {"grimace": [0.1] * 30}})
    assert base["face"]["grimace"][1] == MIN_STD["grimace"]


def test_pitch_baseline_uses_voiced_seconds_only():
    base = compute_baseline({"voice": {"pitch": [0.0] * 25 + [150, 160, 155, 158, 152]}})
    assert base["voice"]["pitch"][0] == pytest.approx(155)


def test_too_few_samples_no_baseline_for_that_modality():
    base = compute_baseline({"face": {"grimace": [0.1] * 5}, "movement": {"hand_motion": [0.1] * 20}})
    assert "face" not in base and "movement" in base


# ---------------------------------------------------------------- Step C fusion
def test_no_baseline_level():
    st = PatientState("P1", "Test", "Bed 01")
    feed(st, 0, CALM_FACE, CALM_MOVE)
    assert st.tick(now=0.5)["level"] == "no_baseline"


def test_calm_is_normal():
    st = ready_patient()
    assert {r["level"] for r in run(st, 100, 10)} == {"normal"}


def test_one_signal_is_watch_never_alert():
    st = ready_patient()
    levels = [r["level"] for r in run(st, 100, 10, move=HIGH_MOVE)]
    assert set(levels) == {"watch"}


def test_two_signals_need_3_of_last_5_seconds():
    st = ready_patient()
    levels = [r["level"] for r in run(st, 100, 5, face=HIGH_FACE, move=HIGH_MOVE)]
    assert levels[:2] == ["watch", "watch"]      # 1st and 2nd second: not yet
    assert levels[2] == "alert"                  # 3rd second: alert
    assert levels[3:] == ["alert", "alert"]


def test_one_cough_gives_no_alert():
    st = ready_patient()
    run(st, 100, 5)
    levels = [r["level"] for r in run(st, 105, 1, face=HIGH_FACE, move=HIGH_MOVE, voice=HIGH_VOICE)]
    levels += [r["level"] for r in run(st, 106, 6)]
    assert "alert" not in levels


def test_unavailable_is_never_normal():
    st = ready_patient()
    r = run(st, 100, 3, fq="no_face")[-1]
    assert r["available"]["face"] is False and r["scores"]["face"] is None
    assert r["quality"]["face"] == "no_face"


def test_stale_modality_marked_unavailable():
    st = ready_patient()
    run(st, 100, 3)
    r = st.tick(now=110)          # nothing received for 7 s
    assert r["quality"]["face"] == "no_signal" and not r["available"]["movement"]


# ---------------------------------------------------------------- Step D reasons
def test_alert_has_reasons_label_action_and_duration():
    st = ready_patient()
    r = run(st, 100, 7, face=HIGH_FACE, move=HIGH_MOVE, voice=HIGH_VOICE)[-1]
    assert r["level"] == "alert"
    text = " ".join(r["reasons"])
    assert "above this patient's normal" in text
    assert "Sustained for 7 seconds." in r["reasons"]
    assert r["label"] == "Potential distress signal, not a pain diagnosis"
    assert "clinical assessment" in r["action"]
    assert set(r["triggered"]) == {"face", "movement", "voice"}


def test_sustained_counts_only_multi_signal_seconds():
    st = ready_patient()
    run(st, 100, 10, move=HIGH_MOVE)                 # 10 s of Watch first (one signal)
    r = run(st, 110, 3, face=HIGH_FACE, move=HIGH_MOVE)[-1]
    assert r["level"] == "alert" and r["sustained_s"] == 3


def test_easing_alert_keeps_real_reasons():
    st = ready_patient()
    run(st, 100, 4, face=HIGH_FACE, move=HIGH_MOVE)
    r = run(st, 104, 1)[-1]                          # calm now, but 3 of last 5 still high
    assert r["level"] == "alert"
    assert "Signals are easing now." in r["reasons"]
    assert any("Facial grimacing" in x or "Brow" in x or "Eye" in x or "Mouth" in x for x in r["reasons"])
    assert not any(" 0." in x for x in r["reasons"])


def test_new_alert_flag_only_once():
    st = ready_patient()
    flags = [r["new_alert"] for r in run(st, 100, 8, face=HIGH_FACE, move=HIGH_MOVE)]
    assert flags.count(True) == 1


# ---------------------------------------------------------------- Step E feedback
def test_feedback_rules():
    st = ready_patient()
    assert st.apply_feedback("confirmed", ["face"]) == []
    assert st.apply_feedback("needs_assessment", ["face"]) == []
    ch = st.apply_feedback("comfortable", ["face", "movement"])
    assert ch == [("face", 2.0, 2.25), ("movement", 2.0, 2.25)]
    assert st.thresholds["voice"] == 2.0
    st.apply_feedback("other_reason", ["face"])
    assert st.thresholds["face"] == 2.5


def test_threshold_never_above_3_5():
    st = ready_patient()
    for _ in range(20):
        st.apply_feedback("comfortable", ["face"])
    assert st.thresholds["face"] == 3.5


# ---------------------------------------------------------------- API (FastAPI test client)
@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("SENTINEL_DB", str(tmp_path / "test.db"))
    for m in ("db", "server", "engine.server", "engine.db"):
        sys.modules.pop(m, None)
    import server
    from fastapi.testclient import TestClient
    with TestClient(server.app) as c:
        yield c, server


def test_api_endpoints(client):
    c, server = client
    pats = c.get("/patients").json()
    assert [p["patient_id"] for p in pats] == ["P1", "P2"]
    assert c.post("/ingest", json=make_feature_message("P1", "face", CALM_FACE)).status_code == 200
    assert c.post("/ingest", json={"type": "feature"}).status_code == 422
    assert c.post("/baseline", json={"patient_id": "P1", "seconds": 5}).status_code == 422
    assert c.post("/baseline", json={"patient_id": "P1", "seconds": 60}).status_code == 200
    assert c.post("/feedback", json={"patient_id": "P1", "feedback": "nope"}).status_code == 422
    assert c.post("/feedback", json={"patient_id": "P1", "feedback": "comfortable"}).status_code == 404
    assert c.get("/history/P1").json()["alerts"] == []
    assert c.get("/history/ZZ").status_code == 404
    # unknown patient is created on first message
    assert c.post("/ingest", json=make_feature_message("P3", "face", CALM_FACE)).status_code == 200
    assert "P3" in [p["patient_id"] for p in c.get("/patients").json()]
    assert c.get("/monitor").status_code == 200
