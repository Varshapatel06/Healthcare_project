import sys, os, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "vision"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "shared"))
import run_vision as rv
from contract import check_feature_message

def test_face_features_calm_vs_grimace():
    calm = rv.face_features({})
    assert calm["grimace"] == 0
    g = rv.face_features({n: 0.8 for names in rv.FACE_GROUPS.values() for n in names})
    assert abs(g["grimace"] - 0.8) < 1e-9 and abs(g["brow"] - 0.8) < 1e-9

def test_motion_scaled_by_shoulders():
    vis = np.ones(33)
    a = np.zeros((33, 2)); a[11] = (100, 100); a[12] = (200, 100)   # shoulders 100 px apart
    b = a.copy(); b[15] += (10, 0); b[16] += (10, 0)
    sw = rv.shoulder_width(a, vis); assert sw == 100
    hm = rv.group_motion(a, b, vis, vis, (15, 16), sw)
    assert abs(hm - 0.1) < 1e-9
    # twice as far away: everything half size -> same value
    hm2 = rv.group_motion(a/2, b/2, vis, vis, (15, 16), sw/2)
    assert abs(hm2 - 0.1) < 1e-9

def test_invisible_points_ignored():
    vis = np.zeros(33)
    a = np.zeros((33, 2))
    assert rv.group_motion(a, a, vis, vis, (15,), 100) is None
    assert rv.shoulder_width(a, vis) is None

def test_window_ok_and_valid():
    w = rv.SecondWindow()
    for _ in range(20):
        w.add(120, rv.face_features({"browDownLeft": .5}), {"motion_energy": .01, "hand_motion": .02, "head_motion": None}, True)
    f, m = w.build("P1", 1.0)
    assert f["quality"] == "ok" and m["quality"] == "ok"
    assert abs(m["features"]["hand_motion"] - 0.02*20*19/20) < 1e-3
    assert check_feature_message(f)[0] and check_feature_message(m)[0]

def test_window_no_face_no_fake_zeros():
    w = rv.SecondWindow()
    for _ in range(20):
        w.add(120, None, None, False)
    f, m = w.build("P1", 1.0)
    assert f["quality"] == "no_face" and f["features"] == {}
    assert m["quality"] == "no_body" and m["features"] == {}
    assert check_feature_message(f)[0] and check_feature_message(m)[0]

def test_window_low_light():
    w = rv.SecondWindow()
    for _ in range(20):
        w.add(10, rv.face_features({}), None, True)
    f, m = w.build("P1", 1.0)
    assert f["quality"] == "low_light" and m["quality"] == "low_light"

def test_mediapipe_api_names_exist():
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision
    import mediapipe as mp
    for n in ("FaceLandmarker", "FaceLandmarkerOptions", "PoseLandmarker", "PoseLandmarkerOptions", "RunningMode"):
        assert hasattr(mp_vision, n)
    assert hasattr(mp_python, "BaseOptions") and hasattr(mp, "Image") and hasattr(mp.ImageFormat, "SRGB")
    assert "output_face_blendshapes" in mp_vision.FaceLandmarkerOptions.__dataclass_fields__
