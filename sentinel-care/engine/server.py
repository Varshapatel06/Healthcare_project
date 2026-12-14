"""
Sentinel Care - Engine + backend (M3).

Run from the sentinel-care/ folder:
    uvicorn engine.server:app --port 8000

Endpoints
    POST /ingest                 vision / audio send one feature message per second
    POST /baseline               start recording a patient's normal  {"patient_id", "seconds"}
    POST /feedback               caregiver feedback                  {"patient_id", "feedback", "alert_timestamp"?}
    POST /reset_thresholds       demo helper: thresholds back to 2.0 {"patient_id"}
    GET  /patients               patients, baseline status, level, thresholds
    GET  /history/{patient_id}   past alerts + last 10 minutes of scores
    GET  /health                 quick check
    WS   /ws                     one result message per patient, every second
    GET  /monitor                simple engine monitor page for testing (not the real dashboard)
"""

from __future__ import annotations

import asyncio
import os
import sys
import time
from collections import deque
from contextlib import asynccontextmanager

from fastapi import Body, FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "shared"))

import db  # noqa: E402
from scoring import PatientState  # noqa: E402
from contract import (  # noqa: E402
    check_feature_message, FEEDBACK_OPTIONS, DEFAULT_THRESHOLD, MODALITIES,
)

# Optional add-on (M1's Alert Explainer). The engine works without it.
try:
    from explainer import explain  # type: ignore  # noqa: E402
except Exception:   # not built yet, or failed to load
    explain = None

DEFAULT_PATIENTS = [("P1", "Patient 1", "Bed 01"), ("P2", "Patient 2", "Bed 02")]
HISTORY_SECONDS = 600                       # keep 10 minutes of scores per patient for the timeline

patients: dict[str, PatientState] = {}
history: dict[str, deque] = {}
latest_results: dict[str, dict] = {}
clients: set[WebSocket] = set()


# ---------------------------------------------------------------------------
# Patients
# ---------------------------------------------------------------------------
def load_patient(pid: str, name: str, bed: str) -> PatientState:
    db.upsert_patient(pid, name, bed)
    st = PatientState(pid, name, bed, baseline=db.load_baseline(pid), thresholds=db.load_thresholds(pid))
    patients[pid] = st
    history[pid] = deque(maxlen=HISTORY_SECONDS)
    return st


def get_patient(pid: str, create: bool = False) -> PatientState:
    if pid not in patients:
        if not create:
            raise HTTPException(404, f"unknown patient '{pid}'")
        bed = f"Bed {len(patients) + 1:02d}"
        print(f"[engine] new patient {pid} -> {bed}")
        load_patient(pid, f"Patient {pid}", bed)
    return patients[pid]


# ---------------------------------------------------------------------------
# The 1-second loop: score every patient, save alerts, push to dashboards
# ---------------------------------------------------------------------------
def tick_patient(st: PatientState, now: float) -> dict:
    finished = st.maybe_finish_baseline(now)
    if finished is not None:
        db.save_baseline(st.pid, finished)
        print(f"[engine] baseline saved for {st.pid}: {sorted(finished)}")

    result = st.tick(now)

    if result["level"] in ("watch", "alert") and explain is not None:
        try:
            result["note"] = explain(result)
        except Exception as e:      # the add-on must never break the core
            print(f"[engine] explainer failed: {e}")

    if result["new_alert"]:
        db.save_alert(st.pid, result["alert_timestamp"], "alert", result["scores"],
                      result["reasons"], result["triggered"])
        print(f"[engine] ALERT {st.pid}: {result['reasons']}")

    history[st.pid].append({"t": round(now, 2), "level": result["level"],
                            **{m: result["scores"][m] for m in MODALITIES}})
    latest_results[st.pid] = result
    return result


async def broadcast(msg: dict) -> None:
    dead = []
    for ws in list(clients):
        try:
            await ws.send_json(msg)
        except Exception:
            dead.append(ws)
    for ws in dead:
        clients.discard(ws)


async def tick_loop() -> None:
    next_t = time.time()
    while True:
        next_t += 1.0
        now = time.time()
        for st in list(patients.values()):
            try:
                result = tick_patient(st, now)
                await broadcast(result)
            except Exception as e:      # one bad patient must not stop the others
                print(f"[engine] tick error for {st.pid}: {e!r}")
        await asyncio.sleep(max(0.0, next_t - time.time()))


@asynccontextmanager
async def lifespan(app: FastAPI):
    db.conn()
    for p in db.list_patients():
        load_patient(p["patient_id"], p["name"], p["bed"])
    for pid, name, bed in DEFAULT_PATIENTS:
        if pid not in patients:
            load_patient(pid, name, bed)
    print(f"[engine] ready with {sorted(patients)} - database {os.path.abspath(db.DB_PATH)}")
    task = asyncio.create_task(tick_loop())
    yield
    task.cancel()


app = FastAPI(title="Sentinel Care engine", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------
@app.post("/ingest")
async def ingest(msg: dict = Body(...)):
    ok, err = check_feature_message(msg)
    if not ok:
        raise HTTPException(422, err)
    get_patient(msg["patient_id"], create=True).ingest(msg)
    return {"ok": True}


@app.post("/baseline")
async def baseline(body: dict = Body(...)):
    pid = body.get("patient_id")
    seconds = int(body.get("seconds", 60))
    if not 10 <= seconds <= 300:
        raise HTTPException(422, "seconds must be between 10 and 300 (guide: 60-120)")
    st = get_patient(pid)
    st.start_baseline(seconds)
    print(f"[engine] recording baseline for {pid}: {seconds} s")
    return {"ok": True, "patient_id": pid, "seconds": seconds}


@app.post("/feedback")
async def feedback(body: dict = Body(...)):
    pid, fb = body.get("patient_id"), body.get("feedback")
    if fb not in FEEDBACK_OPTIONS:
        raise HTTPException(422, f"feedback must be one of {list(FEEDBACK_OPTIONS)}")
    st = get_patient(pid)
    alert = db.get_alert(pid, body.get("alert_timestamp"))
    if alert is None:
        raise HTTPException(404, "no alert to give feedback on")
    db.save_feedback(pid, alert["timestamp"], fb)
    changes = st.apply_feedback(fb, alert["triggered"])
    for mod, old, new in changes:
        db.set_threshold(pid, mod, old, new, reason=fb)
    print(f"[engine] feedback {pid}: {fb} -> {changes or 'no threshold change'}")
    return {"ok": True, "alert_timestamp": alert["timestamp"], "feedback": fb,
            "changes": [{"modality": m, "old": o, "new": n} for m, o, n in changes],
            "thresholds": st.thresholds}


@app.post("/reset_thresholds")
async def reset_thresholds(body: dict = Body(...)):
    st = get_patient(body.get("patient_id"))
    for mod in MODALITIES:
        if st.thresholds[mod] != DEFAULT_THRESHOLD:
            db.set_threshold(st.pid, mod, st.thresholds[mod], DEFAULT_THRESHOLD, reason="reset")
        st.thresholds[mod] = DEFAULT_THRESHOLD
    return {"ok": True, "thresholds": st.thresholds}


@app.get("/patients")
async def list_patients():
    now = time.time()
    return [{"patient_id": st.pid, "name": st.name, "bed": st.bed,
             "baseline": st.baseline_status(now), "has_baseline": bool(st.baseline),
             "level": st.level, "thresholds": st.thresholds}
            for st in sorted(patients.values(), key=lambda s: s.bed)]


@app.get("/history/{patient_id}")
async def get_history(patient_id: str):
    get_patient(patient_id)
    return {"patient_id": patient_id, "alerts": db.list_alerts(patient_id),
            "scores": list(history[patient_id])}


@app.get("/health")
async def health():
    return {"ok": True, "patients": len(patients), "clients": len(clients),
            "explainer": explain is not None}


@app.get("/monitor")
async def monitor():
    return FileResponse(os.path.join(HERE, "monitor.html"))


@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket):
    await ws.accept()
    clients.add(ws)
    try:
        for r in latest_results.values():          # show the current state at once
            await ws.send_json(r)
        while True:
            await ws.receive_text()                # keep the connection open
    except WebSocketDisconnect:
        pass
    finally:
        clients.discard(ws)
