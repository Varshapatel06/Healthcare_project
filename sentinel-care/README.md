# Sentinel Care: engine + backend (M3)

Personalised multimodal distress detection for patients who cannot speak.
UNSCRIPTED Healthtech Buildathon, Track 03. Team Ctrl+Win, VIT Chennai.

This package holds the **engine** (M3's part) plus the shared contract, a
fake-signal simulator, a one-command launcher and tests. Vision (M1), audio (M2)
and the dashboard (M4) plug into it through `shared/contract.py`.

## Folder layout

```
sentinel-care/
  shared/contract.py     message formats + settings. Same copy for everyone. Do not edit alone.
  engine/server.py       FastAPI app: endpoints, 1-second loop, WebSocket
  engine/scoring.py      the brain: baseline, z-score, fusion, reasons, feedback
  engine/db.py           SQLite storage (sentinel.db)
  engine/monitor.html    simple test page at /monitor (not the real dashboard)
  tools/simulate.py      fake patients, for testing and as a last-resort demo
  vision/run_vision.py   M1 (reference version included)
  audio/run_audio.py     M2 (add here)
  dashboard/             M4 (add here)
  tests/                 python -m pytest -q tests
  run_all.py             starts everything with one command
  requirements.txt
```

## Run

From the `sentinel-care/` folder, with Python 3.11:

```
pip install -r requirements.txt
python run_all.py --sim-auto          # engine + simulator playing the demo story (no camera needed)
python run_all.py --sim               # engine + simulator you control by typing (P2 distress, P1 calm ...)
python run_all.py                     # engine + live vision + live audio for P1
python run_all.py --engine-only       # just the engine
uvicorn engine.server:app --port 8000 # engine alone, the guide's way
```

Then open the dashboard, or **http://127.0.0.1:8000/monitor** to watch the engine.

## API for M1, M2 and M4

Engine: `http://127.0.0.1:8000`. All bodies are JSON.

| Method | Path | Who | Body / result |
| --- | --- | --- | --- |
| POST | `/ingest` | M1, M2 | One feature message from `make_feature_message(...)`. 200 = ok, 422 = invalid (the error says why). |
| POST | `/baseline` | M4 | `{"patient_id": "P1", "seconds": 60}` (10 to 300; the guide uses 60 to 120) |
| POST | `/feedback` | M4 | `{"patient_id": "P2", "feedback": "comfortable"}`; feedback is one of `confirmed`, `comfortable`, `other_reason`, `needs_assessment`; optional `alert_timestamp` (default: latest alert). Returns threshold changes. |
| POST | `/reset_thresholds` | demo | `{"patient_id": "P2"}` puts all thresholds back to 2.0 between rehearsals |
| GET | `/patients` | M4 | Patients with bed, baseline status, level, thresholds |
| GET | `/history/{id}` | M4 | `{"alerts": [...], "scores": [last 10 min, 1 point per second]}` for the timeline |
| GET | `/health` | anyone | Quick check |
| WS | `/ws` | M4 | One **result message per patient every second** (format: `EXAMPLE_RESULT` in contract.py) |

Result message fields M4 uses: `patient_id`, `bed`, `level` (`no_baseline` / `normal` / `watch` / `alert`),
`scores` (z per modality, `null` = unavailable), `thresholds`, `available`, `quality`,
`reasons`, `sustained_s`, `label`, `action`, `baseline` (`status`: none / recording / ready, `seconds_left`),
`alert_timestamp` (during an alert), `note` (only if the Alert Explainer add-on is installed).

## How the engine decides (guide section 6)

1. **Baseline:** for 60 to 120 s the patient is calm; the engine stores mean + std per feature.
   A minimum std per feature (`MIN_STD` in contract.py) stops a very still patient from making
   tiny changes look huge. Pitch is learned from voiced seconds only.
2. **z-score** every second: `z = (value - own mean) / own std`. Only rises count, except pitch (both ways).
   Modality score = highest z among its features.
3. **Unavailable:** quality not ok (`no_face`, `no_body`, `low_light`, `noisy`) or no message for 3 s
   means the modality is unavailable, never treated as normal. `silent` audio is normal and counts.
4. **Fusion:** threshold 2.0 per modality. Normal = none above. Watch = 1+ above now.
   Alert = 2+ above in at least 3 of the last 5 seconds.
5. **Reasons:** top feature per high modality, e.g. "Facial grimacing 2.8σ above this patient's normal.",
   plus "Sustained for N seconds.", the label "Potential distress signal, not a pain diagnosis" and the
   suggested action. While an alert is fading, it repeats what caused it and adds "Signals are easing now."
6. **Feedback:** Comfortable / Restless for another reason raise the triggering thresholds by 0.25 (max 3.5).
   Confirmed / Needs clinical assessment are saved with no change. Every change is logged (`threshold_changes`).

## Database (`sentinel.db`)

patients, baselines, thresholds, threshold_changes, alerts, feedback. Only numbers and alerts are stored,
never video or audio. Delete the file for a completely fresh start.

## Tuning on integration day

* Calm person triggers Watch: raise that feature's `MIN_STD` in `shared/contract.py` (tell the team).
* A clear grimace or moan does not trigger: lower its `MIN_STD`, or record a calmer baseline.
* Alert too slow or too eager: `SECONDS_NEEDED` / `WINDOW_SECONDS` in contract.py (guide: 3 of 5).

## Add-on hook (M1's Alert Explainer)

Put `engine/explainer.py` with `def explain(result: dict) -> str`. The engine calls it for watch and alert
and adds the text as `note`. If it is missing or throws an error, the engine carries on without it.
