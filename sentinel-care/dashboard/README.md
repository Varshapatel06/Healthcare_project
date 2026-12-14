# Dashboard (M4)

Owner: M4. React (or Streamlit). Lives entirely in this folder.

Data from the engine (`http://127.0.0.1:8000`, CORS is open):
- WebSocket `ws://127.0.0.1:8000/ws`: one result message per patient every second
  (format: `EXAMPLE_RESULT` in `shared/contract.py`)
- `POST /baseline` `{"patient_id","seconds"}`
- `POST /feedback` `{"patient_id","feedback"}`: confirmed | comfortable | other_reason | needs_assessment
- `GET /history/{patient_id}`: alerts + last 10 min of scores for the timeline
- `GET /patients`

Live test data without camera/mic: `python run_all.py --sim` (type `P2 distress`, `P2 calm` ...)
or `python run_all.py --sim-auto` (plays the whole demo story).
Full API: see the main README.
