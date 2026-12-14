# Vision module (M1)

Watches the patient through the camera and sends the engine **2 messages every second**: `face` and `movement`.

## Files
| File | What it does |
|---|---|
| `run_vision.py` | Camera/video → MediaPipe → 1-second messages → POST `/ingest` + preview window |
| `features.py` | The math only (face features, movement, quality). No camera needed, easy to test |
| `models/` | MediaPipe models, downloaded automatically on first run |

## Install (Python 3.11)
```bash
pip install opencv-python mediapipe numpy requests
```
(or `pip install -r requirements.txt` once M3 has written it)

## Run
```bash
python vision/run_vision.py                               # webcam 0, patient P1
python vision/run_vision.py --patient P2 --camera 1       # second bed
python vision/run_vision.py --video demo_clips/p1_calm.mp4    # backup demo, loops forever
python vision/run_vision.py --no-send --print             # test without the engine
python vision/run_vision.py --log calm_p1.csv             # record numbers, prints calm ranges on exit
```
Preview keys: `q` quit · `m` mirror on/off.
Other options: `--engine http://IP:8000` (engine on another laptop), `--no-preview`, `--width 640`.

## What it sends
| Modality | Features | Meaning |
|---|---|---|
| face | `brow` | brow lowering (browDown L/R) |
| | `eye_squeeze` | eyes squinting or closing (eyeSquint + eyeBlink L/R) |
| | `mouth_stretch` | mouth stretch + upper-lip raise (mouthStretch + mouthUpperUp L/R) |
| | `grimace` | average of brow, eye_squeeze, mouth_stretch, cheekSquint, noseSneer |
| movement | `motion_energy` | whole upper body speed |
| | `hand_motion` | wrists + hand points (fidgeting, picking) |
| | `head_motion` | nose + ears (turning, rocking) |

Face values are 0–1. Movement is in **shoulder-widths per second**, so the same movement gives similar numbers near or far.

**Quality:** `ok`, `no_face` (face found in less than half the frames), `no_body`, `low_light` (mean brightness < 45).
When quality isn't `ok`, `features` is sent **empty** (`{}`), **never zeros**. The engine reads that as unavailable.

## Contract
It imports `ENGINE_URL`, `INGEST_PATH` and `make_feature_message` from `shared/contract.py`.
It prints which contract it used at startup. Checked against M3's contract: every message passes `check_feature_message`.
If M3's `make_feature_message` takes different arguments, only `build_message()` in `run_vision.py` needs changing.

## Testing checklist (step 9)
| Test | How | Expect |
|---|---|---|
| Calm vs grimace | `--no-send` and watch the panel | grimace clearly higher when grimacing |
| Fidget / head turn | move hands, then turn head | hand_motion / head_motion rise |
| Cover camera | hand over the lens | `no_face`/`no_body` or `low_light`, values `--` |
| Dark room | lights off | `low_light` |
| Near vs far | same wave at 1 m and 2 m | similar hand_motion |
| Video mode | `--video clip.mp4` | same kind of numbers, loops |
| 2 patients | two terminals, `--patient P1` and `--patient P2 --video ...` | both run |
| Engine off | run without the engine | prints "not reachable" once, keeps running |
| 10 min | leave it running | no crash |
| Calm ranges for M3 | `--log calm_<name>.csv`, sit calm 2 min, press q | table of min/mean/p95/max, send to M3 |

## Tuning knobs (top of `features.py`)
`LOW_LIGHT_BRIGHTNESS`, `MIN_FOUND_RATIO`, `POSE_VISIBILITY`, `MAX_RATE`.
