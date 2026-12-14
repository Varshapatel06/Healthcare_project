# Vision module (M1)

Owner: M1. Main file: `vision/run_vision.py` (reference version included: test it, tune it, own it).

Sends TWO messages per second (face + movement) to `POST http://127.0.0.1:8000/ingest`.
Run: `python vision/run_vision.py --patient P1` (add `--print --no-send` to test alone).
Models download into `vision/models/` on first run (git-ignored).
