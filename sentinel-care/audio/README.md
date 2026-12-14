# Audio module (M2)

Owner: M2. Main file: `audio/run_audio.py`.

Sends ONE voice message per second to `POST http://127.0.0.1:8000/ingest`,
built with `make_feature_message(patient, "voice", features, quality)` from `shared/contract.py`.

Features: `loudness`, `pitch`, `moan_prob`, `voiced`
Quality: `ok`, `silent` (normal, nothing happening), `noisy`

Options to support: `--patient P1`, `--wav file.wav`, `--device N`, `--yamnet`
Test without the engine: run M3's engine with `python run_all.py --engine-only`
and watch http://127.0.0.1:8000/monitor

Also yours: `demo_clips/` recordings, impact metrics, ElevenLabs spoken alerts (`audio/voice_alerts/`).
