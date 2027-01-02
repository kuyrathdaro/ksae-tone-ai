# Ksae Tone API

HTTP API that loads `model.onnx` once at startup and analyzes uploaded audio (`.mp3`, `.wav`,
`.flac`, `.ogg`, `.m4a`) or music video files (`.mp4`, `.mov`, `.mkv`, `.webm`) into timestamped
**Basic** and **Rich** chord timelines for the Android app.

## Run locally

Install the package with the `api` extra (`ffmpeg` is needed for `.mp4`/MV video extraction):

```sh
pip install -e ".[api]"
KSAE_MODEL_DIR=models/v0.1.0 uvicorn api.app:app --host 0.0.0.0 --port 8000
```

Environment variables:

| Variable | Default | Purpose |
| --- | --- | --- |
| `KSAE_MODEL_DIR` | *(unset)* | Path to folder containing `model.onnx` and `config.json` |
| `KSAE_MAX_UPLOAD_MB` | `100` | Maximum uploaded file size in MB |
| `KSAE_CORS_ORIGINS` | `*` | Comma-separated allowed CORS origins |

## Endpoints

- `GET /health` — Server status and whether a model is loaded.
- `GET /config` — Loaded model vocabulary, audio settings, and training metrics.
- `POST /analyze` — Upload an audio or MV file (`multipart/form-data`, field name `file`).
  Optional query parameters: `transpose` (`-12..12`, negative for capo), `smooth_frames`,
  `min_duration`, `bass_threshold`.

### Example request

```sh
curl -X POST "http://localhost:8000/analyze?transpose=0" \
  -F "file=@song.mp3"
```

### Example response

```json
{
  "duration": 235.4,
  "chords": [
    { "start": 0.0, "end": 14.8, "basic": "N", "rich": "N" },
    { "start": 14.8, "end": 18.2, "basic": "C", "rich": "C" },
    { "start": 18.2, "end": 21.6, "basic": "G", "rich": "G/B" },
    { "start": 21.6, "end": 25.0, "basic": "Am", "rich": "Am7" }
  ]
}
```

Your Android app only needs to call `/analyze` **once per song**, cache the JSON locally (e.g. in
Room), and switch between `basic` and `rich` (or shift chord letters for Capo) instantaneously on
the device.
