# Ksae Tone API & Bilingual Web Studio (`KH` / `EN`)

FastAPI backend serving:

1. **Android Chord API (`POST /analyze`, `GET /latest.json`, `GET /api/quota`)** — Full Chord AI-style
   JSON response (`schema_version`, `engine`, `audio` with `bpm`, `key`, `music_start`/`music_end`,
   `tuning_cents`, `capo_suggestions`, `unique_chords`, `beats`, `waveform`, and structured
   `chords[]` with `basic`, `rich`, `root`, `quality`, `bass`, `confidence`, `bar`).
2. **Bilingual Web Player (`GET /`)** — Khmer (`ខ្មែរ`) and English (`EN`) UI for uploading MP3/WAV
   or MV (`.mp4`) files, switching **Basic ↔ Rich**, Capo/Transpose, speed, Skip MV Intro, and
   submitting song requests with visible daily limits.
3. **Admin & Moderator Console (`/`, Admin / Mod tab)** — Role-based controls backed by SQLite:
   - **Moderator:** Reviews/approves/rejects user song requests, edits & verifies song chords, and
     exports Harte `.lab` files for future Kaggle training.
   - **Admin:** Controls daily user request limits, active model / engine (`api` vs `on_device`),
     Android OTA `/latest.json` manifest (update Android models without Play Store), and staff
     accounts.

## Run locally

Install the package with the `api` extra (`ffmpeg` is needed for `.mp4`/MV video extraction):

```sh
pip install -e ".[api]"
KSAE_MODEL_DIR=models/v0.1.0 uvicorn api.app:app --host 0.0.0.0 --port 8000
```

Open `http://localhost:8000/` in a browser for the Web Studio, or `http://localhost:8000/docs` for
OpenAPI docs. On first visit to the **Admin / Mod** tab, create your first Admin account (or pass
`KSAE_ADMIN_PASSWORD` in the environment for headless startup).

Environment variables:

| Variable | Default | Purpose |
| --- | --- | --- |
| `KSAE_MODEL_DIR` | *(unset)* | Path to folder containing `model.onnx` and `config.json` |
| `KSAE_DB_PATH` | `data/ksae_tone.db` | SQLite database path (ignored by git under `data/`) |
| `KSAE_MAX_UPLOAD_MB` | `100` | Maximum uploaded file size in MB |
| `KSAE_CORS_ORIGINS` | `*` | Comma-separated allowed CORS origins |
| `KSAE_ADMIN_USER` | `admin` | Optional initial Admin username when `KSAE_ADMIN_PASSWORD` is set |
| `KSAE_ADMIN_PASSWORD` | *(unset)* | Optional initial Admin password (never commit secrets) |

## Key Endpoints

### Public & Android
- `GET /` — Bilingual `KH` / `EN` Web Player, Song Request Queue, and Admin/Mod Console.
- `GET /health` — Server health, active model version, `default_engine`, and `needs_setup`.
- `GET /config` — Model vocabulary, audio settings, metrics, and public limits.
- `GET /latest.json` — Android OTA manifest (`version`, `default_engine`, `model_url`, `config_url`,
  `sha256`, `decoder_defaults`).
- `GET /api/quota` — Remaining daily analyze & song-request quota for the caller.
- `POST /analyze` — Upload audio or MV (`multipart/form-data`, field `file`). Optional query params:
  `title`, `transpose` (`-12..12`), `smooth_frames`, `min_duration`, `bass_threshold`, `save`.
- `POST /api/wishes` & `GET /api/wishes/public` — Submit (rate-limited) and view song requests.

### Moderator & Admin (cookie session or `Authorization: Bearer <token>`)
- `POST /api/auth/setup`, `POST /api/auth/login`, `POST /api/auth/logout`, `GET /api/auth/me`
- `GET /api/mod/wishes`, `PATCH /api/mod/wishes/{id}`
- `GET /api/mod/analyses`, `PATCH /api/mod/analyses/{id}`, `GET /api/mod/analyses/{id}/export.lab`
- `GET /api/admin/overview`, `GET|PUT /api/admin/settings`
- `GET|POST /api/admin/models`, `POST /api/admin/models/{version}/activate`
- `GET|POST /api/admin/users`, `PATCH /api/admin/users/{id}`
