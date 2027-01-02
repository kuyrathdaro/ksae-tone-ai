# Ksae Tone API & Bilingual Web Studio (`KH` / `EN`)

FastAPI backend serving:

1. **Android Chord API (`POST /analyze`, `GET /latest.json`, `GET /api/quota`)** — Full Chord AI-style
   JSON response (`schema_version`, `engine`, `audio` with `bpm`, `key`, `music_start`/`music_end`,
   `tuning_cents`, `capo_suggestions`, `unique_chords`, `beats`, `waveform`, and structured
   `chords[]` with `basic`, `rich`, `root`, `quality`, `bass`, `confidence`, `bar`).
2. **Bilingual Web Studio & PWA (`GET /`, `GET /manifest.webmanifest`)** — Khmer (`ខ្មែរ`) and
   English (`EN`) UI for uploading MP3/WAV or MV (`.mp4`) files, live SVG **guitar fretboard** &
   **piano key** diagrams, **Bar Grid** & **Segments** views, **A–B practice loop**, beat
   **metronome**, **Basic ↔ Rich** toggle, Capo/Transpose, **Verified Song Library**, and
   rate-limited song requests. Can be added to Android home screens as a PWA.
3. **Admin & Moderator Console (`/`, Admin / Mod tab)** — Role-based controls backed by SQLite:
   - **Moderator:** Reviews/approves/rejects user song requests, edits & verifies song chords using
     structured `Root / Quality / Bass` dropdowns, and exports Harte `.lab` files for Kaggle
     training.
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
| `KSAE_HF_REPO` | *(unset)* | Optional Hugging Face repo (e.g. `YOUR-NAME/ksae-tone`) to pull on startup |
| `KSAE_HF_VERSION` | *(unset)* | Optional release tag (e.g. `v0.1.0`) to pull alongside `KSAE_HF_REPO` |
| `HF_TOKEN` | *(unset)* | Needed only if `KSAE_HF_REPO` is private |
| `PORT` | `7860` | Listening port in Docker (ModelScope Studio default is `7860`) |

## Run with Docker / ModelScope Studio

The root [Dockerfile](../Dockerfile) bundles Python 3.12, `ffmpeg`, the bilingual Web Studio (`/`),
the Admin/Moderator console, and the Android API (`/analyze`, `/latest.json`) on port `7860`:

```sh
docker build -t ksae-tone-api .
docker run -p 7860:7860 \
  -e KSAE_HF_REPO=YOUR-NAME/ksae-tone \
  -e KSAE_HF_VERSION=v0.1.0 \
  -e KSAE_ADMIN_PASSWORD=choose-a-strong-password \
  ksae-tone-api
```

On **ModelScope Studio**, choose the **Docker** SDK and set `KSAE_HF_REPO`, `KSAE_HF_VERSION`,
`KSAE_ADMIN_PASSWORD` (and `HF_TOKEN` if your model repo is private) in the Studio's secret
environment variables.

> **Note on SQLite persistence:** Free Studio containers reset their local disk on restart/rebuild.
> Setting `KSAE_ADMIN_PASSWORD` recreates your Admin login automatically; for permanent wish queues
> and verified chords in production, mount persistent storage to `/app/data` or connect an external
> database.

## Key Endpoints

### Public & Android
- `GET /` & `GET /manifest.webmanifest` — Bilingual `KH` / `EN` Web Studio (PWA-ready).
- `GET /health` — Server health, active model version, `default_engine`, and `needs_setup`.
- `GET /config` — Model vocabulary, audio settings, metrics, and public limits.
- `GET /latest.json` — Android OTA manifest (`version`, `default_engine`, `model_url`, `config_url`,
  `sha256`, `decoder_defaults`).
- `GET /api/quota` — Remaining daily analyze & song-request quota for the caller.
- `POST /analyze` — Upload audio or MV (`multipart/form-data`, field `file`). Optional query params:
  `title`, `transpose` (`-12..12`), `smooth_frames`, `min_duration`, `bass_threshold`, `save`.
- `GET /api/songs/public` — Browse/search (`?q=`) Moderator-verified chord sheets.
- `POST /api/wishes` & `GET /api/wishes/public` — Submit (rate-limited) and view song requests.

### Moderator & Admin (cookie session or `Authorization: Bearer <token>`)
- `POST /api/auth/setup`, `POST /api/auth/login`, `POST /api/auth/logout`, `GET /api/auth/me`
- `GET /api/mod/wishes`, `PATCH /api/mod/wishes/{id}`
- `GET /api/mod/analyses`, `PATCH /api/mod/analyses/{id}`, `GET /api/mod/analyses/{id}/export.lab`
- `GET /api/admin/overview`, `GET|PUT /api/admin/settings`
- `GET|POST /api/admin/models`, `POST /api/admin/models/{version}/activate`
- `GET|POST /api/admin/users`, `PATCH /api/admin/users/{id}`
