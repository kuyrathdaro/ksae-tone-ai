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
| `KSAE_MODELS_ROOT` | *(unset)* | Restrict Admin `model_dir` registrations to a safe root folder (`/app/models` in Docker) |
| `KSAE_DB_PATH` | `data/ksae_tone.db` | SQLite database path (ignored by git under `data/`) |
| `KSAE_MAX_UPLOAD_MB` | `100` | Maximum uploaded file size in MB |
| `KSAE_MAX_DURATION_SEC` | `900` | Maximum audio/video duration in seconds (15 minutes) |
| `KSAE_MAX_CONCURRENT_ANALYSES` | `2` | Maximum simultaneous `/analyze` jobs before returning HTTP `429` |
| `KSAE_ENABLE_SEPARATION` | `false` | Opt-in to allow `?separate=true` vocal/drum removal via optional `demucs` |
| `KSAE_CORS_ORIGINS` | `*` | Comma-separated allowed CORS origins (set explicit origins in production) |
| `KSAE_API_KEY` | *(unset)* | Optional secret required in `X-API-Key` for guest calls to `/analyze`, `/config`, `/api/quota`, and `POST /api/wishes` |
| `KSAE_TRUST_PROXY` | `false` | Set `true` behind a reverse proxy so `X-Forwarded-For` and `X-Forwarded-Proto` are honored |
| `KSAE_COOKIE_SECURE` | `false` | Force `Secure` flag on session cookies (also enabled automatically on HTTPS) |
| `KSAE_ALLOW_WEB_SETUP` | `true` | Set `false` in production to disable `/api/auth/setup` and bootstrap Admin via `KSAE_ADMIN_PASSWORD` only |
| `KSAE_SETUP_TOKEN` | *(unset)* | Optional one-time secret required in `X-Setup-Token` (or `setup_token`) for `/api/auth/setup` |
| `KSAE_LOGIN_MAX_ATTEMPTS` | `5` | Failed staff login attempts allowed per IP/username before temporary lockout |
| `KSAE_LOGIN_WINDOW_SEC` | `900` | Brute-force lockout window in seconds (15 minutes) |
| `KSAE_ADMIN_USER` | `admin` | Optional initial Admin username when `KSAE_ADMIN_PASSWORD` is set |
| `KSAE_ADMIN_PASSWORD` | *(unset)* | Optional initial Admin password (never commit secrets) |
| `KSAE_HF_REPO` | *(unset)* | Optional Hugging Face repo (e.g. `YOUR-NAME/ksae-tone`) to pull on startup |
| `KSAE_HF_VERSION` | *(unset)* | Optional release tag (e.g. `v0.1.0`) to pull alongside `KSAE_HF_REPO` |
| `HF_TOKEN` | *(unset)* | Needed only if `KSAE_HF_REPO` is private |
| `PORT` | `7860` | Listening port in Docker (ModelScope Studio default is `7860`) |

## Built-in Security Controls

- **Hashed passwords & session tokens:** Passwords use PBKDF2-HMAC-SHA256 (120k rounds) with dummy work on unknown usernames; session tokens are stored as SHA-256 hashes and revoked automatically on password reset or staff deactivation.
- **Brute-force & burst protection:** `/api/auth/login` enforces sliding-window rate limits (`429` + `Retry-After`), guest quotas key strictly on real client IP (ignoring spoofable `X-Client-Id`), and `/analyze` caps concurrent jobs.
- **Upload & URL hardening:** `/analyze` whitelists audio/video extensions, caps file size and duration, applies an `ffmpeg` timeout, and hides internal server paths; song wish and OTA model URLs only accept `http://` or `https://`.
- **Privacy & HTTP headers:** Unverified analyses (`status="auto"`) are hidden from unauthenticated callers on `/api/analyses/{id}`, and responses include `CSP`, `X-Frame-Options: DENY`, `X-Content-Type-Options: nosniff`, and `Cache-Control: no-store` on staff APIs.

## Run with Docker / ModelScope Studio

The root [Dockerfile](../Dockerfile) bundles Python 3.12, `ffmpeg`, the bilingual Web Studio (`/`),
the Admin/Moderator console, and the Android API (`/analyze`, `/latest.json`) on port `7860`:

```sh
docker build -t ksae-tone-api .
docker run -p 7860:7860 \
  -e KSAE_HF_REPO=YOUR-NAME/ksae-tone \
  -e KSAE_HF_VERSION=v0.1.0 \
  -e KSAE_ADMIN_PASSWORD=choose-a-strong-password \
  -e KSAE_ALLOW_WEB_SETUP=false \
  -e KSAE_TRUST_PROXY=true \
  ksae-tone-api
```

On **ModelScope Studio**, choose the **Docker** SDK and set `KSAE_HF_REPO`, `KSAE_HF_VERSION`,
`KSAE_ADMIN_PASSWORD`, `KSAE_ALLOW_WEB_SETUP=false`, `KSAE_TRUST_PROXY=true` (plus `KSAE_API_KEY`
for private Android-only access and `HF_TOKEN` if your model repo is private) in the Studio's
secret environment variables.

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
  `title`, `transpose` (`-12..12`), `smooth_frames`, `min_duration`, `bass_threshold`,
  `hmm_penalty` (`0..10`), `beat_sync` (`true|false`), `separate` (`true|false`, requires
  `KSAE_ENABLE_SEPARATION=true`), `save`.
- `GET /api/songs/public` — Browse/search (`?q=`) Moderator-verified chord sheets.
- `POST /api/wishes` & `GET /api/wishes/public` — Submit (rate-limited) and view song requests.

### Moderator & Admin (cookie session or `Authorization: Bearer <token>`)
- `POST /api/auth/setup`, `POST /api/auth/login`, `POST /api/auth/logout`, `GET /api/auth/me`
- `GET /api/mod/wishes`, `PATCH /api/mod/wishes/{id}`
- `GET /api/mod/analyses`, `PATCH /api/mod/analyses/{id}`, `GET /api/mod/analyses/{id}/export.lab`
- `GET /api/admin/overview`, `GET|PUT /api/admin/settings`
- `GET|POST /api/admin/models`, `POST /api/admin/models/{version}/activate`
- `GET|POST /api/admin/users`, `PATCH /api/admin/users/{id}`
