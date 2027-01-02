# Instructions for coding agents

Training pipeline for the Ksae Tone chord-detection model: it turns audio and chord labels
into features, trains a small network on Kaggle, exports it to ONNX, and publishes versions on
Hugging Face. [README.md](README.md) has the layout, data format, Kaggle steps, release commands
and model input and output. Read it first, and update it when a change makes it wrong.

## Set up and check

Python 3.10 or newer.

```sh
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"

pytest                       # everything: about 30 seconds on a CPU, no GPU, data or token needed
pytest tests/test_chords.py  # one file
ruff check .
```

- Run `pytest` and `ruff check .` before you open a pull request. There is no CI to catch a miss.
- Do not run `ruff format`. The code is not formatted with it, so it would rewrite unrelated lines.

## Working rules

- Changes reach `main` only through a pull request.
- Merge only when the repository owner has said so in their own typed words.
- Do not deploy anything yet.
- Never put tokens or secrets, such as `HF_TOKEN` or `kaggle.json`, in the repository or in a
  notebook, including its saved output. Notebooks read `HF_TOKEN` from Kaggle secrets.
- Do not delete anything automatically, and do not write code that does.

## Security and hardening

Follow these rules whenever adding or changing API endpoints, database queries, file/media handlers,
or Web UI code (details and env vars live in [api/README.md](api/README.md)):

- **Validate all external input and URLs.** Use Pydantic schemas and parameterized SQL (`?`)
  everywhere; never interpolate user input into SQL or shell strings. Restrict user- and
  admin-supplied URLs to `http://` and `https://` (`_validate_http_url` in `api/app.py`,
  `safeHttpUrl` in `api/static/app.js`), and escape every dynamic DOM string (`escapeHtml`) with
  `rel="noopener noreferrer"` on external links to prevent XSS.
- **Harden uploads, paths, and subprocesses.** Whitelist allowed media extensions, enforce byte
  size and duration caps (`KSAE_MAX_UPLOAD_MB`, `KSAE_MAX_DURATION_SEC`), never build filesystem
  paths directly from raw upload filenames, reject `..` traversal and respect `KSAE_MODELS_ROOT`,
  and run external tools (`ffmpeg`) with list arguments (never `shell=True`), `-nostdin`, and a
  timeout.
- **Enforce auth, RBAC, and session safety.** Gate every Moderator/Admin route with
  `_require_role`, store only PBKDF2 password hashes and SHA-256 session token hashes, revoke a
  user's sessions on password reset or deactivation, keep cookies `HttpOnly` + `SameSite=Lax` +
  `Secure` on HTTPS, and protect login/setup flows with brute-force rate limits and
  `KSAE_ALLOW_WEB_SETUP` / `KSAE_SETUP_TOKEN`.
- **Prevent abuse and data leaks.** Key guest quotas on the real client IP (trusting
  `X-Forwarded-For` only when `KSAE_TRUST_PROXY=true`), guard heavy compute routes with concurrency
  limits and optional `KSAE_API_KEY`, never leak internal server paths or raw tracebacks in API
  responses, keep unverified analyses private (`status="verified"` for public reads), and preserve
  HTTP security headers (`CSP`, `X-Frame-Options`, `X-Content-Type-Options`, `Cache-Control:
  no-store` on staff routes).
- **Test security behavior.** Every new endpoint, upload handler, or auth/UI feature must add
  regression tests in `tests/test_api.py` covering unauthorized access, malformed/malicious input,
  and quota/rate enforcement, plus `node --check` on changed JS files.

## Easy to break

- **The notebooks run `main`.** They install this package from GitHub at `REF = "main"`, so a
  merge changes the next Kaggle run. If you rename or change a function that a notebook calls,
  update the notebook in the same pull request.
- **Features are shared.** `LogCQT` in `features.py` prepares the training data and is built into
  `model.onnx`. After changing it or `FeatureConfig`, features must be prepared again and the
  model retrained. Keep to operations that export to ONNX.
- **Class order is fixed.** `LABELS`, `ROOTS`, `QUALITIES`, and `BASSES` in `chords.py` give the
  meaning of each model output, so reordering them breaks existing checkpoints.
- **Dependencies are lower bounds only.** Kaggle ships its own CUDA build of torch, and a pinned
  version could replace it.
- **Data and models stay out of git.** Datasets, features, checkpoints and ONNX files are ignored
  by `.gitignore`. Tests make their own synthetic audio.
- **Published versions are final.** `push` refuses to reuse a tag. Keep that check.
