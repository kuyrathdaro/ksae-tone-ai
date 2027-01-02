"""FastAPI backend, Android OTA manifest, Moderator/Admin API, and Web UI host.

Run locally:
    KSAE_MODEL_DIR=models/v0.1.0 uvicorn api.app:app --host 0.0.0.0 --port 8000
"""

import os
import tempfile
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

import anyio
from fastapi import FastAPI, File, HTTPException, Query, Request, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from ksae_tone.chords import BASSES, QUALITIES, ROOTS, format_chord
from ksae_tone.decode import (
    SCHEMA_VERSION,
    VIDEO_SUFFIXES,
    ChordPredictor,
    estimate_key,
    segments_to_lab,
    suggest_capos,
    unique_chords_summary,
)

from .db import Store

CHUNK_BYTES = 1024 * 1024
SESSION_COOKIE = "ksae_session"
STATIC_DIR = Path(__file__).resolve().parent / "static"


class AuthCredentials(BaseModel):
    username: str = Field(..., min_length=3, max_length=64)
    password: str = Field(..., min_length=6, max_length=128)


class WishCreate(BaseModel):
    song_title: str = Field(..., min_length=1, max_length=160)
    artist: str = Field("", max_length=120)
    source_url: str = Field("", max_length=400)
    notes: str = Field("", max_length=600)
    language: str = Field("km", pattern="^(km|en)$")
    requester_name: str = Field("", max_length=80)


class WishUpdate(BaseModel):
    status: str | None = None
    moderator_note: str | None = Field(None, max_length=600)
    analysis_id: int | None = None


class AnalysisUpdate(BaseModel):
    title: str | None = Field(None, max_length=160)
    status: str = "verified"
    chords: list[dict]


class SettingsPatch(BaseModel):
    daily_analyze_limit: int | None = Field(None, ge=0, le=10_000)
    daily_wish_limit: int | None = Field(None, ge=0, le=1_000)
    default_engine: str | None = None
    smooth_frames: int | None = Field(None, ge=1, le=51)
    min_duration: float | None = Field(None, ge=0.0, le=5.0)
    bass_threshold: float | None = Field(None, ge=0.0, le=1.0)
    max_upload_mb: int | None = Field(None, ge=1, le=500)
    maintenance_mode: bool | None = None


class ModelRegister(BaseModel):
    version: str = Field(..., min_length=1, max_length=64)
    name: str = Field("", max_length=120)
    engine_type: str = Field("onnx", max_length=32)
    model_dir: str = Field("", max_length=400)
    model_url: str = Field("", max_length=500)
    config_url: str = Field("", max_length=500)
    sha256: str = Field("", max_length=128)
    notes: str = Field("", max_length=500)
    activate: bool = False


class StaffCreate(BaseModel):
    username: str = Field(..., min_length=3, max_length=64)
    password: str = Field(..., min_length=6, max_length=128)
    role: str = Field("moderator", pattern="^(admin|moderator)$")


class StaffUpdate(BaseModel):
    role: str | None = Field(None, pattern="^(admin|moderator)$")
    active: bool | None = None
    password: str | None = Field(None, min_length=6, max_length=128)


def _client_key(request: Request) -> str:
    explicit = request.headers.get("x-client-id", "").strip()
    if explicit:
        return f"cid:{explicit[:64]}"
    forwarded = request.headers.get("x-forwarded-for", "").split(",")[0].strip()
    if forwarded:
        return f"ip:{forwarded[:64]}"
    host = request.client.host if request.client else "unknown"
    return f"ip:{host}"


def _extract_token(request: Request) -> str | None:
    auth = request.headers.get("authorization", "")
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    return request.cookies.get(SESSION_COOKIE)


def create_app(
    model_dir: str | Path | None = None,
    max_upload_mb: int | None = None,
    db_path: str | Path | None = None,
) -> FastAPI:
    """Create the Ksae Tone FastAPI application."""
    resolved_dir = model_dir if model_dir is not None else os.environ.get("KSAE_MODEL_DIR")
    resolved_db = Path(
        db_path
        if db_path is not None
        else os.environ.get("KSAE_DB_PATH", "data/ksae_tone.db")
    )

    def _load_predictor(path_str: str | Path | None, version: str | None = None):
        if not path_str:
            return None
        folder = Path(path_str)
        if not (folder / "model.onnx").is_file():
            return None
        return ChordPredictor(folder, version=version)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        store = Store(resolved_db)
        app.state.store = store

        if max_upload_mb is not None:
            store.update_settings({"max_upload_mb": int(max_upload_mb)})
        elif env_limit := os.environ.get("KSAE_MAX_UPLOAD_MB"):
            store.update_settings({"max_upload_mb": int(env_limit)})

        # Optional headless admin bootstrap via environment variable (never hardcoded).
        env_admin_pw = os.environ.get("KSAE_ADMIN_PASSWORD", "")
        if env_admin_pw and store.user_count() == 0:
            store.create_user(
                os.environ.get("KSAE_ADMIN_USER", "admin"),
                env_admin_pw,
                "admin",
            )

        # Optional startup model download for container hosts (ModelScope Studio, Docker, etc.).
        hf_repo = os.environ.get("KSAE_HF_REPO", "").strip()
        hf_version = os.environ.get("KSAE_HF_VERSION", "").strip()
        if hf_repo and hf_version:
            pull_dir = Path(resolved_dir or f"models/{hf_version}")
            if not (pull_dir / "model.onnx").is_file():
                from ksae_tone.hub import pull

                pull(hf_repo, hf_version, pull_dir)
            resolved_model_dir = pull_dir
            if store.get_active_model() is None:
                base_url = f"https://huggingface.co/{hf_repo}/resolve/{hf_version}"
                store.upsert_model(
                    version=hf_version,
                    name=f"Ksae Tone ({hf_version})",
                    model_dir=str(pull_dir),
                    model_url=f"{base_url}/model.onnx",
                    config_url=f"{base_url}/config.json",
                    activate=True,
                )
        else:
            resolved_model_dir = Path(resolved_dir) if resolved_dir else None

        # Register env/argument model_dir if no active model is in the DB yet.
        active = store.get_active_model()
        if resolved_model_dir and active is None and (resolved_model_dir / "model.onnx").is_file():
            active = store.upsert_model(
                version=resolved_model_dir.name or "v0.1.0",
                name=f"Ksae Tone ({resolved_model_dir.name})",
                model_dir=str(resolved_model_dir),
                activate=True,
            )

        target_dir = (active["model_dir"] if active else "") or (
            str(resolved_model_dir) if resolved_model_dir else None
        )
        target_version = active["version"] if active else None
        app.state.model_dir = str(target_dir) if target_dir else None
        app.state.predictor = _load_predictor(target_dir, version=target_version)
        try:
            yield
        finally:
            store.close()

    app = FastAPI(
        title="Ksae Tone Chord API",
        description=(
            "Chord AI-style analysis API for Android, bilingual KH/EN web player, "
            "song request queue, and Admin/Moderator console."
        ),
        lifespan=lifespan,
    )
    origins = [
        o.strip()
        for o in os.environ.get("KSAE_CORS_ORIGINS", "*").split(",")
        if o.strip()
    ]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE"],
        allow_headers=["*"],
    )
    if STATIC_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    def _current_user(request: Request) -> dict | None:
        return app.state.store.get_session_user(_extract_token(request))

    def _require_role(request: Request, roles: set[str]) -> dict:
        user = _current_user(request)
        if user is None:
            raise HTTPException(status_code=401, detail="Authentication required.")
        if user["role"] not in roles:
            raise HTTPException(status_code=403, detail="Insufficient permissions.")
        return user

    # --- Web Frontend ---

    @app.get("/", include_in_schema=False)
    def index():
        page = STATIC_DIR / "index.html"
        if not page.is_file():
            return {"name": "Ksae Tone Chord API", "docs": "/docs"}
        return FileResponse(page)

    @app.get("/manifest.webmanifest", include_in_schema=False)
    def webmanifest():
        manifest = STATIC_DIR / "manifest.webmanifest"
        if not manifest.is_file():
            raise HTTPException(status_code=404, detail="Manifest not found.")
        return FileResponse(manifest, media_type="application/manifest+json")

    # --- Public & Android Endpoints ---

    @app.get("/health")
    def health() -> dict:
        store: Store = app.state.store
        settings = store.get_settings()
        active = store.get_active_model()
        return {
            "status": "ok",
            "schema_version": SCHEMA_VERSION,
            "model_loaded": app.state.predictor is not None,
            "model_dir": app.state.model_dir,
            "active_version": active["version"] if active else None,
            "default_engine": settings["default_engine"],
            "maintenance_mode": settings["maintenance_mode"],
            "needs_setup": store.user_count() == 0,
        }

    @app.get("/config")
    def config() -> dict:
        predictor = app.state.predictor
        if predictor is None:
            raise HTTPException(
                status_code=503,
                detail="No model loaded; set KSAE_MODEL_DIR or activate a model in Admin.",
            )
        settings = app.state.store.get_settings()
        return {
            **predictor.config,
            "schema_version": SCHEMA_VERSION,
            "default_engine": settings["default_engine"],
            "limits": {
                "daily_analyze_limit": settings["daily_analyze_limit"],
                "daily_wish_limit": settings["daily_wish_limit"],
                "max_upload_mb": settings["max_upload_mb"],
            },
        }

    @app.get("/latest.json")
    def latest_manifest() -> dict:
        """Android OTA model & engine manifest (update models/engines without Play Store)."""
        store: Store = app.state.store
        settings = store.get_settings()
        active = store.get_active_model()
        return {
            "schema_version": SCHEMA_VERSION,
            "default_engine": settings["default_engine"],
            "version": active["version"] if active else None,
            "name": active["name"] if active else None,
            "engine_type": active["engine_type"] if active else "onnx",
            "model_url": active["model_url"] if active else "",
            "config_url": active["config_url"] if active else "",
            "sha256": active["sha256"] if active else "",
            "notes": active["notes"] if active else "",
            "decoder_defaults": {
                "smooth_frames": settings["smooth_frames"],
                "min_duration": settings["min_duration"],
                "bass_threshold": settings["bass_threshold"],
            },
        }

    @app.get("/api/quota")
    def quota(request: Request) -> dict:
        store: Store = app.state.store
        settings = store.get_settings()
        user = _current_user(request)
        key = _client_key(request)
        return {
            "unlimited": user is not None,
            "role": user["role"] if user else "guest",
            "analyze": store.get_quota(key, "analyze", int(settings["daily_analyze_limit"])),
            "wish": store.get_quota(key, "wish", int(settings["daily_wish_limit"])),
        }

    @app.post("/analyze")
    async def analyze(
        request: Request,
        file: Annotated[UploadFile, File(...)],
        title: Annotated[str | None, Query(max_length=160)] = None,
        transpose: Annotated[
            int, Query(ge=-12, le=12, description="Semitone shift (negative for capo)")
        ] = 0,
        smooth_frames: Annotated[
            int | None, Query(ge=1, le=51, description="Probability smoothing window")
        ] = None,
        min_duration: Annotated[
            float | None, Query(ge=0.0, le=5.0, description="Minimum chord length (s)")
        ] = None,
        bass_threshold: Annotated[
            float | None, Query(ge=0.0, le=1.0, description="Slash-chord confidence")
        ] = None,
        save: Annotated[bool, Query(description="Store analysis for Moderator review")] = True,
    ) -> dict:
        store: Store = app.state.store
        settings = store.get_settings()
        user = _current_user(request)

        if settings["maintenance_mode"] and user is None:
            raise HTTPException(
                status_code=503,
                detail="Service is temporarily in maintenance mode.",
            )

        predictor = app.state.predictor
        if predictor is None:
            raise HTTPException(
                status_code=503,
                detail="No model loaded; set KSAE_MODEL_DIR or activate a model in Admin.",
            )

        client_key = _client_key(request)
        analyze_limit = int(settings["daily_analyze_limit"])
        if user is None:
            q = store.get_quota(client_key, "analyze", analyze_limit)
            if q["remaining"] <= 0:
                raise HTTPException(
                    status_code=429,
                    detail={
                        "message": "Daily analysis limit reached.",
                        "quota": q,
                    },
                )

        limit_mb = int(settings["max_upload_mb"])
        max_upload_bytes = limit_mb * 1024 * 1024
        filename = Path(file.filename or "upload.wav").name
        suffix = Path(filename).suffix.lower() or ".wav"
        source_type = "video" if suffix in VIDEO_SUFFIXES else "audio"

        eff_smooth = smooth_frames if smooth_frames is not None else int(settings["smooth_frames"])
        eff_min_dur = min_duration if min_duration is not None else float(settings["min_duration"])
        eff_bass = (
            bass_threshold if bass_threshold is not None else float(settings["bass_threshold"])
        )

        started = time.perf_counter()
        with tempfile.TemporaryDirectory(prefix="ksae_tone_") as tmp_dir:
            target = Path(tmp_dir) / f"input{suffix}"
            written = 0
            with target.open("wb") as out:
                while chunk := await file.read(CHUNK_BYTES):
                    written += len(chunk)
                    if written > max_upload_bytes:
                        raise HTTPException(
                            status_code=413,
                            detail=f"Upload exceeds the {limit_mb} MB limit.",
                        )
                    out.write(chunk)
            if written == 0:
                raise HTTPException(status_code=400, detail="Uploaded file is empty.")
            try:
                result = await anyio.to_thread.run_sync(
                    lambda: predictor.predict_file(
                        target,
                        transpose=transpose,
                        smooth_frames=eff_smooth,
                        min_duration=eff_min_dur,
                        bass_threshold=eff_bass,
                    )
                )
            except RuntimeError as error:
                store.record_usage(client_key, "analyze", status="error")
                raise HTTPException(status_code=500, detail=str(error)) from error
            except ValueError as error:
                store.record_usage(client_key, "analyze", status="error")
                raise HTTPException(status_code=400, detail=str(error)) from error

        latency_ms = (time.perf_counter() - started) * 1000.0
        store.record_usage(client_key, "analyze", status="ok", latency_ms=latency_ms)

        if save:
            saved = store.save_analysis(
                title=title or Path(filename).stem,
                filename=filename,
                source_type=source_type,
                result=result,
            )
            result["analysis_id"] = saved["id"]

        result["quota"] = (
            {"unlimited": True}
            if user is not None
            else store.get_quota(client_key, "analyze", analyze_limit)
        )
        return result

    @app.get("/api/songs/public")
    def public_verified_songs(q: str | None = None) -> dict:
        """Public catalog of Moderator-verified songs (usable by Web and Android)."""
        return {
            "songs": app.state.store.list_analyses(status="verified", search=q, limit=100),
        }

    @app.get("/api/analyses/{analysis_id}")
    def get_public_analysis(analysis_id: int) -> dict:
        item = app.state.store.get_analysis(analysis_id)
        if item is None:
            raise HTTPException(status_code=404, detail="Analysis not found.")
        return item

    # --- Public Song Request / Wish Queue ---

    @app.get("/api/wishes/public")
    def public_wishes(status: str | None = None) -> dict:
        return {"wishes": app.state.store.list_wishes(status=status, public_only=True, limit=60)}

    @app.post("/api/wishes", status_code=201)
    def submit_wish(payload: WishCreate, request: Request) -> dict:
        store: Store = app.state.store
        settings = store.get_settings()
        user = _current_user(request)
        client_key = _client_key(request)
        wish_limit = int(settings["daily_wish_limit"])
        if user is None:
            q = store.get_quota(client_key, "wish", wish_limit)
            if q["remaining"] <= 0:
                raise HTTPException(
                    status_code=429,
                    detail={
                        "message": "Daily song request limit reached.",
                        "quota": q,
                    },
                )
        try:
            wish = store.create_wish(
                song_title=payload.song_title,
                artist=payload.artist,
                source_url=payload.source_url,
                notes=payload.notes,
                language=payload.language,
                requester_name=payload.requester_name,
                client_key=client_key,
            )
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        store.record_usage(client_key, "wish", status="ok")
        wish.pop("client_key", None)
        return {
            "wish": wish,
            "quota": (
                {"unlimited": True}
                if user is not None
                else store.get_quota(client_key, "wish", wish_limit)
            ),
        }

    # --- Authentication (Admin & Moderator) ---

    @app.post("/api/auth/setup", status_code=201)
    def auth_setup(payload: AuthCredentials, response: Response) -> dict:
        store: Store = app.state.store
        if store.user_count() > 0:
            raise HTTPException(
                status_code=403,
                detail="Initial admin setup is already complete. Please sign in.",
            )
        try:
            user = store.create_user(payload.username, payload.password, "admin")
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        token = store.create_session(user["id"])
        response.set_cookie(SESSION_COOKIE, token, httponly=True, samesite="lax")
        return {"user": user, "token": token}

    @app.post("/api/auth/login")
    def auth_login(payload: AuthCredentials, response: Response) -> dict:
        store: Store = app.state.store
        user = store.authenticate(payload.username, payload.password)
        if user is None:
            raise HTTPException(status_code=401, detail="Invalid username or password.")
        token = store.create_session(user["id"])
        response.set_cookie(SESSION_COOKIE, token, httponly=True, samesite="lax")
        return {"user": user, "token": token}

    @app.post("/api/auth/logout")
    def auth_logout(request: Request, response: Response) -> dict:
        app.state.store.revoke_session(_extract_token(request))
        response.delete_cookie(SESSION_COOKIE)
        return {"status": "ok"}

    @app.get("/api/auth/me")
    def auth_me(request: Request) -> dict:
        user = _require_role(request, {"admin", "moderator"})
        return {"user": user}

    # --- Moderator + Admin Endpoints ---

    @app.get("/api/mod/wishes")
    def mod_list_wishes(request: Request, status: str | None = None) -> dict:
        _require_role(request, {"admin", "moderator"})
        return {"wishes": app.state.store.list_wishes(status=status, public_only=False, limit=150)}

    @app.patch("/api/mod/wishes/{wish_id}")
    def mod_update_wish(wish_id: int, payload: WishUpdate, request: Request) -> dict:
        user = _require_role(request, {"admin", "moderator"})
        try:
            wish = app.state.store.update_wish(
                wish_id,
                status=payload.status,
                moderator_note=payload.moderator_note,
                handled_by=user["username"],
                analysis_id=payload.analysis_id,
            )
        except KeyError as error:
            raise HTTPException(status_code=404, detail=str(error)) from error
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        return {"wish": wish}

    @app.get("/api/mod/analyses")
    def mod_list_analyses(request: Request, status: str | None = None) -> dict:
        _require_role(request, {"admin", "moderator"})
        return {"analyses": app.state.store.list_analyses(status=status, limit=100)}

    def _normalize_edited_chords(chords: list[dict]) -> list[dict]:
        normalized = []
        for seg in chords:
            item = dict(seg)
            root = item.get("root")
            quality = item.get("quality")
            bass = item.get("bass")
            if root in ROOTS and root != "N" and quality in QUALITIES and quality != "N":
                root_id = ROOTS.index(root)
                qual_id = QUALITIES.index(quality)
                bass_id = BASSES.index(bass) if bass in BASSES and bass != "N" else root_id
                item["basic"] = format_chord(root_id, qual_id, bass_id, mode="basic")
                item["rich"] = format_chord(root_id, qual_id, bass_id, mode="rich")
                item["bass"] = BASSES[bass_id]
            elif root in (None, "", "N") and item.get("basic") in (None, "", "N"):
                item["root"] = None
                item["quality"] = None
                item["bass"] = None
                item["basic"] = "N"
                item["rich"] = "N"
            elif item.get("root") == "N":
                item["root"] = None
                item["quality"] = None
                item["bass"] = None
                item["basic"] = "N"
                item["rich"] = "N"
            normalized.append(item)
        return normalized

    @app.patch("/api/mod/analyses/{analysis_id}")
    def mod_update_analysis(analysis_id: int, payload: AnalysisUpdate, request: Request) -> dict:
        user = _require_role(request, {"admin", "moderator"})
        try:
            clean_chords = _normalize_edited_chords(payload.chords)
            key_info = estimate_key(clean_chords)
            uniques = unique_chords_summary(clean_chords)
            capos = suggest_capos(clean_chords, key_info)
            updated = app.state.store.update_analysis_chords(
                analysis_id,
                clean_chords,
                title=payload.title,
                status=payload.status,
                reviewer=user["username"],
                key_info=key_info,
                unique_chords=uniques,
                capo_suggestions=capos,
            )
        except KeyError as error:
            raise HTTPException(status_code=404, detail=str(error)) from error
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        return {"analysis": updated}

    @app.get("/api/mod/analyses/{analysis_id}/export.lab", response_class=PlainTextResponse)
    def mod_export_lab(analysis_id: int, request: Request) -> str:
        _require_role(request, {"admin", "moderator"})
        item = app.state.store.get_analysis(analysis_id)
        if item is None:
            raise HTTPException(status_code=404, detail="Analysis not found.")
        return segments_to_lab(item["result"].get("chords", []))

    # --- Admin-Only Endpoints ---

    @app.get("/api/admin/overview")
    def admin_overview(request: Request) -> dict:
        _require_role(request, {"admin"})
        store: Store = app.state.store
        return {
            "stats": store.overview_stats(),
            "settings": store.get_settings(),
            "active_model": store.get_active_model(),
            "model_loaded": app.state.predictor is not None,
        }

    @app.get("/api/admin/settings")
    def admin_get_settings(request: Request) -> dict:
        _require_role(request, {"admin"})
        return {"settings": app.state.store.get_settings()}

    @app.put("/api/admin/settings")
    def admin_update_settings(payload: SettingsPatch, request: Request) -> dict:
        _require_role(request, {"admin"})
        patch = {k: v for k, v in payload.model_dump().items() if v is not None}
        try:
            updated = app.state.store.update_settings(patch)
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        return {"settings": updated}

    @app.get("/api/admin/models")
    def admin_list_models(request: Request) -> dict:
        _require_role(request, {"admin"})
        return {"models": app.state.store.list_models()}

    @app.post("/api/admin/models", status_code=201)
    def admin_register_model(payload: ModelRegister, request: Request) -> dict:
        _require_role(request, {"admin"})
        store: Store = app.state.store
        try:
            model = store.upsert_model(**payload.model_dump())
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        if model["is_active"] and model["model_dir"]:
            loaded = _load_predictor(model["model_dir"], version=model["version"])
            if loaded is not None:
                app.state.predictor = loaded
                app.state.model_dir = model["model_dir"]
        return {"model": model, "model_loaded": app.state.predictor is not None}

    @app.post("/api/admin/models/{version}/activate")
    def admin_activate_model(version: str, request: Request) -> dict:
        _require_role(request, {"admin"})
        store: Store = app.state.store
        try:
            model = store.activate_model(version)
        except KeyError as error:
            raise HTTPException(status_code=404, detail=str(error)) from error
        if model["model_dir"]:
            loaded = _load_predictor(model["model_dir"], version=model["version"])
            if loaded is not None:
                app.state.predictor = loaded
                app.state.model_dir = model["model_dir"]
        return {"model": model, "model_loaded": app.state.predictor is not None}

    @app.get("/api/admin/users")
    def admin_list_users(request: Request) -> dict:
        _require_role(request, {"admin"})
        return {"users": app.state.store.list_users()}

    @app.post("/api/admin/users", status_code=201)
    def admin_create_user(payload: StaffCreate, request: Request) -> dict:
        _require_role(request, {"admin"})
        try:
            user = app.state.store.create_user(payload.username, payload.password, payload.role)
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        return {"user": user}

    @app.patch("/api/admin/users/{user_id}")
    def admin_update_user(user_id: int, payload: StaffUpdate, request: Request) -> dict:
        current = _require_role(request, {"admin"})
        if current["id"] == user_id and payload.active is False:
            raise HTTPException(status_code=400, detail="You cannot deactivate your own account.")
        try:
            user = app.state.store.update_user(
                user_id,
                role=payload.role,
                active=payload.active,
                password=payload.password,
            )
        except KeyError as error:
            raise HTTPException(status_code=404, detail=str(error)) from error
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        return {"user": user}

    return app


app = create_app()
