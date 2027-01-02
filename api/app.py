"""HTTP API for analyzing MP3/WAV audio and MV video files with model.onnx.

Run locally:
    KSAE_MODEL_DIR=models/v0.1.0 uvicorn api.app:app --host 0.0.0.0 --port 8000
"""

import os
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

import anyio
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from ksae_tone.decode import ChordPredictor

DEFAULT_MAX_UPLOAD_MB = 100
CHUNK_BYTES = 1024 * 1024


def create_app(
    model_dir: str | Path | None = None,
    max_upload_mb: int | None = None,
) -> FastAPI:
    """Create the Ksae Tone FastAPI application."""
    resolved_dir = model_dir if model_dir is not None else os.environ.get("KSAE_MODEL_DIR")
    limit_mb = (
        max_upload_mb
        if max_upload_mb is not None
        else int(os.environ.get("KSAE_MAX_UPLOAD_MB", DEFAULT_MAX_UPLOAD_MB))
    )
    max_upload_bytes = limit_mb * 1024 * 1024

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.model_dir = str(resolved_dir) if resolved_dir else None
        app.state.predictor = ChordPredictor(resolved_dir) if resolved_dir else None
        yield

    app = FastAPI(
        title="Ksae Tone Chord API",
        description="Analyze MP3/WAV audio or MV video files into Basic & Rich chord timelines.",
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
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )

    @app.get("/health")
    def health() -> dict:
        return {
            "status": "ok",
            "model_loaded": app.state.predictor is not None,
            "model_dir": app.state.model_dir,
        }

    @app.get("/config")
    def config() -> dict:
        predictor = app.state.predictor
        if predictor is None:
            raise HTTPException(
                status_code=503,
                detail="No model loaded; set KSAE_MODEL_DIR to an exported model folder.",
            )
        return predictor.config

    @app.post("/analyze")
    async def analyze(
        file: Annotated[UploadFile, File(...)],
        transpose: Annotated[
            int, Query(ge=-12, le=12, description="Semitone shift (negative for capo)")
        ] = 0,
        smooth_frames: Annotated[
            int, Query(ge=1, le=51, description="Probability smoothing window")
        ] = 5,
        min_duration: Annotated[
            float, Query(ge=0.0, le=5.0, description="Minimum chord length (s)")
        ] = 0.35,
        bass_threshold: Annotated[
            float, Query(ge=0.0, le=1.0, description="Slash-chord confidence")
        ] = 0.5,
    ) -> dict:
        predictor = app.state.predictor
        if predictor is None:
            raise HTTPException(
                status_code=503,
                detail="No model loaded; set KSAE_MODEL_DIR to an exported model folder.",
            )
        suffix = Path(file.filename or "upload.wav").suffix.lower() or ".wav"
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
                return await anyio.to_thread.run_sync(
                    lambda: predictor.predict_file(
                        target,
                        transpose=transpose,
                        smooth_frames=smooth_frames,
                        min_duration=min_duration,
                        bass_threshold=bass_threshold,
                    )
                )
            except RuntimeError as error:
                raise HTTPException(status_code=500, detail=str(error)) from error
            except ValueError as error:
                raise HTTPException(status_code=400, detail=str(error)) from error

    return app


app = create_app()
