"""Live tracklet ingestion router updating FAISS IndexHNSWFlat dynamically.

Also exposes live camera lifecycle endpoints:
  GET  /api/v1/ingest/live/status  -> {"active": bool}
  POST /api/v1/ingest/live/start   -> launch live_webcam_daemon.py subprocess
  POST /api/v1/ingest/live/stop    -> terminate daemon; wait up to 5s for MP4 finalisation
"""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ValidationError
from starlette.datastructures import UploadFile

from core.config import REPO_ROOT, ensure_contracts_on_path
from core.encoder import EncoderService
from core.faiss_index import FAISSIndexManager

ensure_contracts_on_path()
from schemas import TrackletMetadata  # noqa: E402

router = APIRouter(prefix="/api/v1", tags=["ingest"])

# ---------------------------------------------------------------------------
# Shared in-process live-camera state (single process / single Uvicorn worker)
# ---------------------------------------------------------------------------
_live_lock = threading.Lock()
_live_proc: Optional[subprocess.Popen] = None  # type: ignore[type-arg]
_live_active: bool = False

_DAEMON_SCRIPT = (
    REPO_ROOT / "apps" / "vision-pipeline" / "src" / "live_webcam_daemon.py"
)


def _proc_alive() -> bool:
    """Return True if the daemon subprocess is still running."""
    global _live_proc
    return _live_proc is not None and _live_proc.poll() is None


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

class LiveIngestResponse(BaseModel):
    """Response returned after indexing a live tracklet into FAISS."""

    status: str
    tracklet_id: str
    assigned_index_id: int
    total_indexed_tracklets: int


class LiveCameraStatusResponse(BaseModel):
    active: bool


class LiveCameraStartResponse(BaseModel):
    status: str
    pid: Optional[int] = None


class LiveCameraStopResponse(BaseModel):
    status: str
    recording_path: Optional[str] = None


# ---------------------------------------------------------------------------
# Lifecycle endpoints
# ---------------------------------------------------------------------------

@router.get("/ingest/live/status", response_model=LiveCameraStatusResponse)
async def get_live_camera_status() -> LiveCameraStatusResponse:
    """Return whether the live webcam daemon is currently active."""
    global _live_active, _live_proc
    with _live_lock:
        active = _live_active and _proc_alive()
        if _live_active and not _proc_alive():
            _live_active = False
            _live_proc = None
    return LiveCameraStatusResponse(active=active)


@router.post("/ingest/live/start", response_model=LiveCameraStartResponse)
async def start_live_camera(request: Request) -> LiveCameraStartResponse:
    """Launch `live_webcam_daemon.py --source 0` as a background subprocess.

    Idempotent: returns immediately if the daemon is already running.
    """
    global _live_proc, _live_active

    with _live_lock:
        if _live_active and _proc_alive():
            return LiveCameraStartResponse(status="already_running", pid=_live_proc.pid)  # type: ignore[union-attr]

        # Clean up any dead proc handle
        _live_proc = None

        if not _DAEMON_SCRIPT.exists():
            raise HTTPException(
                status_code=500,
                detail=f"Daemon script not found: {_DAEMON_SCRIPT}",
            )

        # Build the subprocess command using the same Python interpreter
        cmd = [
            sys.executable,
            "-u",
            str(_DAEMON_SCRIPT),
            "--source", "0",
            "--api-url", "http://localhost:8000",
        ]
        log_path = REPO_ROOT / "data" / "live_webcam.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_fh = open(log_path, "wb")
        try:
            _live_proc = subprocess.Popen(
                cmd,
                cwd=str(REPO_ROOT),
                stdout=log_fh,
                stderr=subprocess.STDOUT,
            )
        finally:
            log_fh.close()
        _live_active = True

    return LiveCameraStartResponse(status="started", pid=_live_proc.pid)


@router.get("/ingest/live/stream")
async def stream_live_preview(request: Request) -> StreamingResponse:
    """Stream live webcam frames as MJPEG (`multipart/x-mixed-replace`) while active."""
    settings = request.app.state.settings
    preview_path = settings.raw_videos_dir / "webcam_0_preview.jpg"

    async def _mjpeg_generator():
        while True:
            if await request.is_disconnected():
                break
            with _live_lock:
                active = _live_active and _proc_alive()
            if not active:
                break
            if preview_path.exists():
                try:
                    frame_bytes = preview_path.read_bytes()
                    if frame_bytes:
                        yield (
                            b"--frame\r\n"
                            b"Content-Type: image/jpeg\r\n"
                            b"Cache-Control: no-store\r\n\r\n"
                            + frame_bytes
                            + b"\r\n"
                        )
                except OSError:
                    pass
            await asyncio.sleep(0.1)

    return StreamingResponse(
        _mjpeg_generator(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


@router.post("/ingest/live/stop", response_model=LiveCameraStopResponse)
async def stop_live_camera(request: Request) -> LiveCameraStopResponse:
    """Signal graceful stop and wait up to 5 s for VideoWriter MP4 finalisation."""
    global _live_proc, _live_active

    with _live_lock:
        _live_active = False
        proc = _live_proc
        _live_proc = None

    if proc is None or proc.poll() is not None:
        return LiveCameraStopResponse(status="already_stopped")

    start_wait = time.monotonic()
    deadline = start_wait + 6.5

    # On POSIX SIGTERM runs the signal handler cleanly; on Windows let the
    # daemon's 1s /status poll observe active=false first so VideoWriter.release
    # and trailing tracklet upload complete cleanly.
    if os.name != "nt":
        try:
            proc.terminate()
        except OSError:
            pass

    grace_deadline = start_wait + 4.5
    while time.monotonic() < grace_deadline and proc.poll() is None:
        await asyncio.sleep(0.1)

    if proc.poll() is None:
        try:
            proc.terminate()
        except OSError:
            pass
        while time.monotonic() < deadline and proc.poll() is None:
            await asyncio.sleep(0.1)

    if proc.poll() is None:
        try:
            proc.kill()
        except OSError:
            pass

    recording_path: Optional[str] = None
    mp4_candidate = REPO_ROOT / "data" / "raw_videos" / "webcam_0.mp4"
    if mp4_candidate.exists() and mp4_candidate.stat().st_size > 0:
        recording_path = str(mp4_candidate.relative_to(REPO_ROOT).as_posix())

    return LiveCameraStopResponse(status="stopped", recording_path=recording_path)


# ---------------------------------------------------------------------------
# Existing live tracklet ingest endpoint
# ---------------------------------------------------------------------------

@router.post("/ingest/live", response_model=LiveIngestResponse)
async def ingest_live_tracklet(request: Request) -> LiveIngestResponse:
    """Ingest a tracklet via JSON `TrackletMetadata` or multipart crop image + metadata JSON."""
    faiss_manager: FAISSIndexManager = request.app.state.faiss_manager
    encoder: EncoderService = request.app.state.encoder
    content_type = request.headers.get("content-type", "").lower()

    crop_inputs: List[Union[str, bytes]] = []
    meta_obj: TrackletMetadata

    if "multipart/form-data" in content_type:
        form = await request.form()
        raw_meta = form.get("metadata")
        if raw_meta is None:
            raise HTTPException(
                status_code=422, detail="Multipart payload must include 'metadata' JSON field."
            )
        try:
            meta_str = raw_meta if isinstance(raw_meta, str) else (await raw_meta.read()).decode("utf-8")
            meta_obj = TrackletMetadata.model_validate_json(meta_str)
        except (ValidationError, json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise HTTPException(status_code=422, detail=f"Invalid metadata JSON: {exc}") from exc

        for _, value in form.multi_items():
            if isinstance(value, UploadFile):
                file_bytes = await value.read()
                if file_bytes:
                    crop_inputs.append(file_bytes)

        if not crop_inputs:
            crop_inputs = list(meta_obj.crop_paths)
    else:
        try:
            raw_json: Dict[str, Any] = await request.json()
            meta_obj = TrackletMetadata.model_validate(raw_json)
        except ValidationError as exc:
            raise HTTPException(status_code=422, detail=exc.errors()) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid JSON payload: {exc}") from exc

        crop_inputs = list(meta_obj.crop_paths)

    embedding = encoder.encode_crops(crop_inputs, fallback_seed=meta_obj.tracklet_id)
    assigned_id = faiss_manager.add(embedding, meta_obj)

    return LiveIngestResponse(
        status="indexed",
        tracklet_id=meta_obj.tracklet_id,
        assigned_index_id=assigned_id,
        total_indexed_tracklets=faiss_manager.total_indexed_tracklets,
    )
