"""Live Defense-Room Webcam Daemon for real-time Stage 1 + Stage 5 live ingestion.

Captures frames from a local webcam (`--source 0`), RTSP stream, or video file,
runs `PersonDetector` + `PedestrianTracker`, groups detections into 3.0-second windows,
extracts top-3 sharpest crops via `TrackletCropSampler` tagged `cam_id="Live Defense Cam"`,
records the continuous feed to `data/raw_videos/webcam_0.mp4` via `cv2.VideoWriter`,
and uploads multipart payloads to `POST /api/v1/ingest/live`.

Timestamps (start_sec / end_sec) are derived strictly from the recorded frame counter
(frame_idx / fps) so they align 1:1 with the saved MP4.

Stopping is triggered by:
  - SIGINT / SIGTERM (Ctrl-C or OS kill)
  - GET /api/v1/ingest/live/status returning {"active": false}
"""

from __future__ import annotations

import argparse
from concurrent.futures import Future, ThreadPoolExecutor
import logging
import os
import shutil
import signal
import subprocess
import tempfile
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import cv2
import httpx
import numpy as np

VISION_SRC = Path(__file__).resolve().parent
REPO_ROOT = VISION_SRC.parents[2]
SHARED_CONTRACTS_PY = REPO_ROOT / "packages" / "shared-contracts" / "python"

for _p in (str(VISION_SRC), str(SHARED_CONTRACTS_PY)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from constants import TRACKLET_WIN_SEC  # noqa: E402
from crop_sampler import TrackletCropSampler  # noqa: E402
from detector import PersonDetector, SyntheticBoxDetector  # noqa: E402
from schemas import TrackletMetadata  # noqa: E402
from tracker import PedestrianTracker  # noqa: E402

logger = logging.getLogger(__name__)

# Module-level stop flag toggled by SIGINT / SIGTERM
_STOP_REQUESTED: bool = False


def _signal_handler(signum: int, frame: object) -> None:  # noqa: ARG001
    global _STOP_REQUESTED
    logger.info("Signal %d received — requesting graceful stop.", signum)
    _STOP_REQUESTED = True


def _register_signals() -> None:
    """Register SIGINT and SIGTERM handlers (no-op on platforms that lack SIGTERM)."""
    signal.signal(signal.SIGINT, _signal_handler)
    try:
        signal.signal(signal.SIGTERM, _signal_handler)
    except (OSError, AttributeError):
        pass  # Windows may not expose SIGTERM cleanly


def _poll_api_active(api_url: str, timeout: float = 1.0) -> bool:
    """Return False if the API reports the live session has been stopped."""
    try:
        resp = httpx.get(
            f"{api_url.rstrip('/')}/api/v1/ingest/live/status", timeout=timeout
        )
        if resp.status_code == 200:
            return bool(resp.json().get("active", True))
    except Exception:  # network not ready or not running in API mode
        pass
    return True  # keep running if status cannot be determined


def _remux_with_ffmpeg(src: Path, dst: Path) -> bool:
    """Try to remux *src* -> *dst* with libx264 + faststart via ffmpeg.

    Returns True on success, False if ffmpeg is not on PATH or fails.
    """
    if shutil.which("ffmpeg") is None:
        return False
    try:
        result = subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-i", str(src),
                "-c:v", "libx264",
                "-movflags", "+faststart",
                str(dst),
            ],
            capture_output=True,
            timeout=120,
        )
        return result.returncode == 0
    except Exception as exc:
        logger.warning("ffmpeg remux failed: %s", exc)
        return False


def generate_synthetic_frame(
    frame_idx: int, width: int = 640, height: int = 480
) -> np.ndarray:
    """Create a synthetic frame with a textured moving pedestrian box for `--dry-run-frames`."""
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    x1 = 80 + (frame_idx * 10) % max(100, width - 220)
    y1 = 90
    x2 = x1 + 90
    y2 = 360

    # Head, torso, legs, and backpack regions for crisp Laplacian texture
    cv2.rectangle(frame, (x1 + 25, y1), (x1 + 65, y1 + 45), (210, 185, 165), -1)
    cv2.rectangle(frame, (x1 + 10, y1 + 50), (x2 - 10, y1 + 165), (50, 90, 210), -1)
    cv2.rectangle(frame, (x1 + 15, y1 + 170), (x2 - 15, y2), (160, 160, 175), -1)
    cv2.rectangle(frame, (x2 - 22, y1 + 65), (x2, y1 + 155), (220, 220, 220), 2)
    return frame


def _resolve_crop_files(crop_paths: Sequence[str], crops_dir: Path) -> List[Path]:
    resolved: List[Path] = []
    for rel in crop_paths:
        p_repo = REPO_ROOT / rel
        if p_repo.exists():
            resolved.append(p_repo)
        else:
            p_local = crops_dir / Path(rel).name
            if p_local.exists():
                resolved.append(p_local)
    return resolved


def post_tracklet_to_api(
    api_url: str,
    metadata: TrackletMetadata,
    crops_dir: Path,
    http_client: Optional[Any] = None,
    timeout_sec: float = 15.0,
) -> Dict[str, Any]:
    """POST multipart crop image(s) + JSON `TrackletMetadata` to `/api/v1/ingest/live`."""
    crop_files = _resolve_crop_files(metadata.crop_paths, crops_dir)
    files_payload: List[Tuple[str, Tuple[str, bytes, str]]] = [
        ("crop", (p.name, p.read_bytes(), "image/jpeg")) for p in crop_files
    ]
    form_data = {"metadata": metadata.model_dump_json()}

    endpoint = "/api/v1/ingest/live"
    if http_client is not None:
        response = http_client.post(endpoint, data=form_data, files=files_payload or None)
    else:
        url = f"{api_url.rstrip('/')}{endpoint}"
        response = httpx.post(
            url, data=form_data, files=files_payload or None, timeout=timeout_sec
        )

    response.raise_for_status()
    return response.json()  # type: ignore[no-any-return]


def _resolve_detector(
    detector: Optional[Any],
    mock_detector: bool,
    dry_run_frames: Optional[int],
    device: str,
) -> Any:
    if detector is not None:
        return detector
    if mock_detector:
        return SyntheticBoxDetector()
    if dry_run_frames is not None and not (REPO_ROOT / "yolov8n.pt").exists():
        logger.info(
            "Using SyntheticBoxDetector for offline --dry-run-frames (yolov8n.pt not present locally)."
        )
        return SyntheticBoxDetector()
    return PersonDetector(device=device)


def run_live_daemon(
    source: str = "0",
    api_url: str = "http://localhost:8000",
    cam_id: str = "Live Defense Cam",
    dry_run_frames: Optional[int] = None,
    crops_dir: Union[str, Path] = "data/tracklets/crops",
    fps: float = 30.0,
    device: str = "cpu",
    mock_detector: bool = False,
    skip_upload: bool = False,
    record_path: Optional[Union[str, Path]] = None,
    detector: Optional[Any] = None,
    http_client: Optional[Any] = None,
) -> Dict[str, Any]:
    """Run live webcam / stream tracklet extraction and upload to FastAPI.

    If *record_path* is None, the feed is recorded to
    ``data/raw_videos/webcam_0.mp4`` (via a temp file so the final moov atom
    is always written).  Pass ``record_path=False`` to disable recording
    entirely (useful in dry-run / test mode).
    """
    global _STOP_REQUESTED
    _STOP_REQUESTED = False

    crp_dir = Path(crops_dir)
    if not crp_dir.is_absolute():
        crp_dir = REPO_ROOT / crp_dir

    det = _resolve_detector(detector, mock_detector, dry_run_frames, device)
    tracker = PedestrianTracker(frame_rate=int(round(fps)))
    sampler = TrackletCropSampler(crops_dir=crp_dir, win_sec=TRACKLET_WIN_SEC)

    cap: Optional[cv2.VideoCapture] = None
    use_synthetic = False
    video_label = f"webcam_{source}"

    # --- Determine whether we record to MP4 ---
    # record_path=False or dry_run_frames mode -> no recording
    # record_path=None -> default to data/raw_videos/webcam_0.mp4
    should_record: bool
    final_mp4: Optional[Path] = None
    tmp_mp4: Optional[Path] = None
    writer: Optional[cv2.VideoWriter] = None

    if dry_run_frames is not None:
        # Dry-run: no MP4 recording, may use synthetic frames
        should_record = False
        source_path = Path(source)
        if not source.isdigit() and source_path.exists():
            cap = cv2.VideoCapture(str(source_path))
            video_label = source_path.name
            if not cap.isOpened():
                cap = None
                use_synthetic = True
        else:
            use_synthetic = True
            video_label = "live_defense_dry_run.mp4"
    else:
        # Live capture
        src_arg: Union[int, str] = int(source) if source.isdigit() else source
        if sys.platform.startswith("win") and isinstance(src_arg, int):
            cap = cv2.VideoCapture(src_arg, cv2.CAP_DSHOW)
            if not cap.isOpened():
                cap.release()
                cap = cv2.VideoCapture(src_arg)
        else:
            cap = cv2.VideoCapture(src_arg)
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video source: {source}")
        stream_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if np.isfinite(stream_fps) and stream_fps > 0.0:
            fps = stream_fps

        # Pre-warm lazy detector weights before the capture loop starts
        if hasattr(det, "model"):
            _ = det.model

        # Decide recording path
        if record_path is False:  # type: ignore[comparison-overlap]
            should_record = False
        elif record_path is None:
            # Default: record to data/raw_videos/webcam_0.mp4
            raw_videos_dir = REPO_ROOT / "data" / "raw_videos"
            raw_videos_dir.mkdir(parents=True, exist_ok=True)
            final_mp4 = raw_videos_dir / "webcam_0.mp4"
            should_record = True
        else:
            final_mp4 = Path(record_path)
            final_mp4.parent.mkdir(parents=True, exist_ok=True)
            should_record = True

    buffers: Dict[int, Dict[str, Any]] = {}
    emitted: List[TrackletMetadata] = []
    uploaded_count = 0
    frames_processed = 0
    frames_written = 0
    is_live_cam = dry_run_frames is None and source.isdigit()
    writer_fps = min(float(fps), 10.0) if is_live_cam else float(fps)

    preview_dir = final_mp4.parent if final_mp4 is not None else (REPO_ROOT / "data" / "raw_videos")
    preview_dst: Optional[Path] = (preview_dir / "webcam_0_preview.jpg") if dry_run_frames is None else None
    preview_tmp: Optional[Path] = (preview_dir / ".webcam_0_preview.tmp.jpg") if dry_run_frames is None else None
    if preview_dir is not None and dry_run_frames is None:
        preview_dir.mkdir(parents=True, exist_ok=True)

    # Initialise VideoWriter for live recording (not used in dry-run mode)
    if should_record and final_mp4 is not None and cap is not None:
        frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
        frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480)
        # Write to a temp file first; rename/remux on exit so moov atom is complete
        tmp_fd, tmp_name = tempfile.mkstemp(suffix="_raw.mp4", dir=str(final_mp4.parent))
        os.close(tmp_fd)
        tmp_mp4 = Path(tmp_name)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(tmp_mp4), fourcc, writer_fps, (frame_w, frame_h))
        if not writer.isOpened():
            logger.warning("VideoWriter failed to open %s — recording disabled.", tmp_mp4)
            writer = None
            tmp_mp4.unlink(missing_ok=True)
            tmp_mp4 = None
        else:
            logger.info("Recording webcam feed to temp file %s (%.1f fps)", tmp_mp4, writer_fps)

    # API status poll interval (wall clock, only in live/non-dry-run mode)
    _last_status_poll = time.monotonic()
    _last_preview_write = 0.0
    _STATUS_POLL_INTERVAL = 1.0  # seconds
    capture_t0: Optional[float] = None

    upload_pool = ThreadPoolExecutor(max_workers=1) if (http_client is None and not skip_upload) else None
    upload_futures: List[Future[Dict[str, Any]]] = []

    def _emit_tracklet(tid: int, buf: Dict[str, Any], end_ts: float) -> None:
        nonlocal uploaded_count
        if not buf["frames"]:
            return
        meta = sampler.process_tracklet(
            track_id=tid,
            cam_id=cam_id,
            video_id=video_label,
            frames_buffer=buf["frames"],
            start_sec=buf["win_start"],
            end_sec=max(buf["win_start"] + 0.1, end_ts),
        )
        emitted.append(meta)

        if skip_upload:
            return

        if upload_pool is not None:
            upload_futures.append(
                upload_pool.submit(
                    post_tracklet_to_api,
                    api_url,
                    meta,
                    crp_dir,
                    None,
                )
            )
            return

        try:
            post_tracklet_to_api(
                api_url=api_url,
                metadata=meta,
                crops_dir=crp_dir,
                http_client=http_client,
            )
            uploaded_count += 1
        except httpx.HTTPError as exc:
            if dry_run_frames is not None and http_client is None:
                logger.warning(
                    "[DRY-RUN] API server unreachable at %s (%s); skipping network upload.",
                    api_url,
                    exc,
                )
            else:
                logger.error("Failed to upload tracklet %s: %s", meta.tracklet_id, exc)

    try:
        while True:
            if dry_run_frames is not None and frames_processed >= dry_run_frames:
                break

            # Check stop signals (live mode only)
            if dry_run_frames is None:
                if _STOP_REQUESTED:
                    logger.info("Stop flag set — exiting capture loop.")
                    break
                now = time.monotonic()
                if now - _last_status_poll >= _STATUS_POLL_INTERVAL:
                    _last_status_poll = now
                    if not _poll_api_active(api_url):
                        logger.info("API reported active=false — exiting capture loop.")
                        break

            if use_synthetic:
                frame = generate_synthetic_frame(frames_processed)
            else:
                assert cap is not None
                ok, frame = cap.read()
                if not ok or frame is None:
                    break

            if is_live_cam:
                if capture_t0 is None:
                    capture_t0 = time.monotonic()
                timestamp = time.monotonic() - capture_t0
            else:
                # Deterministic frame-counter timeline for dry-runs / prerecorded files
                timestamp = frames_processed / fps

            # Write frame(s) to VideoWriter paced to writer_fps so MP4 timeline aligns 1:1
            if writer is not None:
                if is_live_cam:
                    target_frames = 1 + int(round(timestamp * writer_fps))
                    repeat_count = max(1, min(30, target_frames - frames_written))
                    for _ in range(repeat_count):
                        writer.write(frame)
                    frames_written += repeat_count
                else:
                    writer.write(frame)
                    frames_written += 1

            detections = det.detect(frame)
            active_tracks = tracker.update(detections, frame)

            # Write live preview JPEG (~10 FPS max) for MJPEG endpoint
            if preview_dst is not None and preview_tmp is not None:
                now_prev = time.monotonic()
                if now_prev - _last_preview_write >= 0.10:
                    _last_preview_write = now_prev
                    preview_frame = frame.copy()
                    for trk in active_tracks:
                        bx1, by1, bx2, by2 = [int(round(v)) for v in trk["bbox"]]
                        cv2.rectangle(preview_frame, (bx1, by1), (bx2, by2), (34, 211, 238), 2)
                        cv2.putText(
                            preview_frame,
                            f"ID {trk['track_id']}",
                            (bx1, max(18, by1 - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.55,
                            (34, 211, 238),
                            2,
                        )
                    try:
                        if cv2.imwrite(str(preview_tmp), preview_frame):
                            preview_tmp.replace(preview_dst)
                    except OSError:
                        pass

            for trk in active_tracks:
                tid = int(trk["track_id"])
                buf = buffers.get(tid)
                if buf is None:
                    buf = {"win_start": timestamp, "frames": []}
                    buffers[tid] = buf

                buf["frames"].append(
                    {
                        "frame": frame if is_live_cam else frame.copy(),
                        "bbox": trk["bbox"],
                        "timestamp": timestamp,
                    }
                )

                if (timestamp - buf["win_start"]) >= TRACKLET_WIN_SEC:
                    _emit_tracklet(tid, buf, buf["win_start"] + TRACKLET_WIN_SEC)
                    buffers[tid] = {"win_start": timestamp, "frames": []}

            frames_processed += 1
    except KeyboardInterrupt:
        logger.info("Live webcam daemon stopped by user interrupt.")
    finally:
        if preview_tmp is not None:
            preview_tmp.unlink(missing_ok=True)
        if preview_dst is not None:
            preview_dst.unlink(missing_ok=True)
        if writer is not None:
            writer.release()
            logger.info("VideoWriter released.")
        if cap is not None:
            cap.release()

        # Finalise the MP4: remux with ffmpeg if available, else rename temp file
        if tmp_mp4 is not None and tmp_mp4.exists() and final_mp4 is not None:
            if _remux_with_ffmpeg(tmp_mp4, final_mp4):
                tmp_mp4.unlink(missing_ok=True)
                logger.info("Remuxed webcam recording to %s (faststart)", final_mp4)
            else:
                # ffmpeg not available — rename raw mp4v container as-is
                tmp_mp4.replace(final_mp4)
                logger.info("Saved webcam recording to %s (mp4v, no remux)", final_mp4)

    for tid, buf in buffers.items():
        if buf["frames"]:
            _emit_tracklet(tid, buf, buf["frames"][-1]["timestamp"])

    if upload_pool is not None:
        upload_pool.shutdown(wait=True)
        for fut in upload_futures:
            try:
                fut.result()
                uploaded_count += 1
            except Exception as exc:
                logger.error("Failed to upload tracklet asynchronously: %s", exc)

    return {
        "frames_processed": frames_processed,
        "tracklets_emitted": len(emitted),
        "uploaded_count": uploaded_count,
        "tracklets": emitted,
        "recording_path": str(final_mp4) if final_mp4 and final_mp4.exists() else None,
    }


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """Parse CLI arguments for the live defense-room daemon."""
    parser = argparse.ArgumentParser(
        description="Live Defense-Room Webcam Daemon streaming 3s tracklets to FastAPI."
    )
    parser.add_argument("--source", type=str, default="0", help="Camera index (e.g. 0) or RTSP/MP4 path.")
    parser.add_argument("--api-url", type=str, default="http://localhost:8000")
    parser.add_argument("--cam-id", type=str, default="Live Defense Cam")
    parser.add_argument("--crops-dir", type=str, default="data/tracklets/crops")
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument(
        "--dry-run-frames",
        type=int,
        default=None,
        help="Run N synthetic/offline frames and exit cleanly without requiring a physical webcam.",
    )
    parser.add_argument("--mock-detector", action="store_true")
    parser.add_argument("--skip-upload", action="store_true")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
    _register_signals()
    args = parse_args(argv)
    summary = run_live_daemon(
        source=args.source,
        api_url=args.api_url,
        cam_id=args.cam_id,
        dry_run_frames=args.dry_run_frames,
        crops_dir=args.crops_dir,
        fps=args.fps,
        device=args.device,
        mock_detector=args.mock_detector,
        skip_upload=args.skip_upload,
    )
    rec = summary.get("recording_path")
    print(
        f"Live daemon finished: frames={summary['frames_processed']}, "
        f"tracklets_emitted={summary['tracklets_emitted']}, "
        f"uploaded={summary['uploaded_count']}"
        + (f", recording={rec}" if rec else "")
    )


if __name__ == "__main__":
    main()
