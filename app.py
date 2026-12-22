"""
Sermon Broadcaster
Flask app for processing church service videos into broadcast-ready audio.
"""
import os
import math
import json
import logging
import shutil
import tempfile
import threading
from functools import wraps
from urllib.parse import urlparse

from flask import Flask, Response, render_template, request, jsonify, send_from_directory, url_for
from werkzeug.middleware.dispatcher import DispatcherMiddleware
from werkzeug.utils import secure_filename

import config
from pipeline import db
from pipeline import bumpers, feedback
from pipeline.audio_processor import extract_segment
from pipeline.transcription import transcribe
from pipeline.transcript_export import selected_text, transcribed_text
from pipeline.job_cleanup import cleanup_job_files
from pipeline.time_utils import local_now
from pipeline.review_workflow import (
    analyze_job,
    apply_working_cut,
    undo_working_cut,
    build_preflight,
    create_teaser_preview,
    load_transcript,
    normalize_selections,
    parse_duration,
    render_job,
    review_job_dir,
    sermon_target_seconds,
)

# ── Logging ──────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

# ── Flask App ────────────────────────────────────────────────────────
app = Flask(__name__)
# Mount the same app at both paths; keep direct LAN access on port 5003.
# nginx must preserve /sermon in the upstream request URI.
app.wsgi_app = DispatcherMiddleware(app.wsgi_app, {"/sermon": app.wsgi_app})
app.config["MAX_CONTENT_LENGTH"] = config.MAX_UPLOAD_GB * 1024 * 1024 * 1024

# Upload directory
UPLOAD_DIR = config.UPLOAD_DIR
os.makedirs(UPLOAD_DIR, exist_ok=True)

_cancelled_job_ids = set()
_cancelled_jobs_lock = threading.Lock()


_review_edit_lock = threading.RLock()


def serialized_review_edit(function):
    """Serialize edits and render claims in this single-worker application."""
    @wraps(function)
    def wrapped(*args, **kwargs):
        with _review_edit_lock:
            return function(*args, **kwargs)
    return wrapped


class JobCancelled(RuntimeError):
    """Raised inside a worker after its job is deleted from history."""


def _cancel_job(job_id):
    with _cancelled_jobs_lock:
        _cancelled_job_ids.add(job_id)


def _job_is_cancelled(job_id):
    with _cancelled_jobs_lock:
        return job_id in _cancelled_job_ids


def _finish_cancelled_job(job_id):
    with _cancelled_jobs_lock:
        _cancelled_job_ids.discard(job_id)


def _cleanup_job_files(job_id, job=None):
    cleanup_job_files(job_id, job, upload_dir=UPLOAD_DIR)


def _job_was_deleted(job_id):
    """Detect deletion by this process or by the external cleanup command."""
    return _job_is_cancelled(job_id) or not db.job_exists(job_id)

# Persistence: schema + reconcile orphaned jobs from a prior crash/restart.
# Runs at import time so it executes under systemd too.
db.init_schema()
db.mark_orphans_failed()

ALLOWED_EXTENSIONS = {"mp4", "mkv", "avi", "mov", "webm", "mp3", "wav", "m4a", "flac", "ogg"}


def _allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def _as_bool(value, default=False):
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"true", "1", "yes", "on"}:
            return True
        if normalized in {"false", "0", "no", "off"}:
            return False
    raise ValueError("Boolean options must be true or false")


def _is_youtube_url(value):
    try:
        parsed = urlparse(value)
    except (TypeError, ValueError):
        return False
    hostname = (parsed.hostname or "").lower().rstrip(".")
    return (
        parsed.scheme in {"http", "https"}
        and (hostname == "youtu.be" or hostname == "youtube.com" or hostname.endswith(".youtube.com"))
    )


def _validate_processing_requirements(target_duration, include_dynamic,
                                      include_stock, sermon_only,
                                      manual_selection=False,
                                      manual_teaser=False, bumper_profile=None):
    if not shutil.which("ffmpeg"):
        raise RuntimeError("ffmpeg is not installed or is not available on PATH")

    # Manual mode does not know whether the user will opt into manual teaser
    # selection until the editor opens. Defer those service requirements until
    # render if the editor is left in automatic-teaser mode.
    needs_transcription = not manual_selection
    if needs_transcription:
        backend = (config.TRANSCRIBE_BACKEND or "openai").strip().lower()
        if backend in {"openai", "cloud"} and not config.OPENAI_API_KEY:
            raise RuntimeError("OPENAI_API_KEY is required for the OpenAI transcription backend")
        if backend == "local" and not config.WHISPER_LOCAL_URL:
            raise RuntimeError("WHISPER_LOCAL_URL is required for the local transcription backend")
    needs_automatic_teaser = include_dynamic and not manual_selection
    if needs_automatic_teaser and not config.ANTHROPIC_API_KEY:
        raise RuntimeError("ANTHROPIC_API_KEY is required for automatic teaser selection")

    # This also validates ffprobe, required bumper files, their durations, and
    # the relationship between the requested target and the installed bumpers.
    sermon_target_seconds(target_duration, include_dynamic, include_stock, bumper_profile)


# ── Job Handle ───────────────────────────────────────────────────────

class Job:
    """Thin handle over a persisted job row. State lives in SQLite."""

    def __init__(self, job_id, target_duration, source, source_type,
                 include_bumpers_dynamic=False, include_bumpers_stock=False,
                 sermon_only=False, manual_selection=False, manual_teaser=False,
                 youtube_url=None, local_file=None, bumper_profile=None):
        self.job_id = job_id
        self.youtube_url = youtube_url
        self.local_file = local_file
        self.bumper_profile = bumper_profile
        self.target_duration = target_duration
        self.include_bumpers_dynamic = include_bumpers_dynamic
        self.include_bumpers_stock = include_bumpers_stock
        self.sermon_only = sermon_only
        self.manual_selection = manual_selection
        self.manual_teaser = manual_teaser

        db.create_job(
            job_id=job_id,
            source=source,
            source_type=source_type,
            target_duration=target_duration,
            include_dynamic=include_bumpers_dynamic,
            include_stock=include_bumpers_stock,
            sermon_only=sermon_only,
        )

    def update_status(self, message):
        if _job_was_deleted(self.job_id):
            raise JobCancelled(f"Job {self.job_id} was deleted")
        ts = local_now().strftime("%H:%M:%S")
        db.append_message(self.job_id, ts, message)
        logger.info(f"[Job {self.job_id}] {message}")

    def set_result(self, outputs, metadata):
        db.set_result(self.job_id, outputs, metadata)

    def set_error(self, error_str):
        db.set_error(self.job_id, error_str)


def _run_analysis(job: Job):
    """Prepare persisted audio/transcript artifacts, then pause for review."""
    try:
        db.set_status(job.job_id, "analyzing")
        metadata = analyze_job(
            job.job_id,
            youtube_url=job.youtube_url,
            local_file=job.local_file,
            target_duration=job.target_duration,
            include_dynamic=job.include_bumpers_dynamic,
            include_stock=job.include_bumpers_stock,
            sermon_only=job.sermon_only,
            manual_selection=job.manual_selection,
            manual_teaser=job.manual_teaser,
            status_callback=job.update_status,
            bumper_profile=job.bumper_profile,
        )
        if _job_was_deleted(job.job_id):
            raise JobCancelled(f"Job {job.job_id} was deleted")
        db.set_analysis_ready(job.job_id, metadata)
        if job.manual_selection:
            job.update_status("Audio is ready. Edit the sermon and choose any teaser options in the editor.")
        else:
            job.update_status("Analysis complete. Review the sermon and teaser selections.")
    except JobCancelled:
        logger.info("Analysis for deleted job %s was cancelled", job.job_id)
    except Exception as e:
        if not _job_was_deleted(job.job_id):
            job.set_error(str(e))
            logger.exception(f"Analysis for job {job.job_id} failed")
    finally:
        if _job_was_deleted(job.job_id):
            _cleanup_job_files(job.job_id, {
                "source": os.path.basename(job.local_file) if job.local_file else "",
                "source_type": "upload" if job.local_file else "youtube",
            })
            _finish_cancelled_job(job.job_id)


def _run_render(job_id: str, selections: dict):
    """Render confirmed selections in a background thread."""
    try:
        metadata = db.get_metadata(job_id)
        if not metadata:
            raise ValueError("Review data is no longer available for this job")
        db.set_status(job_id, "rendering")

        def update(message):
            if _job_was_deleted(job_id):
                raise JobCancelled(f"Job {job_id} was deleted")
            ts = local_now().strftime("%H:%M:%S")
            db.append_message(job_id, ts, message)
            logger.info(f"[Job {job_id}] {message}")

        result = render_job(job_id, metadata, selections, status_callback=update)
        if _job_was_deleted(job_id):
            raise JobCancelled(f"Job {job_id} was deleted")
        db.set_result(job_id, result.pop("outputs", []), result)
    except JobCancelled:
        logger.info("Render for deleted job %s was cancelled", job_id)
    except Exception as e:
        if not _job_was_deleted(job_id):
            db.set_review_error(job_id, str(e))
            logger.exception(f"Render for job {job_id} failed")
    finally:
        if _job_was_deleted(job_id):
            _cleanup_job_files(job_id)
            _finish_cancelled_job(job_id)


# ── Routes ───────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template(
        "index.html",
        default_duration=config.DEFAULT_TARGET_DURATION,
        speakers=bumpers.speakers(),
        default_broadcast_duration=config.DEFAULT_BROADCAST_DURATION,
        stock_available=os.path.isfile(os.path.join(config.ASSETS_DIR, "intro_stock.mp3")),
    )


@app.post("/api/preachers/preview")
@app.post("/api/preachers")
def preacher_announcement():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify(error="Provide a preacher name."), 400
    preview = request.path.endswith("/preview")
    action = bumpers.preview_speaker if preview else bumpers.save_speaker
    try:
        entry = action(data.get("name"), data.get("spoken_name"))
    except ValueError as exc:
        return jsonify(error=str(exc)), 400
    except (RuntimeError, OSError) as exc:
        return jsonify(error=str(exc)), 503
    return jsonify(**entry, url=url_for("preacher_audio", clip_id=entry["clip"]))


@app.get("/api/preachers/audio/<clip_id>")
def preacher_audio(clip_id):
    path = bumpers.preview_file(clip_id)
    if path is None:
        return jsonify(error="Announcement not found."), 404
    return send_from_directory(path.parent, path.name, mimetype="audio/wav", conditional=True)


@app.route("/api/health")
def health():
    backend = (config.TRANSCRIBE_BACKEND or "openai").strip().lower()
    checks = {
        "ffmpeg": bool(shutil.which("ffmpeg")),
        "ffprobe": bool(shutil.which("ffprobe")),
        "broadcast_theme": all(path.is_file() for path in bumpers.theme_sources()),
        "intro": os.path.isfile(config.INTRO_PATH),
        "outro": os.path.isfile(config.OUTRO_PATH),
        "anthropic_key": bool(config.ANTHROPIC_API_KEY),
        "transcription_backend": backend,
        "transcription_configured": (
            bool(config.OPENAI_API_KEY) if backend in {"openai", "cloud"}
            else bool(config.WHISPER_LOCAL_URL) if backend == "local"
            else backend in {"faster-whisper", "faster_whisper", "local-cpu"}
        ),
        "stock_intro": os.path.isfile(os.path.join(config.ASSETS_DIR, "intro_stock.mp3")),
    }
    required = (
        checks["ffmpeg"], checks["ffprobe"], checks["intro"], checks["outro"], checks["broadcast_theme"],
        checks["anthropic_key"], checks["transcription_configured"],
    )
    ready = all(required)
    return jsonify({"status": "ok" if ready else "degraded", "checks": checks}), (200 if ready else 503)


@app.route("/api/analyze", methods=["POST"])
@app.route("/api/process", methods=["POST"])
def start_processing():
    """Analyze a source and pause when it is ready for human review."""

    file = None
    local_file = None
    try:
        if request.content_type and "multipart" in request.content_type:
            data = request.form
            file = request.files.get("file")
            youtube_url = str(request.form.get("url", "") or "").strip()
            include_dynamic = _as_bool(request.form.get("include_bumpers_dynamic"), False)
            include_stock = _as_bool(request.form.get("include_bumpers_stock"), False)
            sermon_only = _as_bool(request.form.get("sermon_only"), False)
            manual_selection = _as_bool(request.form.get("manual_selection"), False)
            manual_teaser = _as_bool(request.form.get("manual_teaser"), False)
            target_value = request.form.get("target_duration")
        else:
            data = request.get_json(silent=True) or {}
            if not isinstance(data, dict):
                raise ValueError("Request body must be a JSON object")
            youtube_url = str(data.get("url", "") or "").strip()
            include_dynamic = _as_bool(data.get("include_bumpers_dynamic"), False)
            include_stock = _as_bool(data.get("include_bumpers_stock"), False)
            sermon_only = _as_bool(data.get("sermon_only"), False)
            manual_selection = _as_bool(data.get("manual_selection"), False)
            manual_teaser = _as_bool(data.get("manual_teaser"), False)
            if _as_bool(data.get("include_bumpers"), False) and not (include_dynamic or include_stock):
                include_dynamic = True
            target_value = data.get("target_duration")
        # Clients predating the new bumpers still select the original audio.
        legacy = _as_bool(data.get("use_legacy_bumpers"), True)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    if manual_selection:
        # Manual sermon selection is a complete broadcast workflow. The teaser
        # choice is made later, inside the editor.
        include_dynamic = True
        manual_teaser = False
    else:
        manual_teaser = False

    any_bumpers = include_dynamic or include_stock
    default_duration = (
        config.DEFAULT_BROADCAST_DURATION if any_bumpers
        else config.DEFAULT_TARGET_DURATION
    )
    target_duration = str(target_value or default_duration).strip()
    has_upload = bool(file and file.filename)

    if not youtube_url and not has_upload:
        return jsonify({"error": "Please provide a YouTube URL or upload a file"}), 400
    if has_upload and not _allowed_file(file.filename):
        return jsonify({"error": "That audio/video file type is not supported"}), 400
    if not has_upload and not _is_youtube_url(youtube_url):
        return jsonify({"error": "Please provide a valid YouTube URL"}), 400
    if not any((include_dynamic, include_stock, sermon_only, manual_selection)):
        return jsonify({"error": "Select at least one broadcast or editing option"}), 400

    try:
        parse_duration(target_duration)
        if include_stock and not legacy:
            raise ValueError("Select Use legacy intro/outro for the pre-mixed stock teaser.")
        profile = bumpers.prepare_bumpers(data.get("preacher_id")) if any_bumpers and not legacy else None
        _validate_processing_requirements(
            target_duration, include_dynamic, include_stock, sermon_only,
            manual_selection, manual_teaser, profile,
        )
    except (ValueError, RuntimeError, OSError) as exc:
        return jsonify({"error": str(exc)}), 400

    job_id = local_now().strftime("%Y%m%d_%H%M%S_%f")
    if has_upload:
        filename = secure_filename(f"{job_id}_{file.filename}")
        local_file = os.path.join(UPLOAD_DIR, filename)
        file.save(local_file)
        logger.info(
            "File uploaded: %s (%.1f MB)", local_file,
            os.path.getsize(local_file) / 1024 / 1024,
        )

    source = os.path.basename(local_file) if local_file else youtube_url
    job = Job(job_id, target_duration,
              source=source,
              source_type="upload" if local_file else "youtube",
              include_bumpers_dynamic=include_dynamic,
              include_bumpers_stock=include_stock,
              sermon_only=sermon_only,
              manual_selection=manual_selection,
              manual_teaser=manual_teaser,
              youtube_url=None if local_file else youtube_url,
              local_file=local_file, bumper_profile=profile)

    thread = threading.Thread(target=_run_analysis, args=(job,), daemon=True)
    thread.start()

    return jsonify({"job_id": job_id, "status": "queued"})


@app.route("/api/status/<job_id>")
def job_status(job_id):
    j = db.get_job(job_id)
    if not j:
        return jsonify({"error": "Job not found"}), 404
    return jsonify(j)


@app.route("/api/jobs/<job_id>/transcript")
def review_transcript(job_id):
    job = db.get_job(job_id)
    if not job or not job.get("review"):
        return jsonify({"error": "Review job not found"}), 404
    try:
        transcript = load_transcript(job_id)
        # The editor only needs these three fields. Projecting the response also
        # strips optional Whisper confidence values, which may legally be NaN in
        # Python but are invalid JSON in browsers (and would break response.json()).
        segments = []
        for segment in transcript.get("segments", []):
            try:
                start = float(segment["start"])
                end = float(segment["end"])
            except (KeyError, TypeError, ValueError):
                continue
            if not math.isfinite(start) or not math.isfinite(end):
                continue
            segments.append({
                "start": start,
                "end": end,
                "text": str(segment.get("text") or ""),
            })

        duration = transcript.get("duration", job["review"].get("audio_duration"))
        try:
            duration = float(duration)
        except (TypeError, ValueError):
            duration = float(job["review"].get("audio_duration") or 0.0)
        if not math.isfinite(duration):
            duration = float(job["review"].get("audio_duration") or 0.0)

        return jsonify({
            "segments": segments,
            "duration": duration,
        })
    except (OSError, ValueError) as exc:
        return jsonify({"error": str(exc)}), 404


@app.post("/api/jobs/<job_id>/transcript/download")
def download_sermon_transcript(job_id):
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify(error="Provide the selected sermon start and end."), 400
    try:
        markers = normalize_selections({k: data.get(k) for k in ("sermon_start", "sermon_end")})
        start, end = markers["sermon_start"], markers["sermon_end"]
        directory = review_job_dir(job_id)
        cache_path = os.path.join(directory, "transcript_export.json")
        with tempfile.TemporaryDirectory(dir=config.WORK_DIR) as scratch:
            clip = os.path.join(scratch, "sermon.wav")
            with _review_edit_lock:
                job = db.get_job(job_id)
                if not job or not job.get("review"):
                    return jsonify(error="Review job not found."), 404
                review = job["review"]
                if data.get("edit_count", 0) != review.get("edit_count", 0):
                    return jsonify(error="The recording has changed. Reopen the editor and try again."), 409
                if not 0 <= start < end <= review["audio_duration"]:
                    return jsonify(error="Select a valid sermon start and end."), 400

                # Cuts can remove a whole transcript segment even when part of its
                # audio survives. Transcribe that edited audio for an accurate export.
                text = ""
                if not review.get("edit_count") and not review.get("manual_selection"):
                    text = selected_text(load_transcript(job_id), start, end)
                if not text:
                    audio = os.path.join(directory, "raw_audio.wav")
                    stat = os.stat(audio)
                    key = [stat.st_ino, stat.st_mtime_ns, stat.st_size, start, end]
                    if os.path.isfile(cache_path):
                        with open(cache_path, encoding="utf-8") as handle:
                            cached = json.load(handle)
                        if cached["key"] == key:
                            text = cached["text"]
                    if not text:
                        extract_segment(audio, start, end, clip)

            # Transcribe the snapshot outside the edit lock so other reviews can proceed.
            if not text:
                text = transcribed_text(transcribe(clip))
                if not text:
                    return jsonify(error="No speech was found in the selected sermon."), 422
                with _review_edit_lock:
                    if os.path.isdir(directory):
                        tmp = cache_path + ".tmp"
                        with open(tmp, "w", encoding="utf-8") as handle:
                            json.dump({"key": key, "text": text}, handle)
                        os.replace(tmp, cache_path)
    except ValueError as exc:
        return jsonify(error=str(exc)), 400
    except (OSError, RuntimeError) as exc:
        logger.exception("Transcript export failed for %s", job_id)
        return jsonify(error=f"Could not prepare the sermon transcript: {exc}"), 503
    response = Response(text + "\n", mimetype="text/plain")
    response.headers.set("Content-Disposition", "attachment", filename=f"sermon-{job_id}.txt")
    response.cache_control.no_store = True
    return response


@app.route("/api/jobs/<job_id>/waveform")
def review_waveform(job_id):
    job = db.get_job(job_id)
    if not job or not job.get("review"):
        return jsonify({"error": "Review job not found"}), 404
    return send_from_directory(review_job_dir(job_id), "waveform.json", mimetype="application/json")


@app.route("/api/jobs/<job_id>/audio")
def review_audio(job_id):
    job = db.get_job(job_id)
    if not job or not job.get("review"):
        return jsonify({"error": "Review job not found"}), 404
    return send_from_directory(
        review_job_dir(job_id), "raw_audio.wav", mimetype="audio/wav", conditional=True
    )


@app.route("/api/jobs/<job_id>/preflight", methods=["POST"])
def review_preflight(job_id):
    job = db.get_job(job_id)
    if not job or not job.get("review"):
        return jsonify({"error": "Review job not found"}), 404
    try:
        return jsonify(build_preflight(job["review"], request.get_json() or {}))
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400


@app.route("/api/jobs/<job_id>/cut", methods=["POST"])
@serialized_review_edit
def review_cut(job_id):
    job = db.get_job(job_id)
    metadata = db.get_metadata(job_id)
    if not job or not metadata or not job.get("review"):
        return jsonify({"error": "Review job not found"}), 404
    if job["status"] != "awaiting_review":
        return jsonify({"error": f"Job is currently {job['status']}"}), 409
    data = request.get_json(silent=True) or {}
    if not isinstance(data, dict):
        return jsonify({"error": "Request body must be a JSON object"}), 400
    try:
        result = apply_working_cut(
            job_id,
            metadata,
            data.get("selections") or {},
            data.get("cut_start"),
            data.get("cut_end"),
        )
        db.update_metadata(job_id, {
            "review": result["review"],
            "transcript_summary": result["metadata"]["transcript_summary"],
        })
        return jsonify({
            "review": result["review"],
            "waveform": result["waveform"],
            "removed_duration": result["removed_duration"],
            "teaser_cleared": result["teaser_cleared"],
        })
    except (ValueError, RuntimeError, OSError) as exc:
        return jsonify({"error": str(exc)}), 400


@app.route("/api/jobs/<job_id>/undo-cut", methods=["POST"])
@serialized_review_edit
def review_undo_cut(job_id):
    job = db.get_job(job_id)
    metadata = db.get_metadata(job_id)
    if not job or not metadata or not job.get("review"):
        return jsonify({"error": "Review job not found"}), 404
    if job["status"] != "awaiting_review":
        return jsonify({"error": f"Job is currently {job['status']}"}), 409
    try:
        result = undo_working_cut(job_id, metadata)
        db.update_metadata(job_id, {
            "review": result["review"],
            "transcript_summary": result["metadata"]["transcript_summary"],
        })
        return jsonify({"review": result["review"], "waveform": result["waveform"]})
    except (ValueError, RuntimeError, OSError) as exc:
        return jsonify({"error": str(exc)}), 400


@app.route("/api/jobs/<job_id>/preview-teaser", methods=["POST"])
def review_teaser_preview(job_id):
    job = db.get_job(job_id)
    metadata = db.get_metadata(job_id)
    if not job or not metadata or not job.get("review"):
        return jsonify({"error": "Review job not found"}), 404
    try:
        create_teaser_preview(job_id, metadata, request.get_json() or {})
        return jsonify({"url": url_for("review_teaser_preview_audio", job_id=job_id)})
    except (ValueError, RuntimeError, OSError) as exc:
        return jsonify({"error": str(exc)}), 400


@app.route("/api/jobs/<job_id>/teaser-preview-audio")
def review_teaser_preview_audio(job_id):
    job = db.get_job(job_id)
    if not job or not job.get("review"):
        return jsonify({"error": "Review job not found"}), 404
    return send_from_directory(
        review_job_dir(job_id), "teaser_preview.wav", mimetype="audio/wav", conditional=True
    )


@app.route("/api/jobs/<job_id>/render", methods=["POST"])
@serialized_review_edit
def review_render(job_id):
    job = db.get_job(job_id)
    metadata = db.get_metadata(job_id)
    if not job or not metadata or not job.get("review"):
        return jsonify({"error": "Review job not found"}), 404
    if job["status"] != "awaiting_review":
        return jsonify({"error": f"Job is currently {job['status']}"}), 409

    selections = request.get_json() or {}
    try:
        preflight = build_preflight(job["review"], selections)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    if not preflight["ready"]:
        return jsonify({"error": " ".join(preflight["blockers"]), "preflight": preflight}), 400

    review = dict(metadata["review"])
    review.update(preflight["selections"])
    review["markers_confirmed"] = True
    metadata["review"] = review
    if not db.claim_render(job_id, review):
        current = db.get_job(job_id)
        status = current["status"] if current else "unavailable"
        return jsonify({"error": f"Job is currently {status}"}), 409
    thread = threading.Thread(
        target=_run_render, args=(job_id, preflight["selections"]), daemon=True
    )
    thread.start()
    return jsonify({"job_id": job_id, "status": "rendering"})


@app.route("/api/download/<filename>")
def download_file(filename):
    return send_from_directory(
        config.OUTPUT_DIR,
        filename,
        as_attachment=request.args.get("preview") != "1",
        mimetype="audio/mpeg",
    )


@app.route("/api/history")
def job_history():
    """Return all jobs, newest first, so active work can be resumed."""
    return jsonify(db.list_jobs(limit=200))


@app.route("/api/jobs/<job_id>", methods=["DELETE"])
@serialized_review_edit
def delete_job(job_id):
    """Abandon a job and remove its database records and generated files."""
    job = db.get_job(job_id)
    if not job:
        return jsonify({"error": "Job not found"}), 404

    if job["status"] in {"queued", "running", "analyzing", "rendering"}:
        _cancel_job(job_id)
    if not db.delete_job(job_id):
        return jsonify({"error": "Job not found"}), 404
    _cleanup_job_files(job_id, job)
    logger.info("Deleted job %s and its stored files", job_id)
    return jsonify({"deleted": True, "job_id": job_id})


# ── Feedback routes ──────────────────────────────────────────────────

@app.route("/history")
def history_page():
    return render_template("history.html", app_timezone=config.APP_TIMEZONE)


@app.route("/feedback/<job_id>")
def feedback_page(job_id):
    j = db.get_job(job_id)
    if not j:
        return "Job not found", 404
    return render_template(
        "feedback.html", job_id=job_id, job=j, app_timezone=config.APP_TIMEZONE
    )


@app.route("/api/feedback/<job_id>/start", methods=["POST"])
def feedback_start(job_id):
    j = db.get_job(job_id)
    if not j:
        return jsonify({"error": "Job not found"}), 404
    if j.get("status") != "complete":
        return jsonify({"error": "Feedback is only available for completed jobs"}), 400
    try:
        return jsonify(feedback.start_interview(job_id))
    except Exception as e:
        logger.exception("Feedback start failed")
        return jsonify({"error": str(e)}), 500


@app.route("/api/feedback/<session_id>/message", methods=["POST"])
def feedback_message(session_id):
    data = request.get_json() or {}
    text = (data.get("text") or "").strip()
    if not text:
        return jsonify({"error": "Empty message"}), 400
    try:
        return jsonify(feedback.send_user_message(session_id, text))
    except ValueError as e:
        return jsonify({"error": str(e)}), 404
    except Exception as e:
        logger.exception("Feedback message failed")
        return jsonify({"error": str(e)}), 500


@app.route("/api/feedback/<session_id>/submit", methods=["POST"])
def feedback_submit(session_id):
    data = request.get_json() or {}
    summary = data.get("summary")
    severity = data.get("severity")
    title = data.get("title")
    try:
        issue_url = feedback.submit_to_github(
            session_id,
            summary_override=summary,
            severity_override=severity,
            title_override=title,
        )
        return jsonify({"issue_url": issue_url})
    except ValueError as e:
        return jsonify({"error": str(e)}), 404
    except Exception as e:
        logger.exception("Feedback submit failed")
        return jsonify({"error": str(e)}), 500


# ── Main ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    app.run(host=config.APP_HOST, port=config.APP_PORT, debug=False)
