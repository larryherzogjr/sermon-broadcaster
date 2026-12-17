import importlib
import io
import os
import sys

import pytest

import config


@pytest.fixture(scope="module")
def app_module(tmp_path_factory):
    root = tmp_path_factory.mktemp("app-state")
    config.STATE_DIR = str(root / "state")
    config.DB_PATH = str(root / "state" / "jobs.db")
    config.REVIEW_DIR = str(root / "state" / "review_jobs")
    config.WORK_DIR = str(root / "work")
    config.OUTPUT_DIR = str(root / "output")
    for path in (config.STATE_DIR, config.REVIEW_DIR, config.WORK_DIR, config.OUTPUT_DIR):
        os.makedirs(path, exist_ok=True)

    import pipeline
    for name in ("app", "pipeline.feedback", "pipeline.db"):
        sys.modules.pop(name, None)
    for attribute in ("feedback", "db"):
        if hasattr(pipeline, attribute):
            delattr(pipeline, attribute)

    module = importlib.import_module("app")
    module.UPLOAD_DIR = str(root / "uploads")
    os.makedirs(module.UPLOAD_DIR, exist_ok=True)
    module.app.config.update(TESTING=True)
    return module


@pytest.fixture
def client(app_module):
    return app_module.app.test_client()


def test_hymn_detection_does_not_require_an_anthropic_key(app_module, monkeypatch):
    monkeypatch.setattr(app_module.config, "ANTHROPIC_API_KEY", "")
    monkeypatch.setattr(app_module.config, "TRANSCRIBE_BACKEND", "faster-whisper")
    monkeypatch.setattr(app_module.shutil, "which", lambda _name: "/usr/bin/ffmpeg")
    monkeypatch.setattr(app_module, "sermon_target_seconds", lambda *_args: (1638, {}))
    app_module._validate_processing_requirements("29:30", False, True, False)
    with pytest.raises(RuntimeError, match="automatic teaser"):
        app_module._validate_processing_requirements("29:30", True, False, False)


def test_basic_pages_and_health_render(client):
    index = client.get("/")
    assert index.status_code == 200
    index_html = index.get_data(as_text=True)
    assert "localStorage" not in index_html
    assert "new URLSearchParams(location.search).get('job')" in index_html
    assert 'id="newSessionLink"' in index_html
    assert 'id="manualSelectionCheckbox"' in index_html
    assert 'id="manualTeaserCheckbox"' not in index_html
    assert 'id="manualTeaserEditorCheckbox"' in index_html
    assert 'id="applyCutBtn"' in index_html
    assert "I’ll select it manually" in index_html
    assert 'id="dynamicCheckbox" checked' in index_html
    assert 'id="analyzeBtn" disabled' in index_html

    history = client.get("/history")
    assert history.status_code == 200
    history_html = history.get_data(as_text=True)
    assert "View Progress" in history_html
    assert "View Finished Job" in history_html
    assert 'data-delete-job=' in history_html
    assert "This cannot be undone" in history_html
    assert 'const APP_TIME_ZONE = "America/Chicago"' in history_html
    assert "timeZone: APP_TIME_ZONE" in history_html
    assert client.get("/api/history").status_code == 200
    health = client.get("/api/health")
    assert health.status_code in {200, 503}
    assert health.get_json()["status"] in {"ok", "degraded"}


def test_youtube_url_validation_rejects_lookalike_hosts(app_module):
    assert app_module._is_youtube_url("https://www.youtube.com/watch?v=abcdefghijk")
    assert app_module._is_youtube_url("https://youtu.be/abcdefghijk")
    assert not app_module._is_youtube_url("https://youtube.com.evil.example/video")
    assert not app_module._is_youtube_url("https://example.com/?next=youtube.com")


@pytest.mark.parametrize("prefix", ["", "/sermon"])
def test_dual_mount_pages_api_and_media(client, app_module, monkeypatch, prefix):
    monkeypatch.setattr(app_module.db, "get_job", lambda _id: {"job_id": "example", "review": {"ready": True}})
    for page in ("/", "/history", "/feedback/example"):
        response = client.get(prefix + page)
        assert response.status_code == 200
        html = response.get_data(as_text=True)
        assert f'href="{prefix}/static/ui.css"' in html
        assert f"{prefix}/api/" in html
        if prefix:
            assert 'href="/api/' not in html
            assert 'href="/history' not in html
            assert "fetch('/api/" not in html
            assert "fetch(`/api/" not in html
    assert client.get(prefix + "/static/ui.css").status_code == 200
    assert client.get(prefix + "/api/history").status_code == 200
    assert client.get(prefix + "/api/health").status_code in {200, 503}
    assert client.post(prefix + "/api/analyze", json={}).status_code == 400

    monkeypatch.setattr(app_module.db, "get_job", lambda _id: {"review": {"ready": True}})
    monkeypatch.setattr(app_module.db, "get_metadata", lambda _id: {"ready": True})
    monkeypatch.setattr(app_module, "create_teaser_preview", lambda *_args: None)
    response = client.post(prefix + "/api/jobs/example/preview-teaser", json={})
    assert response.get_json()["url"] == prefix + "/api/jobs/example/teaser-preview-audio"

    audio = os.path.join(app_module.config.OUTPUT_DIR, "proxy-test.mp3")
    with open(audio, "wb") as stream:
        stream.write(b"test audio")
    response = client.get(prefix + "/api/download/proxy-test.mp3?preview=1",
                          headers={"Range": "bytes=0-3"})
    assert response.status_code == 206
    assert response.data == b"test"


@pytest.mark.parametrize(
    ("value", "expected"),
    [(True, True), (False, False), ("true", True), ("false", False), (1, True), (0, False)],
)
def test_boolean_normalization(app_module, value, expected):
    assert app_module._as_bool(value) is expected


def test_fully_manual_selection_does_not_require_anthropic(app_module, monkeypatch):
    monkeypatch.setattr(app_module.shutil, "which", lambda _name: "/usr/bin/tool")
    monkeypatch.setattr(app_module.config, "TRANSCRIBE_BACKEND", "faster-whisper")
    monkeypatch.setattr(app_module.config, "ANTHROPIC_API_KEY", "")
    monkeypatch.setattr(
        app_module, "sermon_target_seconds", lambda *_args: (1638.0, {})
    )

    app_module._validate_processing_requirements(
        "27:18", True, False, False, manual_selection=True, manual_teaser=True
    )

    with pytest.raises(RuntimeError, match="ANTHROPIC_API_KEY"):
        app_module._validate_processing_requirements(
            "27:18", True, False, False, manual_selection=False
        )


def test_manual_editor_defers_transcription_requirements_until_render(app_module, monkeypatch):
    monkeypatch.setattr(app_module.shutil, "which", lambda _name: "/usr/bin/tool")
    monkeypatch.setattr(app_module.config, "TRANSCRIBE_BACKEND", "local")
    monkeypatch.setattr(app_module.config, "WHISPER_LOCAL_URL", "")
    monkeypatch.setattr(app_module.config, "ANTHROPIC_API_KEY", "")
    monkeypatch.setattr(
        app_module, "sermon_target_seconds", lambda *_args: (1638.0, {})
    )

    app_module._validate_processing_requirements(
        "27:18", True, False, False, manual_selection=True, manual_teaser=True
    )

    app_module._validate_processing_requirements(
        "27:18", True, False, False, manual_selection=True, manual_teaser=False
    )


def test_invalid_requests_fail_before_processing(client):
    assert client.post("/api/analyze", json={}).status_code == 400
    assert client.post("/api/analyze", json=[]).status_code == 400
    assert client.post(
        "/api/analyze", json={"url": "https://youtube.com.evil.example/video"}
    ).status_code == 400
    assert client.post(
        "/api/analyze",
        json={
            "url": "https://www.youtube.com/watch?v=abcdefghijk",
            "target_duration": "bad",
        },
    ).status_code == 400
    assert client.post(
        "/api/analyze",
        data={"file": (io.BytesIO(b"not media"), "payload.exe")},
        content_type="multipart/form-data",
    ).status_code == 400


def test_request_requires_a_selected_workflow_option(client):
    response = client.post(
        "/api/analyze",
        json={
            "url": "https://www.youtube.com/watch?v=abcdefghijk",
            "include_bumpers_dynamic": False,
            "include_bumpers_stock": False,
            "sermon_only": False,
            "manual_selection": False,
        },
    )

    assert response.status_code == 400
    assert "Select at least one" in response.get_json()["error"]


def test_missing_media_error_takes_priority_over_option_error(client):
    response = client.post(
        "/api/analyze",
        json={
            "include_bumpers_dynamic": False,
            "include_bumpers_stock": False,
            "sermon_only": False,
            "manual_selection": False,
        },
    )

    assert response.status_code == 400
    assert "YouTube URL or upload a file" in response.get_json()["error"]


def test_valid_request_is_persisted_and_queued(client, app_module, monkeypatch):
    started = []

    class FakeThread:
        def __init__(self, target, args, daemon):
            self.target = target
            self.args = args
            self.daemon = daemon

        def start(self):
            started.append((self.target, self.args, self.daemon))

    monkeypatch.setattr(app_module, "_validate_processing_requirements", lambda *args: None)
    monkeypatch.setattr(app_module.threading, "Thread", FakeThread)

    response = client.post(
        "/api/analyze",
        json={
            "url": "https://www.youtube.com/watch?v=abcdefghijk",
            "target_duration": "27:18",
            "include_bumpers_dynamic": False,
            "include_bumpers_stock": False,
            "sermon_only": True,
        },
    )

    assert response.status_code == 200
    job_id = response.get_json()["job_id"]
    job = client.get(f"/api/status/{job_id}").get_json()
    assert job["status"] == "queued"
    assert job["source_type"] == "youtube"
    assert len(started) == 1
    assert any(item["job_id"] == job_id for item in client.get("/api/history").get_json())


def test_manual_selection_mode_is_forwarded_to_analysis(client, app_module, monkeypatch):
    started = []

    class FakeThread:
        def __init__(self, target, args, daemon):
            self.args = args

        def start(self):
            started.append(self.args)

    monkeypatch.setattr(app_module, "_validate_processing_requirements", lambda *args: None)
    monkeypatch.setattr(app_module.threading, "Thread", FakeThread)

    response = client.post(
        "/api/analyze",
        json={
            "url": "https://www.youtube.com/watch?v=abcdefghijk",
            "target_duration": "27:18",
            "include_bumpers_dynamic": False,
            "include_bumpers_stock": False,
            "sermon_only": False,
            "manual_selection": True,
        },
    )

    assert response.status_code == 200
    assert started[0][0].manual_selection is True
    assert started[0][0].manual_teaser is False
    assert started[0][0].include_bumpers_dynamic is True


def test_render_claim_is_atomic(app_module):
    job_id = "20260714_120000_000001"
    app_module.db.create_job(job_id, "fixture.wav", "upload", "27:18", False, False, True)
    review = {"sermon_start": 0.0, "sermon_end": 100.0}
    app_module.db.set_analysis_ready(job_id, {"review": review})

    assert app_module.db.claim_render(job_id, review) is True
    assert app_module.db.claim_render(job_id, review) is False
    assert app_module.db.get_job(job_id)["status"] == "rendering"


def test_delete_job_removes_database_records_and_files(client, app_module):
    job_id = "20260903_130000_000001"
    upload_name = f"{job_id}_service.wav"
    output_name = f"sermon_{job_id}_dynamic.mp3"
    app_module.db.create_job(
        job_id, upload_name, "upload", "29:30", True, False, False
    )
    app_module.db.set_result(
        job_id,
        [{"variant": "dynamic", "filename": output_name, "note": ""}],
        {"review": {"title": "Delete me"}},
    )
    session_id = app_module.db.create_feedback_session(job_id)
    app_module.db.append_feedback_message(session_id, "user", "test")

    review_dir = os.path.join(app_module.config.REVIEW_DIR, job_id)
    work_dir = os.path.join(app_module.config.WORK_DIR, f"review_{job_id}_123456")
    upload_path = os.path.join(app_module.UPLOAD_DIR, upload_name)
    output_path = os.path.join(app_module.config.OUTPUT_DIR, output_name)
    os.makedirs(review_dir)
    os.makedirs(work_dir)
    for path in (upload_path, output_path, os.path.join(review_dir, "raw_audio.wav")):
        with open(path, "wb") as handle:
            handle.write(b"fixture")

    response = client.delete(f"/api/jobs/{job_id}")

    assert response.status_code == 200
    assert response.get_json()["deleted"] is True
    assert app_module.db.get_job(job_id) is None
    assert app_module.db.get_feedback_session(session_id) is None
    assert not os.path.exists(review_dir)
    assert not os.path.exists(work_dir)
    assert not os.path.exists(upload_path)
    assert not os.path.exists(output_path)


def test_delete_active_job_marks_worker_cancelled(client, app_module):
    job_id = "20260903_130000_000002"
    app_module.db.create_job(
        job_id, "https://youtu.be/abcdefghijk", "youtube", "29:30", True, False, False
    )

    response = client.delete(f"/api/jobs/{job_id}")

    assert response.status_code == 200
    assert app_module._job_is_cancelled(job_id) is True
    assert app_module.db.get_job(job_id) is None
    assert client.delete(f"/api/jobs/{job_id}").status_code == 404


def test_undo_cut_restores_review_metadata(client, app_module, monkeypatch):
    metadata = {"review": {"undo_available": True}}
    restored = {"audio_duration": 100, "undo_available": False}
    monkeypatch.setattr(app_module.db, "get_job", lambda _: {"review": metadata["review"], "status": "awaiting_review"})
    monkeypatch.setattr(app_module.db, "get_metadata", lambda _: metadata)
    monkeypatch.setattr(app_module, "undo_working_cut", lambda *_: {
        "review": restored, "waveform": {"peaks": [0.5]},
        "metadata": {"transcript_summary": {"duration": 100}},
    })
    updates = []
    monkeypatch.setattr(app_module.db, "update_metadata", lambda *args: updates.append(args))
    response = client.post("/api/jobs/1/undo-cut")
    assert response.status_code == 200
    assert response.get_json()["review"] == restored
    assert updates[0][1]["review"] == restored


def test_undo_cut_rejects_rendering_jobs(client, app_module, monkeypatch):
    monkeypatch.setattr(app_module.db, "get_job", lambda _: {"review": {"undo_available": True}, "status": "rendering"})
    monkeypatch.setattr(app_module.db, "get_metadata", lambda _: {"review": {"undo_available": True}})
    assert client.post("/api/jobs/1/undo-cut").status_code == 409


def test_finished_audio_preview_is_inline(client, app_module, tmp_path, monkeypatch):
    monkeypatch.setattr(app_module.config, "OUTPUT_DIR", str(tmp_path))
    (tmp_path / "preview.mp3").write_bytes(b"test audio")
    download = client.get("/api/download/preview.mp3")
    preview = client.get("/api/download/preview.mp3?preview=1")
    assert download.headers["Content-Disposition"].startswith("attachment")
    assert preview.headers["Content-Disposition"].startswith("inline")


def test_preacher_preview_save_and_reuse(client, app_module, monkeypatch):
    from pathlib import Path
    from pipeline import bumpers

    audio = Path(bumpers._speech_file(bumpers.WELCOME)).read_bytes()
    calls = []

    class SpeechResponse:
        content = audio

        def raise_for_status(self):
            pass

    def synthesize(_url, **kwargs):
        calls.append(kwargs["json"])
        return SpeechResponse()

    monkeypatch.setattr(config, "ELEVENLABS_API_KEY", "test")
    monkeypatch.setattr(bumpers.requests, "post", synthesize)
    guest = {"name": "Rev. Jane Doe", "spoken_name": "Reverend Jane Doe"}
    assert client.post("/api/preachers", json=guest).status_code == 400
    announcement = client.post("/sermon/api/preachers/preview", json=guest).get_json()
    assert announcement["url"].startswith("/sermon/")
    assert client.get(announcement["url"]).data == audio
    assert "Rev. Jane Doe" not in client.get("/").get_data(as_text=True)
    saved = client.post("/api/preachers", json=guest).get_json()
    assert saved["id"] == announcement["id"]
    assert "Rev. Jane Doe" in client.get("/").get_data(as_text=True)
    assert client.post("/api/preachers/preview", json=guest).status_code == 200
    assert [body["text"] for body in calls] == ["Today’s sermon is from Reverend Jane Doe."]


@pytest.mark.parametrize("prefix", ["", "/sermon"])
def test_download_selected_transcript(client, app_module, monkeypatch, prefix):
    review = {"audio_duration": 30, "edit_count": 0}
    monkeypatch.setattr(app_module.db, "get_job", lambda _: {"review": review})
    transcript = {
        "segments": [
            {"start": 1, "end": 3, "text": "Before. Grace"},
            {"start": 3, "end": 8, "text": "and peace. [00:04]"},
            {"start": 12, "end": 16, "text": "John 3:16. After."},
        ],
        "words": [
            {"start": 1, "end": 2, "word": "Before."}, {"start": 2, "end": 3, "word": "Grace"},
            {"start": 12, "end": 13, "word": "John"}, {"start": 13, "end": 14, "word": "3:16."},
            {"start": 15, "end": 16, "word": "After."},
        ],
    }
    monkeypatch.setattr(app_module, "load_transcript", lambda _: transcript)
    url = prefix + "/api/jobs/123/transcript/download"
    response = client.post(url, json={"sermon_start": 2, "sermon_end": 14})
    assert response.status_code == 200
    assert response.mimetype == "text/plain"
    assert response.headers["Content-Disposition"] == "attachment; filename=sermon-123.txt"
    assert response.get_data(as_text=True) == "Grace and peace.\n\nJohn 3:16.\n"
    assert client.post(url, json={"sermon_start": 6, "sermon_end": 5}).status_code == 400


def test_manual_transcript_export_uses_current_audio_and_caches_selection(
    client, app_module, monkeypatch, tmp_path
):
    import numpy as np
    import soundfile as sf

    job_id = "123"
    directory = tmp_path / job_id
    directory.mkdir()
    monkeypatch.setattr(config, "REVIEW_DIR", str(tmp_path))
    audio = directory / "raw_audio.wav"
    sf.write(audio, np.zeros(16000 * 10), 16000)
    review = {"audio_duration": 10, "manual_selection": True}
    monkeypatch.setattr(app_module.db, "get_job", lambda _: {"review": review})
    lengths = []

    def transcribe_selected(path):
        lengths.append(sf.info(path).duration)
        return {"full_text": "Here is the selected sermon."}

    monkeypatch.setattr(app_module, "transcribe", transcribe_selected)
    url = f"/api/jobs/{job_id}/transcript/download"
    markers = {"sermon_start": 2, "sermon_end": 8}
    for _ in range(2):
        response = client.post(url, json=markers)
        assert response.status_code == 200
        assert response.get_data(as_text=True) == "Here is the selected sermon.\n"
    assert lengths == [6]
    review.update(edit_count=1, audio_duration=9)
    shorter = directory / "edited.wav"
    sf.write(shorter, np.zeros(16000 * 9), 16000)
    shorter.replace(audio)
    assert client.post(url, json=markers).status_code == 409
    assert client.post(url, json={**markers, "edit_count": 1}).status_code == 200
    assert lengths == [6, 6]


@pytest.mark.parametrize("prefix", ["", "/sermon"])
def test_portal_assets_use_active_mount(client, prefix):
    for page in ["/", "/history"]:
        html = client.get(prefix + page).get_data(as_text=True)
        assert 'data-gf-tool="sermon-broadcaster"' in html
        for asset in ("portal.css", "navigation.js", "emblem.png"):
            path = prefix + "/static/grace/" + asset
            assert f'"{path}"' in html
            assert client.get(path).status_code == 200
