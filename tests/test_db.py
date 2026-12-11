import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

import config
from pipeline import db


def test_progress_waits_for_another_job_write(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DB_PATH", str(tmp_path / "jobs.db"))
    db.init_schema()
    for job_id in ("first", "second"):
        db.create_job(job_id, "https://youtu.be/abcdefghijk", "youtube", "27:18", False, False, True)

    connect = sqlite3.connect

    def connect_without_busy_timeout(*args, **kwargs):
        return connect(*args, **kwargs, timeout=0)

    monkeypatch.setattr(sqlite3, "connect", connect_without_busy_timeout)
    started = threading.Event()

    def record_progress():
        started.set()
        db.append_message("second", "12:00:00", "Downloaded")

    with ThreadPoolExecutor(max_workers=1) as executor:
        with db._connect() as writer:
            writer.execute("BEGIN IMMEDIATE")
            writer.execute("UPDATE jobs SET status='awaiting_review' WHERE id='first'")
            progress = executor.submit(record_progress)
            assert started.wait(timeout=5)
            with pytest.raises(TimeoutError):
                progress.result(timeout=0.2)
            writer.execute("COMMIT")
        progress.result(timeout=5)

    assert db.get_job("first")["status"] == "awaiting_review"
    second = db.get_job("second")
    assert second["status"] == "analyzing"
    assert second["messages"] == [{"time": "12:00:00", "text": "Downloaded"}]


def test_job_status_does_not_change_if_adding_progress_fails(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DB_PATH", str(tmp_path / "jobs.db"))
    db.init_schema()
    db.create_job("job", "https://youtu.be/abcdefghijk", "youtube", "27:18", False, False, True)

    with pytest.raises(sqlite3.IntegrityError):
        db.append_message("job", "12:00:00", None)

    assert db.get_job("job")["status"] == "queued"
