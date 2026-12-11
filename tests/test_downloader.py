import sqlite3
from unittest.mock import MagicMock

import pytest

from pipeline import downloader


def test_progress_error_does_not_retry_a_completed_download(tmp_path, monkeypatch):
    (tmp_path / "raw_audio.wav").write_bytes(b"audio")
    yt_dlp = MagicMock()
    extractor = yt_dlp.return_value.__enter__.return_value
    extractor.extract_info.return_value = {"title": "Service", "duration": 120}
    monkeypatch.setattr(downloader.yt_dlp, "YoutubeDL", yt_dlp)
    monkeypatch.setattr(downloader.config, "YTDLP_MAX_ATTEMPTS", 3)
    monkeypatch.setattr(downloader.time, "sleep", lambda _seconds: None)

    def update_status(message):
        if message.startswith("Downloaded:"):
            raise sqlite3.OperationalError("database is locked")

    url = "https://youtu.be/abcdefghijk"
    with pytest.raises(sqlite3.OperationalError, match="database is locked"):
        downloader.download_audio(url, tmp_path, update_status)

    extractor.extract_info.assert_called_once_with(url, download=True)
