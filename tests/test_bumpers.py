"""Exercise the real bumper mixes, preview and render stages without cloud services."""
import shutil
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

import config
from pipeline import bumpers, review_workflow


@pytest.mark.skipif(not all(shutil.which(name) for name in ("ffmpeg", "ffprobe")),
                    reason="broadcast render needs ffmpeg and ffprobe")
@pytest.mark.parametrize("legacy", [False, True])
def test_manual_broadcast_with_selected_bumpers(tmp_path, monkeypatch, legacy):
    for name in ("STATE_DIR", "REVIEW_DIR", "WORK_DIR", "OUTPUT_DIR"):
        path = tmp_path / name.lower()
        path.mkdir()
        monkeypatch.setattr(config, name, str(path))
    monkeypatch.setattr(config, "ELEVENLABS_API_KEY", "")
    profile = None if legacy else bumpers.prepare_bumpers()
    target = "04:00"
    seconds, _ = review_workflow.sermon_target_seconds(target, True, False, profile)
    source = tmp_path / "source.wav"
    samples = np.arange(round(seconds * 16000)) / 16000
    sf.write(source, 0.1 * np.sin(2 * np.pi * samples * 400), 16000)
    job = "12345"
    metadata = review_workflow.analyze_job(
        job, local_file=str(source), target_duration=target, include_dynamic=True,
        include_stock=False, sermon_only=False, manual_selection=True, bumper_profile=profile,
    )
    selections = {"sermon_start": 0, "sermon_end": seconds, "manual_teaser": True,
                  "teaser_start": 10, "teaser_end": 26}
    preview = review_workflow.create_teaser_preview(job, metadata, selections)
    assert Path(preview).is_file()
    assert sf.info(preview).duration == pytest.approx(
        metadata["review"]["bumper_durations"]["intro"], abs=0.1
    )
    result = review_workflow.render_job(job, metadata, selections)
    assert result["outputs"][0]["duration"] == pytest.approx(240, abs=config.FINAL_DURATION_TOLERANCE_SECONDS)
    assert result["review"]["bumper_profile"] == profile
