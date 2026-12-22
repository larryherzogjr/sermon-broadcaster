"""Exercise the real bumper mixes, preview and render stages without cloud services."""
import shutil
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

import config
from pipeline import assembler, bumpers, review_workflow


def test_choir_keeps_the_refrain_after_long_announcements(monkeypatch):
    monkeypatch.setattr(config, "BROADCAST_THEME_PATH", "")
    sources = bumpers.theme_sources()
    assert sources == (Path(config.INTRO_PATH), Path(config.OUTRO_PATH))
    rate = bumpers.RATE
    intro, outro = bumpers._theme_beds(sources, 38.5, 17.3)
    extended, same_outro = bumpers._theme_beds(sources, 46, 17.3)
    assert len(intro) == round(64.24 * rate)
    assert len(outro) / rate == pytest.approx(45.275, abs=1 / rate)
    assert len(extended) - len(intro) == round(8.22 * rate)
    # Leveling can differ after repeating the horns. The choir stays intact.
    tail = intro[-20 * rate:]
    longer_tail = extended[-20 * rate:]
    np.testing.assert_allclose(tail / tail.max(), longer_tail / longer_tail.max(), atol=1e-7)
    np.testing.assert_array_equal(outro, same_outro)


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="narration needs ffmpeg")
def test_theme_change_preserves_saved_choir_mix(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "STATE_DIR", str(tmp_path))
    monkeypatch.setattr(config, "BROADCAST_THEME_PATH", "")
    choir = bumpers.prepare_bumpers()
    intro, outro = bumpers.bumper_paths(choir)
    monkeypatch.setattr(config, "BROADCAST_THEME_PATH", str(Path(config.ASSETS_DIR, "st-lukes-theme.webm")))
    brass = bumpers.prepare_bumpers()
    assert brass["mix"] != choir["mix"]
    assert sf.info(bumpers.bumper_paths(brass)[0]).duration == pytest.approx(55.46)
    assert bumpers.bumper_paths(choir) == (intro, outro)
    assert sf.info(intro).duration == pytest.approx(64.24)
    assert sf.info(outro).duration == pytest.approx(45.275, abs=1 / bumpers.RATE)
    assert bumpers.bumper_paths() == (config.INTRO_PATH, config.OUTRO_PATH)


@pytest.mark.parametrize("teaser_seconds", [6, 23])
def test_teaser_lowers_only_the_music_under_the_clip(tmp_path, monkeypatch, teaser_seconds):
    rate = 1000
    intro = np.full(40 * rate, 0.2)
    teaser = np.full(teaser_seconds * rate, 0.1)
    monkeypatch.setattr(assembler, "_load_as_mono", lambda *_args, **_kwargs: (intro, rate))
    preview = tmp_path / "teaser_preview.wav"
    assembler.mix_teaser_into_intro("intro.mp3", teaser, rate, preview)
    mixed, _ = sf.read(preview)

    start = round(config.TEASER_WINDOW_START * rate)
    end = round(config.TEASER_WINDOW_END * rate)
    center = start + len(teaser) // 2
    assert len(mixed) == len(intro)
    assert mixed[start - 1] == pytest.approx(0.2, abs=1e-4)
    assert mixed[start] == pytest.approx(0.2, abs=1e-4)
    assert mixed[center] == pytest.approx(0.2 * 10 ** (-6 / 20) + 0.1, abs=1e-4)
    assert mixed[min(start + len(teaser) + rate // 2, end)] == pytest.approx(0.2, abs=1e-4)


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
