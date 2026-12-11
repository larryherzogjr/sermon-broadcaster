"""
Module 7: Audio Assembler
Mixes the teaser clip into the intro bumper and concatenates
intro + sermon + outro into the final broadcast file.
"""
import os
import logging
import subprocess

import numpy as np
import soundfile as sf

import config

logger = logging.getLogger(__name__)

# Teaser window — read from config
TEASER_WINDOW_START = config.TEASER_WINDOW_START
TEASER_WINDOW_END = config.TEASER_WINDOW_END
TEASER_WINDOW_DURATION = TEASER_WINDOW_END - TEASER_WINDOW_START

# Extra attenuation on intros that already have a lower teaser bed.
TEASER_MUSIC_GAIN = 10 ** (-3 / 20)
TEASER_MUSIC_FADE_SECONDS = 0.25


def _load_as_mono(filepath: str, target_sr: int = 44100) -> tuple:
    """Load an audio file as mono at the target sample rate."""
    cmd = [
        "ffmpeg", "-v", "error", "-i", filepath, "-ar", str(target_sr),
        "-ac", "1", "-f", "s16le", "-",
    ]
    result = subprocess.run(cmd, capture_output=True)
    if result.returncode:
        raise RuntimeError(f"Failed to convert {filepath}: {result.stderr.decode(errors='replace')}")
    return np.frombuffer(result.stdout, dtype="<i2").astype("float64") / 32768, target_sr


def mix_teaser_into_intro(intro_path: str, teaser_audio: np.ndarray,
                          teaser_sr: int, output_path: str) -> str:
    """
    Mix a teaser clip into the intro bumper at the teaser window.

    The intro music is ducked (lowered) during the window and the
    teaser is overlaid on top.

    Args:
        intro_path: Path to the intro MP3/WAV
        teaser_audio: Numpy array of the teaser audio (mono)
        teaser_sr: Sample rate of the teaser audio
        output_path: Path to write the mixed intro

    Returns:
        Path to the mixed intro WAV
    """
    # Load intro as mono at the teaser's sample rate
    intro_data, sr = _load_as_mono(intro_path, target_sr=teaser_sr)

    # Calculate sample positions for the teaser window
    window_start_sample = int(TEASER_WINDOW_START * sr)
    window_end_sample = int(TEASER_WINDOW_END * sr)
    window_length = window_end_sample - window_start_sample

    # Trim or pad teaser to fit the window
    if len(teaser_audio) > window_length:
        # Trim teaser to fit, with fade-out at the end
        teaser_clip = teaser_audio[:window_length].copy()
        fade_samples = int(0.3 * sr)
        if fade_samples < len(teaser_clip):
            fade_out = np.linspace(1.0, 0.0, fade_samples)
            teaser_clip[-fade_samples:] *= fade_out
    elif len(teaser_audio) < window_length:
        # Place teaser at the START of the window, pad silence after
        pad_after = window_length - len(teaser_audio)
        teaser_clip = np.concatenate([
            teaser_audio,
            np.zeros(pad_after),
        ])
    else:
        teaser_clip = teaser_audio.copy()

    # Add fade-in to teaser
    fade_in_samples = int(0.2 * sr)
    if fade_in_samples < len(teaser_clip):
        fade_in = np.linspace(0.0, 1.0, fade_in_samples)
        teaser_clip[:fade_in_samples] *= fade_in

    intro_mixed = intro_data.copy()
    music = intro_mixed[window_start_sample:window_end_sample]
    teaser_frames = min(len(teaser_audio), len(music))
    if teaser_frames:
        # Release after short clips, or just inside the window for full clips.
        # Narration outside the teaser window retains its original level.
        fade = min(round(TEASER_MUSIC_FADE_SECONDS * sr), teaser_frames // 2)
        release_end = min(teaser_frames + fade, len(music))
        release_start = release_end - fade
        music[:fade] *= np.linspace(1.0, TEASER_MUSIC_GAIN, fade, endpoint=False)
        music[fade:release_start] *= TEASER_MUSIC_GAIN
        music[release_start:release_end] *= np.linspace(
            TEASER_MUSIC_GAIN, 1.0, fade, endpoint=False
        )
    music += teaser_clip[:len(music)]

    # Clip to prevent distortion
    intro_mixed = np.clip(intro_mixed, -1.0, 1.0)

    sf.write(output_path, intro_mixed, sr, subtype="PCM_16")
    logger.info(f"Mixed teaser into intro: {output_path}")
    return output_path


def assemble_broadcast(intro_path: str, sermon_path: str, outro_path: str,
                       output_path: str, status_callback=None) -> str:
    """
    Concatenate intro + sermon + outro into the final broadcast file.
    
    IMPORTANT: No audio processing (loudnorm, tempo, etc.) is applied here.
    The intro and outro are used exactly as-is. The sermon already has
    loudnorm applied from the fitting stage.

    Args:
        intro_path: Path to the mixed intro (with teaser) WAV
        sermon_path: Path to the fitted sermon MP3/WAV
        outro_path: Path to the outro bumper MP3
        output_path: Path for the final output MP3

    Returns:
        Path to the final broadcast MP3
    """
    if status_callback:
        status_callback("Assembling final broadcast: intro + sermon + outro...")

    work_dir = os.path.dirname(sermon_path)

    # Convert all three pieces to identical WAV format (44100 Hz, mono, PCM16)
    # so ffmpeg concat demuxer can join them cleanly
    pieces = []
    for i, (src, label) in enumerate([
        (intro_path, "intro"),
        (sermon_path, "sermon"),
        (outro_path, "outro"),
    ]):
        dst = os.path.join(work_dir, f"concat_{i}_{label}.wav")
        cmd = [
            "ffmpeg", "-y", "-i", src,
            "-ar", "44100", "-ac", "1", "-acodec", "pcm_s16le",
            dst,
        ]
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(f"Failed to convert {label}: {result.stderr}")

        # Log duration of each piece
        dur_result = subprocess.run(
            ["ffprobe", "-v", "quiet", "-show_entries", "format=duration",
             "-of", "csv=p=0", dst],
            capture_output=True, text=True,
        )
        if dur_result.returncode == 0:
            dur = float(dur_result.stdout.strip())
            logger.info(f"[ASSEMBLE] {label}: {dur:.1f}s")

        pieces.append(dst)

    # Create concat list
    list_path = os.path.join(work_dir, "concat_list.txt")
    with open(list_path, "w") as f:
        for p in pieces:
            f.write(f"file '{os.path.abspath(p)}'\n")

    # Concatenate and encode to MP3 — NO audio filters
    cmd = [
        "ffmpeg", "-y",
        "-f", "concat", "-safe", "0",
        "-i", list_path,
        "-acodec", "libmp3lame",
        "-b:a", config.OUTPUT_BITRATE,
        "-ar", str(config.OUTPUT_SAMPLE_RATE),
        "-ac", "1",
        output_path,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"Broadcast assembly failed: {result.stderr}")

    # Clean up temp files
    for f_path in pieces + [list_path]:
        try:
            os.remove(f_path)
        except OSError:
            pass

    # Log final duration
    dur_result = subprocess.run(
        ["ffprobe", "-v", "quiet", "-show_entries", "format=duration",
         "-of", "csv=p=0", output_path],
        capture_output=True, text=True,
    )
    if dur_result.returncode == 0:
        total = float(dur_result.stdout.strip())
        logger.info(f"[ASSEMBLE] Final broadcast: {total:.1f}s ({total/60:.1f} min)")
        if status_callback:
            status_callback(f"Broadcast assembled: {total/60:.0f}m {total%60:.0f}s total")

    return output_path


def _probe_duration(path: str, label: str) -> float:
    if not os.path.isfile(path):
        raise RuntimeError(f"Required {label} bumper is missing: {path}")
    try:
        result = subprocess.run(
            ["ffprobe", "-v", "quiet", "-show_entries", "format=duration",
             "-of", "csv=p=0", path],
            capture_output=True,
            text=True,
        )
    except FileNotFoundError as exc:
        raise RuntimeError(
            "ffprobe is not installed or is not available on PATH"
        ) from exc
    if result.returncode != 0:
        detail = result.stderr.strip()[-300:] or "unknown ffprobe error"
        raise RuntimeError(f"Could not inspect {label} bumper: {detail}")
    try:
        duration = float(result.stdout.strip())
    except ValueError as exc:
        raise RuntimeError(f"ffprobe returned an invalid duration for {label}") from exc
    if not np.isfinite(duration) or duration <= 0:
        raise RuntimeError(f"The {label} bumper has an invalid duration")
    return duration


def get_bumper_durations(intro_path: str = None, outro_path: str = None) -> dict:
    """Return validated intro/outro durations, failing early on missing assets."""
    intro_path = intro_path or config.INTRO_PATH
    outro_path = outro_path or config.OUTRO_PATH
    return {
        "intro": _probe_duration(intro_path, "intro"),
        "outro": _probe_duration(outro_path, "outro"),
    }
