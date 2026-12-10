"""Roger's reusable narration and the Lift High the Cross broadcast bumpers."""
import filecmp
import hashlib
import io
import json
import os
import re
import subprocess
import tempfile
import threading
from pathlib import Path

import numpy as np
import requests
import soundfile as sf

import config

DEFAULT_PREACHER = "Pastor Dennis Norby"
WELCOME = ("Welcome to Lift High the Cross, from Grace Free Lutheran Church "
           "in Valley City, North Dakota.")
CLOSING = ("Thank you for joining us for Lift High the Cross. To hear more sermons, "
           "or to plan a visit to Grace Free Lutheran Church, find us online at "
           "gracefree dot com. The peace of Christ be with you.")
VOICE = "CwhRBWXzGAHq8TQ4Fs17"  # Ordinary Means Radio essays: Roger
MODEL = "eleven_v4"
VOICE_RATE = 24000
RATE = 44100
# Absolute cues on the published St. Luke’s master, including its opening silence.
FIRST_REFRAIN = 40.63
FINAL_REFRAIN = 186.20
FINAL_REFRAIN_END = 210.55
NARRATOR_ENTRY = 4.95
_lock = threading.RLock()


def introduction(spoken_name):
    return f"Today’s sermon is from {spoken_name}."


def _key(*parts):
    return hashlib.sha256(json.dumps(parts, ensure_ascii=False).encode()).hexdigest()


def _name(value):
    if not isinstance(value, str) or not 1 <= len(value.strip()) <= 100:
        raise ValueError("Enter a preacher name of 1 to 100 characters.")
    return " ".join(value.split())


def _speech_key(text):
    return _key(VOICE, MODEL, text)


def _speech_file(text):
    filename = _speech_key(text) + ".wav"
    bundled = Path(config.ASSETS_DIR, "roger", filename)
    if bundled.is_file():
        return bundled
    return Path(config.STATE_DIR, "narration", filename)


def generate_speech(text):
    """Cache only complete, decoded narration. The app uses a single worker."""
    path = _speech_file(text)
    with _lock:
        if path.is_file():
            return path
        if not config.ELEVENLABS_API_KEY:
            raise RuntimeError("Set ELEVENLABS_API_KEY to generate new narration.")
        try:
            response = requests.post(
                f"https://api.elevenlabs.io/v1/text-to-speech/{VOICE}",
                params={"output_format": "wav_24000"},
                headers={"xi-api-key": config.ELEVENLABS_API_KEY, "Accept": "audio/wav"},
                json={"text": text, "model_id": MODEL, "language_code": "en",
                      "voice_settings": {"stability": 0.5, "similarity_boost": 0.75}},
                timeout=(10, 165), allow_redirects=False,
            )
            response.raise_for_status()
        except requests.RequestException as exc:
            raise RuntimeError(f"ElevenLabs could not generate the narration: {exc}") from exc
        audio, rate = sf.read(io.BytesIO(response.content), dtype="float32")
        if rate != VOICE_RATE or audio.ndim != 1 or not len(audio) or not np.any(audio) or not np.isfinite(audio).all():
            raise RuntimeError("ElevenLabs returned an unusable narration clip.")
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temp:
            temp.write(response.content)
        os.replace(temp.name, path)
        return path


def _speaker(name, spoken_name):
    return {"name": name, "spoken_name": spoken_name,
            "id": _key(name.casefold(), spoken_name), "clip": _speech_key(introduction(spoken_name))}


def speakers():
    entries = {DEFAULT_PREACHER.casefold(): _speaker(DEFAULT_PREACHER, DEFAULT_PREACHER)}
    for path in Path(config.STATE_DIR, "preachers").glob("*.json"):
        entry = json.loads(path.read_text())
        entries[entry["name"].casefold()] = entry
    default = entries.pop(DEFAULT_PREACHER.casefold())
    return [default, *sorted(entries.values(), key=lambda s: s["name"].casefold())]


def preview_speaker(name, spoken_name=None):
    name = _name(name)
    spoken_name = _name(spoken_name or name)
    generate_speech(introduction(spoken_name))
    return _speaker(name, spoken_name)


def save_speaker(name, spoken_name=None):
    name = _name(name)
    spoken_name = _name(spoken_name or name)
    if not _speech_file(introduction(spoken_name)).is_file():
        raise ValueError("Generate the announcement before saving the preacher.")
    entry = _speaker(name, spoken_name)
    directory = Path(config.STATE_DIR, "preachers")
    directory.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=directory, delete=False) as temp:
        json.dump(entry, temp)
    os.replace(temp.name, directory / (_key(name.casefold()) + ".json"))
    return entry


def preview_file(clip_id):
    if re.fullmatch(r"[0-9a-f]{64}", clip_id):
        for directory in (Path(config.ASSETS_DIR, "roger"), Path(config.STATE_DIR, "narration")):
            path = directory / (clip_id + ".wav")
            if path.is_file():
                return path


def _decode(path):
    result = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-vn", "-ac", "1", "-ar",
         str(RATE), "-f", "f32le", "-"], capture_output=True,
    )
    if result.returncode or not result.stdout:
        raise RuntimeError(f"Could not decode bumper audio from {Path(path).name}.")
    return np.frombuffer(result.stdout, dtype="<f4")


def _leveled(audio, target, ceiling):
    peak = float(np.max(np.abs(audio)))
    active = audio[np.abs(audio) > peak * 0.035]
    if not len(active):
        raise ValueError("The recording contains no audible signal.")
    rms = np.sqrt(np.mean(active ** 2))
    return audio * min(target / rms, ceiling / peak)


def _mix(music, length, lines, use_end=False):
    frames = round(length * RATE)
    if len(music) < frames:
        raise ValueError(f"The theme recording needs at least {length:.1f} seconds of music.")
    bed = music[-frames:].copy() if use_end else music[:frames].copy()
    t = np.arange(frames) / RATE
    # Give the title phrase the foreground, then ride the bed under Roger.
    speech_start, speech = lines[0]
    speech_end = speech_start + len(speech) / RATE
    times = [0, 0.06, speech_start - 0.4, speech_start, speech_end]
    gains = [0, 1, 1, 0.19, 0.19]
    if use_end:
        times.extend([speech_end + 0.65, length - 0.8, length])
        gains.extend([1, 1, 0])
    else:
        teaser = config.TEASER_WINDOW_START
        times.extend([min(speech_end + 0.4, teaser - 0.2), teaser - 0.2,
                      teaser, length - 0.5, length])
        gains.extend([0.8, 0.8, 0.19, 0.19, 0])
    envelope = np.interp(t, times, gains)
    bed *= envelope
    for start, audio in lines:
        offset = round(start * RATE)
        bed[offset:offset + len(audio)] += audio
    return bed


def prepare_bumpers(preacher_id=None):
    """Publish an immutable pair so reopened jobs retain the same mix and timing."""
    roster = speakers()
    speaker = next((s for s in roster if s["id"] == preacher_id), None) if preacher_id else roster[0]
    if speaker is None:
        raise ValueError("Select a saved preacher.")
    theme = Path(config.BROADCAST_THEME_PATH)
    if not theme.is_file():
        raise RuntimeError("Install the St. Luke’s brass-and-organ theme or select Use legacy intro/outro.")
    stat = theme.stat()
    texts = (WELCOME, introduction(speaker["spoken_name"]), CLOSING)
    mix_id = _key("refrain-mix-v2", str(theme), stat.st_size, stat.st_mtime_ns, VOICE, MODEL, texts,
                  config.TEASER_WINDOW_START, config.TEASER_WINDOW_END)
    destination = Path(config.STATE_DIR, "bumper_mixes", mix_id)
    with _lock:
        if not destination.is_dir():
            welcome, preacher, closing = [
                _leveled(_decode(generate_speech(text)), 0.15, 0.82)
                for text in texts
            ]
            if NARRATOR_ENTRY + len(welcome) / RATE > config.TEASER_WINDOW_START - 0.2:
                raise ValueError("The welcome narration runs into the teaser window.")
            music = _leveled(_decode(theme), 0.15, 0.72)
            master = Path(config.ASSETS_DIR, "st-lukes-theme.webm")
            if master.is_file() and filecmp.cmp(theme, master, shallow=False):
                intro_music = music[round(FIRST_REFRAIN * RATE):]
                outro_music = music[round(FINAL_REFRAIN * RATE):round(FINAL_REFRAIN_END * RATE)]
                outro_length = FINAL_REFRAIN_END - FINAL_REFRAIN
            else:
                # Custom edits have their own cue points; honor their supplied start/end.
                audible = np.flatnonzero(np.abs(music) > 0.002)
                intro_music = outro_music = music[audible[0]:audible[-1] + 1]
                outro_length = NARRATOR_ENTRY + len(closing) / RATE + 4
            lead = config.TEASER_WINDOW_END + 0.35
            intro = _mix(intro_music, lead + len(preacher) / RATE + 0.75,
                         [(NARRATOR_ENTRY, welcome), (lead, preacher)])
            outro = _mix(outro_music, outro_length, [(NARRATOR_ENTRY, closing)], use_end=True)
            destination.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=destination.parent) as stage:
                pair = Path(stage, "pair")
                pair.mkdir()
                sf.write(pair / "intro.wav", intro, RATE)
                sf.write(pair / "outro.wav", outro, RATE)
                pair.rename(destination)
    return {"mix": mix_id, "preacher": speaker["name"]}


def bumper_paths(profile=None):
    if not profile:
        return config.INTRO_PATH, config.OUTRO_PATH
    directory = Path(config.STATE_DIR, "bumper_mixes", profile["mix"])
    return str(directory / "intro.wav"), str(directory / "outro.wav")
