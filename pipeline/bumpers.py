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
INTRO_TURNAROUND_END = 66.62
FINAL_REFRAIN = 186.13
# Match the held C chord at the end of the refrain to the same chord in the
# final cadence. Keep the players’ release and the room decay after it.
REFRAIN_HELD_CHORD = 209.30
FINAL_HELD_CHORD = 220.20
ROOM_TAIL_END = 226.50
# Cues on the piano recording after trimming the lead-in from the source WAV.
PIANO_SECOND_REFRAIN = 33.14
PIANO_FINAL_REFRAIN = 66.21
REFRAIN_JOIN_SECONDS = 0.06
MUSIC_UNDER_VOICE = 0.39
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


def _crossfade(first, second, seconds):
    overlap = round(seconds * RATE)
    blend = np.linspace(0, 1, overlap, dtype=np.float32)
    return np.concatenate((first[:-overlap],
                           first[-overlap:] * (1 - blend) + second[:overlap] * blend,
                           second[overlap:]))


def _join_refrains(opening, outro, announcement_end):
    intro = _crossfade(opening, outro, REFRAIN_JOIN_SECONDS)
    while len(intro) / RATE < announcement_end + 12:
        # Make room for unusually long names with another complete statement.
        intro = _crossfade(opening, intro, REFRAIN_JOIN_SECONDS)
    return intro, outro


def _piano_beds(music, announcement_end):
    # Join at the matching refrain during the teaser and keep the piano's ending.
    opening_end = round((PIANO_SECOND_REFRAIN + REFRAIN_JOIN_SECONDS) * RATE)
    final_refrain = round(PIANO_FINAL_REFRAIN * RATE)
    return _join_refrains(music[:opening_end], music[final_refrain:], announcement_end)


def _refrain_beds(music, announcement_end):
    def cue(start, end):
        return music[round(start * RATE):round(end * RATE)]

    outro = _crossfade(cue(FINAL_REFRAIN, REFRAIN_HELD_CHORD + 0.18),
                       cue(FINAL_HELD_CHORD, ROOM_TAIL_END), 0.18)
    # Join on the downbeat during the teaser. The second statement of the
    # refrain carries the preacher into the same complete cadence as the outro.
    opening = cue(FIRST_REFRAIN, INTRO_TURNAROUND_END + REFRAIN_JOIN_SECONDS)
    return _join_refrains(opening, outro, announcement_end)


def _custom_beds(music, announcement_end, blessing_end):
    audible = np.flatnonzero(np.abs(music) > 0.002)
    bed = music[audible[0]:audible[-1] + 1]
    head_frames = round((announcement_end + 0.25) * RATE)
    tail_frames = round(12 * RATE)
    outro_frames = round((blessing_end + 8) * RATE)
    if len(bed) < max(head_frames, outro_frames, tail_frames):
        raise ValueError("The theme recording is too short for the selected announcements.")
    return _crossfade(bed[:head_frames], bed[-tail_frames:], 0.25), bed[-outro_frames:]


def _mix(music, lines):
    bed = music.copy()
    t = np.arange(len(bed)) / RATE
    # Ride the music down before Roger enters, keep it steady through adjacent
    # voices (welcome, teaser, preacher), then ease up for the closing phrase.
    speech_start = lines[0][0]
    last_start, last_line = lines[-1]
    speech_end = last_start + len(last_line) / RATE
    down = np.clip((t - (speech_start - 2.2)) / 2.2, 0, 1)
    up = np.clip((t - speech_end) / 1.8, 0, 1)
    bed *= 1 - (1 - MUSIC_UNDER_VOICE) * (np.cos(np.pi * up) - np.cos(np.pi * down)) / 2
    # Only de-click the edges; the cadence already has its recorded release.
    edge = round(0.04 * RATE)
    bed[:edge] *= np.linspace(0, 1, edge)
    bed[-edge:] *= np.linspace(1, 0, edge)
    for start, audio in lines:
        offset = round(start * RATE)
        bed[offset:offset + len(audio)] += audio
    return bed / max(1.0, float(np.max(np.abs(bed))) / 0.98)


def prepare_bumpers(preacher_id=None):
    """Publish an immutable pair so reopened jobs retain the same mix and timing."""
    roster = speakers()
    speaker = next((s for s in roster if s["id"] == preacher_id), None) if preacher_id else roster[0]
    if speaker is None:
        raise ValueError("Select a saved preacher.")
    theme = Path(config.BROADCAST_THEME_PATH)
    if not theme.is_file():
        raise RuntimeError("Install the configured broadcast theme or select Use legacy intro/outro.")
    stat = theme.stat()
    texts = (WELCOME, introduction(speaker["spoken_name"]), CLOSING)
    mix_id = _key("refrain-mix-v3", str(theme), stat.st_size, stat.st_mtime_ns, VOICE, MODEL, texts,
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
            piano = Path(config.ASSETS_DIR, config.PIANO_THEME_FILENAME)
            master = Path(config.ASSETS_DIR, "st-lukes-theme.webm")
            lead = config.TEASER_WINDOW_END + 0.35
            announcement_end = lead + len(preacher) / RATE
            if piano.is_file() and filecmp.cmp(theme, piano, shallow=False):
                intro_music, outro_music = _piano_beds(music, announcement_end)
            elif master.is_file() and filecmp.cmp(theme, master, shallow=False):
                intro_music, outro_music = _refrain_beds(music, announcement_end)
            else:
                intro_music, outro_music = _custom_beds(
                    music, announcement_end, NARRATOR_ENTRY + len(closing) / RATE
                )
            intro = _mix(intro_music, [(NARRATOR_ENTRY, welcome), (lead, preacher)])
            outro = _mix(outro_music, [(NARRATOR_ENTRY, closing)])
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
