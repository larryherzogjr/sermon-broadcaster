# Sermon Broadcaster

A Flask web app that converts church service videos into broadcast-ready radio audio. Automatically identifies the sermon within a full service, fits it to a target broadcast duration, and optionally wraps it with intro and outro bumpers (with either an AI-selected dynamic teaser or a pre-mixed stock teaser).

Built for [Grace Free Lutheran Church](https://gracefree.com/) to streamline weekly sermon preparation for local radio broadcast.

## Features

- **Two input methods:** YouTube URL or direct video/audio file upload (5 GB by default)
- **Human review editor** with a waveform, clickable transcript, and exact sermon/teaser markers
- **Manual sermon extraction** from a YouTube link or uploaded video/audio, with
  draggable crop markers, waveform zoom, repeatable cut-and-join editing, last-cut undo, precise time entry,
  scrubbing, and variable-speed playback
- **Two-stage workflow:** analyze once, review selections, then render without downloading or transcribing again
- **Job cleanup:** abandon active work or delete completed/failed jobs from history,
  including their review audio, temporary files, outputs, and local feedback records
- **Hymn-based sermon detection** using local audio classification
  - Selects between the final two substantial sung hymns
  - Ignores musical responses shorter than 90 seconds and instrumental-only music
  - Joins brief gaps between hymn verses
  - Starts just before nearby speech after the hymn, clearing the final chord
  - Ends after the closing prayer's “Amen” before the hymn announcement when detected;
    otherwise ends just before the final hymn's music
  - Keeps the suggested range independent of broadcast length until human review
- **Duration fitting** to any target length:
  - Trims long pauses (configurable threshold)
  - Expands short pauses if sermon needs to be longer
  - Tempo adjustment (up to 30% faster or 30% slower) without pitch change
- **Two bumper variants** (selectable independently or together):
  - **Dynamic teaser:** Claude selects a compelling 12-22 second clip from the sermon, extracted and mixed into the intro
  - **Stock teaser:** Pre-mixed evergreen intro file used as-is
  - Stock mode uses the legacy recordings and is enabled only when `assets/intro_stock.mp3` is installed
- **Selectable transcription:** OpenAI Whisper API, a local HTTP service, or faster-whisper
- **Production deployment** with single-worker Gunicorn and systemd

## Architecture

```
┌─────────────┐
│  Flask App  │  app.py — UI, file uploads, job tracking
└──────┬──────┘
       │
┌──────▼──────────┐
│ Review Workflow │  pipeline/review_workflow.py — analysis, review, render
└──────┬──────────┘
       │
       ├─ downloader.py        (YouTube via yt-dlp, or local file conversion)
       ├─ transcription.py     (OpenAI, local HTTP, or faster-whisper)
       ├─ music_detector.py    (local YAMNet music/singing classification)
       ├─ boundary_detector.py (final two hymns + closing Amen)
       ├─ audio_processor.py   (silence detection, trim/expand, tempo)
       ├─ teaser_selector.py   (Claude API + verbatim text matching)
       └─ assembler.py         (intro + sermon + outro concatenation)
```

## Review Workflow

1. **Analyze** — download/convert, transcribe, build the waveform, and locate hymns and suggest the sermon and teaser markers
2. **Review** — confirm sermon start/end and teaser start/end in the browser. **Download sermon transcript (.txt)** saves the current sermon selection as readable paragraphs without timecodes, including any cuts already applied.
3. **Preflight** — show the selected duration, available sermon time, warnings, and blockers
4. **Render** — extract the confirmed sermon, fit it conservatively, mix the teaser, and assemble output(s)
5. **Verify** — reject unsafe stretching or a result that cannot meet the required duration

Analysis artifacts are stored under `state/review_jobs/<job_id>/` so a review can be resumed from Job History.
Choose **I’ll select it manually** to bypass automatic sermon-boundary
detection and open the decoded recording at its full range. This mode works for
YouTube links and uploaded video or audio and always produces the complete
intro/sermon/outro broadcast. Inside the editor, enable **Select the teaser
manually** to reveal its markers. Otherwise, only the edited sermon is sent to
Whisper and the teaser selector after the crop and cuts are confirmed. Each cut
is applied immediately to the job's working audio, after which the shortened
waveform can be edited and cut again. **Undo last cut** restores the audio,
transcript, and markers immediately before the most recent cut, including after
reopening the review. Undo is one level deep; applying another cut replaces that
restore point. Finished broadcasts can be played before downloading.

## Setup

### Prerequisites

- Python 3.11+
- ffmpeg/ffprobe with libopus and libmp3lame
- The Python dependencies from `requirements.txt` (including yt-dlp)

### Installation

```bash
git clone https://github.com/larryherzogjr/sermon-broadcaster.git
cd sermon-broadcaster

# Create virtual environment
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# Create .env with API keys and backend configuration
cp .env.example .env
# Edit .env before starting the app.

# Keep the bundled assets/intro.mp3 and assets/outro.mp3 for the default theme.
# Optionally add assets/intro_stock.mp3 for the pre-mixed stock teaser.
```

When both bumper variants are requested, their intro-plus-outro durations must
match so both finished files can satisfy the same broadcast target.

### Broadcast intro and outro

New broadcasts use the original brass and choir recording of “Lift High the Cross”
with Roger’s announcements. The church has permission to use the recording.
Leave `BROADCAST_THEME_PATH` unset for this mix. The app takes the music from
the bundled `assets/intro.mp3` and `assets/outro.mp3` using cues specific to those
recordings. It repeats the opening horn phrase to make room for the preacher
announcement and keeps the choir’s full ending in the outro.

To use a different recording, set `BROADCAST_THEME_PATH` to its file path.
The [piano recording](https://www.youtube.com/watch?v=p20020V0p_U) uses
`assets/lift-high-the-cross-piano.flac` when installed and explicitly selected.
The bundled [brass and organ recording](https://www.youtube.com/watch?v=lovEkx76VvQ)
is `assets/st-lukes-theme.webm`. Kevin Kwan and the Christ & St. Luke’s Festival
Brass performed the Carolyn Hamlin and Richard A. Nichols arrangement, and the
church granted permission for its use.

The bundled welcome, default preacher announcement and closing use the Ordinary
Means Radio essays voice, Roger. Select a preacher when starting a broadcast.
**Add preacher** lets you generate and hear the full line, adjust its pronunciation,
and **Save and select** it for future broadcasts. Set `ELEVENLABS_API_KEY` on the
server to generate new lines. The bundled Pastor Dennis Norby clips and saved
announcements can be used offline. The full mix is timed to the selected
announcement, including the 12–35 second window for the sermon excerpt.

**Use legacy intro/outro** selects the original bumper files. The optional
pre-mixed stock teaser also uses this setting. Reopened reviews retain their
original bumper selection. Keep `state/preachers`, `state/narration`, and
`state/bumper_mixes` with the job database when moving the installation.

### Hymn detector setup

The detector runs locally on CPU using a pinned 16 MB YAMNet model. The first
automatic analysis downloads it into `state/models/yamnet.onnx`. To download
and verify it before starting the service:

```bash
python -m pipeline.music_detector
```

Set `HYMN_MODEL_PATH` to use a different storage location. The service account
must be able to read it (and write its directory when downloading). If the model
is unavailable or fewer than two qualifying hymns are found, the editor opens
with the full recording and an explicit manual-selection warning. No older AI
boundary logic is used. Automatic teaser suggestions are skipped in that case.

See [hymn detection](docs/hymn-detection.md) for the exact rules, model provenance,
and reference recording validation.

### Run locally

```bash
python app.py
# Browse to http://localhost:5003
```

The app performs processing preflight before accepting a job. Missing binaries,
API credentials, or selected bumper files are reported immediately. Runtime
readiness is also available at `GET /api/health`.

### Validation

```bash
pip install -r requirements-dev.txt
make check
```

`make check` compiles the Python sources and runs the pytest suite. The same
command runs in GitHub Actions.

### Production deployment (systemd)

Review `User`, `WorkingDirectory`, and `EnvironmentFile` in
`sermon-broadcaster.service` before installing it; the checked-in values target
the current `/opt/sermon-broadcaster` deployment.

```bash
sudo cp sermon-broadcaster.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable sermon-broadcaster
sudo systemctl start sermon-broadcaster
```

The supplied unit runs one Gunicorn worker with multiple request threads. Keep
it at one worker: processing currently uses in-process background threads and
SQLite job reconciliation. Place an authenticating reverse proxy in front of
the app before exposing it outside a trusted private network.

### Additional nginx access at `https://home.grace/sermon/`

The app serves both `/` and `/sermon/` using Werkzeug's
[application dispatcher](https://werkzeug.palletsprojects.com/en/stable/middleware/dispatcher/).
Navigation, API requests, previews, and downloads follow the path used to open
the app. Keep the existing service bound to `0.0.0.0:5003` for direct LAN access.

Install `deploy/nginx-home.grace.conf` as
`/etc/nginx/snippets/sermon-broadcaster.conf` and add this line **inside the
existing TLS server block** for `home.grace`:

```nginx
include /etc/nginx/snippets/sermon-broadcaster.conf;
```

Deploy the updated `app.py` and all three templates, then restart
`sermon-broadcaster`. Run `sudo nginx -t` before `sudo systemctl reload nginx`.
The proxy preserves `/sermon` in upstream requests; do not add a trailing slash
to `proxy_pass`. `/sermon` redirects to `/sermon/`, preserving query parameters.
The snippet allows 5 GB uploads with 15-minute upload and upstream timeouts.
If `MAX_UPLOAD_GB` is increased, also increase nginx's `client_max_body_size`.

Verify the home page, history, CSS, uploads, review audio seeking, previews, and
downloads through both HTTPS and `http://<vm-ip>:5003/`. Existing nginx routes,
TLS certificates, and the port 5003 listener do not need changes.

`deploy/install-sermon-proxy.sh` installs a prepared staging directory containing
`original/` and `updated/` app files, `original-home.grace`,
`updated-home.grace`, and the nginx snippet. It checks for deployment drift and
active processing jobs, saves a backup, validates nginx, restarts the app, and
checks both access paths. It restores the backup if installation fails. Run it
when no one is submitting or editing jobs, because the app briefly restarts.

### Periodic cleanup (cron)

Install the supplied cron definition:

```bash
sudo cp sermon-broadcaster-cleanup.cron /etc/cron.d/sermon-broadcaster-cleanup
sudo chmod 644 /etc/cron.d/sermon-broadcaster-cleanup
```

It runs daily at 3:00 AM and deletes every Job History entry created more than
14 days ago, regardless of status. The job's database records, uploaded source,
review artifacts, render work directory, outputs, and local feedback are removed
together. Run `venv/bin/python cleanup_jobs.py --days 14 --dry-run` to preview
the affected jobs manually.

## Configuration

All tunable parameters live in `config.py`. Selections have no fixed shortfall cutoff; rendering still enforces pause, tempo, and final-duration limits:

| Setting | Default | Purpose |
|---|---|---|
| `DEFAULT_TARGET_DURATION` | `27:18` | Sermon-only target |
| `DEFAULT_BROADCAST_DURATION` | `29:30` | Full broadcast target (with bumpers) |
| `TEASER_WINDOW_START` | `12.0` | Where teaser sits in the intro (seconds) |
| `TEASER_WINDOW_END` | `35.0` | End of teaser window |
| `MAX_SPEEDUP` | `1.30` | Maximum tempo speedup (30%), after trimming long pauses |
| `MAX_SLOWDOWN` | `0.70` | Maximum tempo slowdown (30%) |
| `PREFERRED_SLOWDOWN` | `0.96` | Reserve half the shortfall for slowdown, up to 4%; fall back to the 30% hard limit if needed |
| `MAX_PAUSE_INSERT_MS` | `500` | Maximum added silence per pause before tempo adjustment |
| `MAX_EXPANDED_PAUSE_MS` | `1500` | Maximum expanded pause length after slowdown; existing longer pauses are left unchanged |
| `MAX_PAUSE_DURATION_MS` | `1500` | Trim pauses longer than this |
| `OUTPUT_BITRATE` | `128k` | Final MP3 bitrate |
| `MAX_UPLOAD_GB` | `5` | Maximum request/upload size |
| `APP_HOST` / `APP_PORT` | `0.0.0.0` / `5003` | Local server bind address |
| `APP_TIMEZONE` | `America/Chicago` | IANA timezone for displayed dates and times (including DST) |

## Output

Files are written to `output/` using the timestamp-based job ID:

- `sermon_<job_id>.mp3` — sermon only (no bumpers)
- `sermon_<job_id>_dynamic.mp3` — with intro (AI teaser) + outro
- `sermon_<job_id>_stock.mp3` — with intro (stock teaser) + outro

## Built With

- [Flask](https://flask.palletsprojects.com/) — web framework
- [Anthropic Claude API](https://docs.anthropic.com/) — teaser selection & feedback
- [OpenAI Whisper API](https://platform.openai.com/docs/guides/speech-to-text) — transcription
- [yt-dlp](https://github.com/yt-dlp/yt-dlp) — YouTube extraction
- [ffmpeg](https://ffmpeg.org/) — audio processing
- [soundfile](https://python-soundfile.readthedocs.io/) / [numpy](https://numpy.org/) — sample-accurate manipulation

## License

Personal/ministry project. Use at your own discretion.

### Portal presentation

Ship the complete `templates/` and `static/` trees together, including both
`grace/` directories. The historic proxy installer lists only the files for
initial nginx setup and is not an application updater. Shared shell updates
come from the sibling `grace-free-ui` repository's `sync.py`. No shared server
or frontend build is required.
