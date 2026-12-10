import os
from dotenv import load_dotenv

load_dotenv()

# Claude API
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")

# Claude is used for teaser selection and feedback, not sermon boundaries.
CLAUDE_MODEL_TEASER = os.getenv("CLAUDE_MODEL_TEASER", "claude-opus-4-8")

# Legacy transcription toggle (superseded by TRANSCRIBE_BACKEND below).
# "local" = faster-whisper on CPU, "cloud" = OpenAI Whisper API.
TRANSCRIBER = os.getenv("TRANSCRIBER", "cloud")

# Transcription backend selector. Supersedes TRANSCRIBER.
#   "openai"         -> OpenAI Whisper API           (default / fallback)
#   "local"          -> headless M1 mini mlx-whisper HTTP service
#   "faster-whisper" -> legacy on-CPU faster-whisper
# Back-compat: if TRANSCRIBE_BACKEND is unset we derive it from TRANSCRIBER
# (cloud -> openai, local -> faster-whisper) so existing .env files keep working.
_legacy_transcriber = (TRANSCRIBER or "").strip().lower()
_default_backend = "faster-whisper" if _legacy_transcriber == "local" else "openai"
TRANSCRIBE_BACKEND = os.getenv("TRANSCRIBE_BACKEND", _default_backend).strip().lower()

# Local M1 mini Whisper service (only used when TRANSCRIBE_BACKEND=local).
# Use the pfSense-reserved static IP, NOT whisper-mini.local (mDNS won't resolve
# from the Linux VM). Base URL only — "/transcribe" and "/health" are appended.
WHISPER_LOCAL_URL = os.getenv("WHISPER_LOCAL_URL", "")
# ~75-min sermon is a 5-8 min synchronous call, so allow a generous timeout.
WHISPER_LOCAL_TIMEOUT = int(os.getenv("WHISPER_LOCAL_TIMEOUT", "600"))
# Optional: if set, the local backend dumps the raw mini JSON response here for
# debugging (off by default). One file per audio basename. Never affects output.
WHISPER_LOCAL_DEBUG_DIR = os.getenv("WHISPER_LOCAL_DEBUG_DIR", "")

# faster-whisper settings (only used when TRANSCRIBE_BACKEND=faster-whisper)
WHISPER_MODEL_SIZE = os.getenv("WHISPER_MODEL_SIZE", "medium")
WHISPER_DEVICE = os.getenv("WHISPER_DEVICE", "cpu")
WHISPER_COMPUTE_TYPE = os.getenv("WHISPER_COMPUTE_TYPE", "int8")

# OpenAI API (only used when TRANSCRIBE_BACKEND=openai)
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_TRANSCRIPTION_TIMEOUT = int(os.getenv("OPENAI_TRANSCRIPTION_TIMEOUT", "900"))

# ── YouTube download (yt-dlp) ─────────────────────────────────────────
# Optional path to a Netscape-format cookies.txt exported from a logged-in
# browser. This is the single most effective fix for YouTube's server-side
# "Sign in to confirm you're not a bot" block. Empty = run without cookies.
YTDLP_COOKIES_FILE = os.getenv("YTDLP_COOKIES_FILE", "")
# Comma-separated yt-dlp player clients to try, in order. Rotating clients is
# the primary workaround for bot-detection — "tv"/mobile clients are often
# reachable when the "web" client is blocked. Empty = yt-dlp defaults.
YTDLP_PLAYER_CLIENTS = os.getenv("YTDLP_PLAYER_CLIENTS", "tv,web_safari,ios,android,web")
# How many times to attempt the download when the error looks transient
# (throttling, 429, network blips). Non-retryable errors (private/removed/
# members-only) fail immediately regardless of this.
YTDLP_MAX_ATTEMPTS = int(os.getenv("YTDLP_MAX_ATTEMPTS", "3"))

# Audio defaults
DEFAULT_TARGET_DURATION = os.getenv("DEFAULT_TARGET_DURATION", "27:18")
DEFAULT_BROADCAST_DURATION = os.getenv("DEFAULT_BROADCAST_DURATION", "29:30")
OUTPUT_FORMAT = "mp3"
OUTPUT_BITRATE = "128k"
OUTPUT_SAMPLE_RATE = 44100

# Web server. The app is intended for a trusted private network unless an
# authenticating reverse proxy is placed in front of it.
APP_HOST = os.getenv("APP_HOST", "0.0.0.0")
APP_PORT = int(os.getenv("APP_PORT", "5003"))
MAX_UPLOAD_GB = int(os.getenv("MAX_UPLOAD_GB", "5"))
# IANA timezone used for every user-facing wall-clock timestamp. IANA zones
# include historical and daylight-saving rules; fixed offsets do not.
APP_TIMEZONE = os.getenv("APP_TIMEZONE", "America/Chicago")

# Bumper paths
ASSETS_DIR = os.path.join(os.path.dirname(__file__), "assets")
INTRO_PATH = os.path.join(ASSETS_DIR, "intro.mp3")
OUTRO_PATH = os.path.join(ASSETS_DIR, "outro.mp3")

# Teaser window in the intro (seconds)
TEASER_WINDOW_START = 12.0
TEASER_WINDOW_END = 35.0

# Silence manipulation thresholds
MAX_PAUSE_DURATION_MS = 1500      # Trim pauses longer than this (ms)
TARGET_PAUSE_DURATION_MS = 800    # Trim them down to this (ms)
MIN_PAUSE_FOR_INSERT_MS = 300     # Minimum existing pause to expand when adding time
MAX_PAUSE_INSERT_MS = 500         # Maximum added silence per existing pause
MAX_EXPANDED_PAUSE_MS = 1500      # Maximum resulting expanded pause, after slowdown
PREFERRED_SLOWDOWN = 0.96         # Aim for at most 4% slowdown before adding pauses

# Tempo adjustment limits
MAX_SPEEDUP = 1.30   # Allow up to 30% speedup after trimming long pauses
MAX_SLOWDOWN = 0.70  # Allow up to 30% slowdown when needed

# Paths
WORK_DIR = os.path.join(os.path.dirname(__file__), "work")
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "output")
UPLOAD_DIR = os.path.join(os.path.dirname(__file__), "uploads")
STATE_DIR = os.path.join(os.path.dirname(__file__), "state")
DB_PATH = os.path.join(STATE_DIR, "jobs.db")
# Persisted source audio, transcripts, waveform summaries, and previews for the
# human review step. These are intentionally separate from WORK_DIR, whose
# contents are disposable render intermediates.
REVIEW_DIR = os.path.join(STATE_DIR, "review_jobs")

# Hymn-based sermon detection. Short sung responses never count as hymns.
HYMN_MIN_DURATION_SECONDS = 90.0
HYMN_MAX_GAP_SECONDS = 5.0  # Bridge short breaks between verses.
HYMN_SPEECH_SEARCH_SECONDS = 15.0  # Clear the final chord before nearby speech.
HYMN_SPEECH_LEAD_SECONDS = 0.3  # Keep a small lead-in before the first spoken word.
HYMN_END_SEARCH_SECONDS = 120.0  # Look for the closing Amen near the final hymn.
HYMN_MODEL_PATH = os.getenv(
    "HYMN_MODEL_PATH", os.path.join(STATE_DIR, "models", "yamnet.onnx")
)

# Rendering enforces pause, tempo, and final-duration limits; preflight does
# not impose a fixed cutoff on how short a sermon selection may be.
FINAL_DURATION_TOLERANCE_SECONDS = 2.0

# Feedback / GitHub issue submission
GITHUB_REPO = os.getenv("GITHUB_REPO", "larryherzogjr/sermon-broadcaster")
GITHUB_TOKEN = os.getenv("GITHUB_TOKEN", "")
FEEDBACK_SOFT_CAP = 5
FEEDBACK_HARD_CAP = 8
CLAUDE_MODEL_FEEDBACK = os.getenv("CLAUDE_MODEL_FEEDBACK", "claude-opus-4-8")

os.makedirs(WORK_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(STATE_DIR, exist_ok=True)
os.makedirs(REVIEW_DIR, exist_ok=True)

# Lift High the Cross, performed by Christ & St. Luke’s organ and festival brass.
BROADCAST_THEME_PATH = os.getenv("BROADCAST_THEME_PATH", os.path.join(ASSETS_DIR, "st-lukes-theme.webm"))
ELEVENLABS_API_KEY = os.getenv("ELEVENLABS_API_KEY", "")
