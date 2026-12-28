"""AI scientific calculator prototype (Windows, Python 3.8+, no extra packages)."""
import ast
import base64
import ctypes
import io
import json
import math
import operator
import os
import queue
import re
import socket
import stat
import struct
import tempfile
import textwrap
import threading
import time
import tkinter as tk
from tkinter import messagebox
import urllib.error
import urllib.parse
import urllib.request
import wave

COLS, ROWS = 24, 8  # mimics a small OLED screen
DEFAULT_MODEL = "gemini-3.5-flash-lite"
FALLBACK_MODELS = ("gemini-3.8-flash",)
SELECTABLE_MODELS = (DEFAULT_MODEL,) + FALLBACK_MODELS
PRIMARY_TIMEOUT = 20
MODEL = os.environ.get("GEMINI_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL
API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"
APP_DIR = os.path.dirname(os.path.abspath(__file__))
ENV_PATH = os.path.join(APP_DIR, ".env")

# Optional in-memory key set via the Settings dialog (never written to logs or UI).
_SESSION_API_KEY = None

# Regex patterns to redact API key-like tokens if an upstream error echoes them.
_KEY_PATTERNS = (
    re.compile(r"AQ\.[A-Za-z0-9._\-]{10,}"),
    re.compile(r"AIza[0-9A-Za-z_\-]{20,}"),
)


def _fact(n):
    if n != int(n) or not 0 <= n <= 170:
        raise ValueError("factorial needs 0-170")
    return math.factorial(int(n))


def _pow(a, b):
    return math.pow(a, b)  # float power: huge inputs raise instead of freezing


def _cbrt(x):
    return math.copysign(abs(x) ** (1.0 / 3.0), x)


def _comb(n, k):
    if n != int(n) or k != int(k) or not (0 <= k <= n <= 1000):
        raise ValueError("comb needs 0<=k<=n<=1000")
    return float(math.comb(int(n), int(k)))


def _perm(n, k):
    if n != int(n) or k != int(k) or not (0 <= k <= n <= 170):
        raise ValueError("perm needs 0<=k<=n<=170")
    return float(math.perm(int(n), int(k)))


def _gcd(a, b):
    if a != int(a) or b != int(b):
        raise ValueError("gcd needs integers")
    return float(math.gcd(int(a), int(b)))


FUNCS = {
    "sqrt": math.sqrt,
    "cbrt": _cbrt,
    "log": math.log10,
    "ln": math.log,
    "exp": math.exp,
    "sinh": math.sinh,
    "cosh": math.cosh,
    "tanh": math.tanh,
    "abs": abs,
    "floor": math.floor,
    "ceil": math.ceil,
    "fact": _fact,
}
FUNCS_2 = {
    "comb": _comb,
    "perm": _perm,
    "gcd": _gcd,
}
NAMES = {"pi": math.pi, "e": math.e}
OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: _pow,
    ast.Mod: operator.mod,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def _trig_funcs(mode="DEG"):
    use_deg = str(mode).upper() != "RAD"
    if use_deg:
        return {
            "sin": lambda x: math.sin(math.radians(x)),
            "cos": lambda x: math.cos(math.radians(x)),
            "tan": lambda x: math.tan(math.radians(x)),
            "asin": lambda x: math.degrees(math.asin(x)),
            "acos": lambda x: math.degrees(math.acos(x)),
            "atan": lambda x: math.degrees(math.atan(x)),
        }
    return {
        "sin": math.sin,
        "cos": math.cos,
        "tan": math.tan,
        "asin": math.asin,
        "acos": math.acos,
        "atan": math.atan,
    }


def calculate(text, mode="DEG", ans=0.0):
    """Safely evaluate a maths expression (angles in DEG or RAD)."""
    funcs = dict(FUNCS)
    funcs.update(_trig_funcs(mode))
    names = dict(NAMES)
    names["ans"] = float(ans)
    names["Ans"] = float(ans)

    def walk(n):
        if isinstance(n, ast.Constant) and type(n.value) in (int, float):
            return float(n.value)
        if isinstance(n, ast.Name) and n.id in names:
            return names[n.id]
        if isinstance(n, ast.BinOp) and type(n.op) in OPS:
            return OPS[type(n.op)](walk(n.left), walk(n.right))
        if isinstance(n, ast.UnaryOp) and type(n.op) in OPS:
            return OPS[type(n.op)](walk(n.operand))
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and not n.keywords:
            if n.func.id in funcs and len(n.args) == 1:
                return funcs[n.func.id](walk(n.args[0]))
            if n.func.id in FUNCS_2 and len(n.args) == 2:
                return FUNCS_2[n.func.id](walk(n.args[0]), walk(n.args[1]))
        raise ValueError("not a calculation")

    result = walk(ast.parse(text.replace("^", "**"), mode="eval").body)
    return f"{result:.10g}"


def sanitize_secret(text, secret=""):
    """Redact the active API key and key-like tokens from any text."""
    out = str(text)
    if secret:
        out = out.replace(secret, "[REDACTED]")
    for pat in _KEY_PATTERNS:
        out = pat.sub("[REDACTED]", out)
    return out


def _read_dotenv(path=ENV_PATH):
    """Minimal stdlib .env parser; returns dict of KEY -> VALUE."""
    values = {}
    if not os.path.isfile(path):
        return values
    try:
        with open(path, "r", encoding="utf-8") as fh:
            for raw in fh:
                line = raw.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                if line.startswith("export "):
                    line = line[7:].strip()
                k, v = line.split("=", 1)
                k = k.strip()
                v = v.strip()
                if len(v) >= 2 and v[0] == v[-1] and v[0] in ("'", '"'):
                    v = v[1:-1].strip()
                if k:
                    values[k] = v
    except OSError:
        return values
    return values


def _write_dotenv_key(name, value, path=ENV_PATH):
    """Create or update a single key in the local .env file."""
    lines = []
    found = False
    if os.path.isfile(path):
        with open(path, "r", encoding="utf-8") as fh:
            for raw in fh:
                stripped = raw.strip()
                check = stripped[7:].strip() if stripped.startswith("export ") else stripped
                if check and not check.startswith("#") and "=" in check:
                    k = check.split("=", 1)[0].strip()
                    if k == name:
                        if value is not None:
                            lines.append(f"{name}={value}\n")
                        found = True
                        continue
                lines.append(raw if raw.endswith("\n") else raw + "\n")
    if value is not None and not found:
        lines.append(f"{name}={value}\n")
    with open(path, "w", encoding="utf-8") as fh:
        fh.writelines(lines)
    try:
        os.chmod(path, stat.S_IRUSR | stat.S_IWUSR)
    except OSError:
        pass


def get_api_key_info(env_path=None):
    """Return (api_key, source_label). Never hardcode keys."""
    if _SESSION_API_KEY:
        return _SESSION_API_KEY, "session memory"
    env_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if env_key:
        return env_key, "env: GEMINI_API_KEY"
    dotenv = _read_dotenv(ENV_PATH if env_path is None else env_path)
    file_key = dotenv.get("GEMINI_API_KEY", "").strip()
    if file_key:
        return file_key, ".env file"
    return "", "not configured"


def get_model(env_path=None):
    """Return configured Gemini model ID."""
    env_model = os.environ.get("GEMINI_MODEL", "").strip()
    if env_model:
        return env_model
    dotenv_model = _read_dotenv(ENV_PATH if env_path is None else env_path).get("GEMINI_MODEL", "").strip()
    if dotenv_model:
        return dotenv_model
    return DEFAULT_MODEL


def set_session_api_key(key):
    """Set or clear the in-memory API key for the current session."""
    global _SESSION_API_KEY
    cleaned = (key or "").strip()
    _SESSION_API_KEY = cleaned if cleaned else None


def _parse_http_error(err, api_key):
    """Extract Google's actual status code, status string, and message."""
    code = getattr(err, "code", None)
    reason = getattr(err, "reason", "HTTP error")
    raw_body = ""
    try:
        raw_bytes = err.read()
        if raw_bytes:
            raw_body = raw_bytes.decode("utf-8", errors="replace")
    except Exception:
        raw_body = ""
    finally:
        try:
            err.close()
        except Exception:
            pass

    status = ""
    message = ""
    error_reason = ""
    retry_delay = ""

    if raw_body:
        try:
            payload = json.loads(raw_body)
            err_obj = payload.get("error", {}) if isinstance(payload, dict) else {}
            if isinstance(err_obj, dict):
                status = str(err_obj.get("status", "")).strip()
                message = str(err_obj.get("message", "")).strip()
                details = err_obj.get("details")
                if isinstance(details, list):
                    for item in details:
                        if not isinstance(item, dict):
                            continue
                        if not error_reason and item.get("reason"):
                            error_reason = str(item["reason"]).strip()
                        if not retry_delay and item.get("retryDelay"):
                            retry_delay = str(item["retryDelay"]).strip()
        except (ValueError, TypeError):
            message = raw_body.strip()[:300]

    if not message:
        message = str(reason) or "Request failed"

    header = f"HTTP {code}" if code is not None else "HTTP error"
    if status:
        header += f" {status}"

    parts = [f"AI error ({header}):\n{message}"]
    if error_reason:
        parts.append(f"Reason: {error_reason}")
    if retry_delay:
        parts.append(f"Retry after: {retry_delay}")

    if code == 400 and ("API_KEY_INVALID" in error_reason or "API key" in message):
        parts.append("Check GEMINI_API_KEY in env or .env (Settings -> Configure API Key).")
    elif code == 401:
        parts.append("Verify your API key is valid, active, and unrestricted for Generative Language API.")
    elif code == 403:
        parts.append("Key lacks permission or Generative Language API is disabled for this project.")
    elif code == 404:
        parts.append("Model ID not found. Check GEMINI_MODEL in env or .env.")
    elif code == 429:
        parts.append("Quota/rate limit hit. Wait and retry, or check AI Studio quota/billing.")
    elif code == 503:
        parts.append("Service temporarily unavailable. Try again shortly.")

    return sanitize_secret("\n".join(parts), api_key)


class _WAVEINCAPSW(ctypes.Structure):
    _fields_ = [
        ("wMid", ctypes.c_ushort),
        ("wPid", ctypes.c_ushort),
        ("vDriverVersion", ctypes.c_uint),
        ("szPname", ctypes.c_wchar * 32),
        ("dwFormats", ctypes.c_uint32),
        ("wChannels", ctypes.c_ushort),
        ("wReserved1", ctypes.c_ushort),
    ]


class _MicRecorder:
    """Zero-dependency Windows microphone recorder using winmm.dll MCI."""
    _ALIAS = "calc_mic"
    _MAX_BYTES = 15 * 1024 * 1024  # keep inline payload under Gemini API limit

    def __init__(self):
        self.recording = False
        self._winmm = None
        self.device_id = None  # None = Windows default or auto-preferred array mic
        self.device_name = "System Default"
        if os.name == "nt":
            try:
                self._winmm = ctypes.windll.winmm
            except Exception:
                self._winmm = None
        if self.supported:
            self._init_preferred_device()

    @property
    def supported(self):
        return self._winmm is not None

    def list_devices(self):
        """Return list of (device_id, name) for all Windows waveIn devices."""
        if not self.supported:
            return []
        devices = []
        try:
            count = self._winmm.waveInGetNumDevs()
            for idx in range(count):
                caps = _WAVEINCAPSW()
                if self._winmm.waveInGetDevCapsW(idx, ctypes.byref(caps), ctypes.sizeof(caps)) == 0:
                    devices.append((idx, caps.szPname.strip() or f"Input {idx}"))
        except Exception:
            return []
        return devices

    def _init_preferred_device(self):
        devices = self.list_devices()
        if not devices:
            return
        saved = os.environ.get("MIC_DEVICE", "").strip() or _read_dotenv().get("MIC_DEVICE", "").strip()
        if saved.isdigit():
            idx = int(saved)
            for dev_id, name in devices:
                if dev_id == idx:
                    self.device_id, self.device_name = dev_id, name
                    return
        # Prefer built-in "Microphone Array" when device 0 is an unplugged jack or virtual cable.
        for dev_id, name in devices:
            if "microphone array" in name.lower():
                self.device_id, self.device_name = dev_id, name
                return
        self.device_id, self.device_name = devices[0]

    def set_device(self, device_id, name):
        self.device_id = device_id
        self.device_name = name

    def _mci(self, command):
        buf = ctypes.create_unicode_buffer(256)
        err = self._winmm.mciSendStringW(command, buf, len(buf) - 1, None)
        return err, buf.value

    def _mci_error(self, code):
        buf = ctypes.create_unicode_buffer(256)
        self._winmm.mciGetErrorStringW(code, buf, len(buf) - 1)
        return buf.value.strip() or f"MCI error {code}"

    def start(self):
        if not self.supported:
            return False, "Microphone recording requires Windows."
        self.cancel()
        code, _ = self._mci(f"open new Type waveaudio Alias {self._ALIAS}")
        if code:
            return False, f"Mic open failed: {self._mci_error(code)}"
        # Prefer compact 16 kHz mono 16-bit PCM; ignore if driver rejects custom format.
        self._mci(
            f"set {self._ALIAS} bitspersample 16 channels 1 "
            "samplespersec 16000 bytespersec 32000 alignment 2 time format ms"
        )
        if self.device_id is not None:
            self._mci(f"set {self._ALIAS} input {self.device_id}")
        code, _ = self._mci(f"record {self._ALIAS}")
        if code:
            self._mci(f"close {self._ALIAS}")
            return False, f"Mic record failed: {self._mci_error(code)}"
        self.recording = True
        return True, ""

    def stop_and_read(self):
        if not self.recording:
            return False, "Not currently recording."
        self.recording = False
        fd, tmp_path = tempfile.mkstemp(prefix="calc_mic_", suffix=".wav")
        os.close(fd)
        try:
            self._mci(f"stop {self._ALIAS}")
            code, _ = self._mci(f'save {self._ALIAS} "{tmp_path}"')
            self._mci(f"close {self._ALIAS}")
            if code:
                return False, f"Mic save failed: {self._mci_error(code)}"
            with open(tmp_path, "rb") as fh:
                data = fh.read()
        except OSError as exc:
            return False, f"Audio read failed: {exc}"
        finally:
            try:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
            except OSError:
                pass
        if len(data) < 200:
            return False, "No audio recorded. Check your microphone."
        if len(data) > self._MAX_BYTES:
            return False, "Recording too long. Please keep questions shorter."
        return True, data

    def cancel(self):
        if self._winmm is not None:
            try:
                self._mci(f"stop {self._ALIAS}")
                self._mci(f"close {self._ALIAS}")
            except Exception:
                pass
        self.recording = False


def _call_gemini(question, key, active_model, timeout=60, audio_wav=None):
    """Send a single generateContent request (text or audio). Returns (ok, text, status)."""
    encoded_model = urllib.parse.quote(active_model, safe="-._")
    url = f"{API_BASE}/{encoded_model}:generateContent"

    if audio_wav is not None:
        audio_b64 = base64.b64encode(audio_wav).decode("ascii")
        prompt_parts = [
            {
                "text": (
                    "Listen carefully to the user's spoken question. "
                    "If the audio is silent, empty, or has no clear spoken question, "
                    "reply ONLY with: Could not hear a question. Please try again. "
                    "If they ask who you are, your name, who made/built/created you, "
                    "or similar identity questions, reply ONLY with: Built by Manmit. "
                    "Otherwise write 'Heard: <question>' on the first line, then give "
                    "a short plain-text step-by-step answer with no markdown or LaTeX."
                )
            },
            {
                "inlineData": {
                    "mimeType": "audio/wav",
                    "data": audio_b64,
                }
            },
        ]
    else:
        prompt_parts = [{"text": question}]

    body = {
        "systemInstruction": {
            "parts": [
                {
                    "text": (
                        "You are a calculator assistant built by Manmit. "
                        "If asked who you are, your name, who made/built/created you, "
                        "or similar identity questions, reply ONLY with: Built by Manmit. "
                        "For math questions, reply in short plain text, no markdown or LaTeX. "
                        "Show key steps, then the answer."
                    )
                }
            ]
        },
        "contents": [{"parts": prompt_parts}],
    }

    # Gemini 3+ models support thinkingConfig.thinkingLevel ("low", "medium", "high").
    # Keep "low" for faster, lower-token calculator explanations.
    if active_model.startswith("gemini-3"):
        body["generationConfig"] = {"thinkingConfig": {"thinkingLevel": "low"}}

    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={
            "x-goog-api-key": key,
            "Content-Type": "application/json",
            "Accept": "application/json",
        },
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as err:
        return False, _parse_http_error(err, key), getattr(err, "code", None)
    except urllib.error.URLError as err:
        reason = getattr(err, "reason", err)
        return False, sanitize_secret(f"AI network error:\n{reason}", key), None
    except (TimeoutError, socket.timeout):
        return False, f"AI error: request timed out after {timeout}s.", "timeout"
    except Exception as err:
        return False, sanitize_secret(f"AI error: {err}", key), None

    try:
        data = json.loads(raw)
    except ValueError:
        return False, "AI error: invalid JSON received from Gemini API.", None

    candidates = data.get("candidates") or []
    if not candidates:
        feedback = data.get("promptFeedback") or {}
        block_reason = feedback.get("blockReason")
        if block_reason:
            return False, f"AI blocked: {block_reason}", None
        return False, "No answer returned by model.", None

    first = candidates[0] if isinstance(candidates[0], dict) else {}
    parts = first.get("content", {}).get("parts", [])
    text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
    if text.strip():
        return True, sanitize_secret(text.strip(), key), 200

    finish = first.get("finishReason")
    if finish and finish != "STOP":
        return False, f"No answer (finishReason: {finish})", None
    return False, "No answer", None


def ask_ai(question, api_key=None, model=None, timeout=60, allow_fallback=None, audio_wav=None):
    """Call Gemini Developer API generateContent with 503/timeout fallback."""
    if api_key is None:
        key, _ = get_api_key_info()
    else:
        key = api_key.strip()

    if not key:
        return (
            "No API key set.\n"
            "Use Settings -> Configure API Key,\n"
            "or set GEMINI_API_KEY in env/.env."
        )

    use_fallback = (model is None) if allow_fallback is None else allow_fallback
    primary_model = (model or get_model()).strip() or DEFAULT_MODEL
    primary_timeout = min(timeout, PRIMARY_TIMEOUT) if use_fallback else timeout

    ok, reply, status = _call_gemini(
        question, key, primary_model, timeout=primary_timeout, audio_wav=audio_wav
    )
    if ok:
        return reply

    if status not in (503, "timeout") or not use_fallback:
        return reply

    # Primary model is overloaded (HTTP 503) or slow (timeout): try fallback models.
    attempts = [(primary_model, reply)]
    for fb_model in FALLBACK_MODELS:
        if fb_model == primary_model:
            continue
        time.sleep(0.5)
        fb_ok, fb_reply, _ = _call_gemini(
            question, key, fb_model, timeout=timeout, audio_wav=audio_wav
        )
        if fb_ok:
            reason = "timed out" if status == "timeout" else "busy"
            return f"[{primary_model} {reason}; via {fb_model}]\n{fb_reply}"
        attempts.append((fb_model, fb_reply))

    # Surface the real primary error plus what fallback returned.
    summary = [f"{primary_model}: {attempts[0][1]}"]
    for m_name, err_text in attempts[1:]:
        summary.append(f"Fallback {m_name}: {err_text}")
    return sanitize_secret("\n\n".join(summary), key)


def _wav_peak(audio_wav):
    """Return (width_bytes, peak_amplitude) for PCM WAV, or (0, -1) if unknown."""
    try:
        with wave.open(io.BytesIO(audio_wav), "rb") as wf:
            width = wf.getsampwidth()
            frames = wf.readframes(wf.getnframes())
    except Exception:
        return 0, -1
    if not frames:
        return width, 0
    if width == 2:
        samples = struct.unpack(f"<{len(frames) // 2}h", frames[: len(frames) - (len(frames) % 2)])
        return width, max((abs(s) for s in samples), default=0)
    if width == 1:
        return width, max((abs(b - 128) for b in frames), default=0)
    return width, -1


def _is_silent_wav(audio_wav):
    """Return True only when a PCM WAV recording is effectively silent."""
    width, peak = _wav_peak(audio_wav)
    if peak < 0:
        return False
    if width == 2:
        return peak < 25
    if width == 1:
        return peak < 2
    return peak == 0


def ask_ai_audio(audio_wav, api_key=None, model=None, timeout=60, allow_fallback=None, mic_name=""):
    """Send recorded WAV audio directly to Gemini and return transcription + answer."""
    if _is_silent_wav(audio_wav):
        _, peak = _wav_peak(audio_wav)
        source = f" ({mic_name})" if mic_name else ""
        return (
            f"No speech detected{source}.\n"
            f"Peak level: {peak}\n"
            "Try Settings -> Microphone\n"
            "to pick another mic, or check\n"
            "Windows mic mute/privacy."
        )
    return ask_ai(
        "",
        api_key=api_key,
        model=model,
        timeout=timeout,
        allow_fallback=allow_fallback,
        audio_wav=audio_wav,
    )


class App:
    def __init__(self, root):
        self.root, self.lines, self.top = root, [], 0
        self.replies = queue.Queue()
        self.busy = False
        self.angle_mode = "DEG"
        self.last_ans = 0.0
        self.mic = _MicRecorder()
        root.title("AI Scientific Calculator")
        root.configure(bg="#2c333d")
        root.resizable(False, False)
        root.protocol("WM_DELETE_WINDOW", self._on_close)

        # Classic scientific calculator LCD palette.
        lcd_bg = "#cad7b5"
        lcd_bar_bg = "#b6c5a0"
        lcd_input_bg = "#d8e2c7"
        lcd_ink = "#142216"
        lcd_bezel = "#1f261f"

        # Minimal menu bar for secure API key and model configuration.
        menubar = tk.Menu(root)
        settings_menu = tk.Menu(menubar, tearoff=0)
        settings_menu.add_command(label="Configure API Key...", command=self.configure_key)
        settings_menu.add_command(label="API Key Status", command=self.show_key_status)
        model_menu = tk.Menu(settings_menu, tearoff=0)
        for m_name in SELECTABLE_MODELS:
            model_menu.add_command(
                label=m_name,
                command=lambda m=m_name: self.select_model(m),
            )
        settings_menu.add_cascade(label="Model", menu=model_menu)
        mic_menu = tk.Menu(settings_menu, tearoff=0)
        mic_devices = self.mic.list_devices()
        if mic_devices:
            for dev_id, dev_name in mic_devices:
                mic_menu.add_command(
                    label=f"[{dev_id}] {dev_name}",
                    command=lambda d=dev_id, n=dev_name: self.select_mic(d, n),
                )
        else:
            mic_menu.add_command(label="No microphones found", state="disabled")
        settings_menu.add_cascade(label="Microphone", menu=mic_menu)
        settings_menu.add_separator()
        settings_menu.add_command(label="Clear API Key", command=self.clear_key)
        menubar.add_cascade(label="Settings", menu=settings_menu)
        root.config(menu=menubar)

        # Recessed LCD bezel holding status strip, scrollable output, and scrollable input.
        lcd_frame = tk.Frame(
            root,
            bg=lcd_bezel,
            padx=4,
            pady=4,
            relief="sunken",
            bd=2,
        )
        lcd_frame.grid(row=0, column=0, columnspan=6, sticky="we", padx=10, pady=(10, 8))

        self.status_bar = tk.Label(
            lcd_frame,
            text="",
            anchor="w",
            font=("Consolas", 9, "bold"),
            bg=lcd_bar_bg,
            fg=lcd_ink,
            padx=8,
            pady=3,
        )
        self.status_bar.pack(fill="x")

        # Scrollable LCD output area with vertical scrollbar + hover mouse-wheel support.
        screen_frame = tk.Frame(lcd_frame, bg=lcd_bg)
        screen_frame.pack(fill="both", expand=True)
        self.scrollbar = tk.Scrollbar(
            screen_frame,
            orient="vertical",
            bg="#9aa987",
            troughcolor=lcd_bar_bg,
            activebackground="#6f7f5e",
        )
        self.screen = tk.Text(
            screen_frame,
            width=COLS + 10,
            height=ROWS,
            font=("Consolas", 14, "bold"),
            bg=lcd_bg,
            fg=lcd_ink,
            wrap="word",
            state="disabled",
            cursor="arrow",
            relief="flat",
            bd=0,
            padx=8,
            pady=6,
            yscrollcommand=self.scrollbar.set,
        )
        self.scrollbar.config(command=self.screen.yview)
        self.screen.pack(side="left", fill="both", expand=True)
        self.scrollbar.pack(side="right", fill="y")

        # Subtle LCD divider line between output and input area.
        tk.Frame(lcd_frame, height=1, bg="#7d8c6b").pack(fill="x")

        # Vertically scrollable LCD input area for typed expressions/questions.
        entry_frame = tk.Frame(lcd_frame, bg=lcd_input_bg)
        entry_frame.pack(fill="x")
        self.entry_scrollbar = tk.Scrollbar(
            entry_frame,
            orient="vertical",
            bg="#a9b796",
            troughcolor=lcd_bar_bg,
            activebackground="#6f7f5e",
        )
        self.entry = tk.Text(
            entry_frame,
            width=COLS + 10,
            height=2,
            font=("Consolas", 13),
            bg=lcd_input_bg,
            fg=lcd_ink,
            insertbackground=lcd_ink,
            wrap="word",
            relief="flat",
            bd=0,
            padx=8,
            pady=5,
            yscrollcommand=self.entry_scrollbar.set,
        )
        self.entry_scrollbar.config(command=self.entry.yview)
        self.mic_btn = tk.Button(
            entry_frame,
            text="\U0001f3a4",
            width=3,
            font=("Segoe UI Emoji", 12),
            bg="#0284c7",
            fg="#ffffff",
            activebackground="#0369a1",
            activeforeground="#ffffff",
            relief="flat",
            bd=0,
            cursor="hand2",
            command=self.toggle_mic,
        )
        self.entry.pack(side="left", fill="both", expand=True)
        self.entry_scrollbar.pack(side="left", fill="y")
        self.mic_btn.pack(side="right", fill="y", padx=(2, 0))
        self.entry.focus()

        # Independent vertical mouse-wheel scrolling for output vs typed input.
        for widget in (self.screen, screen_frame, self.scrollbar):
            widget.bind("<MouseWheel>", self._on_mousewheel)
        for widget in (self.entry, entry_frame, self.entry_scrollbar):
            widget.bind("<MouseWheel>", self._on_entry_mousewheel)

        # Scientific 6-column keypad: default/digit buttons WHITE, other groups colored.
        rows = [
            ["DEG", "sin(", "cos(", "tan(", "log(", "ln("],
            ["Ans", "asin(", "acos(", "atan(", "exp(", "10^x"],
            ["pi", "sinh(", "cosh(", "tanh(", "sqrt(", "cbrt("],
            ["e", "x²", "x⁻¹", "^", "fact(", "abs("],
            ["comb(", "perm(", "gcd(", "(", ")", ","],
            ["7", "8", "9", "DEL", "AC", "%"],
            ["4", "5", "6", "*", "/", "UP"],
            ["1", "2", "3", "+", "-", "DOWN"],
            ["0", ".", "floor(", "ceil(", "="],
        ]
        digits = {"0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "."}
        ops = {"+", "-", "*", "/", "^", "%", "(", ")"}
        consts = {"pi", "e", "Ans", ","}
        self.mode_btn = None
        for r_idx, row_keys in enumerate(rows):
            for c_idx, k in enumerate(row_keys):
                if k in digits:
                    bg, fg, abg, afg = "#ffffff", "#0f172a", "#e2e8f0", "#0f172a"
                elif k in ops:
                    bg, fg, abg, afg = "#2563eb", "#ffffff", "#1d4ed8", "#ffffff"
                elif k in consts:
                    bg, fg, abg, afg = "#0284c7", "#ffffff", "#0369a1", "#ffffff"
                elif k == "DEL":
                    bg, fg, abg, afg = "#f97316", "#ffffff", "#ea580c", "#ffffff"
                elif k == "AC":
                    bg, fg, abg, afg = "#ef4444", "#ffffff", "#dc2626", "#ffffff"
                elif k == "=":
                    bg, fg, abg, afg = "#10b981", "#052e16", "#059669", "#ffffff"
                elif k in ("UP", "DOWN"):
                    bg, fg, abg, afg = "#0d9488", "#ffffff", "#0f766e", "#ffffff"
                elif k == "DEG":
                    bg, fg, abg, afg = "#7c3aed", "#ffffff", "#6d28d9", "#ffffff"
                else:
                    bg, fg, abg, afg = "#475569", "#ffffff", "#334155", "#ffffff"

                span = 2 if k == "=" else 1
                btn = tk.Button(
                    root,
                    text=k,
                    width=6 if span == 1 else 13,
                    height=2,
                    font=("Consolas", 10, "bold"),
                    bg=bg,
                    fg=fg,
                    activebackground=abg,
                    activeforeground=afg,
                    relief="raised",
                    bd=2,
                    command=lambda k=k: self.press(k),
                )
                btn.grid(row=1 + r_idx, column=c_idx, columnspan=span, padx=2, pady=2, sticky="we")
                if k == "DEG":
                    self.mode_btn = btn

        self.ai_btn = tk.Button(
            root,
            text="ASK AI  (Ctrl+Enter)",
            height=2,
            font=("Consolas", 11, "bold"),
            bg="#fbbf24",
            fg="#0f172a",
            activebackground="#f59e0b",
            activeforeground="#0f172a",
            relief="raised",
            bd=2,
            command=self.ai,
        )
        self.ai_btn.grid(row=1 + len(rows), column=0, columnspan=6, sticky="we", padx=10, pady=(6, 10))

        # Reliable Enter vs Ctrl+Enter vs Shift+Enter bindings on root and entry.
        for widget in (root, self.entry):
            widget.bind("<Control-Return>", self._on_ctrl_enter)
            widget.bind("<Control-KP_Enter>", self._on_ctrl_enter)
            widget.bind("<Return>", self._on_enter)
            widget.bind("<KP_Enter>", self._on_enter)
            widget.bind("<Shift-Return>", self._on_shift_enter)
            widget.bind("<Prior>", lambda e: self._scroll_page(-1))
            widget.bind("<Next>", lambda e: self._scroll_page(1))

        self._update_status()
        self.show(
            "Hello Manmit!\n\n"
            "Tap microphone to ask,\n"
            "or enter a sum (= / Enter).\n"
            "ASK AI: Ctrl+Enter."
        )
        self.poll()

    def _on_close(self):
        self.mic.cancel()
        self.root.destroy()

    def toggle_mic(self):
        if self.busy:
            return
        if not self.mic.recording:
            ok, err = self.mic.start()
            if not ok:
                self.show(f"Mic error:\n{err}")
                return
            self.mic_btn.config(
                text="\u23f9",
                bg="#dc2626",
                activebackground="#b91c1c",
            )
            self.show(
                f"Listening...\n"
                f"Mic: {self.mic.device_name}\n"
                "Speak, then tap mic to stop."
            )
            return

        # Stop recording and send audio to Gemini in the background.
        self.mic_btn.config(
            text="\U0001f3a4",
            bg="#0284c7",
            activebackground="#0369a1",
        )
        ok, payload = self.mic.stop_and_read()
        if not ok:
            self.show(f"Mic error:\n{payload}")
            return

        self.busy = True
        self.show("Thinking...")
        active_mic = self.mic.device_name

        def work():
            try:
                self.replies.put(ask_ai_audio(payload, mic_name=active_mic))
            except Exception as err:
                key, _ = get_api_key_info()
                self.replies.put(sanitize_secret(f"AI error: {err}", key))

        threading.Thread(target=work, daemon=True).start()

    def select_mic(self, device_id, name):
        self.mic.set_device(device_id, name)
        os.environ["MIC_DEVICE"] = str(device_id)
        try:
            _write_dotenv_key("MIC_DEVICE", str(device_id))
            self.show(f"Microphone saved:\n[{device_id}] {name}")
        except OSError:
            self.show(f"Microphone selected:\n[{device_id}] {name}")

    def get_input(self):
        return self.entry.get("1.0", "end-1c")

    def clear_input(self):
        self.entry.delete("1.0", "end")

    def insert_input(self, text):
        self.entry.insert("insert", text)
        self.entry.see("insert")

    def backspace_input(self):
        pos = self.entry.index("insert")
        if pos != "1.0":
            self.entry.delete("insert-1c", "insert")

    def _on_enter(self, event=None):
        # On Windows, check Control bit (0x0004) in case <Return> fires with Ctrl held.
        if event is not None and (getattr(event, "state", 0) & 0x0004):
            return self._on_ctrl_enter(event)
        # Shift+Enter inserts a newline inside the multi-line input box.
        if event is not None and (getattr(event, "state", 0) & 0x0001):
            return self._on_shift_enter(event)
        self.press("=")
        return "break"

    def _on_shift_enter(self, event=None):
        self.entry.insert("insert", "\n")
        self.entry.see("insert")
        return "break"

    def _on_ctrl_enter(self, event=None):
        self.ai()
        return "break"

    def _on_mousewheel(self, event):
        delta = getattr(event, "delta", 0)
        if delta:
            step = -1 if delta > 0 else 1
            self.screen.yview_scroll(step, "units")
        return "break"

    def _on_entry_mousewheel(self, event):
        delta = getattr(event, "delta", 0)
        if delta:
            step = -1 if delta > 0 else 1
            self.entry.yview_scroll(step, "units")
        return "break"

    def _scroll_page(self, direction):
        self.screen.yview_scroll(direction, "pages")
        return "break"

    def _update_status(self):
        model = get_model()
        ans_str = f"{self.last_ans:.6g}"
        self.status_bar.config(text=f"{self.angle_mode}  |  Ans={ans_str}  |  {model}")
        if self.mode_btn is not None:
            self.mode_btn.config(text=self.angle_mode)

    def get_screen_text(self):
        return self.screen.get("1.0", "end-1c")

    def configure_key(self):
        """Open a masked dialog to set GEMINI_API_KEY securely."""
        win = tk.Toplevel(self.root)
        win.title("Configure Gemini API Key")
        win.configure(bg="#2b2d33")
        win.resizable(False, False)
        win.transient(self.root)
        win.grab_set()

        tk.Label(
            win,
            text="Enter Gemini API key (input is hidden):",
            bg="#2b2d33",
            fg="#ffffff",
        ).pack(padx=14, pady=(12, 4), anchor="w")

        key_var = tk.StringVar()
        entry = tk.Entry(win, textvariable=key_var, show="*", width=44, font=("Consolas", 11))
        entry.pack(padx=14, pady=4)
        entry.focus()

        save_var = tk.BooleanVar(value=True)
        tk.Checkbutton(
            win,
            text="Save to local .env file (ignored by git)",
            variable=save_var,
            bg="#2b2d33",
            fg="#ffffff",
            selectcolor="#2b2d33",
            activebackground="#2b2d33",
            activeforeground="#ffffff",
        ).pack(padx=14, pady=6, anchor="w")

        def on_save():
            val = key_var.get().strip()
            if not val:
                messagebox.showwarning("Empty Key", "Please enter an API key.", parent=win)
                return
            set_session_api_key(val)
            if save_var.get():
                try:
                    _write_dotenv_key("GEMINI_API_KEY", val)
                    self.show("API key saved to .env\n(hidden for security).")
                except OSError as exc:
                    self.show(f"Key set for session;\n.env write failed:\n{exc}")
            else:
                self.show("API key set for this\nsession only (hidden).")
            key_var.set("")
            win.destroy()

        btn_frame = tk.Frame(win, bg="#2b2d33")
        btn_frame.pack(pady=(6, 12))
        tk.Button(btn_frame, text="Save", width=10, command=on_save).pack(side="left", padx=6)
        tk.Button(btn_frame, text="Cancel", width=10, command=win.destroy).pack(side="left", padx=6)
        win.bind("<Return>", lambda e: on_save())
        win.bind("<Escape>", lambda e: win.destroy())

    def show_key_status(self):
        key, source = get_api_key_info()
        model = get_model()
        status = "Configured" if key else "Missing"
        self.show(f"API Key: {status}\nSource: {source}\nModel:\n{model}")

    def select_model(self, model_name):
        os.environ["GEMINI_MODEL"] = model_name
        try:
            _write_dotenv_key("GEMINI_MODEL", model_name)
            self.show(f"Model saved to .env:\n{model_name}")
        except OSError:
            self.show(f"Model set for session:\n{model_name}")
        self._update_status()

    def clear_key(self):
        set_session_api_key("")
        try:
            _write_dotenv_key("GEMINI_API_KEY", None)
        except OSError:
            pass
        if os.environ.get("GEMINI_API_KEY", "").strip():
            self.show("Session & .env cleared.\nEnv var GEMINI_API_KEY\nis still set in shell.")
        else:
            self.show("API key cleared.")

    def show(self, text):
        content = str(text)
        self.lines = [
            w for p in content.split("\n")
            for w in (textwrap.wrap(p, COLS + 4) or [""])
        ]
        self.top = 0
        self.draw(content)

    def draw(self, content=None):
        text = "\n".join(self.lines) if content is None else content
        self.screen.config(state="normal")
        self.screen.delete("1.0", "end")
        self.screen.insert("1.0", text)
        self.screen.yview_moveto(0.0)
        self.screen.config(state="disabled")

    def press(self, k):
        shortcuts = {
            "x²": "^2",
            "x⁻¹": "^(-1)",
            "10^x": "10^(",
        }
        if k in ("DEG", "RAD"):
            self.angle_mode = "RAD" if self.angle_mode == "DEG" else "DEG"
            self._update_status()
            self.show(f"Angle mode: {self.angle_mode}")
        elif k == "AC":
            self.clear_input()
            self.show("")
        elif k == "DEL":
            self.backspace_input()
        elif k in ("UP", "DOWN"):
            step = -1 if k == "UP" else 1
            self.screen.yview_scroll(step, "units")
        elif k == "=":
            text = self.get_input().strip()
            try:
                value = calculate(text, mode=self.angle_mode, ans=self.last_ans)
                self.last_ans = float(value)
                self._update_status()
                self.show(f"{text}\n= {value}")
            except Exception:
                self.show("Math error.\nFor words, press ASK AI\n(or Ctrl+Enter)")
        else:
            self.insert_input(shortcuts.get(k, k))

    def ai(self):
        question = self.get_input().strip()
        if not question or self.busy:
            return
        self.busy = True
        self.show("Thinking...")

        def work():
            try:
                self.replies.put(ask_ai(question))
            except Exception as err:
                key, _ = get_api_key_info()
                self.replies.put(sanitize_secret(f"AI error: {err}", key))

        threading.Thread(target=work, daemon=True).start()

    def poll(self):
        try:
            self.show(self.replies.get_nowait())
            self.busy = False
        except queue.Empty:
            pass
        self.root.after(100, self.poll)


if __name__ == "__main__":
    root = tk.Tk()
    App(root)
    root.mainloop()
