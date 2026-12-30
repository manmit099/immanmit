"""Vercel Python serverless function: POST /api/ask (Gemini AI proxy)."""
from http.server import BaseHTTPRequestHandler
import json
import os
import re
import socket
import time
import urllib.error
import urllib.parse
import urllib.request

DEFAULT_MODEL = "gemini-3.5-flash-lite"
FALLBACK_MODELS = ("gemini-3.8-flash",)
PRIMARY_TIMEOUT = 20
API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"
MAX_QUESTION_LEN = 2000

_KEY_PATTERNS = (
    re.compile(r"AQ\.[A-Za-z0-9._\-]{10,}"),
    re.compile(r"AIza[0-9A-Za-z_\-]{20,}"),
)


def _sanitize(text, secret=""):
    out = str(text)
    if secret:
        out = out.replace(secret, "[REDACTED]")
    for pat in _KEY_PATTERNS:
        out = pat.sub("[REDACTED]", out)
    return out


def _get_model():
    return os.environ.get("GEMINI_MODEL", "").strip() or DEFAULT_MODEL


def _parse_http_error(err, api_key):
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
        parts.append("Check GEMINI_API_KEY in Vercel Environment Variables.")
    elif code == 401:
        parts.append("Verify GEMINI_API_KEY is valid and enabled for Generative Language API.")
    elif code == 403:
        parts.append("API key lacks permission for Generative Language API.")
    elif code == 404:
        parts.append("Model ID not found. Check GEMINI_MODEL.")
    elif code == 429:
        parts.append("Quota/rate limit reached. Wait and retry.")
    elif code == 503:
        parts.append("Service temporarily unavailable. Try again shortly.")

    return _sanitize("\n".join(parts), api_key)


ALLOWED_AUDIO_MIMES = {
    "audio/webm",
    "audio/mp4",
    "audio/ogg",
    "audio/wav",
    "audio/mpeg",
    "audio/aac",
    "audio/flac",
}
MAX_AUDIO_B64_LEN = 3_800_000  # safely under Vercel 4.5 MB request body limit


def _normalize_mime(mime_type):
    base = str(mime_type or "audio/webm").split(";", 1)[0].strip().lower()
    if base == "audio/x-wav":
        base = "audio/wav"
    if base in ("audio/x-m4a", "audio/m4a"):
        base = "audio/mp4"
    return base if base in ALLOWED_AUDIO_MIMES else "audio/webm"


def _call_gemini(question, key, active_model, timeout=25, audio_b64=None, mime_type="audio/webm"):
    encoded_model = urllib.parse.quote(active_model, safe="-._")
    url = f"{API_BASE}/{encoded_model}:generateContent"

    if audio_b64:
        clean_mime = _normalize_mime(mime_type)
        parts = [
            {
                "text": (
                    "Listen carefully to the user's spoken question. "
                    "If the audio is silent, blank, or has no clear spoken words, "
                    "reply ONLY with: Could not hear a question. Please try again. "
                    "Otherwise put 'Heard: <exact spoken question>' on the first line, "
                    "then give a short plain-text step-by-step answer with no markdown or LaTeX."
                )
            },
            {"inlineData": {"mimeType": clean_mime, "data": audio_b64}},
        ]
    else:
        parts = [{"text": question}]

    body = {
        "systemInstruction": {
            "parts": [
                {
                    "text": (
                        "You are a helpful scientific calculator assistant. "
                        "Reply in short plain text with no markdown or LaTeX. "
                        "Show key steps, then the final answer."
                    )
                }
            ]
        },
        "contents": [{"parts": parts}],
    }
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
        return False, _sanitize(f"AI network error:\n{getattr(err, 'reason', err)}", key), 502
    except (TimeoutError, socket.timeout):
        return False, f"AI error: request timed out after {timeout}s.", 504
    except Exception as err:
        return False, _sanitize(f"AI error: {err}", key), 500

    try:
        data = json.loads(raw)
    except ValueError:
        return False, "AI error: invalid JSON received from Gemini API.", 502

    candidates = data.get("candidates") or []
    if not candidates:
        block = (data.get("promptFeedback") or {}).get("blockReason")
        if block:
            return False, f"AI blocked: {block}", 400
        return False, "No answer returned by model.", 502

    first = candidates[0] if isinstance(candidates[0], dict) else {}
    parts = first.get("content", {}).get("parts", [])
    text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
    if text.strip():
        return True, _sanitize(text.strip(), key), 200

    finish = first.get("finishReason")
    if finish and finish != "STOP":
        return False, f"No answer (finishReason: {finish})", 502
    return False, "No answer", 502


def ask_gemini(question, audio_b64=None, mime_type="audio/webm"):
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not key:
        return False, "Server missing GEMINI_API_KEY environment variable.", 500, _get_model()

    primary_model = _get_model()
    ok, reply, status = _call_gemini(
        question, key, primary_model, timeout=PRIMARY_TIMEOUT,
        audio_b64=audio_b64, mime_type=mime_type,
    )
    if ok:
        return True, reply, 200, primary_model

    if status not in (503, 504):
        return False, reply, int(status or 502), primary_model

    attempts = [(primary_model, reply)]
    for fb_model in FALLBACK_MODELS:
        if fb_model == primary_model:
            continue
        time.sleep(0.4)
        fb_ok, fb_reply, fb_status = _call_gemini(
            question, key, fb_model, timeout=25,
            audio_b64=audio_b64, mime_type=mime_type,
        )
        if fb_ok:
            reason = "timed out" if status == 504 else "busy"
            return True, f"[{primary_model} {reason}; via {fb_model}]\n{fb_reply}", 200, fb_model
        attempts.append((fb_model, fb_reply))

    combined = [f"{attempts[0][0]}: {attempts[0][1]}"]
    for m_name, err_text in attempts[1:]:
        combined.append(f"Fallback {m_name}: {err_text}")
    return False, _sanitize("\n\n".join(combined), key), int(status or 502), primary_model


class handler(BaseHTTPRequestHandler):
    def _send_json(self, code, payload):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        configured = bool(os.environ.get("GEMINI_API_KEY", "").strip())
        self._send_json(200, {"ok": True, "model": _get_model(), "configured": configured})

    def do_POST(self):
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self._send_json(400, {"ok": False, "error": "Invalid Content-Length."})
            return

        if length <= 0 or length > 32768:
            self._send_json(400, {"ok": False, "error": "Invalid request size."})
            return

        try:
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            self._send_json(400, {"ok": False, "error": "Invalid JSON body."})
            return

        question = str(payload.get("question", "")).strip() if isinstance(payload, dict) else ""
        if not question:
            self._send_json(400, {"ok": False, "error": "Please enter a question."})
            return
        if len(question) > MAX_QUESTION_LEN:
            self._send_json(400, {"ok": False, "error": "Question is too long."})
            return

        ok, text, status, used_model = ask_gemini(question)
        if ok:
            self._send_json(200, {"ok": True, "answer": text, "model": used_model})
        else:
            self._send_json(status, {"ok": False, "error": text, "model": used_model})
