"""Unified Vercel Python entrypoint handling /api/ask, /api/calculate, and /."""
from http.server import BaseHTTPRequestHandler
import json
import os
import sys
import urllib.parse

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

import ask as ask_mod
import calculate as calc_mod

_PUBLIC_DIR = os.path.join(os.path.dirname(_THIS_DIR), "public")
_PUBLIC_INDEX = os.path.join(_PUBLIC_DIR, "index.html")
_PUBLIC_MANIFEST = os.path.join(_PUBLIC_DIR, "manifest.json")
_MAX_POST_BYTES = 4 * 1024 * 1024  # 4 MB for text + short base64 voice clips


class handler(BaseHTTPRequestHandler):
    def _send_json(self, code, payload):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self, max_bytes=32768):
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            return None, (400, {"ok": False, "error": "Invalid Content-Length."})
        if length <= 0 or length > max_bytes:
            return None, (400, {"ok": False, "error": "Invalid request size."})
        try:
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            return None, (400, {"ok": False, "error": "Invalid JSON body."})
        if not isinstance(payload, dict):
            return None, (400, {"ok": False, "error": "Expected JSON object."})
        return payload, None

    def _route_name(self, payload=None):
        parsed = urllib.parse.urlparse(self.path)
        params = urllib.parse.parse_qs(parsed.query)
        route = (params.get("route") or [""])[0].strip().lower()
        if route in ("ask", "calculate"):
            return route

        path = parsed.path.rstrip("/") or "/"
        if path.endswith("/api/ask") or path.endswith("/ask"):
            return "ask"
        if path.endswith("/api/calculate") or path.endswith("/calculate"):
            return "calculate"

        # Detect POST routes from payload even if a rewrite overwrites the path or query.
        if isinstance(payload, dict):
            if "question" in payload or "audio_base64" in payload:
                return "ask"
            if "expression" in payload:
                return "calculate"
        return "home"

    def do_GET(self):
        parsed_path = urllib.parse.urlparse(self.path).path.rstrip("/") or "/"
        if parsed_path.endswith("/manifest.json") and os.path.isfile(_PUBLIC_MANIFEST):
            with open(_PUBLIC_MANIFEST, "rb") as fh:
                data = fh.read()
            self.send_response(200)
            self.send_header("Content-Type", "application/manifest+json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return

        route = self._route_name()
        if route == "ask":
            configured = bool(os.environ.get("GEMINI_API_KEY", "").strip())
            self._send_json(
                200,
                {"ok": True, "model": ask_mod._get_model(), "configured": configured},
            )
            return

        if route == "calculate":
            self._send_json(405, {"ok": False, "error": "Use POST /api/calculate."})
            return

        if os.path.isfile(_PUBLIC_INDEX):
            with open(_PUBLIC_INDEX, "rb") as fh:
                html = fh.read()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html)))
            self.end_headers()
            self.wfile.write(html)
            return

        self._send_json(404, {"ok": False, "error": "Not found."})

    def do_POST(self):
        payload, err = self._read_json(max_bytes=_MAX_POST_BYTES)
        if err:
            self._send_json(*err)
            return

        route = self._route_name(payload)

        if route == "calculate":
            expr = str(payload.get("expression", "")).strip()
            mode = str(payload.get("mode", "DEG")).upper()
            try:
                ans = float(payload.get("ans", 0.0))
            except (TypeError, ValueError):
                ans = 0.0
            try:
                value = calc_mod.calculate(expr, mode=mode, ans=ans)
                self._send_json(200, {"ok": True, "result": value})
            except Exception:
                self._send_json(
                    400,
                    {"ok": False, "error": "Math error.\nFor words, tap ASK AI."},
                )
            return

        if route == "ask":
            audio_b64 = str(payload.get("audio_base64", "")).strip()
            if audio_b64:
                if len(audio_b64) > ask_mod.MAX_AUDIO_B64_LEN:
                    self._send_json(400, {"ok": False, "error": "Recording too long. Please keep it under 30s."})
                    return
                mime_type = str(payload.get("mime_type", "audio/webm")).strip()
                ok, text, status, used_model = ask_mod.ask_gemini(
                    "", audio_b64=audio_b64, mime_type=mime_type
                )
                if ok:
                    heard = ""
                    answer = text
                    lines = text.splitlines()
                    if lines and lines[0].lower().startswith("heard:"):
                        heard = lines[0][6:].strip()
                        rest = "\n".join(lines[1:]).strip()
                        if rest:
                            answer = rest
                    self._send_json(
                        200,
                        {"ok": True, "answer": answer, "heard": heard, "model": used_model},
                    )
                else:
                    self._send_json(status, {"ok": False, "error": text, "model": used_model})
                return

            question = str(payload.get("question", "")).strip()
            if not question:
                self._send_json(400, {"ok": False, "error": "Please enter a question."})
                return
            if len(question) > ask_mod.MAX_QUESTION_LEN:
                self._send_json(400, {"ok": False, "error": "Question is too long."})
                return
            ok, text, status, used_model = ask_mod.ask_gemini(question)
            if ok:
                self._send_json(200, {"ok": True, "answer": text, "model": used_model})
            else:
                self._send_json(status, {"ok": False, "error": text, "model": used_model})
            return

        self._send_json(404, {"ok": False, "error": f"Unknown endpoint: {route}"})
