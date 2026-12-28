"""Unit and GUI smoke tests for AI Scientific Calculator."""
import io
import json
import os
import tempfile
import tkinter as tk
import unittest
from unittest import mock
import urllib.error

import calculator


def _make_http_error(code, reason, payload):
    raw = json.dumps(payload).encode("utf-8") if isinstance(payload, dict) else str(payload).encode("utf-8")
    return urllib.error.HTTPError(
        url="https://generativelanguage.googleapis.com/v1beta/models/gemini-3.8-flash:generateContent",
        code=code,
        msg=reason,
        hdrs={},
        fp=io.BytesIO(raw),
    )


class TestCalculatorMath(unittest.TestCase):
    def test_basic_addition(self):
        self.assertEqual(calculator.calculate("2+2"), "4")

    def test_trig_and_constants(self):
        self.assertEqual(calculator.calculate("sin(30)", mode="DEG"), "0.5")
        self.assertEqual(calculator.calculate("sin(pi/2)", mode="RAD"), "1")
        self.assertEqual(calculator.calculate("cos(0)"), "1")
        self.assertEqual(calculator.calculate("sqrt(16)"), "4")
        self.assertEqual(calculator.calculate("2^8"), "256")
        self.assertEqual(calculator.calculate("fact(5)"), "120")
        self.assertEqual(calculator.calculate("abs(-7)"), "7")
        self.assertEqual(calculator.calculate("Ans*3", ans=4), "12")
        self.assertEqual(calculator.calculate("floor(3.9)+ceil(1.2)"), "5")
        self.assertEqual(calculator.calculate("cbrt(27)"), "3")
        self.assertEqual(calculator.calculate("comb(5,2)"), "10")
        self.assertEqual(calculator.calculate("perm(5,2)"), "20")
        self.assertEqual(calculator.calculate("gcd(12,18)"), "6")

    def test_invalid_expression_raises(self):
        with self.assertRaises(Exception):
            calculator.calculate("what is gravity")


class TestConfigAndRedaction(unittest.TestCase):
    def setUp(self):
        calculator.set_session_api_key("")
        self._env_backup = os.environ.pop("GEMINI_API_KEY", None)

    def tearDown(self):
        calculator.set_session_api_key("")
        if self._env_backup is not None:
            os.environ["GEMINI_API_KEY"] = self._env_backup
        else:
            os.environ.pop("GEMINI_API_KEY", None)

    def test_sanitize_secret_redacts_key_and_patterns(self):
        fake_aq = "AQ.AbCdEfGhIjKlMnOpQrStUvWxYz123456"
        fake_aiza = "AIzaSyD1234567890abcdefghijklmnop"
        text = f"bad key {fake_aq} and {fake_aiza} in response"
        cleaned = calculator.sanitize_secret(text, fake_aq)
        self.assertNotIn(fake_aq, cleaned)
        self.assertNotIn(fake_aiza, cleaned)
        self.assertIn("[REDACTED]", cleaned)

    def test_dotenv_read_write_and_precedence(self):
        with tempfile.TemporaryDirectory() as tmp:
            env_path = os.path.join(tmp, ".env")
            calculator._write_dotenv_key("GEMINI_API_KEY", "file-test-key", env_path)
            key, source = calculator.get_api_key_info(env_path)
            self.assertEqual(key, "file-test-key")
            self.assertEqual(source, ".env file")

            os.environ["GEMINI_API_KEY"] = "env-test-key"
            key, source = calculator.get_api_key_info(env_path)
            self.assertEqual(key, "env-test-key")
            self.assertEqual(source, "env: GEMINI_API_KEY")

            calculator.set_session_api_key("session-test-key")
            key, source = calculator.get_api_key_info(env_path)
            self.assertEqual(key, "session-test-key")
            self.assertEqual(source, "session memory")

            calculator.set_session_api_key("")
            os.environ.pop("GEMINI_API_KEY", None)
            calculator._write_dotenv_key("GEMINI_API_KEY", None, env_path)
            key, source = calculator.get_api_key_info(env_path)
            self.assertEqual(key, "")
            self.assertEqual(source, "not configured")

    def test_missing_key_message(self):
        with tempfile.TemporaryDirectory() as tmp:
            env_path = os.path.join(tmp, ".env")
            with mock.patch.object(calculator, "ENV_PATH", env_path):
                reply = calculator.ask_ai("2+2")
        self.assertIn("No API key set", reply)


class TestAskAIErrorHandling(unittest.TestCase):
    def test_http_400_invalid_api_key_shows_google_error_and_redacts(self):
        bad_key = "AQ.InvalidKeyTest1234567890"
        err = _make_http_error(
            400,
            "Bad Request",
            {
                "error": {
                    "code": 400,
                    "message": f"API key not valid: {bad_key}. Please pass a valid API key.",
                    "status": "INVALID_ARGUMENT",
                    "details": [{"reason": "API_KEY_INVALID"}],
                }
            },
        )
        with mock.patch("urllib.request.urlopen", side_effect=err):
            reply = calculator.ask_ai("2+2", api_key=bad_key)
        self.assertIn("HTTP 400 INVALID_ARGUMENT", reply)
        self.assertIn("API key not valid", reply)
        self.assertIn("API_KEY_INVALID", reply)
        self.assertNotIn(bad_key, reply)
        self.assertIn("[REDACTED]", reply)

    def test_http_429_quota_error_shows_status_and_retry(self):
        err = _make_http_error(
            429,
            "Too Many Requests",
            {
                "error": {
                    "code": 429,
                    "message": "You exceeded your current quota.",
                    "status": "RESOURCE_EXHAUSTED",
                    "details": [{"retryDelay": "22s"}],
                }
            },
        )
        with mock.patch("urllib.request.urlopen", side_effect=err):
            reply = calculator.ask_ai("2+2", api_key="test-key")
        self.assertIn("HTTP 429 RESOURCE_EXHAUSTED", reply)
        self.assertIn("exceeded your current quota", reply)
        self.assertIn("22s", reply)

    def test_http_404_model_not_found(self):
        err = _make_http_error(
            404,
            "Not Found",
            {"error": {"code": 404, "message": "Model not found.", "status": "NOT_FOUND"}},
        )
        with mock.patch("urllib.request.urlopen", side_effect=err):
            reply = calculator.ask_ai("2+2", api_key="test-key", model="bad-model")
        self.assertIn("HTTP 404 NOT_FOUND", reply)
        self.assertIn("GEMINI_MODEL", reply)

    def test_success_filters_thought_parts_and_uses_thinking_config(self):
        captured = {}

        class _FakeResp:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self):
                return json.dumps(
                    {
                        "candidates": [
                            {
                                "content": {
                                    "parts": [
                                        {"text": "internal reasoning", "thought": True},
                                        {"text": "2 + 2 = 4"},
                                    ]
                                },
                                "finishReason": "STOP",
                            }
                        ]
                    }
                ).encode("utf-8")

        def _fake_urlopen(req, timeout=60):
            captured["url"] = req.full_url
            captured["headers"] = dict(req.header_items())
            captured["body"] = json.loads(req.data.decode("utf-8"))
            return _FakeResp()

        with mock.patch("urllib.request.urlopen", side_effect=_fake_urlopen):
            reply = calculator.ask_ai("2+2", api_key="dummy-key", model="gemini-3.8-flash")
        self.assertEqual(reply, "2 + 2 = 4")
        self.assertEqual(
            captured["url"],
            "https://generativelanguage.googleapis.com/v1beta/models/gemini-3.8-flash:generateContent",
        )
        self.assertNotIn("key=", captured["url"])
        self.assertEqual(captured["headers"].get("X-goog-api-key"), "dummy-key")
        self.assertEqual(
            captured["body"]["generationConfig"]["thinkingConfig"]["thinkingLevel"],
            "low",
        )

    def test_non_gemini3_model_omits_thinking_config(self):
        captured = {}

        class _FakeResp:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self):
                return json.dumps(
                    {"candidates": [{"content": {"parts": [{"text": "4"}]}}]}
                ).encode("utf-8")

        def _fake_urlopen(req, timeout=60):
            captured["body"] = json.loads(req.data.decode("utf-8"))
            return _FakeResp()

        with mock.patch("urllib.request.urlopen", side_effect=_fake_urlopen):
            calculator.ask_ai("2+2", api_key="dummy-key", model="gemini-2.0-flash")
        self.assertNotIn("generationConfig", captured["body"])

    def test_network_error(self):
        with mock.patch("urllib.request.urlopen", side_effect=urllib.error.URLError("DNS failure")):
            reply = calculator.ask_ai("2+2", api_key="dummy-key")
        self.assertIn("network error", reply.lower())
        self.assertIn("DNS failure", reply)

    def test_blocked_response(self):
        class _FakeResp:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self):
                return json.dumps({"promptFeedback": {"blockReason": "SAFETY"}}).encode("utf-8")

        with mock.patch("urllib.request.urlopen", return_value=_FakeResp()):
            reply = calculator.ask_ai("test", api_key="dummy-key")
        self.assertIn("SAFETY", reply)

    def test_http_503_falls_back_transparently(self):
        err_503 = _make_http_error(
            503,
            "Service Unavailable",
            {
                "error": {
                    "code": 503,
                    "message": "This model is currently experiencing high demand.",
                    "status": "UNAVAILABLE",
                }
            },
        )

        class _FakeResp:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self):
                return json.dumps(
                    {"candidates": [{"content": {"parts": [{"text": "2 + 2 = 4"}]}}]}
                ).encode("utf-8")

        with mock.patch("time.sleep"), mock.patch(
            "urllib.request.urlopen", side_effect=[err_503, _FakeResp()]
        ):
            reply = calculator.ask_ai("2+2", api_key="dummy-key")
        self.assertIn("busy; via gemini-3.8-flash", reply)
        self.assertIn("2 + 2 = 4", reply)

    def test_timeout_falls_back_transparently(self):
        class _FakeResp:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self):
                return json.dumps(
                    {"candidates": [{"content": {"parts": [{"text": "2x"}]}}]}
                ).encode("utf-8")

        with mock.patch("time.sleep"), mock.patch(
            "urllib.request.urlopen", side_effect=[TimeoutError("timed out"), _FakeResp()]
        ):
            reply = calculator.ask_ai("derivative of x^2", api_key="dummy-key")
        self.assertIn("timed out; via gemini-3.8-flash", reply)
        self.assertIn("2x", reply)

    def test_audio_request_sends_inline_wav(self):
        captured = {}

        class _FakeResp:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self):
                return json.dumps(
                    {"candidates": [{"content": {"parts": [{"text": "Heard: 2+2\n4"}]}}]}
                ).encode("utf-8")

        def _fake_urlopen(req, timeout=60):
            captured["body"] = json.loads(req.data.decode("utf-8"))
            return _FakeResp()

        fake_wav = b"RIFF" + b"\x00" * 300
        with mock.patch("urllib.request.urlopen", side_effect=_fake_urlopen):
            reply = calculator.ask_ai_audio(fake_wav, api_key="dummy-key", model="gemini-3.5-flash-lite")
        self.assertIn("Heard: 2+2", reply)
        parts = captured["body"]["contents"][0]["parts"]
        self.assertEqual(parts[1]["inlineData"]["mimeType"], "audio/wav")
        self.assertTrue(len(parts[1]["inlineData"]["data"]) > 100)

    def test_http_503_all_models_fail_reports_both(self):
        err1 = _make_http_error(
            503,
            "Service Unavailable",
            {"error": {"code": 503, "message": "Primary busy.", "status": "UNAVAILABLE"}},
        )
        err2 = _make_http_error(
            503,
            "Service Unavailable",
            {"error": {"code": 503, "message": "Fallback busy.", "status": "UNAVAILABLE"}},
        )
        with mock.patch("time.sleep"), mock.patch(
            "urllib.request.urlopen", side_effect=[err1, err2]
        ):
            reply = calculator.ask_ai("2+2", api_key="dummy-key")
        self.assertIn("Primary busy.", reply)
        self.assertIn("Fallback busy.", reply)


class TestAppGUI(unittest.TestCase):
    def test_normal_calc_and_ai_flow(self):
        root = tk.Tk()
        root.withdraw()
        try:
            app = calculator.App(root)
            # Default display greets Manmit and mentions tapping the microphone.
            startup_text = app.get_screen_text()
            self.assertIn("Hello Manmit!", startup_text)
            self.assertIn("Tap microphone to ask", startup_text)
            self.assertTrue(hasattr(app, "mic_btn"))

            # Test microphone start -> stop -> AI reply flow without touching hardware.
            with mock.patch.object(app.mic, "start", return_value=(True, "")), mock.patch.object(
                app.mic, "stop_and_read", return_value=(True, b"RIFF" + b"\x00" * 300)
            ), mock.patch.object(calculator, "ask_ai_audio", return_value="Heard: 3+3\n6"):
                app.toggle_mic()
                app.mic.recording = True
                self.assertIn("Listening...", app.get_screen_text())
                app.toggle_mic()
                for _ in range(20):
                    root.update()
                    if not app.busy:
                        break
                    root.after(20)
                self.assertIn("Heard: 3+3", app.get_screen_text())
                self.assertFalse(app.busy)

            app.insert_input("2+2")
            app.press("=")
            self.assertIn("= 4", app.get_screen_text())
            self.assertEqual(app.last_ans, 4.0)

            # Test DEG/RAD toggle and Ans chaining.
            app.press("DEG")
            self.assertEqual(app.angle_mode, "RAD")
            app.press("RAD")
            self.assertEqual(app.angle_mode, "DEG")

            app.clear_input()
            app.insert_input("Ans*5")
            app.press("=")
            self.assertIn("= 20", app.get_screen_text())

            # Test scientific shortcut buttons (x²).
            app.clear_input()
            app.insert_input("5")
            app.press("x²")
            self.assertEqual(app.get_input(), "5^2")
            app.press("=")
            self.assertIn("= 25", app.get_screen_text())

            # Test classic LCD color and retro ivory-white default digit buttons.
            self.assertEqual(app.screen.cget("bg"), "#cad7b5")
            digit_bgs = [
                w.cget("bg") for w in root.winfo_children()
                if isinstance(w, tk.Button) and w.cget("text") in {"0", "7", "."}
            ]
            self.assertTrue(digit_bgs and all(bg == "#f3efe6" for bg in digit_bgs))

            # Test scrollable output LCD accepts long output and scrolls cleanly.
            app.show("\n".join(f"Line {i}" for i in range(1, 25)))
            root.update_idletasks()
            app.press("DOWN")
            root.update_idletasks()
            self.assertGreater(app.screen.yview()[0], 0.0)
            app.press("UP")

            # Test typed input box scrolls vertically on mouse wheel hover.
            app.clear_input()
            app.insert_input("\n".join(f"Typed {i}" for i in range(1, 12)))
            app.entry.yview_moveto(0.0)
            root.update_idletasks()
            wheel_down = type("Event", (), {"delta": -120})()
            res = app._on_entry_mousewheel(wheel_down)
            root.update_idletasks()
            self.assertEqual(res, "break")
            self.assertGreater(app.entry.yview()[0], 0.0)

            # Verify Ctrl+Enter handler triggers ASK AI and returns "break".
            with mock.patch.object(calculator, "ask_ai", return_value="Step 1: 2+2=4"):
                app.clear_input()
                app.insert_input("2+2")
                result = app._on_ctrl_enter()
                self.assertEqual(result, "break")
                self.assertEqual(app.get_screen_text(), "Thinking...")
                # Pump event loop briefly for worker thread to push reply.
                for _ in range(20):
                    root.update()
                    if not app.busy:
                        break
                    root.after(20)
                self.assertIn("2+2=4", app.get_screen_text())
                self.assertFalse(app.busy)

            # Verify Enter with Control modifier also routes to ASK AI (not "=").
            with mock.patch.object(app, "ai") as mock_ai:
                fake_event = type("Event", (), {"state": 0x0004})()
                res = app._on_enter(fake_event)
                self.assertEqual(res, "break")
                mock_ai.assert_called_once()

            app.press("AC")
            self.assertEqual(app.get_input(), "")
            self.assertEqual(app.get_screen_text(), "")
        finally:
            root.destroy()


if __name__ == "__main__":
    unittest.main()
