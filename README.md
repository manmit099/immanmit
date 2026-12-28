# AI Scientific Calculator

A Python 3.8+ Tkinter scientific calculator with Gemini API integration (standard library only, no extra packages required).

## Features
- Safe AST-based math evaluator (`sin`, `cos`, `tan`, `asin`, `acos`, `atan`, `sqrt`, `log`, `ln`, `fact`, `pi`, `e`, `+ - * / ^ %`) with angles in degrees.
- Simulated 24x8 OLED screen with `UP`/`DOWN` scrolling.
- Real Gemini API integration via `https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent` using the `x-goog-api-key` header (default model: `gemini-3.5-flash-lite`, automatic fallback to `gemini-3.8-flash` on `503`/timeout).
- Clear HTTP error reporting showing Google's actual status code, status string, message, reason, and retry hint.
- Automatic secret redaction so API keys are never shown in the UI or error output.

## Secure API Key Setup

> Never hardcode your API key in source files or commit `.env` to GitHub.

Choose **one** of these methods:

1. **In-app menu (easiest):**
   Run `python calculator.py`, then open **Settings → Configure API Key...** (masked input; saves to local `.env` or keeps in session memory only).

2. **Secure CLI setup script:**
   ```powershell
   python setup_key.py
   ```
   Prompts with hidden input and writes `GEMINI_API_KEY` to `.env` (which is ignored by `.gitignore`).

3. **Environment variable (PowerShell):**
   ```powershell
   $env:GEMINI_API_KEY = "YOUR_NEW_KEY"
   python calculator.py
   ```
   Or persist for your Windows user profile:
   ```powershell
   setx GEMINI_API_KEY "YOUR_NEW_KEY"
   ```
   *(Open a new terminal after `setx`.)*

## Optional Model Override
Set `GEMINI_MODEL` in your environment or `.env` (default: `gemini-3.5-flash-lite`; also selectable from **Settings → Model**).

## Run Tests
```powershell
python -m unittest test_calculator.py -v
```

## Deploy to Vercel (Web Version)
This repository includes a Vercel-ready web app (`public/index.html` + Python serverless functions `api/ask.py` and `api/calculate.py`) alongside the desktop `calculator.py` app.

1. Push this repository to GitHub (`.env` is ignored by `.gitignore`).
2. Go to [vercel.com/new](https://vercel.com/new) and import your GitHub repository.
3. Under **Environment Variables**, add:
   - `GEMINI_API_KEY` = your Google AI Studio API key
   - *(optional)* `GEMINI_MODEL` = `gemini-3.5-flash-lite`
4. Click **Deploy**. Your calculator will be live over HTTPS (enabling browser microphone access).
