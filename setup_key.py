"""Securely configure GEMINI_API_KEY in the local .env file without echoing it."""
import getpass
import sys

from calculator import ENV_PATH, _write_dotenv_key


def main():
    print("Gemini API Key Setup")
    print("Paste your API key from Google AI Studio (input will be hidden).")
    key = getpass.getpass("GEMINI_API_KEY: ").strip()
    if not key:
        print("Aborted: no key entered.", file=sys.stderr)
        sys.exit(1)
    _write_dotenv_key("GEMINI_API_KEY", key, ENV_PATH)
    print(f"Saved GEMINI_API_KEY to {ENV_PATH} (value hidden).")
    print("Remember: never commit .env to GitHub.")


if __name__ == "__main__":
    main()
