"""
Check whether an OpenAI API key is valid and has usable quota.

Run:
    python test_api_key.py
"""

from __future__ import annotations

import getpass
import os
import re

from openai import APIConnectionError, AuthenticationError, OpenAI, PermissionDeniedError, RateLimitError


API_KEY_PATTERN = re.compile(r"sk-[A-Za-z0-9_-]+")


def hide_key(text: str) -> str:
    return API_KEY_PATTERN.sub("sk-***", text)


def main() -> None:
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        api_key = getpass.getpass("Paste your OpenAI API key: ").strip()

    if not api_key:
        print("No API key provided.")
        return

    client = OpenAI(api_key=api_key)

    try:
        response = client.responses.create(
            model=os.getenv("TRANSLATE_MODEL", "gpt-5.4-mini"),
            instructions="Reply with only OK.",
            input="ping",
            max_output_tokens=8,
        )
        print("OpenAI API key is valid and usable.")
        print(f"Response: {response.output_text.strip()}")
    except AuthenticationError as exc:
        print("OpenAI API key is invalid or revoked.")
        print(hide_key(str(exc)))
    except PermissionDeniedError as exc:
        print("OpenAI API key authenticated, but permission was denied.")
        print(hide_key(str(exc)))
    except RateLimitError as exc:
        print("OpenAI API key authenticated, but the account is rate-limited or out of quota.")
        print(hide_key(str(exc)))
    except APIConnectionError as exc:
        print("Could not reach OpenAI. Check network/proxy/firewall.")
        print(hide_key(str(exc)))
    except Exception as exc:
        print(f"Unexpected error: {type(exc).__name__}")
        print(hide_key(str(exc)))


if __name__ == "__main__":
    main()
