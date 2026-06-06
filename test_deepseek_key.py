"""
Check whether a DeepSeek API key is valid and has usable quota.

Run:
    .\\.venv\\Scripts\\python.exe test_deepseek_key.py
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
    api_key = os.getenv("DEEPSEEK_API_KEY", "").strip()
    if not api_key:
        api_key = getpass.getpass("Paste your DeepSeek API key: ").strip()

    if not api_key:
        print("No API key provided.")
        return

    client = OpenAI(api_key=api_key, base_url="https://api.deepseek.com")

    try:
        response = client.chat.completions.create(
            model=os.getenv("DEEPSEEK_MODEL", "deepseek-v4-flash"),
            messages=[
                {"role": "system", "content": "Reply with only OK."},
                {"role": "user", "content": "ping"},
            ],
            max_tokens=8,
            temperature=0,
            extra_body={"thinking": {"type": "disabled"}},
        )
        content = response.choices[0].message.content or ""
        print("DeepSeek API key is valid and usable.")
        print(f"Response: {content.strip()}")
    except AuthenticationError as exc:
        print("DeepSeek API key is invalid or revoked.")
        print(hide_key(str(exc)))
    except PermissionDeniedError as exc:
        print("DeepSeek API key authenticated, but permission was denied.")
        print(hide_key(str(exc)))
    except RateLimitError as exc:
        print("DeepSeek API key authenticated, but the account is rate-limited or out of quota.")
        print(hide_key(str(exc)))
    except APIConnectionError as exc:
        print("Could not reach DeepSeek. Check network/proxy/firewall.")
        print(hide_key(str(exc)))
    except Exception as exc:
        print(f"Unexpected error: {type(exc).__name__}")
        print(hide_key(str(exc)))


if __name__ == "__main__":
    main()
