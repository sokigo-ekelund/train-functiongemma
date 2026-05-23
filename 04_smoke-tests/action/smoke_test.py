#!/usr/bin/env python3
"""
Smoke test: Call functiongemma-action via Ollama and display the generated email.

Verifies end-to-end that the trained action model is loaded in Ollama and emits
a parseable function call. Intended as a quick sanity check after import; the
interactive Streamlit demo lives under 05_demo/.

Usage:
    python 04_smoke-tests/action/smoke_test.py
    python 04_smoke-tests/action/smoke_test.py "Skicka mail till erik@test.se om att mötet flyttats till kl 15"
"""

import json
import re
import sys
import textwrap
import urllib.error
import urllib.request

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL = "functiongemma-action"
DEFAULT_PROMPT = "Send email to anna@example.com about the meeting moved to 3pm"


def call_ollama(prompt: str) -> str:
    payload = json.dumps({
        "model": MODEL,
        "prompt": prompt,
        "stream": False,
    }).encode()

    req = urllib.request.Request(
        OLLAMA_URL,
        data=payload,
        headers={"Content-Type": "application/json"},
    )

    try:
        with urllib.request.urlopen(req) as resp:
            data = json.loads(resp.read())
    except urllib.error.URLError as exc:
        sys.exit(f"Could not connect to Ollama at {OLLAMA_URL}\n"
                 f"Make sure Ollama is running (ollama serve).\n"
                 f"Error: {exc}")

    return data.get("response", "")


def parse_function_call(raw: str) -> tuple[str, dict[str, str]] | None:
    """Parse FunctionGemma native format into (function_name, {param: value})."""
    m = re.search(r"call:(\w+)\{(.+)\}", raw, re.DOTALL)
    if not m:
        return None

    func_name = m.group(1)
    params_str = m.group(2)

    params: dict[str, str] = {}
    for key, value in re.findall(r"(\w+):<escape>(.*?)<escape>", params_str, re.DOTALL):
        params[key] = value

    return func_name, params


def print_email_preview(params: dict[str, str]) -> None:
    recipient = params.get("recipient", params.get("to", "???"))
    subject = params.get("subject", "???")
    body = params.get("body", "")

    width = 52
    inner = width - 2

    wrapped_body = textwrap.fill(body, width=inner - 2)

    print()
    print(f"  ╔{'═' * (width - 2)}╗")
    print(f"  ║{'EMAIL PREVIEW (not sent)':^{width - 2}}║")
    print(f"  ╠{'═' * (width - 2)}╣")
    print(f"  ║  {'To:':<10}{recipient:<{inner - 12}}║")
    print(f"  ║  {'Subject:':<10}{subject:<{inner - 12}}║")
    print(f"  ╠{'═' * (width - 2)}╣")
    for line in wrapped_body.splitlines():
        print(f"  ║  {line:<{inner - 2}}║")
    print(f"  ╚{'═' * (width - 2)}╝")
    print()


def print_generic_call(func_name: str, params: dict[str, str]) -> None:
    print(f"\n  Function: {func_name}")
    for key, value in params.items():
        print(f"    {key}: {value}")
    print()


def main() -> None:
    prompt = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_PROMPT

    print(f"Prompt: {prompt}")
    print(f"Model:  {MODEL}")
    print("Calling Ollama...\n")

    raw = call_ollama(prompt)

    print(f"Raw response:\n  {raw.strip()}\n")

    result = parse_function_call(raw)
    if result is None:
        print("No function call detected in the response.")
        return

    func_name, params = result

    if func_name == "send_email":
        print_email_preview(params)
    else:
        print_generic_call(func_name, params)


if __name__ == "__main__":
    main()
