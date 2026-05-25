"""Ollama-klient + FunctionGemma-parser för Streamlit-demon.

Parsern är en kopia av logiken i `04_smoke-tests/action/smoke_test.py` —
medvetet duplicerad så att smoke-testen förblir fristående utan
beroenden in i demon.

Förlängningarna jämfört med smoke-testen:
- `call_ollama_stream`: yieldar tokens en och en så att UI kan animera.
- `ping_ollama` + `get_model_info`: används av sidebar-statusen.
"""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Iterator

OLLAMA_BASE_URL = "http://localhost:11434"
OLLAMA_GENERATE_URL = f"{OLLAMA_BASE_URL}/api/generate"
OLLAMA_TAGS_URL = f"{OLLAMA_BASE_URL}/api/tags"
MODEL = "functiongemma-action"

# Håll modellen varm i Ollamas RAM under demon — annars unloadas den efter
# 5 min och nästa cold-load kan ta 30+ sekunder under resurspress (t.ex. om
# en träningsnotebook samtidigt äter MPS-minne).
KEEP_ALIVE = "30m"

# Cold-load kan vara långsam; warmupen får generös timeout. Vanliga anrop
# under demon klarar sig med default-timeouten.
DEFAULT_TIMEOUT_S = 60
WARMUP_TIMEOUT_S = 180

# Skyddsnät så modellen inte hänger appen om den råkar loopa på en luddig
# prompt. Ett rimligt function call är typiskt 50–150 tokens; 256 är god
# marginal utan att tillåta oändliga loopar.
MAX_TOKENS = 256

GPT4_BASELINE_MS = 1500


@dataclass
class GenerationResult:
    raw: str
    latency_ms: int  # eval_duration — ren modellgenereringstid
    total_ms: int  # total_duration — inkl. prompt-eval och Ollamas serverkö
    ok: bool
    error: str | None = None


@dataclass
class ModelStatus:
    online: bool
    model_name: str | None = None
    size_mb: int | None = None
    quantization: str | None = None
    parameter_size: str | None = None
    error: str | None = None


def _http_post_json(
    url: str, payload: dict, timeout: int = DEFAULT_TIMEOUT_S
) -> urllib.request.addinfourl:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    return urllib.request.urlopen(req, timeout=timeout)


def _ns_to_ms(ns: int | None) -> int:
    """Ollama rapporterar tider i nanosekunder; vi vill ha millisekunder."""
    return int((ns or 0) / 1_000_000)


def call_ollama_blocking(prompt: str, timeout: int = DEFAULT_TIMEOUT_S) -> GenerationResult:
    """Synkront anrop. Latens-siffrorna kommer från Ollamas egna mätningar
    (oberoende av nätverk och klient-dröjsmål)."""
    payload = {
        "model": MODEL,
        "prompt": prompt,
        "stream": False,
        "keep_alive": KEEP_ALIVE,
        "options": {"num_predict": MAX_TOKENS},
    }
    try:
        with _http_post_json(OLLAMA_GENERATE_URL, payload, timeout=timeout) as resp:
            data = json.loads(resp.read())
    except (urllib.error.URLError, TimeoutError) as exc:
        return GenerationResult(raw="", latency_ms=0, total_ms=0, ok=False, error=str(exc))

    return GenerationResult(
        raw=data.get("response", ""),
        latency_ms=_ns_to_ms(data.get("eval_duration")),
        total_ms=_ns_to_ms(data.get("total_duration")),
        ok=True,
    )


def call_ollama_stream(prompt: str) -> Iterator[tuple[str, tuple[int, int] | None]]:
    """Generator som yieldar (partial_text, (eval_ms, total_ms) | None).

    Sista yielden har (eval_ms, total_ms) satt — båda från Ollamas eget
    `done`-meddelande, alltså serverside-mätt. Klient-dröjsmål
    (slow-streaming-pausen i UI:t) räknas inte in.
    """
    payload = {
        "model": MODEL,
        "prompt": prompt,
        "stream": True,
        "keep_alive": KEEP_ALIVE,
        "options": {"num_predict": MAX_TOKENS},
    }
    accumulated = ""

    try:
        with _http_post_json(OLLAMA_GENERATE_URL, payload) as resp:
            for line in resp:
                if not line:
                    continue
                try:
                    chunk = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if chunk.get("done"):
                    eval_ms = _ns_to_ms(chunk.get("eval_duration"))
                    total_ms = _ns_to_ms(chunk.get("total_duration"))
                    yield accumulated, (eval_ms, total_ms)
                    return
                token = chunk.get("response", "")
                if token:
                    accumulated += token
                    yield accumulated, None
    except (urllib.error.URLError, TimeoutError):
        yield accumulated, (0, 0)


def ping_ollama() -> ModelStatus:
    """Kontrollerar att Ollama svarar och att vår modell är importerad."""
    try:
        with urllib.request.urlopen(OLLAMA_TAGS_URL, timeout=2) as resp:
            data = json.loads(resp.read())
    except (urllib.error.URLError, TimeoutError) as exc:
        return ModelStatus(online=False, error=str(exc))

    for model in data.get("models", []):
        name = model.get("name", "")
        if name.startswith(MODEL):
            details = model.get("details", {})
            return ModelStatus(
                online=True,
                model_name=name,
                size_mb=round(model.get("size", 0) / 1024 / 1024),
                quantization=details.get("quantization_level"),
                parameter_size=details.get("parameter_size"),
            )

    return ModelStatus(online=False, error=f"Modell '{MODEL}' hittades inte i Ollama")


def parse_function_call(raw: str) -> tuple[str, dict[str, str]] | None:
    """Parsa FunctionGemmas native format → (function_name, {param: value})."""
    m = re.search(r"call:(\w+)\{(.+)\}", raw, re.DOTALL)
    if not m:
        return None

    func_name = m.group(1)
    params_str = m.group(2)

    params: dict[str, str] = {}
    for key, value in re.findall(r"(\w+):<escape>(.*?)<escape>", params_str, re.DOTALL):
        params[key] = value

    return func_name, params
