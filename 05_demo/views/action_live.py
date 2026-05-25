"""Sida 2 — Action live: huvuddemot.

Tre förinställda prompts + fritextfält. När en prompt körs:
1. Streamar rå output från Ollama (slow-streaming om demo-läget är på)
2. Parsar function call
3. Renderar simulerat sidoeffekt-kort
4. Bokför latens i sidebaren
"""

import sys
import time
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lib.examples import PRESETS  # noqa: E402
from lib.ollama_client import call_ollama_stream, parse_function_call  # noqa: E402
from lib.ui import (  # noqa: E402
    record_call,
    render_api_card,
    render_chain_card,
    render_email_preview,
    render_generic_call,
    render_sidebar,
)


def stream_to_placeholder(prompt: str, placeholder, slow: bool) -> tuple[str, int, int]:
    """Skickar prompten till Ollama och uppdaterar `placeholder` token för token.

    Returnerar (raw_text, eval_ms, total_ms).
    """
    accumulated = ""
    eval_ms = 0
    total_ms = 0
    prev_len = 0

    for partial, final_timings in call_ollama_stream(prompt):
        if slow and len(partial) > prev_len:
            time.sleep(0.05)
        accumulated = partial
        prev_len = len(partial)
        placeholder.code(
            accumulated or "(väntar på första token …)",
            language="text",
            wrap_lines=True,
        )
        if final_timings is not None:
            eval_ms, total_ms = final_timings

    return accumulated, eval_ms, total_ms


def render_result(raw: str, eval_ms: int, total_ms: int) -> None:
    record_call(eval_ms)

    st.markdown("#### Resultat")
    cols = st.columns([1, 1, 1])
    with cols[0]:
        st.metric(
            "Modelltid",
            f"{eval_ms} ms",
            help=(
                "Ollamas `eval_duration` — tiden modellen själv genererar tokens. "
                "Detta är 'modellens hastighet', oberoende av andra processer "
                "som äter MPS."
            ),
        )
    with cols[1]:
        st.metric(
            "Totaltid",
            f"{total_ms} ms",
            help=(
                "Ollamas `total_duration` — inkluderar prompt-eval och eventuell "
                "serverkö. Skiljer sig mycket från modelltiden om Ollama är "
                "pressade (t.ex. om en träning kör samtidigt)."
            ),
        )
    with cols[2]:
        st.metric("Tecken genererade", f"{len(raw)}")

    parsed = parse_function_call(raw)
    if parsed is None:
        st.error(
            "Kunde inte parsa något function call ur svaret. "
            "Kontrollera att special tokens är CONTROL i GGUF "
            "(`03_artefacts/EXPORT-OLLAMA.md` steg 3)."
        )
        return

    func_name, params = parsed

    st.markdown("#### Strukturerat verktygsanrop")
    st.markdown(
        f"**Verktyg:** `{func_name}`  ·  **{len(params)} argument** parsade ur rå output."
    )

    st.markdown("#### Simulerad sidoeffekt")
    if func_name == "send_email":
        render_email_preview(params)
    elif func_name == "call_ai_api":
        render_api_card(params)
    elif func_name == "chain_ai_then_email":
        render_chain_card(params)
    else:
        render_generic_call(func_name, params)


render_sidebar()

st.title("Action live")
st.markdown(
    "Prompten går till lokal Ollama (`functiongemma-action`). "
    "Modellen producerar ett strukturerat verktygsanrop i FunctionGemmas native "
    "format. Vi visar **rå output**, **parsad struktur** och en **simulerad "
    "sidoeffekt** — ingen riktig SMTP, ingen riktig molnkostnad."
)

st.markdown("### Välj exempel eller skriv eget")

cols = st.columns(len(PRESETS))
for col, preset in zip(cols, PRESETS):
    with col:
        if st.button(preset.label, use_container_width=True, key=f"preset_{preset.label}"):
            st.session_state["pending_prompt"] = preset.prompt
            st.session_state["pending_description"] = preset.description

prompt = st.text_area(
    "Egen prompt (eller välj exempel ovan)",
    value=st.session_state.get("pending_prompt", ""),
    height=80,
    placeholder="Skriv en uppgift — engelska fungerar bäst med denna modell.",
)

description = st.session_state.pop("pending_description", None)
if description:
    st.caption(description)

st.session_state["pending_prompt"] = prompt

run = st.button(
    "Kör prompten",
    type="primary",
    disabled=not prompt.strip(),
    use_container_width=False,
)

if run and prompt.strip():
    slow = st.session_state.get("demo_mode", True)

    st.markdown("#### Rå output från modellen")
    st.caption(
        "FunctionGemmas native format. Special tokens (`<start_function_call>`, "
        "`<escape>`, …) är de som gör modellen *deterministisk* — vanlig Gemma "
        "har dem inte."
    )
    placeholder = st.empty()

    raw, eval_ms, total_ms = stream_to_placeholder(prompt.strip(), placeholder, slow=slow)

    if not raw:
        st.error(
            "Ingen output från Ollama. Kontrollera att Ollama kör på "
            "`localhost:11434` och att `functiongemma-action` är importerad."
        )
    else:
        render_result(raw, eval_ms, total_ms)

st.markdown("---")
st.caption(
    "Tips för demo: använd toggeln *Långsam streaming* i sidebaren för att se "
    "modellen generera token-för-token. I full hastighet svarar den oftast på "
    "under 100 ms — så snabbt att publiken inte hinner uppfatta att den jobbar."
)
