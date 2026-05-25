"""Sida 1 — Varför: säljvinkeln i 60 sekunder.

Tre live-mätta statistikkort, fem mönster i tabellform, och en
jämförelse mot GPT-4 för exakt samma uppgift.
"""

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lib.ollama_client import (  # noqa: E402
    GPT4_BASELINE_MS,
    call_ollama_blocking,
    ping_ollama,
)
from lib.ui import render_sidebar  # noqa: E402

WARMUP_PROMPT = "Send email to anna@firma.se about the meeting being moved to 3pm"
WARMUP_TIMEOUT_S = 8  # kort timeout: sidan får inte hänga om Ollama är upptaget
FALLBACK_LATENCY_MS = 300  # typisk eval_duration warm på M-Mac


def warmup_latency() -> tuple[int | None, str | None]:
    """Snabb live-mätning av modellens `eval_duration`.

    Returnerar `eval_duration` (modellgenereringstid, oberoende av kö-tryck)
    om vi får svar inom WARMUP_TIMEOUT_S. Annars `(None, error)` så att
    UI:t kan visa en fallback-siffra utan att blockera sidan i flera minuter.

    Cachen lever i session_state och *cachar bara lyckade mätningar* — så
    ett tillfälligt timeout (t.ex. mitt under en träningskörning) hindrar
    inte sidan från att försöka igen vid nästa visning.
    """
    cached = st.session_state.get("warmup_latency_ms")
    if cached is not None:
        return cached, None

    status = ping_ollama()
    if not status.online:
        return None, "Ollama svarar inte"

    result = call_ollama_blocking(WARMUP_PROMPT, timeout=WARMUP_TIMEOUT_S)
    if not result.ok:
        return None, result.error

    st.session_state["warmup_latency_ms"] = result.latency_ms
    return result.latency_ms, None


def stat_card(value: str, label: str, sublabel: str = "") -> None:
    sublabel_html = (
        f"<div style='font-size:12px; color:#8b949e; margin-top:4px;'>{sublabel}</div>"
        if sublabel
        else ""
    )
    st.markdown(
        f"""
        <div style="border:1px solid #d0d7de; border-radius:12px; padding:24px;
                    background:#fff; box-shadow:0 1px 3px rgba(0,0,0,0.05);
                    height:140px; display:flex; flex-direction:column;
                    justify-content:center;">
          <div style="font-size:36px; font-weight:700; color:#0969da;">{value}</div>
          <div style="font-size:14px; color:#57606a; margin-top:4px;">{label}</div>
          {sublabel_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


render_sidebar()

st.title("Varför en lokal aktionsmodell?")
st.markdown(
    "FunctionGemma 270M, finetunad på 45 syntetiska exempel, kör lokalt i Ollama "
    "och producerar deterministisk strukturerad output. Inte en chattbott — "
    "**en byggsten**."
)

st.markdown("### Tre siffror som förändrar diskussionen")

with st.spinner("Mäter latens live mot Ollama …"):
    latency_ms, error = warmup_latency()

if latency_ms is not None:
    latency_value = f"{latency_ms} ms"
    latency_sub = "Ollamas `eval_duration` på din maskin, just nu."
else:
    latency_value = f"~{FALLBACK_LATENCY_MS} ms"
    latency_sub = "Typisk warm-mätning på M-Mac (live-mätning misslyckades)."

col1, col2, col3 = st.columns(3)
with col1:
    stat_card("278 MB", "Hela modellen, kvantiserad", "Q8_0 GGUF · ryms i RAM på vilken Mac som helst")
with col2:
    stat_card(latency_value, "Latens, prompt → function call", latency_sub)
with col3:
    stat_card("0 kr", "Per anrop", "Ingen API-faktura · ingen rate limit · ingen leverantörsrisk")

if error:
    cols = st.columns([3, 1])
    with cols[0]:
        st.warning(
            f"Live-mätningen misslyckades (`{error}`). Sannolikt för att Ollama "
            "är upptaget — t.ex. om en träning kör samtidigt och äter MPS-resurser. "
            "Siffran ovan är en typisk warm-mätning på M-Mac. Försök igen när "
            "Ollama är ledig."
        )
    with cols[1]:
        if st.button("Försök mäta igen", use_container_width=True):
            st.session_state.pop("warmup_latency_ms", None)
            st.rerun()

st.markdown("---")

st.markdown("### Fem mönster där en liten lokal modell vinner")
st.markdown(
    "*Lokal+liten* är inte bara billigare eller snabbare än cloud-LLM:er — "
    "det öppnar för **en annan kategori** av tillämpningar."
)

st.markdown(
    """
    | Mönster | Vad lokal+liten ger | Vad cloud-LLM:er är dåliga på |
    |---|---|---|
    | **Router** | <50 ms beslut om vart en query ska skickas | Kostar pengar bara för att *välja* |
    | **Gate / förfilter** | Stoppar 80 % av trafiken innan den blir dyr | Slösar tokens på trivialiteter |
    | **Strukturerare** | Fri text → JSON/CLI/API-anrop i alltid samma form | Format-drift mellan releaser |
    | **Sanerare** | PII/sekretess lämnar aldrig enheten | Compliance-mardröm |
    | **Offline-assistent** | Funkar i flyget / hos kunden / i fält | Kräver internet |
    """
)

st.info(
    "Demon på nästa sida (**Action live**) visar mönstret **Strukturerare** "
    "i praktiken. En tränad router-modell är nästa task i pipelinen — den blir "
    "en egen sida när den är klar."
)

st.markdown("---")

st.markdown("### Lokal action vs cloud-LLM — samma uppgift")

comparison_latency = latency_ms if latency_ms is not None else FALLBACK_LATENCY_MS
st.markdown(
    f"""
    | | **Lokal action (denna demo)** | **GPT-4 via API** |
    |---|---|---|
    | **Latens (prompt → tool call)** | {comparison_latency} ms | ≈ {GPT4_BASELINE_MS} ms (nätverk + serverkö) |
    | **Kostnad per 1 000 anrop** | 0 kr | ≈ 10–50 kr (beroende på prompt-längd) |
    | **Integritet** | Promptarna lämnar aldrig maskinen | Hela prompten skickas till leverantören |
    | **Kontrollerbarhet** | Vi äger vikter, schema och beteende | Leverantören kan byta modell när som helst |
    | **Offline** | Ja | Nej |
    | **Bredd** | Tre verktyg, exakt det vi tränat på | Allt — men ofta överdimensionerat för uppgiften |
    """
)

st.caption(
    "Tradeoffen är medveten: en 270M-modell *kan inte* resonera fritt. "
    "Men för en *avgränsad* tool-yta är den paradoxalt nog bättre än GPT-4 — "
    "deterministisk, snabb och förutsägbar."
)
