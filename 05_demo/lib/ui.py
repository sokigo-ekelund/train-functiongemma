"""Gemensamma UI-byggblock: sidebar, sidoeffekt-kort, statistikkort.

Allt här är ren rendering — ingen logik mot Ollama (den ligger i
ollama_client.py). Funktionerna tar redan parsad data och producerar
Streamlit-element.
"""

from __future__ import annotations

import streamlit as st

from .ollama_client import GPT4_BASELINE_MS, ModelStatus, ping_ollama


def init_session_state() -> None:
    """Initierar session_state-nycklar som flera sidor delar på."""
    st.session_state.setdefault("last_latency_ms", None)
    st.session_state.setdefault("saved_ms_vs_gpt4", 0)
    st.session_state.setdefault("call_count", 0)
    st.session_state.setdefault("demo_mode", True)


def record_call(latency_ms: int) -> None:
    """Bokför en lyckad körning så sidebaren kan visa kumulativ statistik."""
    st.session_state["last_latency_ms"] = latency_ms
    st.session_state["call_count"] += 1
    saved = max(0, GPT4_BASELINE_MS - latency_ms)
    st.session_state["saved_ms_vs_gpt4"] += saved


@st.cache_data(ttl=10, show_spinner=False)
def _cached_ping() -> ModelStatus:
    return ping_ollama()


def render_sidebar() -> None:
    """Status, latens-räknare och demo-toggle. Anropas från varje sida."""
    init_session_state()

    with st.sidebar:
        st.markdown("### Modell")
        status = _cached_ping()

        if status.online:
            st.success(f"{status.model_name}")
            st.caption(
                f"{status.size_mb} MB · {status.quantization} · "
                f"{status.parameter_size} parametrar"
            )
        else:
            st.error("Ollama svarar inte")
            st.caption(status.error or "Starta med `ollama serve`")

        st.markdown("---")
        st.markdown("### Live-statistik")

        last_latency = st.session_state.get("last_latency_ms")
        latency_display = f"{last_latency} ms" if last_latency is not None else "—"
        st.metric(
            "Senaste modelltid",
            latency_display,
            help="Ollamas `eval_duration` — modellens egen genereringstid.",
        )

        saved_seconds = st.session_state["saved_ms_vs_gpt4"] / 1000
        st.metric(
            f"Sparat vs GPT-4 ({st.session_state['call_count']} anrop)",
            f"{saved_seconds:,.1f} s".replace(",", " "),
            help=(
                f"Estimat: GPT-4 ≈ {GPT4_BASELINE_MS} ms per anrop. "
                "Räknar (1500 − modelltid) per körning."
            ),
        )

        st.markdown("---")
        st.markdown("### Demo")
        st.session_state["demo_mode"] = st.toggle(
            "Långsam streaming",
            value=st.session_state["demo_mode"],
            help="Lägger 80 ms per token så publiken hinner se genereringen.",
        )

        st.markdown("---")
        st.caption(
            "FunctionGemma 270M, finetunad på 45 syntetiska exempel. "
            "Inferens: lokal Ollama, ingen molnkostnad."
        )


def render_email_preview(params: dict[str, str]) -> None:
    """Mejl-preview-kort. Inspirerat av ASCII-rutan i smoke-testen."""
    recipient = params.get("recipient", params.get("to", "—"))
    subject = params.get("subject", "—")
    body = params.get("body", "")

    st.markdown(
        f"""
        <div style="border:1px solid #d0d7de; border-radius:8px; padding:0;
                    background:#fff; box-shadow:0 1px 3px rgba(0,0,0,0.05);">
          <div style="background:#f6f8fa; border-bottom:1px solid #d0d7de;
                      padding:8px 16px; border-radius:8px 8px 0 0;
                      font-size:12px; color:#57606a; letter-spacing:0.4px;">
            EMAIL PREVIEW (not sent)
          </div>
          <div style="padding:16px;">
            <div style="font-size:13px; color:#57606a;">Till</div>
            <div style="margin-bottom:8px; font-family:monospace;">{recipient}</div>
            <div style="font-size:13px; color:#57606a;">Ämne</div>
            <div style="margin-bottom:12px; font-weight:600;">{subject}</div>
            <div style="border-top:1px solid #eaeef2; padding-top:12px;
                        white-space:pre-wrap; color:#1f2328;">{body}</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_api_card(params: dict[str, str]) -> None:
    """Kort som visar 'skulle ha anropat extern AI-API'."""
    provider = params.get("provider", "—").lower()
    prompt = params.get("prompt", "")

    provider_label = {
        "openai": "OpenAI · GPT-4o",
        "anthropic": "Anthropic · Claude Sonnet 4.5",
        "google": "Google · Gemini 2.5",
    }.get(provider, f"{provider.capitalize()} (okänd)")

    st.markdown(
        f"""
        <div style="border:1px solid #d0d7de; border-radius:8px; padding:0;
                    background:#fff; box-shadow:0 1px 3px rgba(0,0,0,0.05);">
          <div style="background:#fff8e6; border-bottom:1px solid #d0d7de;
                      padding:8px 16px; border-radius:8px 8px 0 0;
                      font-size:12px; color:#57606a; letter-spacing:0.4px;">
            API CALL (simulerad, ingen riktig molnkostnad)
          </div>
          <div style="padding:16px;">
            <div style="font-size:13px; color:#57606a;">Leverantör</div>
            <div style="margin-bottom:8px; font-weight:600;">{provider_label}</div>
            <div style="font-size:13px; color:#57606a;">Prompt skickad</div>
            <div style="border-top:1px solid #eaeef2; padding-top:8px; margin-top:8px;
                        white-space:pre-wrap; font-family:monospace; font-size:13px;
                        color:#1f2328;">{prompt}</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_chain_card(params: dict[str, str]) -> None:
    """Kedja: AI-API → mejl. Visar båda korten staplade."""
    api_params = {
        "provider": params.get("provider", "—"),
        "prompt": params.get("prompt", ""),
    }
    email_params = {
        "recipient": params.get("recipient", "—"),
        "subject": "Genererat av AI (förhandsvisning)",
        "body": "(innehållet skulle genereras av AI-anropet ovan)",
    }

    render_api_card(api_params)
    st.markdown(
        "<div style='text-align:center; font-size:24px; color:#57606a;'>↓</div>",
        unsafe_allow_html=True,
    )
    render_email_preview(email_params)


def render_generic_call(func_name: str, params: dict[str, str]) -> None:
    """Fallback om modellen genererar ett okänt verktyg."""
    st.info(f"Verktyg: `{func_name}`")
    st.json(params)
