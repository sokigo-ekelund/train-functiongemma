#!/usr/bin/env bash
# Startar Streamlit-demon för functiongemma-action.
#
# Kollar att Ollama kör, att modellen är importerad och att venv är
# uppsatt — innan Streamlit dras igång. Felmeddelandena pekar mot
# rätt dokumentation om något saknas.
#
# Användning:
#   ./05_demo/start.sh          # default port 8501 (Streamlits standard)
#   ./05_demo/start.sh 8765     # egen port

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

PORT="${1:-8501}"
OLLAMA_URL="http://localhost:11434"
MODEL="functiongemma-action"

say() { printf '%s\n' "$*" >&2; }
die() { say "ERROR: $*"; exit 1; }

say "→ Kontrollerar Ollama (${OLLAMA_URL}) …"
if ! curl -fsS --max-time 3 "${OLLAMA_URL}/api/tags" > /tmp/_ollama_tags.json 2>/dev/null; then
    die "Ollama svarar inte på ${OLLAMA_URL}. Starta med 'ollama serve' eller öppna Ollama.app."
fi

if ! grep -q "\"${MODEL}" /tmp/_ollama_tags.json; then
    die "Modellen '${MODEL}' är inte importerad i Ollama. Se 03_artefacts/EXPORT-OLLAMA.md."
fi
rm -f /tmp/_ollama_tags.json

say "→ Kontrollerar Python-venv …"
if [ ! -x .venv/bin/streamlit ]; then
    if [ ! -d .venv ]; then
        die "Hittar inte .venv i repo-roten. Se SETUP.md."
    fi
    say "→ Installerar Streamlit-beroenden i .venv …"
    .venv/bin/pip install -q -r 05_demo/requirements-demo.txt
fi

say "→ Startar Streamlit på http://localhost:${PORT}"
say "  (Ctrl+C för att stoppa)"
exec .venv/bin/streamlit run 05_demo/app.py \
    --server.port "${PORT}" \
    --browser.gatherUsageStats false
