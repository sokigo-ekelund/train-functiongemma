# 05_demo — Interaktiv demo

Streamlit-app som låter publiken testa de tränade modellerna live. Tänkt
slutprodukt för demos på möten, presentationer och konferenser där en
interaktiv visning slår en statisk slide.

## Status

**Inte byggd än.** Den här mappen är för närvarande bara en placeholder med
beroendelista (`requirements-demo.txt`). När appen byggs hamnar koden här,
med en sida per modell (`action`, framtida `router`, osv).

För enkel CLI-verifiering att modellen funkar mot Ollama, se
`../04_smoke-tests/action/smoke_test.py`.

## Planerad design

| Aspekt | Val |
|--------|-----|
| **Framework** | Streamlit (snabb iteration, en fil per sida) |
| **Multipage** | En sida per modell — `action/`, framtida `router/` |
| **Inferens** | Anrop mot lokal Ollama via HTTP (samma stack som smoke-testen) |
| **Innehåll per sida** | Översikt → exempel-prompts → fritextinput → visualiserad function call |

## Filer

| Fil | Roll |
|-----|------|
| `requirements-demo.txt` | Beroenden för Streamlit-appen (separat från CLI-beroenden i `../requirements.txt`). Listas när appen börjar byggas. |

## När appen finns

Förväntat körkommando (från repo-roten):

```bash
pip install -r 05_demo/requirements-demo.txt
streamlit run 05_demo/app.py
```

Kräver att `functiongemma-action` (och eventuella framtida modeller) är
importerade i Ollama — se `../03_artefacts/EXPORT-OLLAMA.md`.

## Relation till de andra stegen

- **`../04_smoke-tests/`** — CLI/unittest. Snabb verifiering att modellen
  laddar och svarar korrekt. Inget UI.
- **`05_demo/`** (det här steget) — interaktiv app för live-demonstration.
- **`../06_presentation/`** — backup-slides när den interaktiva demon inte
  går att köra (offline-konferens, kort tid, icke-teknisk publik).
