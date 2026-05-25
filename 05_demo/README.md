# 05_demo — Interaktiv Streamlit-demo

Live-demo av `functiongemma-action` för CTO-/produktpublik. Två sidor:
*Varför* (säljvinkeln + live-mätta nyckeltal) och *Action live* (modellen
gör ett verktygsanrop framför publiken med streamad rå output).

## Snabbstart

```bash
./05_demo/start.sh
```

Scriptet kontrollerar att Ollama kör, att `functiongemma-action` är
importerad, och att `.venv/` är uppsatt med Streamlit — innan appen
startas på `http://localhost:8501`. Egen port: `./05_demo/start.sh 8765`.

Om du hellre kör Streamlit direkt:

```bash
pip install -r 05_demo/requirements-demo.txt
streamlit run 05_demo/app.py
```

Båda förutsätter att Ollama svarar på `localhost:11434` och att
`functiongemma-action` är importerad — se
[`../03_artefacts/EXPORT-OLLAMA.md`](../03_artefacts/EXPORT-OLLAMA.md).

## Sidor

| Sida | Mål | Innehåll |
|------|-----|----------|
| **Varför** (`views/varfor.py`) | Säljvinkel på 60 sekunder | Tre live-mätta nyckeltal (storlek, latens, kostnad), fem mönster där en liten lokal modell vinner, jämförelse mot GPT-4 för samma uppgift. |
| **Action live** (`views/action_live.py`) | Visa modellen *göra* något på <100 ms | Tre förinställda prompts + fritextfält. Streamar rå output, parsar function call, renderar simulerat sidoeffekt-kort (mejl-preview, API-anrop, kedja). |

En tredje sida — **Action som router** — är planerad och blir aktuell
när `functiongemma-router` finns som egen Ollama-modell. Tills dess
nämns router-mönstret bara i texten på *Varför*-sidan.

## Filer

```
05_demo/
├── README.md                  ← denna fil
├── start.sh                   ← startar appen efter förkontroller
├── requirements-demo.txt      ← streamlit
├── app.py                     ← entry-punkt, st.navigation
├── views/                     ← (inte `pages/` — det skulle auto-detekteras
│   │                            av Streamlit och skriva över våra titlar)
│   ├── varfor.py              ← Sida 1
│   └── action_live.py         ← Sida 2
└── lib/
    ├── ollama_client.py       ← Ollama-anrop (streaming + blocking) + parser
    ├── ui.py                  ← sidebar, statistikkort, sidoeffekt-kort
    └── examples.py            ← förinställda prompts
```

## Designval

| Aspekt | Val | Motivering |
|--------|-----|------------|
| **Framework** | Streamlit (`st.navigation`-API) | Snabb iteration, en fil per sida, multipage utan extra bibliotek. |
| **Inferens** | Lokal Ollama via `urllib` (stdlib) | Samma stack som smoke-testen, inga extra paket. |
| **Sidoeffekter** | Mockade (mejl-preview, API-anrop-kort) | Ingen riktig SMTP, inga API-nycklar, inga externa beroenden under demon. |
| **Latensmätning** | Warmup-anrop vid första visning av *Varför* + live-mätning på varje körning | Ärligt: siffrorna kommer från användarens egen maskin, just nu. |
| **Demo-läge** | Toggle i sidebar lägger 50 ms per token | Modellen svarar så snabbt att publiken inte hinner uppfatta att den genererar — slow streaming gör det synligt. |

## Sidebar (gemensam för alla sidor)

- **Modell-status** med live ping mot `/api/tags` (cachad 10 s)
- **Senaste latens** + **kumulativ tid sparat vs GPT-4-baseline** (1 500 ms)
- **Toggle** för långsam streaming

## Relation till andra steg

- [`../04_smoke-tests/action/`](../04_smoke-tests/action/) — CLI-verifiering att modellen laddar. Använd det för snabb sanity check innan demon.
- [`../06_presentation/`](../06_presentation/) — backup-slides om Streamlit-demon inte är möjlig (offline-konferens, kort tid, icke-teknisk publik).

## Backup inför live-demo

Streamlit + Ollama är generellt stabilt, men inför skarpa demos:

1. Kör *Varför* + en *Action live*-prompt **innan** publiken kommer in — då är warmup-cachen varm och första körningen visar realistisk latens.
2. Ha screenshots i `../06_presentation/screenshots/` av varje sida i lyckat tillstånd. Om Ollama tappar anslutning under demon, byt till slides utan att tappa tråden.
