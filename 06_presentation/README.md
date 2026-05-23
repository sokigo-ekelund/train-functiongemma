# 06_presentation — Backup-presentation och talarmaterial

Backup-mapp för presentationsmaterial när repots Streamlit-app (`../05_demo/`)
inte räcker till — t.ex. om du behöver en deck inför en demo som inte kan
köras live.

## Tänkt innehåll

- **Slides** (Keynote/PowerPoint/PDF): övergripande budskap, arkitekturbild,
  träningspipeline (01 → 06), exempel på output, jämförelse mot stora cloud-modeller.
- **Talarmanus / nyckelpunkter**: kort prosa över varför en lokal aktionsmodell
  spelar roll i produkter (latens, kostnad, sekretess, offline) och vad publiken
  ska ta med sig.
- **Screenshots**: bilder från Streamlit-appen, terminal-output från
  `../04_smoke-tests/action/smoke_test.py`, exempel på function calls.
- **Säljpunkter**: tid (en eftermiddag), kostnad (0 kr), modellstorlek
  (~278 MB Q8_0), inga GPU-krav lokalt.

## När presentationen är levande

Streamlit-appen i `../05_demo/` är primärt presentationsmaterial. Den här
mappen är för tillfällen där en interaktiv demo inte är möjlig (icke-teknisk
publik, scen utan internet, en kort konferenstid där setup inte hinns med).
