# 01_data-prep — Generera träningsdata

**Vad steget gör:** Producerar `training_data.jsonl` per modell — den fil
som träningssteget läser. Datan är syntetisk (vi skriver promptar och
function calls själva) och formaterad enligt OpenAI-style tool-format som
FunctionGemmas chat-template förväntar sig.

## Modeller

| Mapp | Modell | Notebook | Output |
|------|--------|----------|--------|
| [action/](action/) | Aktionsmodell (3 verktyg: `send_email`, `call_ai_api`, `chain_ai_then_email`) | `action/prepare_data.ipynb` | `action/training_data.jsonl` (~45 exempel) |

Framtida modeller (t.ex. `router/`) läggs som syskonmappar med samma layout.

## Köra

Från repo-roten (eller direkt i `01_data-prep/action/`):

```bash
jupyter lab 01_data-prep/action/prepare_data.ipynb
# Kör alla celler -> skriver training_data.jsonl i samma mapp
```

## Vad du behöver veta

- **OpenAI-style wrapper är obligatorisk.** Varje tool ska ha `{"type": "function", "function": {...}}`-strukturen, annars kraschar FunctionGemmas Jinja-template senare i träningen (`'dict object' has no attribute 'function'`). Se `../02_training/MAC-TRAINING.md` avsnitt 3 för bakgrund.
- **Syntetisk data räcker långt på 270M.** Vi behöver inte hundratals exempel — modellen lär sig formatet och generaliserar. 45 exempel ger rimliga function calls för både engelska och svenska promptar efter ~5–15 min träning.
- **Datan följer med i git.** `training_data.jsonl` är gitad eftersom den är liten och deterministisk; vikter och GGUF är det inte (se `../03_artefacts/`).

## Nästa steg

→ `../02_training/` — använd `training_data.jsonl` för att finjustera adaptern.
