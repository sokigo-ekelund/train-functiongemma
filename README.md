# FunctionGemma 270M – Finträning med custom tools

Ett **pedagogiskt fine-tuning-projekt**: vi tar [FunctionGemma 270M](https://huggingface.co/google/functiongemma-270m-it),
finjusterar den med LoRA till att producera function calls för tre verktyg —
`send_email`, `call_ai_api`, `chain_ai_then_email` — och visar hela kedjan
från syntetisk träningsdata till körande modell. Lokalt, utan cloud, utan GPU.

Första modellen heter `action`. Fler modeller (t.ex. `router/`) kan läggas
till som syskonmappar i samma struktur.

## Tre vägar att gå

Beroende på vad du vill, börja här:

| Jag vill... | Börja med |
|---|---|
| **Förstå hur det funkar** — pedagogisk genomgång av hela pipelinen | [`WALKTHROUGH.md`](WALKTHROUGH.md) |
| **Bara köra det** — kort recept per steg, gång 4+ | [`01_data-prep/README.md`](01_data-prep/README.md) → `02_training/` → `03_artefacts/` → `04_smoke-tests/` |
| **Sätta upp en ny dator** — system-beroenden, venv, scenarios | [`SETUP.md`](SETUP.md) |
| **Slå upp en term** (LoRA, GGUF, MPS …) | [`GLOSSARY.md`](GLOSSARY.md) |

## Projektstruktur

```
train-functiongemma/
├── README.md                           # Du är här
├── WALKTHROUGH.md                      # Pedagogisk genomgång av hela pipelinen
├── SETUP.md                            # Komma igång på en ny dator
├── GLOSSARY.md                         # Alfabetiskt uppslagsverk
├── AGENTS.md                           # Orientering för bidragsgivare / assistenter
├── requirements.txt                    # CLI-beroenden för export-skriptet
├── LICENSE
│
├── 01_data-prep/                       # Steg 1: Generera träningsdata
├── 02_training/                        # Steg 2: Finjustera LoRA-adapter
├── 03_artefacts/                       # Steg 3: Merge → GGUF / vLLM-modell
├── 04_smoke-tests/                     # Steg 4: Verifiera att modellen funkar
├── 05_demo/                            # Steg 5: Streamlit-app (start: ./05_demo/start.sh)
└── 06_presentation/                    # Steg 6: Backup-slides
```

Varje toppmapp har sin egen `README.md` med kort operativt recept för det
steget. Modell-state (data, träning, artefakter, smoke-tests) ligger i
per-modell-undermappar (idag bara `action/`).

## Vad följer med via `git clone`?

`git clone` ger dig **all kod, all dokumentation och träningsdatasetet**.
Det ger dig **inte** tränade vikter (`adapter_model.safetensors`),
`merged-model/` eller GGUF-filen — de är gitignorerade och återskapas på
den nya datorn (typiskt 5–15 min total tid på en M-serie Mac). Detaljer i
[`SETUP.md`](SETUP.md).

## Licens

Källkod och dokumentation under **MIT** — se [`LICENSE`](LICENSE).
