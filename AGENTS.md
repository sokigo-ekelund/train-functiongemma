# AGENTS.md – orientering för kodassistenter

Det här repot är ett **pedagogiskt fine-tuning-projekt**: vi tar en pytteliten språkmodell (FunctionGemma 270M) och tränar den till att göra något specifikt, och visar upp hela kedjan från datainsamling till körande demo. Repot är organiserat efter pipelinens steg på toppnivå:

```
01_data-prep/   → 02_training/   → 03_artefacts/   → 04_smoke-tests/   → 05_demo/   → 06_presentation/
```

Varje steg har sin egen `README.md` som förklarar vad steget gör. Inom de steg där modell-state lever (`01_` t.o.m. `04_`) finns en **mapp per modell** (i dag bara `action/`). `05_demo/` och `06_presentation/` är delade gränssnitt utan modellunderindelning.

Den första (och i dag enda) modellen heter **action**: en lokal aktionsmodell som producerar function calls till tre verktyg — `send_email`, `call_ai_api`, `chain_ai_then_email`. Träningsdata är syntetisk, OpenAI-style tool-format. FunctionGemma kräver en **specifik chat template** med specialtokens (se `02_training/MAC-TRAINING.md` / `02_training/COLAB-TRAINING.md` för detaljer och gotchas).

## Första gången på en ny maskin

Om du arbetar i en färsk klon (t.ex. efter `git clone` på en annan Mac), börja med **`SETUP.md`** i roten. Den listar systemberoenden, venv-uppsättning och scenario A/B/C (köra demo / träna om / exportera till Ollama).

**Vikter och stora artefakter ligger inte i repot** (gitignorerade). Förvänta dig att dessa saknas på en ren klon och måste återskapas:

- `03_artefacts/action/adapter-mac/adapter_model.safetensors` + tokenizer-filer → träna via `02_training/action/train_mac.ipynb`
- `03_artefacts/action/merged-model/` → kör `python 02_training/export_to_ollama.py --adapter mac`
- `03_artefacts/action/functiongemma-action-Q8_0.gguf` → llama.cpp-konvertering (se `03_artefacts/EXPORT-OLLAMA.md`)
- `llama.cpp/` → klonas separat vid behov

**Designval (medvetet):** vi pushar inte vikter till repot — varken via Git LFS, HF Hub eller Releases. Träningen är snabb nog att köras om från `01_data-prep/<modell>/training_data.jsonl` på en ny maskin. Föreslå inte att lägga vikter i repot utan att projektet uttryckligen byter spår.

**Om användaren ber dig "kratta manegen" / "sätta upp miljön" / "bootstrap" på en ny dator:** följ `SETUP.md` i ordning — verifiera systemberoenden, skapa `.venv`, installera `requirements.txt`, och kör Scenario B (träna om) som standard. Pausa och fråga vid val som kräver användaren (t.ex. JupyterLab Desktop vs `jupyter lab` i venv, eller om de vill hoppa direkt till Scenario C/export). Färdig prompt-mall finns i `SETUP.md` under "Färdig prompt till Cursor".

## Teknikval (definierade)

Dessa val är medvetna; introducera inte **MLX**, **JAX** eller andra Mac-ramverk i träningspipen utan att projektet uttryckligen byter spår.

| Område | Val |
|--------|-----|
| **Basmodell** | `unsloth/functiongemma-270m-it` (FunctionGemma 270M IT; samma som i `02_training/export_to_ollama.py`). |
| **Finjustering** | LoRA (PEFT); en modell per mapp under `01_`/`02_`/`03_`/`04_`, separata adapters per plattform (`adapter-mac/`, `adapter-colab/`). |
| **Mac-träning** | **PyTorch** på **MPS** (Apple Silicon), **transformers** + **PEFT**, **HuggingFace Trainer**, **float32** (MPS), optimizer **adamw_torch**. Ingen Unsloth, **ingen MLX**. |
| **Colab-träning** | **Unsloth** + **trl** (`SFTTrainer`), **CUDA**, **float16**, **adamw_8bit** (bitsandbytes). |
| **Export / merge** | Python-skript med **transformers** + **peft** (`02_training/export_to_ollama.py`) → katalog **`03_artefacts/action/merged-model/`**. |
| **Lokal inferens (dokumenterat)** | **Ollama** + **GGUF** (via llama.cpp-konvertering enligt `03_artefacts/EXPORT-OLLAMA.md`), eller **vLLM** mot mergad HF-modell (`03_artefacts/EXPORT-VLLM.md`). |
| **Smoke-test / runtime-verifiering** | `04_smoke-tests/action/smoke_test.py`: **stdlib** (`urllib`) mot Ollamas HTTP-API — ingen separat inference-stack i repot. |
| **Demo** | Streamlit-app i `05_demo/` (kör med `./05_demo/start.sh`). Anropar lokal Ollama via stdlib-urllib. Två sidor i dag: *Varför* (säljvinkel + live-mätt latens) och *Action live* (streamad rå output + parsad function call + simulerat sidoeffekt-kort). |

Versionspinnar och kända begränsningar (t.ex. MPS och fp16) finns i `02_training/MAC-TRAINING.md` och `02_training/COLAB-TRAINING.md`.

## Katalogupplägg

Repot följer pipelinens livscykel. Nya modeller (t.ex. `router/`, `klassificerare/`) läggs till som syskonmappar bredvid `action/` i `01_`–`04_`.

| Sökväg | Roll |
|--------|------|
| `SETUP.md` | Komma igång på en ny dator (transport via GitHub, scenario A/B/C). |
| `requirements.txt` | CLI-beroenden för `02_training/export_to_ollama.py`. Träningsnotebooks installerar sina egna paket. |
| `01_data-prep/` | **Steg 1 — Dataförberedelse.** Per-modell-mappar med notebook och utdata-jsonl. |
| `01_data-prep/action/prepare_data.ipynb` | Genererar `training_data.jsonl` för action-modellen. |
| `01_data-prep/action/training_data.jsonl` | Träningsdata för action-modellen (JSONL, OpenAI-style tool-format). |
| `02_training/` | **Steg 2 — Finjustering.** Plattformsguider, exportskript och per-modell-undermappar. |
| `02_training/MAC-TRAINING.md` | Mac-guide: stack, filer, kritiska insikter. |
| `02_training/COLAB-TRAINING.md` | Colab-guide + skillnader mot Mac. |
| `02_training/export_to_ollama.py` | Mergar vald LoRA med basmodell → `03_artefacts/action/merged-model/`. Flagga: `--adapter mac` eller `--adapter colab`. Paths är repo-relativa, så det fungerar oavsett CWD. |
| `02_training/action/train_mac.ipynb` | Träning på Mac (MPS, PEFT, float32). LoRA-output: `03_artefacts/action/adapter-mac/`. |
| `02_training/action/train_colab.ipynb` | Träning på Colab (CUDA, Unsloth, fp16). LoRA-output (efter nedladdning + uppackning): `03_artefacts/action/adapter-colab/`. |
| `02_training/action/Modelfile` | Ollama-import för action-modellen efter GGUF-konvertering. |
| `03_artefacts/` | **Steg 3 — Artefakter.** Adapters (metadata gitad, vikter gitignored), merged-model och GGUF (allt under per-modell-undermapp, allt utom adapter-metadata gitignored). |
| `03_artefacts/EXPORT-OLLAMA.md` | Fullständig export till Ollama (inkl. **patch av tokenizer/special tokens** – nödvändigt för korrekt beteende). |
| `03_artefacts/EXPORT-VLLM.md` | Serving med vLLM från mergad HF-modell (ingen GGUF). |
| `04_smoke-tests/` | **Steg 4 — Verifiering.** Snabba end-to-end-test per modell. |
| `04_smoke-tests/action/smoke_test.py` | CLI-skript: anropar Ollama (`functiongemma-action`) och visar parsad function call som ett mejl-preview-kort. |
| `04_smoke-tests/action/test_smoke.py` | Unit-tester för parser och utskrift (`unittest`, inga externa beroenden, kräver inte körande Ollama). |
| `05_demo/` | **Steg 5 — Demo.** Streamlit-app med en sida per modell. I dag: *Varför* och *Action live* för action-modellen. |
| `05_demo/start.sh` | Wrapper som kontrollerar Ollama, modell och venv innan Streamlit dras igång. Default port 8501; egen port med `./05_demo/start.sh 8765`. |
| `05_demo/app.py` | Entry-punkt som listar sidorna via `st.navigation`. Sidorna ligger i `views/` (inte `pages/`, det skulle auto-detekteras och skriva över titlarna). |
| `05_demo/views/` | Sidorna: `varfor.py` (säljvinkel + live-mätt latens) och `action_live.py` (streamad rå output + parsad function call). |
| `05_demo/lib/` | Delade helpers: `ollama_client.py` (HTTP + parser), `ui.py` (sidebar + sidoeffekt-kort), `examples.py` (förinställda prompts). |
| `05_demo/requirements-demo.txt` | Beroenden för Streamlit-appen — separat från CLI-beroenden i `requirements.txt`. |
| `06_presentation/` | **Steg 6 — Presentation.** Backup-material (slides, talarmanus) för tillfällen då Streamlit-appen inte räcker till. |

**Kopior av adapter-filer** (t.ex. `chat_template.jinja`, `adapter_config.json`) finns både under `adapter-mac/` och `adapter-colab/` – de motsvarar olika träningskörningar, inte dubbletter av samma koncept.

## Rekommenderat arbetsflöde

1. **Välj modell:** Arbeta i en specifik undermapp (idag bara `action/`).
2. **Data:** Kör `01_data-prep/action/prepare_data.ipynb` → uppdaterar `01_data-prep/action/training_data.jsonl`.
3. **Träning:** Välj **antingen** `02_training/action/train_mac.ipynb` **eller** `02_training/action/train_colab.ipynb` beroende på hårdvara. Båda skriver sin adapter till `03_artefacts/action/adapter-{mac|colab}/`.
4. **Export:** `python 02_training/export_to_ollama.py --adapter mac` (eller `--adapter colab`) → `03_artefacts/action/merged-model/`. Följ sedan `03_artefacts/EXPORT-OLLAMA.md` eller `03_artefacts/EXPORT-VLLM.md`.
5. **Röktest:** Med Ollama-modellen importerad, `python 04_smoke-tests/action/smoke_test.py` (kräver körande Ollama).

## Att lägga till en ny modell

För en ny modell, t.ex. `router`:

1. Skapa syskonmappar under varje steg där modell-state lever: `01_data-prep/router/`, `02_training/router/`, `03_artefacts/router/`, `04_smoke-tests/router/`. Lägg samma typ av filer som under `action/` (`prepare_data.ipynb`, `training_data.jsonl`, `train_mac.ipynb`, `train_colab.ipynb`, `Modelfile`, smoke-test).
2. Träna en separat LoRA-adapter (`adapter-mac/`, `adapter-colab/`) — vi kombinerar inte modeller i samma adapter.
3. Utöka `02_training/export_to_ollama.py` med en `--task action|router`-flagga när det behövs (idag bara action; flaggan dokumenterad i scriptets docstring).
4. Importera modellen till Ollama som t.ex. `functiongemma-router` — varje modell får sin egen Ollama-modell eftersom Ollama inte stöder runtime-byte av LoRA-adapter.
5. Lägg till en sida i `05_demo/views/` (registrera den i `app.py`:s `st.navigation`) och uppdatera `06_presentation/` om det påverkar narrativet.

## Konventioner för ändringar

- **Träningsdata / format:** Ändringar i `01_data-prep/<modell>/prepare_data.ipynb` ska vara konsistenta med FunctionGemmas förväntade roller och tool-format (OpenAI-style wrapper); se befintliga guider innan du ändrar hur meddelanden eller tool calls serialiseras.
- **Notebook vs script:** Kärnträning sker i notebooks; `02_training/export_to_ollama.py` och `04_smoke-tests/action/smoke_test.py` är avsedda för CLI och automation.
- **Dokumentation:** Övergripande översikt i `README.md`; pipelinens helhet och designval i `AGENTS.md`; per-steg-detaljer i respektive `0X_*/README.md`; plattforms- och export-detaljer i `02_training/*-TRAINING.md` och `03_artefacts/EXPORT-*.md`.

## Språk

Kod, mappnamn och tekniska termer är **engelska** (action, router, smoke-tests). Användarorienterad prosa och commit-meddelanden är **svenska** om inget annat anges i projektet.
