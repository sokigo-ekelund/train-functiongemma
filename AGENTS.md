# AGENTS.md – orientering för kodassistenter

Det här repot är organiserat efter projektets livscykel: **`training/`** för att bygga modellen, **`demo/`** för att använda den, **`ppt/`** för att presentera den. Inom `training/` är upplägget en monorepo med **en mapp per tillämpning** under `training/tasks/`. Första tillämpningen är `aktor` — modellen lär sig tre egna verktyg: `send_email`, `call_ai_api`, `chain_ai_then_email`. Träningsdata är syntetisk, OpenAI-style tool-format, och FunctionGemma kräver en **specifik chat template** med specialtokens (se `training/docs/MAC-TRAINING.md` / `training/docs/COLAB-TRAINING.md` för detaljer och gotchas).

## Första gången på en ny maskin

Om du arbetar i en färsk klon (t.ex. efter `git clone` på en annan Mac), börja med **`SETUP.md`** i roten. Den listar systemberoenden, venv-uppsättning och scenario A/B/C (köra demo / träna om / exportera till Ollama).

**Vikter och stora artefakter ligger inte i repot** (gitignorerade). Förvänta dig att dessa saknas på en ren klon och måste återskapas:

- `training/tasks/aktor/adapter-mac/adapter_model.safetensors` + tokenizer-filer → träna via `training/tasks/aktor/train_mac.ipynb`
- `merged-model/` → kör `python training/export_to_ollama.py --adapter mac`
- `functiongemma-sidecar-Q8_0.gguf` → llama.cpp-konvertering (se `training/docs/EXPORT-OLLAMA.md`)
- `llama.cpp/` → klonas separat vid behov

**Designval (medvetet):** vi pushar inte vikter till repot — varken via Git LFS, HF Hub eller Releases. Träningen är snabb nog att köras om från `training/tasks/<task>/training_data.jsonl` på en ny maskin. Föreslå inte att lägga vikter i repot utan att projektet uttryckligen byter spår.

**Om användaren ber dig "kratta manegen" / "sätta upp miljön" / "bootstrap" på en ny dator:** följ `SETUP.md` i ordning — verifiera systemberoenden, skapa `.venv`, installera `requirements.txt`, och kör Scenario B (träna om) som standard. Pausa och fråga vid val som kräver användaren (t.ex. JupyterLab Desktop vs `jupyter lab` i venv, eller om de vill hoppa direkt till Scenario C/export). Färdig prompt-mall finns i `SETUP.md` under "Färdig prompt till Cursor".

## Teknikval (definierade)

Dessa val är medvetna; introducera inte **MLX**, **JAX** eller andra Mac-ramverk i träningspipen utan att projektet uttryckligen byter spår.

| Område | Val |
|--------|-----|
| **Basmodell** | `unsloth/functiongemma-270m-it` (FunctionGemma 270M IT; samma som i `training/export_to_ollama.py`). |
| **Finjustering** | LoRA (PEFT); en task per mapp under `training/tasks/`, separata adapters per plattform (`adapter-mac/`, `adapter-colab/`). |
| **Mac-träning** | **PyTorch** på **MPS** (Apple Silicon), **transformers** + **PEFT**, **HuggingFace Trainer**, **float32** (MPS), optimizer **adamw_torch**. Ingen Unsloth, **ingen MLX**. |
| **Colab-träning** | **Unsloth** + **trl** (`SFTTrainer`), **CUDA**, **float16**, **adamw_8bit** (bitsandbytes). |
| **Export / merge** | Python-skript med **transformers** + **peft** (`training/export_to_ollama.py`) → katalog **`merged-model/`** (i repo-roten). |
| **Lokal inferens (dokumenterat)** | **Ollama** + **GGUF** (via llama.cpp-konvertering enligt `training/docs/EXPORT-OLLAMA.md`), eller **vLLM** mot mergad HF-modell (`training/docs/EXPORT-VLLM.md`). |
| **Demoklient** | `demo/demo_email.py`: **stdlib** (`urllib`) mot Ollamas HTTP-API — ingen separat inference-stack i repot. |

Versionspinnar och kända begränsningar (t.ex. MPS och fp16) finns i `training/docs/MAC-TRAINING.md` och `training/docs/COLAB-TRAINING.md`.

## Katalogupplägg

Top-level är delat efter livscykel — `training/`, `demo/`, `ppt/`. Inom `training/` finns tasks-monorepon med **en mapp per tillämpning** under `training/tasks/`. Tanken är att lägga till nya tillämpningar (t.ex. `router`, `klassificerare`) som syskonmappar — varje task är self-contained med egen data, egna träningsnotebooks och egna adapter-outputs.

| Sökväg | Roll |
|--------|------|
| `SETUP.md` | Komma igång på en ny dator (transport via GitHub, scenario A/B/C). |
| `requirements.txt` | CLI-beroenden för `training/export_to_ollama.py`. Träningsnotebooks installerar sina egna paket. |
| `training/export_to_ollama.py` | Mergar vald LoRA med basmodell → `merged-model/` (i repo-roten). Flaggor: `--adapter mac` eller `--adapter colab`. Adapter-paths är skript-relativa, så det fungerar oavsett CWD. |
| `training/tasks/aktor/` | Tillämpning **Aktör**: tre verktyg (`send_email`, `call_ai_api`, `chain_ai_then_email`). |
| `training/tasks/aktor/prepare_data.ipynb` | Genererar `training/tasks/aktor/training_data.jsonl`. |
| `training/tasks/aktor/training_data.jsonl` | Träningsdata för aktör-tasken (JSONL). |
| `training/tasks/aktor/train_mac.ipynb` | Träning på Mac (MPS, PEFT, float32). LoRA-output: `training/tasks/aktor/adapter-mac/`. |
| `training/tasks/aktor/train_colab.ipynb` | Träning på Colab (CUDA, Unsloth, fp16). LoRA-output: `training/tasks/aktor/adapter-colab/`. |
| `training/tasks/aktor/Modelfile` | Ollama-import för aktör-modellen efter GGUF-konvertering. |
| `training/docs/MAC-TRAINING.md` | Mac-guide: stack, filer, kritiska insikter. |
| `training/docs/COLAB-TRAINING.md` | Colab-guide + skillnader mot Mac. |
| `training/docs/EXPORT-OLLAMA.md` | Fullständig export till Ollama (inkl. **patch av tokenizer/special tokens** – nödvändigt för korrekt beteende). |
| `training/docs/EXPORT-VLLM.md` | Serving med vLLM från mergad HF-modell (ingen GGUF). |
| `demo/demo_email.py` | Enkel klientdemo: anropar Ollama (`functiongemma-sidecar`) och visar parsad function call. |
| `demo/test_demo_email.py` | Tester för demo-logiken. |
| `demo/requirements-demo.txt` | Beroenden för demos (Streamlit-app m.m.) — separat från CLI-beroenden i roten. |
| `ppt/` | Backup-presentation och talarmaterial för demo-tillfällen. |

**Kopior av adapter-filer** (t.ex. `chat_template.jinja`, `adapter_config.json`) finns både under `adapter-mac/` och `adapter-colab/` – de motsvarar olika träningskörningar, inte dubbletter av samma koncept.

Större genererade artefakter (t.ex. `merged-model/`, GGUF, checkpoints) hamnar i repo-roten och är gitignorerade. De byggs av träningskedjan men hör inte till `training/`-mappen — de är *output* från den.

## Rekommenderat arbetsflöde

1. **Välj task:** Arbeta i en specifik mapp under `training/tasks/` (idag bara `aktor/`).
2. **Data:** Kör `training/tasks/<task>/prepare_data.ipynb` → uppdaterar `training/tasks/<task>/training_data.jsonl`.
3. **Träning:** Välj **antingen** `training/tasks/<task>/train_mac.ipynb` **eller** `training/tasks/<task>/train_colab.ipynb` beroende på hårdvara.
4. **Export:** `python training/export_to_ollama.py --adapter mac` eller `--adapter colab` → `merged-model/`. Följ sedan `training/docs/EXPORT-OLLAMA.md` eller `training/docs/EXPORT-VLLM.md`.
5. **Röktest:** Med Ollama-modell importerad, `python demo/demo_email.py` (kräver körande Ollama).

## Att lägga till en ny tillämpning

För en ny tillämpning, t.ex. `router`:

1. Skapa `training/tasks/router/` med samma layout som `training/tasks/aktor/` (egen `prepare_data.ipynb`, `training_data.jsonl`, `train_mac.ipynb`, `train_colab.ipynb`, `Modelfile`).
2. Träna en separat LoRA-adapter (`adapter-mac/`, `adapter-colab/`) — vi kombinerar inte tasks i samma adapter.
3. Utöka `training/export_to_ollama.py` med en `--task`-flagga om/när det behövs (idag bara Aktör).
4. Modellen importeras till Ollama som t.ex. `functiongemma-router` — varje task får sin egen Ollama-modell eftersom Ollama inte stöder runtime-byte av LoRA-adapter.

## Konventioner för ändringar

- **Träningsdata / format:** Ändringar i `training/tasks/<task>/prepare_data.ipynb` ska vara konsistenta med FunctionGemmas förväntade roller och tool-format (OpenAI-style wrapper); se befintliga guider innan du ändrar hur meddelanden eller tool calls serialiseras.
- **Notebook vs script:** Kärnträning sker i notebooks; `training/export_to_ollama.py` och `demo/demo_email.py` är avsedda för CLI och automation.
- **Dokumentation:** Övergripande översikt i `README.md`; plattforms- och export-detaljer i `training/docs/`; tasksspecifika detaljer i respektive `training/tasks/<task>/README.md`.

## Språk

Använd **svenska** i användarorienterad text och commit-meddelanden om inget annat anges i projektet.
