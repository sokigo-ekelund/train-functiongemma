# AGENTS.md – orientering för kodassistenter

Det här repot är en **monorepo** för att finjustera **FunctionGemma 270M** med LoRA mot olika tillämpningar. Varje tillämpning bor i sin egen mapp under `tasks/`. Första tillämpningen är `aktor` — modellen lär sig tre egna verktyg: `send_email`, `call_ai_api`, `chain_ai_then_email`. Träningsdata är syntetisk, OpenAI-style tool-format, och FunctionGemma kräver en **specifik chat template** med specialtokens (se `docs/MAC-TRAINING.md` / `docs/COLAB-TRAINING.md` för detaljer och gotchas).

## Första gången på en ny maskin

Om du arbetar i en färsk klon (t.ex. efter `git clone` på en annan Mac), börja med **`SETUP.md`** i roten. Den listar systemberoenden, venv-uppsättning och scenario A/B/C (köra demo / träna om / exportera till Ollama).

**Vikter och stora artefakter ligger inte i repot** (gitignorerade). Förvänta dig att dessa saknas på en ren klon och måste återskapas:

- `tasks/aktor/adapter-mac/adapter_model.safetensors` + tokenizer-filer → träna via `tasks/aktor/train_mac.ipynb`
- `merged-model/` → kör `python export_to_ollama.py --adapter mac`
- `functiongemma-sidecar-Q8_0.gguf` → llama.cpp-konvertering (se `docs/EXPORT-OLLAMA.md`)
- `llama.cpp/` → klonas separat vid behov

**Designval (medvetet):** vi pushar inte vikter till repot — varken via Git LFS, HF Hub eller Releases. Träningen är snabb nog att köras om från `tasks/<task>/training_data.jsonl` på en ny maskin. Föreslå inte att lägga vikter i repot utan att projektet uttryckligen byter spår.

**Om användaren ber dig "kratta manegen" / "sätta upp miljön" / "bootstrap" på en ny dator:** följ `SETUP.md` i ordning — verifiera systemberoenden, skapa `.venv`, installera `requirements.txt`, och kör Scenario B (träna om) som standard. Pausa och fråga vid val som kräver användaren (t.ex. JupyterLab Desktop vs `jupyter lab` i venv, eller om de vill hoppa direkt till Scenario C/export). Färdig prompt-mall finns i `SETUP.md` under "Färdig prompt till Cursor".

## Teknikval (definierade)

Dessa val är medvetna; introducera inte **MLX**, **JAX** eller andra Mac-ramverk i träningspipen utan att projektet uttryckligen byter spår.

| Område | Val |
|--------|-----|
| **Basmodell** | `unsloth/functiongemma-270m-it` (FunctionGemma 270M IT; samma som i `export_to_ollama.py`). |
| **Finjustering** | LoRA (PEFT); en task per mapp under `tasks/`, separata adapters per plattform (`adapter-mac/`, `adapter-colab/`). |
| **Mac-träning** | **PyTorch** på **MPS** (Apple Silicon), **transformers** + **PEFT**, **HuggingFace Trainer**, **float32** (MPS), optimizer **adamw_torch**. Ingen Unsloth, **ingen MLX**. |
| **Colab-träning** | **Unsloth** + **trl** (`SFTTrainer`), **CUDA**, **float16**, **adamw_8bit** (bitsandbytes). |
| **Export / merge** | Python-skript med **transformers** + **peft** (`export_to_ollama.py`) → katalog **`merged-model/`**. |
| **Lokal inferens (dokumenterat)** | **Ollama** + **GGUF** (via llama.cpp-konvertering enligt `docs/EXPORT-OLLAMA.md`), eller **vLLM** mot mergad HF-modell (`docs/EXPORT-VLLM.md`). |
| **Demoklient** | `demo/demo_email.py`: **stdlib** (`urllib`) mot Ollamas HTTP-API — ingen separat inference-stack i repot. |

Versionspinnar och kända begränsningar (t.ex. MPS och fp16) finns i `docs/MAC-TRAINING.md` och `docs/COLAB-TRAINING.md`.

## Katalogupplägg

Repot är organiserat som en monorepo med **en mapp per tillämpning** under `tasks/`. Tanken är att lägga till nya tillämpningar (t.ex. `router`, `klassificerare`) som syskonmappar — varje task är self-contained med egen data, egna träningsnotebooks och egna adapter-outputs.

| Sökväg | Roll |
|--------|------|
| `SETUP.md` | Komma igång på en ny dator (transport via GitHub, scenario A/B/C). |
| `requirements.txt` | CLI-beroenden för `export_to_ollama.py`. Träningsnotebooks installerar sina egna paket. |
| `export_to_ollama.py` | Mergar vald LoRA med basmodell → `merged-model/`. Flaggor: `--adapter mac` eller `--adapter colab`. |
| `tasks/aktor/` | Tillämpning **Aktör**: tre verktyg (`send_email`, `call_ai_api`, `chain_ai_then_email`). |
| `tasks/aktor/prepare_data.ipynb` | Genererar `tasks/aktor/training_data.jsonl`. |
| `tasks/aktor/training_data.jsonl` | Träningsdata för aktör-tasken (JSONL). |
| `tasks/aktor/train_mac.ipynb` | Träning på Mac (MPS, PEFT, float32). LoRA-output: `tasks/aktor/adapter-mac/`. |
| `tasks/aktor/train_colab.ipynb` | Träning på Colab (CUDA, Unsloth, fp16). LoRA-output: `tasks/aktor/adapter-colab/`. |
| `tasks/aktor/Modelfile` | Ollama-import för aktör-modellen efter GGUF-konvertering. |
| `docs/MAC-TRAINING.md` | Mac-guide: stack, filer, kritiska insikter. |
| `docs/COLAB-TRAINING.md` | Colab-guide + skillnader mot Mac. |
| `docs/EXPORT-OLLAMA.md` | Fullständig export till Ollama (inkl. **patch av tokenizer/special tokens** – nödvändigt för korrekt beteende). |
| `docs/EXPORT-VLLM.md` | Serving med vLLM från mergad HF-modell (ingen GGUF). |
| `demo/demo_email.py` | Enkel klientdemo: anropar Ollama (`functiongemma-sidecar`) och visar parsad function call. |
| `demo/test_demo_email.py` | Tester för demo-logiken. |
| `demo/requirements-demo.txt` | Beroenden för demos (Streamlit-app m.m.) — separat från CLI-beroenden i roten. |
| `ppt/` | Backup-presentation och talarmaterial för demo-tillfällen. |

**Kopior av adapter-filer** (t.ex. `chat_template.jinja`, `adapter_config.json`) finns både under `adapter-mac/` och `adapter-colab/` – de motsvarar olika träningskörningar, inte dubbletter av samma koncept.

Större genererade artefakter (t.ex. `merged-model/`, GGUF, checkpoints) beskrivs i `README.md` och är gitignorerade.

## Rekommenderat arbetsflöde

1. **Välj task:** Arbeta i en specifik mapp under `tasks/` (idag bara `aktor/`).
2. **Data:** Kör `tasks/<task>/prepare_data.ipynb` → uppdaterar `tasks/<task>/training_data.jsonl`.
3. **Träning:** Välj **antingen** `tasks/<task>/train_mac.ipynb` **eller** `tasks/<task>/train_colab.ipynb` beroende på hårdvara.
4. **Export:** `python export_to_ollama.py --adapter mac` eller `--adapter colab` → `merged-model/`. Följ sedan `docs/EXPORT-OLLAMA.md` eller `docs/EXPORT-VLLM.md`.
5. **Röktest:** Med Ollama-modell importerad, `python demo/demo_email.py` (kräver körande Ollama).

## Att lägga till en ny tillämpning

För en ny tillämpning, t.ex. `router`:

1. Skapa `tasks/router/` med samma layout som `tasks/aktor/` (egen `prepare_data.ipynb`, `training_data.jsonl`, `train_mac.ipynb`, `train_colab.ipynb`, `Modelfile`).
2. Träna en separat LoRA-adapter (`adapter-mac/`, `adapter-colab/`) — vi kombinerar inte tasks i samma adapter.
3. Utöka `export_to_ollama.py` med en `--task`-flagga om/när det behövs (idag bara Aktör).
4. Modellen importeras till Ollama som t.ex. `functiongemma-router` — varje task får sin egen Ollama-modell eftersom Ollama inte stöder runtime-byte av LoRA-adapter.

## Konventioner för ändringar

- **Träningsdata / format:** Ändringar i `tasks/<task>/prepare_data.ipynb` ska vara konsistenta med FunctionGemmas förväntade roller och tool-format (OpenAI-style wrapper); se befintliga guider innan du ändrar hur meddelanden eller tool calls serialiseras.
- **Notebook vs script:** Kärnträning sker i notebooks; `export_to_ollama.py` och `demo/demo_email.py` är avsedda för CLI och automation.
- **Dokumentation:** Övergripande översikt i `README.md`; plattforms- och export-detaljer i `docs/`; tasksspecifika detaljer i respektive `tasks/<task>/README.md`.

## Språk

Använd **svenska** i användarorienterad text och commit-meddelanden om inget annat anges i projektet.
