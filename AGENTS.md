# AGENTS.md – orientering för kodassistenter

Det här repot finjusterar **FunctionGemma 270M** med LoRA så att modellen lär sig tre egna verktyg: `send_email`, `call_ai_api`, `chain_ai_then_email`. Träningsdata är syntetisk, OpenAI-style tool-format, och FunctionGemma kräver en **specifik chat template** med specialtokens (se `mac/MAC-TRAINING.md` / `colab/COLAB-TRAINING.md` för detaljer och gotchas).

## Första gången på en ny maskin

Om du arbetar i en färsk klon (t.ex. efter `git clone` på en annan Mac), börja med **`SETUP.md`** i roten. Den listar systemberoenden, venv-uppsättning och scenario A/B/C (köra demo / träna om / exportera till Ollama).

**Vikter och stora artefakter ligger inte i repot** (gitignorerade). Förvänta dig att dessa saknas på en ren klon och måste återskapas:

- `mac/functiongemma-sidecar-lora/adapter_model.safetensors` + tokenizer-filer → träna via `mac/train_local_mac.ipynb`
- `merged-model/` → kör `python export_to_ollama.py --adapter mac`
- `functiongemma-sidecar-Q8_0.gguf` → llama.cpp-konvertering (se `EXPORT-OLLAMA.md`)
- `llama.cpp/` → klonas separat vid behov

**Designval (medvetet):** vi pushar inte vikter till repot — varken via Git LFS, HF Hub eller Releases. Träningen är snabb nog att köras om från `training_data.jsonl` på en ny maskin. Föreslå inte att lägga vikter i repot utan att projektet uttryckligen byter spår.

**Om användaren ber dig "kratta manegen" / "sätta upp miljön" / "bootstrap" på en ny dator:** följ `SETUP.md` i ordning — verifiera systemberoenden, skapa `.venv`, installera `requirements.txt`, och kör Scenario B (träna om) som standard. Pausa och fråga vid val som kräver användaren (t.ex. JupyterLab Desktop vs `jupyter lab` i venv, eller om de vill hoppa direkt till Scenario C/export). Färdig prompt-mall finns i `SETUP.md` under "Färdig prompt till Cursor".

## Teknikval (definierade)

Dessa val är medvetna; introducera inte **MLX**, **JAX** eller andra Mac-ramverk i träningspipen utan att projektet uttryckligen byter spår.

| Område | Val |
|--------|-----|
| **Basmodell** | `unsloth/functiongemma-270m-it` (FunctionGemma 270M IT; samma som i `export_to_ollama.py`). |
| **Finjustering** | LoRA (PEFT); separata adapters under `mac/` resp. `colab/`. |
| **Mac-träning** | **PyTorch** på **MPS** (Apple Silicon), **transformers** + **PEFT**, **HuggingFace Trainer**, **float32** (MPS), optimizer **adamw_torch**. Ingen Unsloth, **ingen MLX**. |
| **Colab-träning** | **Unsloth** + **trl** (`SFTTrainer`), **CUDA**, **float16**, **adamw_8bit** (bitsandbytes). |
| **Export / merge** | Python-skript med **transformers** + **peft** (`export_to_ollama.py`) → katalog **`merged-model/`**. |
| **Lokal inferens (dokumenterat)** | **Ollama** + **GGUF** (via llama.cpp-konvertering enligt `EXPORT-OLLAMA.md`), eller **vLLM** mot mergad HF-modell (`EXPORT-VLLM.md`). |
| **Demoklient** | `demo_email.py`: **stdlib** (`urllib`) mot Ollamas HTTP-API — ingen separat inference-stack i repot. |

Versionspinnar och kända begränsningar (t.ex. MPS och fp16) finns i `mac/MAC-TRAINING.md` och `colab/COLAB-TRAINING.md`.

## Katalogupplägg

| Sökväg | Roll |
|--------|------|
| `SETUP.md` | Komma igång på en ny dator (transport via GitHub, scenario A/B/C). |
| `requirements.txt` | CLI-beroenden för `export_to_ollama.py`. Träningsnotebooken installerar sina egna paket. |
| `prepare_data.ipynb` | Genererar `training_data.jsonl` (kör lokalt). |
| `training_data.jsonl` | Träningsdata (JSONL); källa för båda träningsvägarna. |
| `mac/train_local_mac.ipynb` | Träning på Mac (MPS, PEFT, float32). LoRA-output: `mac/functiongemma-sidecar-lora/`. |
| `colab/train_colab.ipynb` | Träning på Colab (CUDA, Unsloth, fp16). LoRA-output: `colab/functiongemma-sidecar-lora/`. |
| `mac/MAC-TRAINING.md` | Mac-guide: stack, filer, kritiska insikter. |
| `colab/COLAB-TRAINING.md` | Colab-guide + skillnader mot Mac. |
| `export_to_ollama.py` | Mergar vald LoRA med basmodell → `merged-model/`. Flaggor: `--adapter mac` eller `--adapter colab`. |
| `Modelfile` | Ollama-import efter GGUF-konvertering. |
| `EXPORT-OLLAMA.md` | Fullständig export till Ollama (inkl. **patch av tokenizer/special tokens** – nödvändigt för korrekt beteende). |
| `EXPORT-VLLM.md` | Serving med vLLM från mergad HF-modell (ingen GGUF). |
| `demo_email.py` | Enkel klientdemo: anropar Ollama (`functiongemma-sidecar`) och visar parsad function call. |
| `test_demo_email.py` | Tester för demo-logiken. |

**Kopior av adapter-filer** (t.ex. `chat_template.jinja`, `adapter_config.json`) kan finnas både under `mac/functiongemma-sidecar-lora/` och `colab/functiongemma-sidecar-lora/` – de motsvarar olika träningskörningar, inte dubbletter av samma koncept.

Större genererade artefakter (t.ex. `merged-model/`, GGUF, checkpoints) beskrivs i `README.md` och är ofta gitignorerade eller levereras separat.

## Rekommenderat arbetsflöde

1. **Data:** Kör `prepare_data.ipynb` → uppdaterar `training_data.jsonl`.
2. **Träning:** Välj **antingen** `mac/train_local_mac.ipynb` **eller** `colab/train_colab.ipynb` beroende på hårdvara.
3. **Export:** `python export_to_ollama.py --adapter mac` eller `--adapter colab` → `merged-model/`. Följ sedan `EXPORT-OLLAMA.md` eller `EXPORT-VLLM.md`.
4. **Röktest:** Med Ollama modell importerad, `python demo_email.py` (kräver körande Ollama).

## Konventioner för ändringar

- **Träningsdata / format:** Ändringar i `prepare_data.ipynb` ska vara konsistenta med FunctionGemmas förväntade roller och tool-format (OpenAI-style wrapper); se befintliga guider innan du ändrar hur meddelanden eller tool calls serialiseras.
- **Notebook vs script:** Kärnträning sker i notebooks; `export_to_ollama.py` och `demo_email.py` är avsedda för CLI och automation.
- **Dokumentation:** Övergripande översikt i `README.md`; plattformsspecifika detaljer i respektive `*-TRAINING.md` / `EXPORT-*.md`.

## Språk

Använd **svenska** i användarorienterad text och commit-meddelanden om inget annat anges i projektet.
