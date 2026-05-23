# FunctionGemma 270M – Finträning med custom tools

Ett **pedagogiskt fine-tuning-projekt**: vi tar [FunctionGemma 270M](https://huggingface.co/google/functiongemma-270m-it),
finjusterar den med LoRA till att utföra en specifik uppgift, och visar hela kedjan
från datainsamling till körande demo — lokalt, utan cloud, utan GPU.

Första modellen heter **action**: en aktionsmodell som producerar function calls
till tre verktyg — `send_email`, `call_ai_api`, `chain_ai_then_email`.
Fler modeller (t.ex. `router`) kan läggas till som syskonmappar i samma struktur.

## Komma igång på en ny dator

`git clone` ger dig all kod, all dokumentation och träningsdatasetet. Det
**ger dig inte** tränade vikter (`adapter_model.safetensors`), `merged-model/`
eller GGUF-filen — de är gitignorerade och återskapas på den nya datorn.

Följ **[`SETUP.md`](SETUP.md)** för fullständig steg-för-steg från ren Mac:
system-beroenden, venv, vad som följer/inte följer med, och tre scenarios
(bara köra demon, träna om, exportera till Ollama).

## Projektstruktur

Repot följer pipelinens livscykel. Varje steg är en numrerad toppmapp; modell-state
(data, träning, artefakter, smoke-tests) lever i per-modell-undermappar (idag bara
`action/`). Demo och presentation är delade gränssnitt utan modellunderindelning.

```
train-functiongemma/
├── AGENTS.md                           # Orientering för bidragsgivare / assistenter
├── SETUP.md                            # Komma igång på en ny dator (transport via GitHub)
├── requirements.txt                    # CLI-beroenden för 02_training/export_to_ollama.py
├── LICENSE                             # MIT
│
├── 01_data-prep/                       # STEG 1: Generera träningsdata
│   ├── README.md
│   └── action/
│       ├── prepare_data.ipynb          # Bygger 45 syntetiska exempel
│       └── training_data.jsonl         # Output: OpenAI-style tool-format
│
├── 02_training/                        # STEG 2: Finjustera modellen
│   ├── README.md
│   ├── MAC-TRAINING.md                 # Mac-träning: stack, filer, kritiska insikter
│   ├── COLAB-TRAINING.md               # Colab-träning + skillnader mot Mac
│   ├── export_to_ollama.py             # Mergar vald LoRA → full HF-modell
│   └── action/
│       ├── train_mac.ipynb             # Mac (MPS, PEFT, float32)
│       ├── train_colab.ipynb           # Google Colab (CUDA, Unsloth, fp16)
│       └── Modelfile                   # Ollama-konfiguration för action-modellen
│
├── 03_artefacts/                       # STEG 3: Genererade modellfiler (mest gitignored)
│   ├── README.md
│   ├── EXPORT-OLLAMA.md                # Export till Ollama (inkl. patch av special tokens)
│   ├── EXPORT-VLLM.md                  # Serving med vLLM från mergad HF-modell
│   └── action/
│       ├── adapter-mac/                # LoRA-adapter (metadata gitad, vikter gitignored)
│       ├── adapter-colab/              # samma fast tränad i Colab
│       ├── merged-model/               # gitignored — produceras av export_to_ollama.py
│       └── functiongemma-action-Q8_0.gguf  # gitignored — produceras av llama.cpp
│
├── 04_smoke-tests/                     # STEG 4: Snabb verifiering att modellen funkar
│   ├── README.md
│   └── action/
│       ├── smoke_test.py               # CLI: Ollama + parsad function call (stdlib)
│       └── test_smoke.py               # unittest (kör utan Ollama)
│
├── 05_demo/                            # STEG 5: Streamlit-app (planerad — ej byggd än)
│   ├── README.md
│   └── requirements-demo.txt
│
└── 06_presentation/                    # STEG 6: Backup-slides och talarmaterial
    └── README.md
```

## Pipeline — från färsk clone till körande modell

Sju steg, i ordning. Alla kommandon körs från **repo-roten**. Tar ~15–20 min totalt
på en M-serie Mac (mest träningstid). Per-steg-detaljer i respektive `0X_*/README.md`.

### 0. Förutsättningar (engångsjobb per dator)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
git clone https://github.com/ggml-org/llama.cpp.git    # behövs för GGUF-konvertering i steg 4
# Ollama installerat och igång:  brew install ollama && ollama serve &
```

Fullständig setup-guide (system-beroenden, Apple Silicon-specifikt) finns i [`SETUP.md`](SETUP.md).

### 1. Generera träningsdata → `01_data-prep/action/training_data.jsonl`

Öppna och kör alla celler i [`01_data-prep/action/prepare_data.ipynb`](01_data-prep/action/prepare_data.ipynb).
Genererar 45 syntetiska exempel i OpenAI-style tool call-format.

### 2. Träna LoRA-adaptern → `03_artefacts/action/adapter-{mac,colab}/`

Välj plattform och kör notebooken uppifrån och ner:

| | Mac (default) | Google Colab |
|--|---------------|-------------|
| **Notebook** | [`02_training/action/train_mac.ipynb`](02_training/action/train_mac.ipynb) | [`02_training/action/train_colab.ipynb`](02_training/action/train_colab.ipynb) |
| **GPU / precision** | Apple MPS, float32 | NVIDIA T4 (CUDA), float16 |
| **Stack** | transformers + PEFT | Unsloth + trl |
| **Tid** | ~5–15 min | ~3–5 min |
| **Guide** | [`02_training/MAC-TRAINING.md`](02_training/MAC-TRAINING.md) | [`02_training/COLAB-TRAINING.md`](02_training/COLAB-TRAINING.md) |

Mac-notebooken skriver adaptern direkt till `03_artefacts/action/adapter-mac/`.
Colab-notebooken laddar ned en zip som du packar upp till `03_artefacts/action/adapter-colab/`.

### 3. Merga LoRA + basmodell → `03_artefacts/action/merged-model/`

```bash
python 02_training/export_to_ollama.py --adapter mac     # eller --adapter colab
```

### 4. Konvertera till GGUF + importera i Ollama

```bash
# 4a. Patcha tokenizer_config.json med special tokens — KRITISKT.
#     Utan denna patch behandlar Ollama FunctionGemmas kontrolltokens som vanlig text.
#     Snippet finns i 03_artefacts/EXPORT-OLLAMA.md steg 3 (kopiera in i python3).

# 4b. Konvertera HF-modell → GGUF Q8_0 (~278 MB)
python llama.cpp/convert_hf_to_gguf.py 03_artefacts/action/merged-model \
    --outtype q8_0 --outfile 03_artefacts/action/functiongemma-action-Q8_0.gguf

# 4c. Importera i Ollama
ollama create functiongemma-action -f 02_training/action/Modelfile
```

Fullständig guide (inkl. patch-snippet och felsökning): [`03_artefacts/EXPORT-OLLAMA.md`](03_artefacts/EXPORT-OLLAMA.md).

### 5. Verifiera att modellen funkar

```bash
python3 04_smoke-tests/action/smoke_test.py
# Förväntat: ett ASCII-mejl-preview-kort dyker upp
```

Kör även unit-testerna (kräver inte Ollama):

```bash
python3 -m unittest discover -s 04_smoke-tests/action -v
```

### 6. Demo (framtida)

Streamlit-app i [`05_demo/`](05_demo/) — planerad, inte byggd ännu.

---

## Alternativ: Servera via vLLM istället för Ollama

Om du har en maskin med NVIDIA GPU kan du serva modellen med vLLM istället —
ingen GGUF-konvertering, ingen tokenizer-patch. Se [`03_artefacts/EXPORT-VLLM.md`](03_artefacts/EXPORT-VLLM.md).
Kort flöde:

```bash
python 02_training/export_to_ollama.py --adapter mac
cp 03_artefacts/action/adapter-mac/chat_template.jinja 03_artefacts/action/merged-model/
rsync -avz 03_artefacts/action/merged-model/ user@gpu-server:~/functiongemma-action/

# På GPU-maskinen:
pip install vllm
vllm serve ~/functiongemma-action/ \
    --chat-template ~/functiongemma-action/chat_template.jinja \
    --host 0.0.0.0 --port 8000 --dtype float16
```

## Viktigt att veta

FunctionGemma har en specialiserad chat template med tokens som
`<start_function_declaration>`, `<start_function_call>`, `<escape>` etc.
Detta påverkar hur träningsdata måste formateras och varför tokenizer-patchen
i steg 4a är nödvändig. Detaljer i `02_training/*-TRAINING.md` och
`03_artefacts/EXPORT-OLLAMA.md`.

## Licens

Källkod och dokumentation i det här repot licensieras under **MIT** — se `LICENSE`.
