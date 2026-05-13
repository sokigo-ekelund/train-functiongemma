# FunctionGemma 270M – Finträning med custom tools

Finträning av [FunctionGemma 270M](https://huggingface.co/google/functiongemma-270m-it) med LoRA
för att lära modellen tre custom functions: `send_email`, `call_ai_api`, `chain_ai_then_email`.

## Komma igång på en ny dator

`git clone` ger dig all kod, all dokumentation och träningsdatasetet. Det
**ger dig inte** tränade vikter (`adapter_model.safetensors`), `merged-model/`
eller GGUF-filen — de är gitignorerade och återskapas på den nya datorn.

Följ **[`SETUP.md`](SETUP.md)** för fullständig steg-för-steg från ren Mac:
system-beroenden, venv, vad som följer/inte följer med, och tre scenarios
(bara köra demon, träna om, exportera till Ollama).

## Projektstruktur

Repot är organiserat efter projektets livscykel: **`training/`** för att bygga modellen, **`demo/`** för att använda den, **`ppt/`** för att presentera den. Träningsmappen i sin tur är en monorepo med **en mapp per tillämpning** under `training/tasks/`. Första tillämpningen är `aktor` (verktygen `send_email`, `call_ai_api`, `chain_ai_then_email`); fler tillämpningar (t.ex. `router`) tillkommer som egna mappar.

```
train-functiongemma/
├── AGENTS.md                           # Orientering för bidragsgivare / assistenter
├── SETUP.md                            # Komma igång på en ny dator (transport via GitHub)
├── requirements.txt                    # CLI-beroenden för training/export_to_ollama.py
├── LICENSE                             # MIT
│
├── training/                           # ALLT som rör att träna en modell
│   ├── export_to_ollama.py             # Mergar vald LoRA → full HF-modell
│   ├── tasks/                          # En mapp per tillämpning
│   │   └── aktor/
│   │       ├── README.md               # Vad tasken gör och hur man tränar den
│   │       ├── prepare_data.ipynb      # Genererar träningsdata för tasken
│   │       ├── training_data.jsonl     # 45 exempel (3 functions, SV+EN)
│   │       ├── train_mac.ipynb         # Träning på Mac (MPS, PEFT, float32)
│   │       ├── train_colab.ipynb       # Träning på Google Colab (CUDA, Unsloth, fp16)
│   │       ├── adapter-mac/            # Output: LoRA-adapter (Mac)
│   │       ├── adapter-colab/          # Output: LoRA-adapter (Colab)
│   │       └── Modelfile               # Ollama-konfiguration för aktör-modellen
│   └── docs/                           # Plattforms- och export-guider
│       ├── MAC-TRAINING.md             # Mac-träning: stack, filer, kritiska insikter
│       ├── COLAB-TRAINING.md           # Colab-träning + skillnader mot Mac
│       ├── EXPORT-OLLAMA.md            # Export till Ollama (inkl. patch av special tokens)
│       └── EXPORT-VLLM.md              # Serving med vLLM från mergad HF-modell
│
├── demo/                               # Runtime mot färdig modell
│   ├── README.md
│   ├── demo_email.py                   # CLI-demo: Ollama + parsad function call (stdlib)
│   ├── test_demo_email.py              # Tester (unittest)
│   └── requirements-demo.txt           # Beroenden för demos (Streamlit-app m.m.)
│
├── ppt/                                # Backup-presentation och talarmaterial
│   └── README.md
│
└── (gitignored) merged-model/, *.gguf, llama.cpp/
```

## Arbetsflöde

### 1. Generera träningsdata

Kör `training/tasks/aktor/prepare_data.ipynb` (lokalt). Den skapar `training/tasks/aktor/training_data.jsonl` med 45 syntetiska exempel
i OpenAI-style tool call-format.

### 2. Välj träningsmiljö

| | Mac | Google Colab |
|--|-----|-------------|
| **Notebook** | `training/tasks/aktor/train_mac.ipynb` | `training/tasks/aktor/train_colab.ipynb` |
| **GPU** | Apple MPS | NVIDIA T4 (CUDA) |
| **Stack** | transformers + PEFT | Unsloth + trl |
| **Precision** | float32 | float16 |
| **Dokumentation** | `training/docs/MAC-TRAINING.md` | `training/docs/COLAB-TRAINING.md` |

### Mac

Öppna `training/tasks/aktor/train_mac.ipynb` i JupyterLab Desktop. Kräver Mac med Apple Silicon.
Se `training/docs/MAC-TRAINING.md` för fullständig guide.

### Google Colab

Ladda upp `training/tasks/aktor/train_colab.ipynb` till Google Colab och `training/tasks/aktor/training_data.jsonl` till Files-panelen.
Välj T4 GPU som runtime. Se `training/docs/COLAB-TRAINING.md` för fullständig guide.

### 3. Exportera till Ollama

Se `training/docs/EXPORT-OLLAMA.md` för fullständig guide. Kort (kör från repo-roten):

```bash
python training/export_to_ollama.py --adapter mac                          # merga LoRA → full modell
# patcha tokenizer_config.json med special tokens (se training/docs/EXPORT-OLLAMA.md steg 3)
python llama.cpp/convert_hf_to_gguf.py merged-model \
    --outtype q8_0 --outfile functiongemma-sidecar-Q8_0.gguf               # konvertera till GGUF (278 MB)
ollama create functiongemma-sidecar -f training/tasks/aktor/Modelfile      # importera i Ollama
ollama run functiongemma-sidecar "Send email to anna@example.com about the meeting"
```

**OBS:** Steg 3 i `training/docs/EXPORT-OLLAMA.md` (patcha special tokens) är kritiskt —
utan det behandlar Ollama FunctionGemmas kontrolltokens som vanlig text.

### 4. Alternativ: Serva med vLLM

Om du har en maskin med NVIDIA GPU kan du serva modellen med vLLM istället.
Ingen GGUF-konvertering behövs — vLLM använder HuggingFace-formatet direkt.
Se `training/docs/EXPORT-VLLM.md` för fullständig guide. Kort:

```bash
python training/export_to_ollama.py --adapter mac                          # merga LoRA → full modell
cp training/tasks/aktor/adapter-mac/chat_template.jinja merged-model/
rsync -avz merged-model/ user@gpu-server:~/functiongemma-sidecar/

# På GPU-maskinen:
pip install vllm
vllm serve ~/functiongemma-sidecar/ \
    --chat-template ~/functiongemma-sidecar/chat_template.jinja \
    --host 0.0.0.0 --port 8000 --dtype float16
```

## Viktigt att veta

FunctionGemma har en specialiserad chat template med tokens som
`<start_function_declaration>`, `<start_function_call>`, `<escape>` etc.
Detta påverkar hur träningsdata måste formateras. Se respektive
`*-TRAINING.md` för detaljer och kända gotchas.

## Demo och tester

Efter att modellen kör i Ollama (`functiongemma-sidecar` enligt `training/tasks/aktor/Modelfile`):

```bash
python3 demo/demo_email.py
```

Kör enhetstester (stdlib `unittest`, inga extra beroenden):

```bash
python3 -m unittest discover -s demo -v
```

## Licens

Källkod och dokumentation i det här repot licensieras under **MIT** — se `LICENSE`.
