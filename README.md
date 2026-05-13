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

```
train-functiongemma/
├── AGENTS.md                           # Orientering för bidragsgivare / assistenter
├── SETUP.md                            # Komma igång på en ny dator (transport via GitHub)
├── requirements.txt                    # CLI-beroenden för export_to_ollama.py
├── LICENSE                             # MIT
├── prepare_data.ipynb                  # Steg 1: Generera träningsdata
├── training_data.jsonl                 # 45 träningsexempel (3 functions, SV+EN)
├── demo_email.py                       # Demo: Ollama + parsad function call (stdlib)
├── test_demo_email.py                  # Tester (unittest)
├── export_to_ollama.py                 # Steg 3: Merga LoRA → full modell
├── Modelfile                           # Steg 3: Ollama-konfiguration
├── EXPORT-OLLAMA.md                    # Dokumentation: export till Ollama
├── EXPORT-VLLM.md                      # Dokumentation: serving med vLLM
├── functiongemma-sidecar-Q8_0.gguf     # GGUF-modell för Ollama (278 MB)
├── merged-model/                       # Mergad HF-modell (mellansteg)
├── mac/
│   ├── train_local_mac.ipynb           # Träning på Mac (MPS, PEFT, float32)
│   ├── MAC-TRAINING.md                # Dokumentation + insikter
│   ├── functiongemma-sidecar-lora/    # Output: LoRA-adapter
│   └── outputs/                        # Trainer checkpoints
└── colab/
    ├── train_colab.ipynb               # Träning på Google Colab (CUDA, Unsloth, fp16)
    └── COLAB-TRAINING.md              # Dokumentation + insikter
```

## Arbetsflöde

### 1. Generera träningsdata

Kör `prepare_data.ipynb` (lokalt). Den skapar `training_data.jsonl` med 45 syntetiska exempel
i OpenAI-style tool call-format.

### 2. Välj träningsmiljö

| | Mac | Google Colab |
|--|-----|-------------|
| **Notebook** | `mac/train_local_mac.ipynb` | `colab/train_colab.ipynb` |
| **GPU** | Apple MPS | NVIDIA T4 (CUDA) |
| **Stack** | transformers + PEFT | Unsloth + trl |
| **Precision** | float32 | float16 |
| **Dokumentation** | `mac/MAC-TRAINING.md` | `colab/COLAB-TRAINING.md` |

### Mac

Öppna `mac/train_local_mac.ipynb` i JupyterLab Desktop. Kräver Mac med Apple Silicon.
Se `mac/MAC-TRAINING.md` för fullständig guide.

### Google Colab

Ladda upp `colab/train_colab.ipynb` till Google Colab och `training_data.jsonl` till Files-panelen.
Välj T4 GPU som runtime. Se `colab/COLAB-TRAINING.md` för fullständig guide.

### 3. Exportera till Ollama

Se `EXPORT-OLLAMA.md` för fullständig guide. Kort:

```bash
python export_to_ollama.py --adapter mac                      # merga LoRA → full modell
# patcha tokenizer_config.json med special tokens (se EXPORT-OLLAMA.md steg 3)
python llama.cpp/convert_hf_to_gguf.py merged-model \
    --outtype q8_0 --outfile functiongemma-sidecar-Q8_0.gguf  # konvertera till GGUF (278 MB)
ollama create functiongemma-sidecar -f Modelfile               # importera i Ollama
ollama run functiongemma-sidecar "Send email to anna@example.com about the meeting"
```

**OBS:** Steg 3 i `EXPORT-OLLAMA.md` (patcha special tokens) är kritiskt —
utan det behandlar Ollama FunctionGemmas kontrolltokens som vanlig text.

### 4. Alternativ: Serva med vLLM

Om du har en maskin med NVIDIA GPU kan du serva modellen med vLLM istället.
Ingen GGUF-konvertering behövs — vLLM använder HuggingFace-formatet direkt.
Se `EXPORT-VLLM.md` för fullständig guide. Kort:

```bash
python export_to_ollama.py --adapter mac                      # merga LoRA → full modell
cp mac/functiongemma-sidecar-lora/chat_template.jinja merged-model/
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

Efter att modellen kör i Ollama (`functiongemma-sidecar` enligt `Modelfile`):

```bash
python3 demo_email.py
```

Kör enhetstester (stdlib `unittest`, inga extra beroenden):

```bash
python3 -m unittest test_demo_email -v
```

## Licens

Källkod och dokumentation i det här repot licensieras under **MIT** — se `LICENSE`.
