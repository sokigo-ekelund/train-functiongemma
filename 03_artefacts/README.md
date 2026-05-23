# 03_artefacts — Modellfiler och exportguider

**Vad steget gör:** Bostadsmapp för allt som *produceras* från träningen —
adapters, mergade HF-modeller och GGUF-filer. Mest gitignored (vikter), men
adapter-metadata och exportguider följer med i git.

## Innehåll

| Fil/mapp | Roll | I git? |
|----------|------|--------|
| [EXPORT-OLLAMA.md](EXPORT-OLLAMA.md) | Fullständig export till Ollama (inkl. **kritisk patch** av tokenizer/special tokens) | Ja |
| [EXPORT-VLLM.md](EXPORT-VLLM.md) | Serving med vLLM från mergad HF-modell (ingen GGUF) | Ja |
| [action/adapter-mac/](action/adapter-mac/) | LoRA-adapter från Mac-träning: `adapter_config.json`, `chat_template.jinja`, tokenizer-metadata + `adapter_model.safetensors` | Delvis (vikter gitignored) |
| [action/adapter-colab/](action/adapter-colab/) | Samma fast tränad i Colab (annan rank) | Delvis (vikter gitignored) |
| `action/merged-model/` | Full HF-modell (basmodell + LoRA mergad). Produceras av `02_training/export_to_ollama.py`. | Nej (gitignored) |
| `action/functiongemma-action-Q8_0.gguf` | Kvantiserad GGUF för Ollama (~278 MB). Produceras av `llama.cpp/convert_hf_to_gguf.py`. | Nej (gitignored) |

Framtida modeller (t.ex. `router/`) läggs som syskonmappar bredvid `action/`.

## Vad som ligger i git och vad som inte gör det

**Följer med i git** (litet och nödvändigt för att förstå/replikera):
- `adapter_config.json`, `chat_template.jinja`, `added_tokens.json`,
  `special_tokens_map.json` — metadata som beskriver adaptern.

**Gitignored** (stort och regenererbart):
- `adapter_model.safetensors` (~60 MB) — regenereras genom att köra
  `02_training/action/train_mac.ipynb` eller `train_colab.ipynb`.
- `merged-model/` — regenereras med `python 02_training/export_to_ollama.py --adapter mac`.
- `*.gguf` — regenereras med `llama.cpp/convert_hf_to_gguf.py` (se [EXPORT-OLLAMA.md](EXPORT-OLLAMA.md)).

**Designval:** Vi pushar inte vikter till repot — varken via Git LFS, HF Hub
eller Releases. Träningen är snabb nog att köras om från
`01_data-prep/<modell>/training_data.jsonl` på en ny maskin. Se
[`../SETUP.md`](../SETUP.md) för hur man bootstrappar på en ny dator.

## Tre olika "färdiga modeller" — vilken är vilken?

| | Adapter (~60 MB) | Merged model (~1 GB) | GGUF Q8_0 (~278 MB) |
|--|-----------------|---------------------|---------------------|
| **Format** | LoRA-delta-vikter (PEFT) | Full HuggingFace-modell | Kvantiserad llama.cpp |
| **Behöver basmodell?** | Ja (laddas runtime) | Nej | Nej |
| **Inferens** | HF Transformers / vLLM | HF Transformers / vLLM | Ollama / llama.cpp |
| **Mac-lokal?** | Träning bara | Bara via HF Transformers | Ja (Ollama) |
| **Använd för** | Träningsoutput | Mellansteg eller vLLM | Final Ollama-modell |

## Nästa steg

→ `../04_smoke-tests/` — verifiera att modellen fungerar end-to-end.
