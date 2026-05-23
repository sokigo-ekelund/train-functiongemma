# 02_training — Finjustera modellen

**Vad steget gör:** Läser `training_data.jsonl` från `01_data-prep/<modell>/`
och tränar en LoRA-adapter ovanpå basmodellen `unsloth/functiongemma-270m-it`.
Output: en LoRA-adapter (~60 MB i `.safetensors`) som skrivs direkt till
`03_artefacts/<modell>/adapter-{mac|colab}/`.

## Innehåll

| Fil/mapp | Roll |
|----------|------|
| [MAC-TRAINING.md](MAC-TRAINING.md) | Mac-träning: stack, filer, kritiska insikter, gotchas |
| [COLAB-TRAINING.md](COLAB-TRAINING.md) | Colab-träning + skillnader mot Mac |
| [export_to_ollama.py](export_to_ollama.py) | Mergar vald LoRA-adapter med basmodellen → `03_artefacts/<modell>/merged-model/` |
| [action/](action/) | Action-modellens notebooks och Ollama-konfig (`train_mac.ipynb`, `train_colab.ipynb`, `Modelfile`) |

Framtida modeller (t.ex. `router/`) läggs som syskonmappar bredvid `action/`.

## Välj plattform

| | Mac | Google Colab |
|--|-----|-------------|
| **Notebook** | `action/train_mac.ipynb` | `action/train_colab.ipynb` |
| **GPU** | Apple MPS | NVIDIA T4 (CUDA) |
| **Stack** | transformers + PEFT + HuggingFace Trainer | Unsloth + trl (`SFTTrainer`) |
| **Precision** | float32 (MPS-krav) | float16 |
| **Optimizer** | adamw_torch | adamw_8bit (bitsandbytes) |
| **Tid** | ~5–15 min på M-serien | ~3–5 min på T4 |
| **Output-path för adapter** | `../03_artefacts/action/adapter-mac/` | Ladda ner zip → packa upp till `03_artefacts/action/adapter-colab/` |
| **Guide** | [MAC-TRAINING.md](MAC-TRAINING.md) | [COLAB-TRAINING.md](COLAB-TRAINING.md) |

## Exportera till körbar modell

När adaptern finns, merga in den i basmodellen (kör från repo-roten):

```bash
python 02_training/export_to_ollama.py --adapter mac     # eller --adapter colab
```

Detta producerar `03_artefacts/action/merged-model/` (full HF-modell). Därefter
konverteras den till GGUF / serveras med vLLM enligt
`../03_artefacts/EXPORT-OLLAMA.md` eller `../03_artefacts/EXPORT-VLLM.md`.

## Att veta

- **LoRA, inte fullträning.** Vi tränar bara små rank-decomposition-matriser
  ovanpå basmodellen — det är därför adaptern är ~60 MB istället för 1 GB.
- **Plattformsadaptrarna är inte utbytbara.** Mac (r=64) och Colab (r=128) ger
  olika hyperparametrar; använd `--adapter mac` med `adapter-mac/` och
  `--adapter colab` med `adapter-colab/`.
- **Ollama-namnet på modellen är `functiongemma-action`** (se `action/Modelfile`).
  Framtida modeller får egna namn (`functiongemma-router`, etc.) eftersom
  Ollama inte stöder runtime-byte av LoRA.

## Nästa steg

→ `../03_artefacts/` — där den exporterade modellen lever och konverteras till GGUF.
