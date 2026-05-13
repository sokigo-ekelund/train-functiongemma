# Task: Aktör

Finjustering av FunctionGemma 270M som en **lokal aktionsmodell** med tre egna verktyg:

| Verktyg | Vad det gör |
|---------|-------------|
| `send_email` | Skickar mejl med `recipient`, `subject`, `body`. |
| `call_ai_api` | Anropar en AI-modell med en prompt och returnerar svar. |
| `chain_ai_then_email` | Kedja: generera innehåll med AI, skicka som mejl. |

Träningsdata är syntetisk (svenska + engelska prompts), OpenAI-style tool-format.

## Filer i den här mappen

| Fil | Roll |
|-----|------|
| `prepare_data.ipynb` | Genererar `training_data.jsonl` (45 exempel). |
| `training_data.jsonl` | Träningsdata för tasken. |
| `train_mac.ipynb` | Träning på Mac (MPS, PEFT, float32). |
| `train_colab.ipynb` | Träning på Google Colab (CUDA, Unsloth, fp16). |
| `adapter-mac/` | LoRA-output från Mac-träning (vikter gitignored). |
| `adapter-colab/` | LoRA-output från Colab-träning (vikter gitignored). |
| `Modelfile` | Ollama-konfig för aktör-modellen efter GGUF-konvertering. |

## Träna och exportera

Alla CLI-kommandon nedan körs från **repo-roten**.

1. Generera data: kör `prepare_data.ipynb` lokalt (i den här mappen).
2. Träna: öppna `train_mac.ipynb` (Mac) eller `train_colab.ipynb` (Colab).
3. Mergea: `python training/export_to_ollama.py --adapter mac` (eller `--adapter colab`).
4. Konvertera till GGUF och importera i Ollama enligt `../../docs/EXPORT-OLLAMA.md`.

Plattformsspecifika detaljer och kända gotchas finns i `../../docs/MAC-TRAINING.md` och `../../docs/COLAB-TRAINING.md`.

## Verifiering efter export

```bash
# Från repo-roten:
ollama create functiongemma-sidecar -f training/tasks/aktor/Modelfile
python demo/demo_email.py
```
