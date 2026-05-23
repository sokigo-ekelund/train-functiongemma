# FunctionGemma 270M – Google Colab-träning med Unsloth

> **Konceptuell bakgrund** (varför LoRA, vad är PEFT, hur ser pipelinen ut)
> finns i [`../WALKTHROUGH.md`](../WALKTHROUGH.md). Den här guiden är
> *teknisk referens* för dig som vill köra träningen på Colab.

## Sammanfattning

Finträning av FunctionGemma 270M på Google Colab med Unsloth och CUDA GPU (T4).
Modellen lär sig tre custom functions: `send_email`, `call_ai_api`, `chain_ai_then_email`.

## Stack

- **Modell:** `unsloth/functiongemma-270m-it` (Googles `google/functiongemma-270m-it` utan gate)
- **Libraries:** Unsloth, transformers 4.56.2, trl (SFTTrainer), peft, datasets 4.3.0
- **Unsloth** för GPU-optimeringar (gradient checkpointing, memory-efficient LoRA)
- **Device:** CUDA (T4 GPU på Colab free tier)
- **Precision:** float16
- **Optimizer:** adamw_8bit (via bitsandbytes)

## Filer

| Fil | Beskrivning |
|-----|------------|
| `../01_data-prep/action/prepare_data.ipynb` | Genererar `01_data-prep/action/training_data.jsonl` (45 exempel, 3 functions) |
| `../01_data-prep/action/training_data.jsonl` | Träningsdata i JSONL-format |
| `action/train_colab.ipynb` | Träning på Colab med Unsloth (denna guide) |
| `action/train_mac.ipynb` | Alternativ: träning på Mac med PEFT |

## Så här kör du

1. Öppna `02_training/action/train_colab.ipynb` i Google Colab
2. Runtime > Change runtime type > **T4 GPU**
3. Ladda upp `01_data-prep/action/training_data.jsonl` till Colabs Files-panel (eller använd `files.upload()`)
4. Kör alla celler uppifrån och ned

## Kritiska insikter

### Delade med Mac-versionen

Se `MAC-TRAINING.md` (samma mapp) för fullständig dokumentation av:

1. **FunctionGemma vs vanlig Gemma 3** — annan chat template med specialtokens
2. **AutoProcessor vs AutoTokenizer** — Unsloth hanterar detta internt
3. **Tool-format: OpenAI-style wrapper krävs** — `ensure_openai_tool_format()` konverterar
4. **Tool calls kan INTE skickas genom apply_chat_template** — manuell separation krävs
5. **Label-maskning** — Unsloths `train_on_responses_only()` används istället för manuell maskning

### Colab-specifika skillnader

| Aspekt | Mac | Colab |
|--------|-----|-------|
| Modell-laddning | `AutoModelForCausalLM` + `AutoProcessor` | `FastLanguageModel.from_pretrained` |
| LoRA | `peft.get_peft_model()` | `FastLanguageModel.get_peft_model()` |
| Trainer | `Trainer` + `TrainingArguments` | `SFTTrainer` + `SFTConfig` |
| Label-maskning | Manuell (hitta `<start_of_turn>model\n`) | `train_on_responses_only()` |
| Precision | float32 (MPS-krav) | float16 (CUDA) |
| Optimizer | adamw_torch | adamw_8bit |
| Gradient checkpointing | Nej | `"unsloth"` |

### Implementationsdetaljer värda att känna till

1. **`ensure_openai_tool_format()` används** — `01_data-prep/action/training_data.jsonl`
   har flat tool-format som wrappas till OpenAI-format innan
   `apply_chat_template` anropas. Bakgrund: [`../WALKTHROUGH.md`](../WALKTHROUGH.md) Steg 01.

2. **`format_example()` separerar tool calls manuellt** — Assistant-meddelanden
   med `tool_calls` plockas ut och function call-strängen byggs manuellt i
   FunctionGemma-format (`<start_function_call>call:name{...}<end_function_call>`).

3. **trl-version pinnas inte** — Låter Unsloth-installationen hantera rätt
   version, undviker API-inkompatibilitet med transformers 4.56.2.

4. **`role: "developer"` i test-promptar** — FunctionGemmas förväntade roll
   för system-instruktioner, inte `role: "system"`.

## Träningsconfig

```
LoRA: r=128, alpha=256, dropout=0
Targets: q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj
Batch: 4 x 4 gradient accumulation = 16 effektiv
Epoker: 3
LR: 2e-4, linear scheduler, warmup 5 steps
Optimizer: adamw_8bit
Precision: float16
Gradient checkpointing: unsloth
```

## Output

LoRA-adapter sparas i `functiongemma-action-lora/` (relativt till notebooken på Colab) och kan laddas ned som zip. Packa upp den i `03_artefacts/action/adapter-colab/` lokalt för att kunna köra `python 02_training/export_to_ollama.py --adapter colab`.
