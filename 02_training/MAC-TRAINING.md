# FunctionGemma 270M – Lokal Mac-träning

> **Konceptuell bakgrund** (varför LoRA, vad är PEFT, hur ser pipelinen ut)
> finns i [`../WALKTHROUGH.md`](../WALKTHROUGH.md). Den här guiden är
> *teknisk referens*: stack, filer, gotchas — för dig som redan känner
> dig hemma med grunderna och vill köra på Mac.

## Sammanfattning

FunctionGemma 270M finjusteras lokalt på Mac (Apple Silicon, t.ex. M4 16GB)
med LoRA — utan Unsloth (som kräver CUDA). Modellen lär sig tre custom
functions: `send_email`, `call_ai_api`, `chain_ai_then_email`.

## Stack

- **Modell:** `unsloth/functiongemma-270m-it` (Googles gated `google/functiongemma-270m-it` wrappat av Unsloth utan gate)
- **Libraries:** transformers 4.56.2, peft >=0.15.0, datasets 4.3.0, accelerate
- **Ingen Unsloth** – standard HuggingFace PEFT + Trainer
- **Device:** MPS (Apple Metal), float32 (MPS stödjer inte fp16-träning)
- **Optimizer:** adamw_torch (adamw_8bit/bitsandbytes funkar inte på Mac)

## Filer

| Fil | Beskrivning |
|-----|------------|
| `../01_data-prep/action/prepare_data.ipynb` | Genererar `01_data-prep/action/training_data.jsonl` (45 exempel, 3 functions) |
| `../01_data-prep/action/training_data.jsonl` | Träningsdata i JSONL-format |
| `action/train_mac.ipynb` | Träning på Mac med PEFT (denna guide) |
| `action/train_colab.ipynb` | Träning på Google Colab med Unsloth |

## Tekniska detaljer och gotchas

### 1. FunctionGemma ≠ vanlig Gemma 3

FunctionGemma har samma arkitektur som Gemma 3 270M men en helt annan chat
template med specialtokens för function calling (`<start_function_call>`,
`<escape>` m.fl.). Konceptuell bakgrund: [`../WALKTHROUGH.md`](../WALKTHROUGH.md)
under *"Förkunskap"*. Templaten är inbakad i modellens tokenizer-config på
Hugging Face.

### 2. AutoProcessor, inte AutoTokenizer

Googles officiella kod använder `AutoProcessor` för att ladda FunctionGemma.
I praktiken returnerar detta en `GemmaTokenizerFast` (processorn *är* tokenizern),
men `AutoProcessor` ser till att rätt chat template laddas.

**Viktigt:** `processor` har ingen `.tokenizer`-egenskap. Använd `processor` direkt
för encode/decode.

### 3. Tool-format: OpenAI-style wrapper krävs

FunctionGemmas Jinja-template förväntar sig tools wrappade i
`{"type": "function", "function": {...}}`-skalet. Skickas tools in i flat
format (utan wrappern) kraschar templaten med
`'dict object' has no attribute 'function'`.

`01_data-prep/action/prepare_data.ipynb` skriver tools i flat format för
läsbarhet. Train-notebooken har därför `ensure_openai_tool_format()` som
wrappar on-the-fly innan `apply_chat_template` anropas. Bakgrund:
[`../WALKTHROUGH.md`](../WALKTHROUGH.md) Steg 01.

Format-exempel:

```json
{
  "type": "function",
  "function": {
    "name": "send_email",
    "description": "...",
    "parameters": {
      "type": "object",
      "properties": { ... },
      "required": [...]
    }
  }
}
```

### 4. Tool calls kan INTE skickas genom apply_chat_template

`apply_chat_template` med assistant-meddelanden som innehåller `tool_calls`
kraschar med `UndefinedError`. Lösningen:

1. Skicka **bara** developer + user-meddelanden genom `apply_chat_template`
   med `add_generation_prompt=True` (ger `<start_of_turn>model\n`)
2. **Manuellt** appenda modellens function call i rätt format:
   `<start_function_call>call:name{key:<escape>value<escape>,...}<end_function_call><end_of_turn>`

### 5. Label-maskning (train on responses only)

Utan Unsloths `train_on_responses_only()` gör vi manuell label-maskning:

- Tokenisera hela texten
- Hitta `<start_of_turn>model\n` i token-sekvensen
- Sätt labels = -100 för allt innan (system, tools, user)
- Träna bara på modellens svar (function call)

### 6. JupyterLab Desktop – specifika problem

- **`!pip install` hamnar i fel Python.** Lösning: `!{sys.executable} -m pip install`
- **scipy/numpy krasch** (`libgfortran.5.dylib` not found). Lösning: pinna scipy<1.15 + numpy<2.3.0 med `--force-reinstall`
- **`>=` i pip-kommandon tolkas av zsh som redirect.** Lösning: citattecken `"peft>=0.15.0"`
- **`%%capture` döljer installationsfel.** Ta bort vid debugging.

### 7. Modell-access (gated repo)

`google/functiongemma-270m-it` är gated. Använd `unsloth/functiongemma-270m-it`
som är samma modell utan gate (ingen HuggingFace-inloggning krävs).

### 8. Transformer-varningar (fixade)

- `torch_dtype` deprecated → använd `dtype`
- `attn_implementation='eager'` rekommenderas för Gemma 3
- `tokenizer=` deprecated i Trainer → använd `processing_class=`

## Träningsconfig

```
LoRA: r=64, alpha=128, dropout=0.05
Targets: q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj
Batch: 2 x 8 gradient accumulation = 16 effektiv
Epoker: 5
LR: 2e-4, cosine scheduler, warmup 10 steps
Optimizer: adamw_torch
Precision: float32 (MPS krav)
```

## Colab-pipelinen

Colab-träningen har en egen guide: [`COLAB-TRAINING.md`](COLAB-TRAINING.md).
Den dokumenterar Unsloth-stacken, parameter-skillnaderna (r=128 vs r=64,
fp16 vs float32, adamw_8bit vs adamw_torch) och hur Colab hanterar
label-maskning automatiskt via `train_on_responses_only()`.

## Resultat

Träningen producerade rimliga function calls för alla fyra testpromptar
(engelska + svenska). LoRA-adapter sparas i `03_artefacts/action/adapter-mac/`.
