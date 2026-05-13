# FunctionGemma 270M – Lokal Mac-träning

## Sammanfattning

Vi har framgångsrikt finjusterat FunctionGemma 270M lokalt på Mac Air M4 (16GB) med LoRA,
helt utan Unsloth (som kräver CUDA). Modellen lärde sig tre custom functions:
`send_email`, `call_ai_api`, `chain_ai_then_email`.

## Stack

- **Modell:** `unsloth/functiongemma-270m-it` (Googles gated `google/functiongemma-270m-it` wrappat av Unsloth utan gate)
- **Libraries:** transformers 4.56.2, peft >=0.15.0, datasets 4.3.0, accelerate
- **Ingen Unsloth** – standard HuggingFace PEFT + Trainer
- **Device:** MPS (Apple Metal), float32 (MPS stödjer inte fp16-träning)
- **Optimizer:** adamw_torch (adamw_8bit/bitsandbytes funkar inte på Mac)

## Filer

| Fil | Beskrivning |
|-----|------------|
| `../tasks/aktor/prepare_data.ipynb` | Genererar `training/tasks/aktor/training_data.jsonl` (45 exempel, 3 functions) |
| `../tasks/aktor/training_data.jsonl` | Träningsdata i JSONL-format |
| `../tasks/aktor/train_mac.ipynb` | Träning på Mac med PEFT (denna guide) |
| `../tasks/aktor/train_colab.ipynb` | Träning på Google Colab med Unsloth |

## Kritiska insikter och problem

### 1. FunctionGemma ≠ vanlig Gemma 3

FunctionGemma 270M har **samma arkitektur** som Gemma 3 270M men en helt annan
**chat template** med speciella tokens för function calling:

- `<start_function_declaration>` / `<end_function_declaration>` – tool-definitioner
- `<start_function_call>call:name{...}<end_function_call>` – modellens function calls
- `<start_function_response>` / `<end_function_response>` – tool-resultat
- `<escape>` – wrapprar strängvärden i arguments

Denna template finns inbakad i modellens tokenizer-config på HuggingFace.

### 2. AutoProcessor, inte AutoTokenizer

Googles officiella kod använder `AutoProcessor` för att ladda FunctionGemma.
I praktiken returnerar detta en `GemmaTokenizerFast` (processorn *är* tokenizern),
men `AutoProcessor` ser till att rätt chat template laddas.

**Viktigt:** `processor` har ingen `.tokenizer`-egenskap. Använd `processor` direkt
för encode/decode.

### 3. Tool-format: OpenAI-style wrapper krävs

FunctionGemmas Jinja-template förväntar sig tools i OpenAI-format:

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

**Problem vi stötte på:** `training/tasks/aktor/prepare_data.ipynb` genererade tools i flat format
(utan `type`/`function` wrapper), vilket fick Jinja-templaten att krascha med
`'dict object' has no attribute 'function'`. Lösning: `ensure_openai_tool_format()`
i train-notebooken som wrappar flat → OpenAI-format on-the-fly.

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

## Colab-notebook (train_colab.ipynb) – STATUS: EJ TESTAD

Colab-notebooken (`training/tasks/aktor/train_colab.ipynb`) använder Unsloth och skiljer sig på flera sätt:

- `FastLanguageModel.from_pretrained` istf AutoModelForCausalLM
- `load_in_16bit=True` (CUDA fp16)
- `SFTConfig` + `SFTTrainer` istf TrainingArguments + Trainer
- `train_on_responses_only()` istf manuell label-maskning
- `r=128, alpha=256` (mer VRAM på GPU)
- `adamw_8bit` optimizer

**KÄNT PROBLEM:** Colab-notebooken har troligen samma tool-format-bugg som
Mac-versionen hade – `training_data.jsonl` har flat tools utan OpenAI-wrapper.
Unsloths patchade tokenizer *kanske* hanterar det, men det behöver verifieras.

**VIKTIGT FÖR NY CHATT:** Se punkt 3 och 4 ovan. Tool-formatet och hur
function calls formateras i träningsdata är det svåraste. Referera till detta
dokument.

## Resultat

Träningen producerade rimliga function calls för alla fyra testpromptar
(engelska + svenska). LoRA-adapter sparas i `training/tasks/aktor/adapter-mac/`.
