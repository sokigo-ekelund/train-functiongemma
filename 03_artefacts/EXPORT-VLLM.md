# FunctionGemma Action → vLLM Serving

Steg-för-steg-guide för att serva den fintränade modellen med
[vLLM](https://docs.vllm.ai/) på en maskin med NVIDIA GPU.

## Översikt

```
LoRA adapter (.safetensors)
    ↓  02_training/export_to_ollama.py (merge_and_unload)   ← samma steg som Ollama
Full HuggingFace-modell (03_artefacts/action/merged-model/)
    ↓  kopiera till GPU-maskin
    ↓  vllm serve
OpenAI-kompatibelt API (port 8000)
```

Jämfört med Ollama-pipelinen behövs **ingen** GGUF-konvertering och **ingen**
special token-patch — vLLM använder HuggingFace-tokenizern direkt.

## Förutsättningar

- Linux-maskin med **NVIDIA GPU** (CUDA 12.1+)
- Python 3.10+
- ~2 GB diskutrymme för modellen
- En tränad LoRA-adapter i `03_artefacts/action/adapter-mac/` eller
  `03_artefacts/action/adapter-colab/`

**OBS:** vLLM stödjer inte Apple Silicon (MPS). För lokal Mac-körning,
använd Ollama istället (se `EXPORT-OLLAMA.md`).

## Steg 1: Merga LoRA-adapter till full modell

Detta steg kan göras lokalt (t.ex. på din Mac) innan du kopierar till
GPU-maskinen. Det är samma merge-steg som för Ollama.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install torch transformers peft safetensors sentencepiece protobuf

# Merga — välj --adapter mac eller colab (kör från repo-roten)
python 02_training/export_to_ollama.py --adapter mac
```

Detta skapar `03_artefacts/action/merged-model/` med den fullständiga modellen i HuggingFace-format.

## Steg 2: Kopiera chat template

Chat-templaten konverterar OpenAI-format (tools/tool_calls) till
FunctionGemmas nativa specialtoken-format. Den finns redan sparad av
tränings-notebooken:

```bash
cp 03_artefacts/action/adapter-mac/chat_template.jinja 03_artefacts/action/merged-model/
```

## Steg 3: Kopiera till GPU-maskinen

Kopiera hela `03_artefacts/action/merged-model/`-katalogen till din GPU-maskin:

```bash
# Exempel med rsync
rsync -avz 03_artefacts/action/merged-model/ user@gpu-server:~/functiongemma-action/

# Eller med scp
scp -r 03_artefacts/action/merged-model/ user@gpu-server:~/functiongemma-action/
```

### Alternativ: Pusha till HuggingFace Hub

Om du föredrar att hämta modellen via HuggingFace Hub:

```python
from huggingface_hub import HfApi

api = HfApi()
api.upload_folder(
    folder_path="03_artefacts/action/merged-model",
    repo_id="ditt-användarnamn/functiongemma-action",
    repo_type="model",
)
```

Då kan du starta vLLM med repo-ID istället för lokal sökväg.

## Steg 4: Installera vLLM på GPU-maskinen

```bash
pip install vllm
```

Verifiera att CUDA fungerar:

```bash
python -c "import torch; print(f'CUDA: {torch.cuda.is_available()}, GPU: {torch.cuda.get_device_name(0)}')"
```

## Steg 5: Starta vLLM-servern

### Alternativ A: Mergad modell (rekommenderat)

```bash
vllm serve ~/functiongemma-action/ \
    --chat-template ~/functiongemma-action/chat_template.jinja \
    --host 0.0.0.0 \
    --port 8000 \
    --dtype float16
```

### Alternativ B: Basmodell + LoRA (utan merge)

Om du kopierar LoRA-adaptern direkt istället för att merga kan vLLM
ladda den dynamiskt. Detta är användbart om du vill serva flera
LoRA-varianter på samma basmodell.

```bash
# Kopiera LoRA-adaptern till GPU-maskinen
rsync -avz 03_artefacts/action/adapter-mac/ user@gpu-server:~/functiongemma-action-lora/

# Starta med --enable-lora
vllm serve unsloth/functiongemma-270m-it \
    --enable-lora \
    --lora-modules functiongemma-action=~/functiongemma-action-lora/ \
    --chat-template ~/functiongemma-action-lora/chat_template.jinja \
    --host 0.0.0.0 \
    --port 8000
```

Detta är också mönstret för att serva **flera modeller samtidigt**: ladda upp
`03_artefacts/action/adapter-mac/` och `03_artefacts/router/adapter-mac/` (när
router-modellen finns) som separata `--lora-modules` och välj rätt via
`model`-fältet i request:en.

Med detta alternativ anger du `"model": "functiongemma-action"` i
API-anropen för att aktivera LoRA-adaptern.

## Steg 6: Testa

### Enkel textgenerering

```bash
curl -s http://gpu-server:8000/v1/completions -d '{
  "model": "functiongemma-action",
  "prompt": "<start_of_turn>user\nSend email to anna@example.com about the meeting<end_of_turn>\n<start_of_turn>model\n",
  "max_tokens": 200,
  "stop": ["<end_of_turn>", "<end_function_call>"],
  "temperature": 0.1
}' | python3 -m json.tool
```

### Med chat completions API och tools

```bash
curl -s http://gpu-server:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
  "model": "functiongemma-action",
  "messages": [
    {
      "role": "system",
      "content": "You are a helpful assistant that can call functions."
    },
    {
      "role": "user",
      "content": "Send email to anna@example.com about the meeting moved to 3pm"
    }
  ],
  "tools": [
    {
      "type": "function",
      "function": {
        "name": "send_email",
        "description": "Send an email to a recipient",
        "parameters": {
          "type": "object",
          "properties": {
            "recipient": {"type": "string", "description": "The email address"},
            "subject": {"type": "string", "description": "The subject line"},
            "body": {"type": "string", "description": "The body content"}
          },
          "required": ["recipient", "subject", "body"]
        }
      }
    }
  ],
  "stop": ["<end_of_turn>", "<end_function_call>"],
  "temperature": 0.1
}' | python3 -m json.tool
```

Förväntad output i `choices[0].message.content`:

```
<start_function_call>call:send_email{body:<escape>The meeting moved to 3pm.<escape>,recipient:<escape>anna@example.com<escape>,subject:<escape>the meeting moved to 3pm<escape>}<end_function_call>
```

### Fler testexempel

```bash
# AI API-anrop
curl -s http://gpu-server:8000/v1/chat/completions -d '{
  "model": "functiongemma-action",
  "messages": [
    {"role": "system", "content": "You are a helpful assistant that can call functions."},
    {"role": "user", "content": "Use GPT-4 to write a poem about cats"}
  ],
  "tools": [... samma tools som ovan ...],
  "stop": ["<end_of_turn>", "<end_function_call>"],
  "temperature": 0.1
}'

# Chain-funktion
curl -s http://gpu-server:8000/v1/chat/completions -d '{
  "model": "functiongemma-action",
  "messages": [
    {"role": "system", "content": "You are a helpful assistant that can call functions."},
    {"role": "user", "content": "Använd Claude för att skriva en rapport och skicka den till erik@test.se"}
  ],
  "tools": [... alla tre tools ...],
  "stop": ["<end_of_turn>", "<end_function_call>"],
  "temperature": 0.1
}'
```

## Parsa tool calls i applikationskod

vLLM har inbyggda tool parsers för vissa modellformat (Hermes, Llama, Mistral),
men inte för FunctionGemma. Modellens output kommer som rå text i
FunctionGemmas nativa format. Här är ett Python-exempel för att parsa det:

```python
import re
import json

def parse_function_call(text: str) -> dict | None:
    """Parsa FunctionGemma-format till strukturerad dict.

    Input:  '<start_function_call>call:send_email{body:<escape>Hello<escape>,
             recipient:<escape>a@b.com<escape>}<end_function_call>'
    Output: {'name': 'send_email', 'arguments': {'body': 'Hello', 'recipient': 'a@b.com'}}
    """
    match = re.search(
        r"<start_function_call>call:(\w+)\{(.+?)\}<end_function_call>",
        text, re.DOTALL,
    )
    if not match:
        return None

    name = match.group(1)
    params_str = match.group(2)

    arguments = {}
    for param_match in re.finditer(
        r"(\w+):<escape>(.*?)<escape>", params_str
    ):
        arguments[param_match.group(1)] = param_match.group(2)

    return {"name": name, "arguments": arguments}


# Exempel
response_text = (
    "<start_function_call>call:send_email{"
    "body:<escape>The meeting moved to 3pm.<escape>,"
    "recipient:<escape>anna@example.com<escape>,"
    "subject:<escape>the meeting moved to 3pm<escape>"
    "}<end_function_call>"
)

result = parse_function_call(response_text)
print(json.dumps(result, indent=2))
# {
#   "name": "send_email",
#   "arguments": {
#     "body": "The meeting moved to 3pm.",
#     "recipient": "anna@example.com",
#     "subject": "the meeting moved to 3pm"
#   }
# }
```

## Jämförelse: vLLM vs Ollama

| | Ollama | vLLM |
|--|--------|------|
| **Modellformat** | GGUF (kräver konvertering) | HuggingFace direkt |
| **Special token-patch** | Ja (kritiskt) | Nej |
| **GPU-krav** | Valfritt (CPU/MPS/CUDA) | NVIDIA CUDA (eller AMD ROCm) |
| **Mac-stöd** | Ja | Nej |
| **API-format** | Eget Ollama-API | OpenAI-kompatibelt |
| **Concurrent requests** | Sekventiellt | Continuous batching |
| **Dynamisk LoRA** | Nej | Ja (--enable-lora) |
| **Kvantisering** | GGUF Q4/Q8 etc. | AWQ, GPTQ, FP8 |

**Tumregel:** Ollama för lokal utveckling på Mac, vLLM för
server-deployment med NVIDIA GPU.

## Felsökning

### "torch.cuda.OutOfMemoryError"

FunctionGemma 270M är liten (~518 MB i float16), så detta bör inte
hända med moderna GPUer. Om det ändå händer, prova `--dtype float16`
eller `--gpu-memory-utilization 0.9`.

### Modellen genererar vanlig text istället för function calls

Kontrollera att:
1. Chat-templaten (`--chat-template`) pekar på rätt fil
2. Tools skickas med i API-anropet (annars får modellen inga
   function declarations i prompten)
3. Stop-tokens (`<end_of_turn>`, `<end_function_call>`) är med

### "Model architecture not supported"

Verifiera att `03_artefacts/action/merged-model/config.json` har
`"model_type": "gemma2"` (eller `"gemma"`). vLLM stödjer båda via
`GemmaForCausalLM` / `Gemma2ForCausalLM`.

### Chat template-fel

Om vLLM klagar på chat-templaten, verifiera att filen
`chat_template.jinja` kopierades korrekt (se Steg 2). Templaten
använder FunctionGemma-specifika macros för att formatera tool
declarations.

### Tokenizer-varningar

Varningar om "Special tokens have been added in the vocabulary" är
normala och ofarliga — det är FunctionGemmas 9 specialtokens som
registreras.

## Filöversikt — vad som behövs på GPU-maskinen

```
~/functiongemma-action/           # = 03_artefacts/action/merged-model/ (kopierad)
├── model.safetensors             # Modellvikter (~518 MB i float32)
├── config.json                   # Modellarkitektur
├── tokenizer.model               # SentencePiece-tokenizer
├── tokenizer.json                # Fast tokenizer
├── tokenizer_config.json         # Tokenizer-konfiguration
├── special_tokens_map.json       # Special tokens
├── added_tokens.json             # Added tokens
├── chat_template.jinja           # FunctionGemma chat template
└── generation_config.json        # Genererings-defaults
```
