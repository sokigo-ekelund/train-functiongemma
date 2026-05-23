# FunctionGemma Action → Ollama Export

> **Konceptuell bakgrund** (varför merge, vad är kvantisering, varför
> behövs tokenizer-patchen) finns i [`../WALKTHROUGH.md`](../WALKTHROUGH.md)
> Steg 03. Den här guiden är *operativ*: kommandon, snippets, felsökning.

Steg-för-steg-guide för att konvertera den fintränade LoRA-adaptern till en
GGUF-modell som kan köras i Ollama.

## Översikt

```
LoRA adapter (.safetensors)
    ↓  02_training/export_to_ollama.py (merge_and_unload)
Full HuggingFace-modell (03_artefacts/action/merged-model/)
    ↓  patch tokenizer_config.json (special tokens)
    ↓  convert_hf_to_gguf.py --outtype q8_0
GGUF-fil (~278 MB, Q8_0)
    ↓  ollama create -f 02_training/action/Modelfile
Ollama-modell (functiongemma-action — redo att köra)
```

## Förutsättningar

- Python 3.10+
- Ollama installerat (`brew install ollama` eller [ollama.com](https://ollama.com))
- ~2 GB diskutrymme (temporärt under konvertering)
- En tränad LoRA-adapter i `03_artefacts/action/adapter-mac/` eller
  `03_artefacts/action/adapter-colab/`

## Steg 1: Merga LoRA-adapter till full modell

```bash
# Skapa virtuell miljö och installera beroenden
python3 -m venv .venv
source .venv/bin/activate
pip install torch transformers peft safetensors sentencepiece protobuf

# Merga — välj --adapter mac eller colab (kör från repo-roten)
python 02_training/export_to_ollama.py --adapter mac
```

Detta skapar `03_artefacts/action/merged-model/` med den fullständiga modellen i HuggingFace-format.

**Viktigt:** Scriptet laddar basmodellen i `float32` (inte `float16`) eftersom
Mac-träningen kördes i float32. Att merga i float16 ger numerisk instabilitet
(`inf`/`nan` i probability tensors).

## Steg 2: Kopiera tokenizer-filer

`export_to_ollama.py` sparar `tokenizer.model` och `tokenizer_config.json`,
men du behöver även se till att dessa filer finns i `03_artefacts/action/merged-model/`:

```bash
cp 03_artefacts/action/adapter-mac/tokenizer.model       03_artefacts/action/merged-model/
cp 03_artefacts/action/adapter-mac/special_tokens_map.json 03_artefacts/action/merged-model/
cp 03_artefacts/action/adapter-mac/added_tokens.json     03_artefacts/action/merged-model/
```

Utan dessa filer fallbackar GGUF-konverteraren till en BPE-tokenizer istället
för SentencePiece, vilket ger fel tokenizer-hash och missar specialtokens.

## Steg 3: Patcha special tokens (kritiskt!)

FunctionGemma har 9 specialtokens som måste markeras som **CONTROL** i GGUF
(typ 3), annars behandlar Ollama dem som vanlig text. Bakgrund och
felsökningssymptom: [`../WALKTHROUGH.md`](../WALKTHROUGH.md) under
*"Tokenizer-patchen — varför den behövs"*.

Token-ID:n som måste patchas:

| Token ID | Token | Funktion |
|----------|-------|----------|
| 46 | `<start_function_declaration>` | Start av tool-deklaration |
| 47 | `<end_function_declaration>` | Slut på tool-deklaration |
| 48 | `<start_function_call>` | Start av funktionsanrop |
| 49 | `<end_function_call>` | Slut på funktionsanrop |
| 50 | `<start_function_response>` | Start av funktionssvar |
| 51 | `<end_function_response>` | Slut på funktionssvar |
| 52 | `<escape>` | Escape-delimiter för strängvärden |
| 105 | `<start_of_turn>` | Start av turn (Gemma chat format) |
| 106 | `<end_of_turn>` | Slut på turn |

`convert_hf_to_gguf.py` läser `added_tokens_decoder` i
`tokenizer_config.json` för att avgöra tokentyp. Patchen sätter
`special: true` för alla nio.

**Kör denna patch innan GGUF-konvertering:**

```python
import json

SPECIAL_TOKENS = {
    46: "<start_function_declaration>",
    47: "<end_function_declaration>",
    48: "<start_function_call>",
    49: "<end_function_call>",
    50: "<start_function_response>",
    51: "<end_function_response>",
    52: "<escape>",
    105: "<start_of_turn>",
    106: "<end_of_turn>",
}

with open("03_artefacts/action/merged-model/tokenizer_config.json") as f:
    config = json.load(f)

decoder = config.get("added_tokens_decoder", {})
for tid, content in SPECIAL_TOKENS.items():
    decoder[str(tid)] = {
        "content": content,
        "lstrip": False,
        "normalized": False,
        "rstrip": False,
        "single_word": False,
        "special": True,
    }
config["added_tokens_decoder"] = decoder

with open("03_artefacts/action/merged-model/tokenizer_config.json", "w") as f:
    json.dump(config, f, indent=2, ensure_ascii=False)
```

### Hur man verifierar att det fungerade

Efter GGUF-konvertering kan man verifiera med:

```python
import gguf

reader = gguf.GGUFReader("03_artefacts/action/functiongemma-action-Q8_0.gguf")
types_field = reader.fields["tokenizer.ggml.token_type"]
tokens_field = reader.fields["tokenizer.ggml.tokens"]

for tid in [46, 47, 48, 49, 50, 51, 52, 105, 106]:
    ttype = types_field.parts[types_field.data[tid]].item()
    tok = bytes(tokens_field.parts[tokens_field.data[tid]]).decode()
    # ttype ska vara 3 (CONTROL), inte 1 (NORMAL)
    print(f"  Token {tid}: type={ttype} ({'CONTROL' if ttype == 3 else 'WRONG!'})  {tok}")
```

## Steg 4: Konvertera till GGUF

```bash
git clone https://github.com/ggml-org/llama.cpp.git
pip install -r llama.cpp/requirements/requirements-convert_hf_to_gguf.txt
```

Konverteringsscriptet stödjer Q8_0 direkt — inget behov av att bygga
llama.cpp med cmake:

```bash
python llama.cpp/convert_hf_to_gguf.py 03_artefacts/action/merged-model \
    --outtype q8_0 \
    --outfile 03_artefacts/action/functiongemma-action-Q8_0.gguf
```

### Storleksjämförelse

| Format | Storlek |
|--------|---------|
| f32 | ca 1.0 GB |
| f16 | ca 518 MB |
| **Q8_0** | **ca 278 MB** ← rekommenderat |
| Q4_K_M | ca 150 MB |

Vi kör Q8_0 av default. Resonemang om varför Q8_0 är säkert val för 270M:
[`../WALKTHROUGH.md`](../WALKTHROUGH.md) under *"Vad är kvantisering"*.

## Steg 5: Importera i Ollama

Action-modellen har en färdig `02_training/action/Modelfile`. Den pekar på
`../../03_artefacts/action/functiongemma-action-Q8_0.gguf` (relativt Modelfile)
och innehåller chat-template, stop-tokens och system-prompt med alla tre
tool-deklarationer.

```bash
ollama create functiongemma-action -f 02_training/action/Modelfile
```

## Steg 6: Testa

```bash
# Engelska (fungerar bäst)
ollama run functiongemma-action "Send email to anna@example.com about the meeting moved to 3pm"

# AI API-anrop
ollama run functiongemma-action "Use GPT-4 to write a poem about cats"

# Chain-funktion (svenska)
ollama run functiongemma-action "Använd Claude för att skriva en rapport och skicka den till erik@test.se"
```

Förväntad output (exempel):

```
<start_function_call>call:send_email{recipient:<escape>anna@example.com<escape>,subject:<escape>the meeting moved to 3pm<escape>,body:<escape>The meeting moved to 3pm.<escape>}<end_function_call>
```

### Via API

```bash
curl -s http://localhost:11434/api/generate -d '{
  "model": "functiongemma-action",
  "prompt": "Send email to anna@example.com about the meeting moved to 3pm",
  "stream": false
}' | python3 -m json.tool
```

## Modelfile-anpassning

`02_training/action/Modelfile` innehåller:

- **FROM** — Sökväg till GGUF-filen (relativ från Modelfile)
- **TEMPLATE** — Gemma 3-format med `<start_of_turn>` / `<end_of_turn>`
- **SYSTEM** — Alla tre tool-deklarationer i FunctionGemmas nativa format
- **PARAMETER stop** — Stoppar generering vid `<end_of_turn>` och `<end_function_call>`
- **PARAMETER temperature 0.1** — Låg temperatur för deterministiska function calls
- **PARAMETER num_ctx 2048** — Kontextfönster

### Anpassa tools

Redigera `SYSTEM`-blocket i `02_training/action/Modelfile` för att ändra
tillgängliga tools. Varje tool wrappas i `<start_function_declaration>` /
`<end_function_declaration>` med FunctionGemmas specifika format:

```
<start_function_declaration>declaration:funktionsnamn{description:<escape>Beskrivning<escape>,parameters:{properties:{param1:{description:<escape>Beskrivning<escape>,type:<escape>STRING<escape>}},required:[<escape>param1<escape>],type:<escape>OBJECT<escape>}}<end_function_declaration>
```

Se `../02_training/MAC-TRAINING.md` avsnitt 3 för formatdetaljer. Nya modeller
(t.ex. en framtida `router`) får sin egen `Modelfile` under
`02_training/<modell>/Modelfile` med tillämpningens egna verktygsdeklarationer.

## Felsökning

### Modellen genererar vanlig text istället för function calls

**Trolig orsak:** Special tokens är markerade som NORMAL istället för CONTROL
i GGUF-filen. Se [Steg 3](#steg-3-patcha-special-tokens-kritiskt) ovan.

**Symptom:**
- Tokens som `<end_of_turn>` visas som `<end_of-turn>` (fel tokenisering)
- Modellen svarar med fritext som "Send an email to a recipient..."
- Funktionsanropsformat saknas helt

**Verifiering:** Kör verifieringsscriptet i Steg 3 — alla 9 tokens ska ha
type=3 (CONTROL).

### "model not found" vid ollama create

Kontrollera att GGUF-filens sökväg i `Modelfile` (`FROM`-raden) är korrekt
relativt till var Modelfile-filen ligger. Standard är `../../03_artefacts/action/...`.

### RuntimeError: probability tensor contains inf/nan

Basmodellen har tränats i float32 på Mac. Om du laddar i float16 vid merge
kan viktvärdena overflow:a. Lösning: använd `dtype=torch.float32` i
`02_training/export_to_ollama.py` (redan satt som default).

### Tokenizer-varningar vid GGUF-konvertering

Varningar om "replacing token" för de 9 specialtokens är förväntade och
ofarliga — det är just patchen från Steg 3 som träder i kraft.

### BPE pre-tokenizer was not recognized

Saknade SentencePiece-filer i `03_artefacts/action/merged-model/`. Se [Steg 2](#steg-2-kopiera-tokenizer-filer).

## Filöversikt efter export

```
train-functiongemma/
├── 03_artefacts/action/
│   ├── merged-model/                              # Full HF-modell (mellansteg, gitignored)
│   │   ├── model.safetensors
│   │   ├── config.json
│   │   ├── tokenizer.model
│   │   ├── tokenizer_config.json                 # Patchad med added_tokens_decoder
│   │   ├── special_tokens_map.json
│   │   └── added_tokens.json
│   └── functiongemma-action-Q8_0.gguf            # Slutprodukt, ~278 MB (gitignored)
└── 02_training/
    ├── export_to_ollama.py                        # Merge-script
    └── action/Modelfile                           # Ollama-konfiguration för action-modellen
```
