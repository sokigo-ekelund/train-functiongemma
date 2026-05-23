# WALKTHROUGH.md – Träna FunctionGemma 270M, från noll till körande modell

En pedagogisk genomgång av hela pipelinen — *varför* den ser ut som den gör,
vad nyckelbegreppen betyder, och var det gör ont. Den här filen är skriven
för dig som klonar repot för första gången och vill *förstå* projektet,
inte bara kopiera bash-rader.

## Hur du läser den här guiden

Repots dokumentation är en pyramid. Olika filer är skrivna för olika
lärotillfällen:

| Vill jag... | Läs |
|---|---|
| Förstå vad projektet är på 30 sekunder | [`README.md`](README.md) |
| Förstå *varför* pipelinen ser ut så här (du är här) | `WALKTHROUGH.md` |
| Slå upp ett ord ("Vad var GGUF nu igen?") | [`GLOSSARY.md`](GLOSSARY.md) |
| Köra steget — kort recept för gång 4+ | `0X_*/README.md` |
| Sätta upp en ny dator från ren clone | [`SETUP.md`](SETUP.md) |
| Plattformsspecifika gotchas i träning | [`02_training/MAC-TRAINING.md`](02_training/MAC-TRAINING.md) / [`02_training/COLAB-TRAINING.md`](02_training/COLAB-TRAINING.md) |
| Detaljer om export och servering | [`03_artefacts/EXPORT-OLLAMA.md`](03_artefacts/EXPORT-OLLAMA.md) / [`03_artefacts/EXPORT-VLLM.md`](03_artefacts/EXPORT-VLLM.md) |

**Läsavtal:** den här guiden förklarar *varför* och pekar vidare. Den
duplicerar inte bash-kommandon som finns i de operativa filerna — istället
står det i slutet av varje kapitel "→ Kör enligt …".

## Vad vi vill uppnå

Vi tar en pyttesmå språkmodell — **FunctionGemma 270M**, 270 miljoner
parametrar — och tränar den till att *enbart* producera **function calls**
till tre verktyg:

- `send_email(recipient, subject, body)`
- `call_ai_api(provider, prompt)`
- `chain_ai_then_email(provider, prompt, recipient)`

Ingen fritextkonversation. Inget tjafs. Bara strukturerad output som ett
kringliggande system kan köra.

### Varför 270M lokalt istället för GPT-4 i molnet?

- **Latens.** Ingen rundtur över internet. Modellen svarar på en M-Mac på <100 ms.
- **Kostnad.** Ingen API-faktura. Ingen rate-limit.
- **Integritet.** Promptarna lämnar aldrig maskinen.
- **Pedagogiskt värde.** Vi får visa hela kedjan, från syntetisk träningsdata
  till körande modell, utan att gömma något bakom ett SaaS-API.

Tradeoffen är att en 270M-modell inte kan resonera fritt — men den behöver
inte göra det. För ett begränsat verktyg-API är den paradoxalt nog **bättre**
än GPT-4: deterministisk, snabb, och fokuserad på exakt en uppgift.

### Pipelinen i en bild

```mermaid
flowchart LR
    Data["01: training_data.jsonl<br/>45 syntetiska exempel"]
    Adapter["02: LoRA-adapter<br/>~60 MB safetensors"]
    Merged["03a: Merged HF-modell<br/>~1 GB"]
    GGUF["03b: GGUF Q8_0<br/>~278 MB"]
    Ollama["04: Ollama-modell<br/>functiongemma-action"]

    Data --> Adapter
    Adapter --> Merged
    Merged --> GGUF
    GGUF --> Ollama
    Ollama --> Test["Smoke test<br/>+ demo"]
```

Fyra artefakter byggs i tur och ordning, var och en mer "kompakt" och
runtime-redo än den föregående.

## Förkunskap: vad är FunctionGemma egentligen?

FunctionGemma är **inte** vanlig Gemma. Den har samma underliggande
arkitektur (Gemma 3 270M) men en helt egen **chat template** och nio
**special tokens** som strukturerar function calls:

- `<start_function_declaration>` / `<end_function_declaration>` — definition av tillgängliga verktyg
- `<start_function_call>call:NAME{...}<end_function_call>` — modellens anrop
- `<start_function_response>` / `<end_function_response>` — verktygets svar
- `<escape>` — wrappar strängvärden i argumentlistor
- `<start_of_turn>` / `<end_of_turn>` — Gemma-arvet, markerar talarbyten

Två konsekvenser av detta:

1. **Vår träningsdata måste serialiseras med rätt template.** Skickar du
   in "vanliga" `system`/`user`/`assistant`-meddelanden utan att respektera
   FunctionGemmas Jinja-mall får du en trasig modell — eller en
   Jinja-krasch under träning.
2. **När modellen senare exporteras till Ollama måste de nio special
   tokens markeras som CONTROL i GGUF-filen.** Annars tokeniserar Ollama
   `<end_of_turn>` som vanlig text — bokstav för bokstav — och modellen
   stannar aldrig. Vi återkommer till varför i steg 03.

> **"IT" i namnet** står för *Instruction-Tuned* — en variant som är
> efterträdad på att följa instruktioner, till skillnad från en ren
> basmodell som bara kompletterar text.

## Steg 01 — Vi behöver träningsdata

För att lära en modell något nytt behöver vi visa exempel. För
finjustering räcker **förvånansvärt få** exempel — vi använder 45 stycken.

### Varför så lite data räcker

För en 270M-modell på en *snäv* uppgift (tre tools, fasta argumentnamn) är
inte målet att modellen ska *uppfinna* nya beteenden. Den ska bara lära sig
**formatet**: när det dyker upp en prompt om mejl ska den producera ett
`<start_function_call>call:send_email{...}<end_function_call>`.

Det generaliserar långt: efter ca 5–15 minuters träning kan modellen
hantera både engelska och svenska promptar och variationer på fraseringar
den aldrig sett, så länge intentionen mappar till någon av de tre tools.

### Hur ett exempel ser ut

Varje rad i `training_data.jsonl` är ett JSON-objekt med två delar — en
lista *tools* (vad som finns tillgängligt) och en lista *messages* (samtalet):

```json
{
  "tools": [
    {"type": "function", "function": {"name": "send_email", "parameters": {...}}}
  ],
  "messages": [
    {"role": "user", "content": "Send a mail to anna@example.com about the meeting"},
    {"role": "assistant", "tool_calls": [{"function": {"name": "send_email",
      "arguments": "{\"recipient\":\"anna@example.com\",...}"}}]}
  ]
}
```

### OpenAI-style tool-format — och varför det måste se ut så

`tools` måste wrappas i `{"type": "function", "function": {...}}`-skalet
ovan. Det är en de facto-standard som OpenAI introducerade och som
FunctionGemmas Jinja-template *kräver*.

Skickar du in ett "flatt" tool-objekt utan wrappern (bara `name`,
`description`, `parameters` direkt på toppnivå) kraschar templaten med
`'dict object' has no attribute 'function'` — i mitten av träningen, ofta
efter att ha redan kostat dig 5 minuter på MPS. Spara dig själv huvudvärken.

### JSONL i en mening

JSON Lines: ett JSON-objekt per rad. Praktiskt eftersom verktyg kan strömma
rad-för-rad utan att parsa hela filen.

→ **Kör enligt** [`01_data-prep/README.md`](01_data-prep/README.md). Notebooken
ger dig exakt 45 rader; den är reproducerbar och deterministisk.

## Steg 02 — Vi finjusterar

Nu har vi data. Tid att lära modellen.

### Vad finjustering är (kort repetition)

Att fortsätta träna en redan färdigtränad modell på ett litet,
specialiserat dataset så att den blir bra på en specifik uppgift. Vi börjar
inte från noll — basmodellen kan redan språk.

### Varför LoRA, inte fullt fine-tune?

**Full finjustering** = vi uppdaterar alla 270 miljoner vikter. Funkar,
men:

- Tar längre tid
- Kräver mer GPU-minne (varje vikt + dess gradient + dess optimizer-state)
- Producerar 1+ GB output som måste lagras eller pushas
- Versionshantering blir jobbigt

**LoRA** (Low-Rank Adaptation) = vi *fryser* basmodellens vikter och
tränar bara små "adaptrar" — extra matriser som klistras in på utvalda
ställen. Resultatet:

- Bara ca 60 MB nya vikter att spara (`adapter_model.safetensors`)
- 5–15 min träning på en M-Mac, 3–5 min på Colab T4
- Lätt att versionshantera flera adaptrar parallellt (tänk: olika "personlighet"
  per kund, alla på samma basmodell)
- Pedagogiskt vinner vi: vi kan visa basmodell + delta separat

Tradeoffen är att LoRA inte kan göra *vad som helst* — men för domänspecifik
finjustering är skillnaden i praktiken försumbar.

### PEFT vs SFT — den ortogonala matrisen

Två termer dyker upp ständigt i ML-litteratur, och de blandas ofta ihop —
men de svarar på *olika* frågor:

- **PEFT** = "hur många parametrar uppdateras?" (LoRA är PEFT; full
  fine-tune är icke-PEFT)
- **SFT** = "vad är träningssignalen?" (input/output-par är SFT; preferenser
  är DPO/RLHF; ostrukturerad text är CPT)

|                              | **Full** (alla vikter rör sig) | **PEFT / LoRA** (bara adapter rör sig) |
| ---------------------------- | ------------------------------ | -------------------------------------- |
| **SFT** (input/output-par)   | Klassisk SFT                   | **← det vi gör (LoRA-SFT)**            |
| **DPO / RLHF** (preferenser) | Full RLHF                      | LoRA-RLHF                              |
| **CPT** (ostrukturerad text) | Full pre-training              | LoRA-CPT                               |

Vi gör alltså **LoRA-SFT**: `peft`-biblioteket bestämmer *vilka* vikter som
rör sig, `Trainer`/`SFTTrainer` plus input/output-paren i `training_data.jsonl`
bestämmer *hur* vi mäter framsteg.

### Mac eller Colab?

Båda funkar. Du tränar samma basmodell, på samma data, mot samma mål — men
hårdvarustacken skiljer:

| | Mac (default) | Google Colab |
|--|---------------|-------------|
| **Hårdvara** | Apple Silicon GPU via MPS | NVIDIA T4 (gratis tier) |
| **Stack** | `transformers` + `peft` + Hugging Faces `Trainer` | Unsloth + `trl`s `SFTTrainer` |
| **Precision** | float32 (MPS klarar inte fp16-träning stabilt) | float16 |
| **Tid** | 5–15 min | 3–5 min |
| **Vill du köra** | … på din egen maskin, offline | … utan att slå i lokalt minne |

Båda producerar en LoRA-adapter med samma format men med olika
hyperparametrar (Mac: r=64, Colab: r=128). De är **inte utbytbara** vid
export — använd `--adapter mac` med Mac-adaptern och `--adapter colab` med
Colab-adaptern.

→ **Kör enligt** [`02_training/README.md`](02_training/README.md).
Plattformsspecifika gotchas: [`MAC-TRAINING.md`](02_training/MAC-TRAINING.md)
eller [`COLAB-TRAINING.md`](02_training/COLAB-TRAINING.md).

## Steg 03 — Vi exporterar

Vi har nu en LoRA-adapter (~60 MB). Det räcker inte. Inga lokala
inferens-servrar — varken Ollama eller vLLM — kan starta från en lös
adapter; de vill ha en *fristående* modell.

Och beroende på vilken körmiljö vi siktar på behöver vi olika format. Här
delar pipelinen sig.

### Steg 1 (gemensamt): merge

Vi *bakar in* LoRA-adaptern i basmodellens vikter. Resultatet är en helt
vanlig Hugging Face-modell — ungefär 1 GB i float32 — som inte längre vet
om att den någonsin varit finjusterad. Den ligger i
`03_artefacts/action/merged-model/`.

Detta steg gör vi alltid, oavsett om målet är Ollama eller vLLM.

### Steg 2: två vägar

```mermaid
flowchart TD
    Adapter["LoRA-adapter (60 MB)"]
    Merged["Merged HF-modell (~1 GB)"]
    GGUF["GGUF Q8_0 (~278 MB)"]
    OllamaRun["Ollama / llama.cpp<br/>(Mac, Linux, Windows)"]
    VLLMRun["vLLM<br/>(NVIDIA GPU)"]

    Adapter --> Merged
    Merged --> GGUF --> OllamaRun
    Merged -. kopiera direkt .-> VLLMRun
```

**Väg A — Ollama (för lokal Mac-användning):**
HF-modellen → konvertera till GGUF → kvantisera till Q8_0 (~278 MB) →
patcha tokenizer → importera i Ollama.

**Väg B — vLLM (för NVIDIA GPU-server):**
Kopiera den mergade HF-modellen direkt till GPU-maskinen. Ingen
GGUF-konvertering, ingen tokenizer-patch.

### Vad är kvantisering, och är Q8_0 skadligt?

I den ursprungliga modellen lagras varje vikt som ett 32-bitars (eller
16-bitars) flyttal. **Kvantisering** packar ner vikterna till färre bitar.
Q8_0 betyder 8 bitar per vikt ("version 0").

Resultatet:

- Filen blir ca 4× mindre
- Inferens går snabbare (mindre minnesbandbredd)
- Kvalitetsförlusten är **i praktiken omärkbar** för Q8_0 på 270M

Det finns mer aggressiva varianter (Q4_K_M, ~150 MB, märkbart sämre på
små modeller; Q5_K_M, mellansteg). För den här modellstorleken är Q8_0 den
sweet spot där kvalitet och storlek möts.

### Tokenizer-patchen — varför den behövs

Det här är den *enda* ickeförväntade fällan i hela pipelinen, och den
ligger mellan steg 03b och 04.

FunctionGemmas nio special tokens (`<start_function_call>` m.fl.) är
korrekt definierade i SentencePiece-modellen — men markerade som
`USER_DEFINED`, inte `CONTROL`. När `convert_hf_to_gguf.py` skapar
GGUF-filen sätter den dem till `NORMAL` (typ 1) som standard. Ollama
behandlar då `<end_of_turn>` som vanlig text — bokstav för bokstav — och
matchar aldrig hela token. Modellen stannar aldrig och du får en
oändlig ström av sönderdelad text.

Lösningen är ett kort Python-snippet som patchar
`tokenizer_config.json` *före* GGUF-konverteringen så att alla nio
markeras som `special: true`. Då plockar konverteraren upp dem korrekt
som CONTROL (typ 3).

Snippet:en finns i [`EXPORT-OLLAMA.md`](03_artefacts/EXPORT-OLLAMA.md) Steg 3.
Den är 30 rader — kör den, gå vidare. **Inget av detta är ett problem på vLLM-vägen,**
eftersom vLLM använder Hugging Face-tokenizern direkt utan att översätta till GGUF.

### Ollama vs vLLM — när väljer man vad?

| | **Ollama** | **vLLM** |
|--|--------|------|
| **Modellformat** | GGUF (kräver konvertering) | HuggingFace direkt |
| **Special token-patch** | Ja (kritiskt) | Nej |
| **GPU-krav** | Valfritt (CPU/MPS/CUDA) | NVIDIA CUDA (eller AMD ROCm) |
| **Mac-stöd** | Ja | Nej |
| **API-format** | Eget Ollama-API | OpenAI-kompatibelt |
| **Concurrent requests** | Sekventiellt | Continuous batching |
| **Dynamisk LoRA-byte** | Nej | Ja (`--enable-lora`) |
| **Bra för** | Lokal utveckling, demo, offline | Server-deployment, hög throughput |

Tumregel: **Ollama för Mac och lokala demos, vLLM för GPU-servrar i drift.**

→ **Kör enligt** [`03_artefacts/EXPORT-OLLAMA.md`](03_artefacts/EXPORT-OLLAMA.md)
(om Ollama) eller [`03_artefacts/EXPORT-VLLM.md`](03_artefacts/EXPORT-VLLM.md)
(om vLLM).

## Steg 04 — Funkar det?

Modellen är importerad. Smoke-testet är tre saker i tur och ordning:

1. **Skickar en prompt** till Ollama via HTTP.
2. **Tar emot rå text** modellen genererar.
3. **Parsar** texten enligt FunctionGemmas format
   (`<start_function_call>call:NAME{key:<escape>val<escape>,...}<end_function_call>`)
   och presenterar resultatet som ett mejl-preview-kort.

### Vad smoke-testet faktiskt bevisar

- Att Ollama serverar modellen ✓
- Att modellen producerar **strukturellt korrekt** function-call-syntax ✓
- Att special tokens är CONTROL i GGUF (annars skulle steg 3 misslyckas) ✓

### Vad det *inte* bevisar

- Att modellen är "klok" på alla edge cases — för det behövs ett större
  testset. Vårt smoke-test är medvetet begränsat: det svarar på frågan
  *"funkar pipelinen alls?"*, inte *"är modellen produktionsmogen?"*.

Vid sidan av smoke-testet finns även **unit-tester** för parsern (rena
funktioner, kräver ingen körande Ollama). Bra som första check när du
klonat färskt: *"är miljön ens uppe?"*

### Vanliga symptom och var lösningen står

| Symptom | Trolig orsak | Var lösningen står |
|---|---|---|
| Modellen genererar fritext, inga function calls | Special tokens är NORMAL i GGUF, inte CONTROL | [`EXPORT-OLLAMA.md`](03_artefacts/EXPORT-OLLAMA.md) Steg 3 |
| `RuntimeError: probability tensor contains inf/nan` | Merge gjordes i float16 — ska vara float32 | [`EXPORT-OLLAMA.md`](03_artefacts/EXPORT-OLLAMA.md) felsökning |
| `'dict object' has no attribute 'function'` under träning | Tools saknar OpenAI-wrapper | [`MAC-TRAINING.md`](02_training/MAC-TRAINING.md) gotchas |
| Smoke-testet får inget svar alls | Ollama serverar inte / modellen inte importerad | [`04_smoke-tests/README.md`](04_smoke-tests/README.md) |

→ **Kör enligt** [`04_smoke-tests/README.md`](04_smoke-tests/README.md).

## Vad du nu förstår

- **Vad FunctionGemma är** och varför dess special tokens måste behandlas varsamt
- **Varför 45 syntetiska exempel räcker** för att lära en 270M-modell ett nytt format
- **Vad LoRA gör** och varför vi väljer det framför full finjustering
- **Skillnaden mellan PEFT och SFT** — två ortogonala dimensioner
- **Varför merge är obligatoriskt** innan körmiljöerna kan ladda modellen
- **Vad kvantisering är** och varför Q8_0 är säker för 270M
- **Varför tokenizer-patchen behövs** — och bara på Ollama-vägen
- **Vad smoke-testet bevisar och inte bevisar**

Stötte du på en term som inte ringt en klocka direkt? Slå upp i
[`GLOSSARY.md`](GLOSSARY.md) — alfabetisk lista, en till två meningar per term.

## Vad nu? — för dig som vill träna en NY modell

Action-modellen var bara början. Hela strukturen är designad för att lägga
till fler modeller (t.ex. en `router/` som väljer vilket nedströms-system
en prompt ska gå till) som **syskonmappar** bredvid `action/`.

Steg-för-steg-receptet för "lägg till en ny modell" finns i
[`AGENTS.md`](AGENTS.md) under rubriken *"Att lägga till en ny modell"*.
Den korta versionen:

1. Skapa `01_data-prep/<nyttnamn>/`, `02_training/<nyttnamn>/`,
   `03_artefacts/<nyttnamn>/`, `04_smoke-tests/<nyttnamn>/` med samma
   layout som under `action/`.
2. Träna en separat LoRA-adapter — vi kombinerar inte modeller i samma adapter.
3. Importera i Ollama som t.ex. `functiongemma-router` (Ollama stöder inte
   runtime-byte av LoRA, så varje modell får sin egen Ollama-modell).

För själva pipelinen — data → träna → exportera → testa — gäller exakt det
du nyss lärt dig. Bara filsökvägarna ändras.
