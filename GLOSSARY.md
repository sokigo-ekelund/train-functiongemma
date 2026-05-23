# GLOSSARY.md – ordlista för projektet

Alfabetiskt uppslagsverk för termer som dyker upp i `README.md`, `WALKTHROUGH.md`,
`SETUP.md`, `AGENTS.md` och de olika `*-TRAINING.md` / `EXPORT-*.md`-guiderna.
En till två meningar per term — för konceptuell bakgrund och resonemang om
*varför*, läs [`WALKTHROUGH.md`](WALKTHROUGH.md). För djupteknisk detalj om
hur saker faktiskt utförs, se respektive guide.

## Termer

**accelerate** — Hugging Faces hjälpbibliotek som abstraherar bort hårdvarudetaljer (CPU/GPU/multi-GPU) i träningskoden. Indirekt beroende via `Trainer`.

**adamw_torch / adamw_8bit** — *AdamW* är optimeraren (gradient-uppdateringsalgoritm) som används under träning. `adamw_torch` är PyTorch-standarden (Mac); `adamw_8bit` är en kvantiserad variant från `bitsandbytes` som sparar GPU-minne (Colab).

**Adapter** — själva LoRA-resultatet: en liten katalog med vikter (`adapter_model.safetensors`) plus metadata. Lever under `03_artefacts/action/adapter-{mac,colab}/`.

**bitsandbytes** — Python-bibliotek med 8-bit-optimerare och kvantiserade lager. CUDA-only, används bara på Colab-sidan.

**Chat template** — Jinja2-mall (`chat_template.jinja`) som beskriver hur en lista av meddelanden serialiseras till en tokenström med rätt special tokens. FunctionGemma har en mycket specifik mall — fel mall ⇒ trasig modell.

**Checkpoint** — mellanlagring av modellvikter under träning (under `02_training/action/outputs/`). Gör det möjligt att återuppta en avbruten körning.

**convert_hf_to_gguf.py** — llama.cpp-skriptet som tar en mergad Hugging Face-modell och producerar en GGUF-fil.

**CUDA** — NVIDIAs GPU-accelerationslager. Krävs för Colab-träning (T4-GPU) och vLLM-servering.

**Finjustering / fine-tuning** — att fortsätta träna en färdig basmodell på ett litet, specialiserat dataset så den blir bra på en specifik uppgift.

**float32 / float16 / fp16** — precisionen som vikter och beräkningar lagras i. Float32 = 32-bit (säker default, mer minne), float16/fp16 = 16-bit (snabbare, mindre minne, men instabilt på MPS — därför float32 på Mac, fp16 på Colab/CUDA).

**Function calling / tool calling** — när en språkmodell svarar med ett strukturerat funktion-/verktygsanrop (`{"name": "send_email", "arguments": {...}}`) istället för fri text.

**FunctionGemma 270M (IT)** — Googles lilla språkmodell (270 miljoner parametrar) specialtränad på function calls. "IT" = *Instruction-Tuned*. Vi använder Unsloths kopia (`unsloth/functiongemma-270m-it`) eftersom Googles original är gated.

**GGUF** — kompakt single-file modellformat utvecklat av llama.cpp-teamet. "Modell-paketet" man ger till lokala inferens-runtimes som Ollama. Innehåller vikter + tokenizer + metadata i en fil.

**Hugging Face / transformers / Hub** — Hugging Face är företaget+communityt; *transformers* är deras Python-bibliotek för att ladda modeller; *Hub* är deras modell-/datasethosting (analog till GitHub fast för modeller).

**Inferens** — att *köra* en tränad modell på ny indata (motsatsen till att träna den).

**JSONL** — *JSON Lines*: textformat med ett JSON-objekt per rad. Praktiskt för träningsdata.

**llama.cpp** — C/C++-biblioteket som GGUF-formatet och Ollama bygger på. Vi använder det bara som *konvertering*-verktyg (`convert_hf_to_gguf.py`), inte som runtime.

**LoRA (Low-Rank Adaptation)** — teknik där basmodellens vikter fryses och bara små "adaptrar" (extra matriser) tränas ovanpå. Resultatet: ca 60 MB nya vikter istället för ca 500 MB+, snabbare träning, lättare versionshantering.

**Merge** — att slå ihop LoRA-adaptern med basmodellens vikter till en fristående modell. Görs av `02_training/export_to_ollama.py`. Krävs för att Ollama/llama.cpp ska kunna använda modellen — GGUF stöder inte LoRA-adaptrar runtime.

**Modelfile** — Ollamas konfigurationsformat (analog till `Dockerfile`). Pekar ut GGUF-filen, anger system-prompt, parametrar och chat template.

**MPS (Metal Performance Shaders)** — Apples GPU-accelerationslager. PyTorchs "MPS backend" gör att träning kan använda Apple Silicons GPU.

**Notebook** — Jupyter-fil (`.ipynb`) med blandning av kod, prosa och output-celler. Används i steg 01 (data-prep) och 02 (träning).

**Ollama** — lokal modellservare för Mac/Linux/Windows. Tar GGUF-filer, exponerar HTTP-API på `localhost:11434`. Vår primära inferens-stack lokalt.

**OpenAI-style tool-format** — de facto-standard för att beskriva tillgängliga verktyg och deras anrop i träningsdata. Tools wrappas som `{"type": "function", "function": {...}}`.

**Parametrar / vikter** — talen som modellen "lärt sig" under träning. För FunctionGemma 270M är det 270 miljoner stycken.

**PEFT (Parameter-Efficient Fine-Tuning)** — kategori av tekniker för att finjustera bara en liten andel av modellens vikter (t.ex. via LoRA), och namnet på Hugging Faces bibliotek som implementerar dem. Svarar på frågan *"hur många parametrar uppdaterar vi?"*.

**Q8_0 (kvantisering)** — *kvantisering* packar ner vikterna från 32-bit till färre bitar per vikt. Q8_0 = 8-bit ("version 0"); ger ca 4× mindre fil och snabbare inferens med marginell kvalitetsförlust. Andra varianter: Q4_K_M (mindre, lägre kvalitet), F16 (ingen kvantisering).

**safetensors** — säkert, snabbt filformat för modellvikter (alternativ till äldre `.bin`/`.pt`). Kan inte exekvera kod.

**sentencepiece** — tokenizerings-bibliotek som FunctionGemmas tokenizer bygger på.

**SFT (Supervised Fine-Tuning)** — typ av träningssignal där exemplen är färdiga input/output-par. Svarar på frågan *"vad är träningssignalen?"*. Alternativen är t.ex. DPO/RLHF (preferenser).

**Smoke test** — snabbt, ytligt test som verifierar att huvudflödet fungerar. `04_smoke-tests/action/smoke_test.py` skickar en prompt till Ollama och kollar att svaret är en parsbar function call.

**Special tokens** — kontrolltokens i FunctionGemmas vokabulär (`<start_function_call>`, `<escape>` m.fl.) som markerar struktur. Måste markeras som CONTROL i GGUF-filen för att Ollama ska tolka dem rätt.

**Streamlit** — Python-ramverk för att snabbt bygga demo-appar i webbläsaren. Används för den planerade demon i `05_demo/`.

**T4** — NVIDIA Tesla T4, gratis-GPU på Google Colab. Tillräcklig för 270M-modeller men har begränsat VRAM (16 GB).

**Tokens / tokenizer** — modellen ser inte text utan *tokens* (siffror som representerar ordbitar). Tokenizern översätter mellan text och tokens.

**Trainer / SFTTrainer** — Hugging Faces (`Trainer`) respektive `trl`s (`SFTTrainer`) abstraktioner som sköter träningsloopen. `SFTTrainer` är en tunn wrapper ovanpå `Trainer` med bekvämligheter för SFT.

**trl (Transformer Reinforcement Learning)** — Hugging Faces bibliotek för träning av språkmodeller med tekniker som SFT, DPO, RLHF. Vi använder bara `SFTTrainer`-delen i Colab.

**Unit test** — finkorniga tester av enskilda funktioner. `test_smoke.py` kör parsern i isolation, utan körande Ollama.

**Unsloth** — tredjepartsbibliotek som optimerar LoRA-träning på CUDA. Används i Colab-notebooken; fungerar inte på Mac/MPS.

**venv** — Pythons inbyggda virtual-environment-verktyg. `.venv/` i repo-roten isolerar projektets beroenden från systemets Python.

**vLLM** — högpresterande inferens-server för NVIDIA-GPU:er. Alternativ till Ollama när du har CUDA-maskin och vill servera utan GGUF-konvertering.

## Snabbreferens — vad ligger var

| Term | Var i repot |
|------|-------------|
| Träningsdata (JSONL) | `01_data-prep/action/training_data.jsonl` |
| LoRA-adapter | `03_artefacts/action/adapter-{mac,colab}/` |
| Mergad HF-modell | `03_artefacts/action/merged-model/` |
| GGUF (Q8_0) | `03_artefacts/action/functiongemma-action-Q8_0.gguf` |
| Modelfile (Ollama) | `02_training/action/Modelfile` |
| Chat template | `03_artefacts/action/adapter-*/chat_template.jinja` |
