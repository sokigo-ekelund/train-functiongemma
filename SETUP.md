# SETUP.md – komma igång på en ny Mac

Den här guiden beskriver hur du tar upp projektet på en ny dator (typiskt en
annan Mac med Apple Silicon) från en ren `git clone`. Allt nödvändigt finns i
GitHub-repot — inga lokala Cursor-filer, vikter eller cache-mappar behöver
flyttas manuellt.

## Vad som följer med via `git clone`

| Kategori | Filer | Status |
|----------|-------|--------|
| **Projektkunskap** | `AGENTS.md`, `README.md`, `SETUP.md`, `02_training/MAC-TRAINING.md`, `02_training/COLAB-TRAINING.md`, `03_artefacts/EXPORT-OLLAMA.md`, `03_artefacts/EXPORT-VLLM.md` | Följer med |
| **Kod** | `01_data-prep/action/prepare_data.ipynb`, `02_training/action/train_mac.ipynb`, `02_training/action/train_colab.ipynb`, `02_training/export_to_ollama.py`, `04_smoke-tests/action/smoke_test.py`, `04_smoke-tests/action/test_smoke.py` | Följer med |
| **Träningsdata** | `01_data-prep/action/training_data.jsonl` | Följer med |
| **Adapter-metadata** | `03_artefacts/action/adapter-mac/{adapter_config.json,chat_template.jinja,added_tokens.json,special_tokens_map.json}` (samma för `adapter-colab/`) | Följer med |
| **Ollama-config** | `02_training/action/Modelfile`, `requirements.txt` | Följer med |

## Vad som **inte** följer med (gitignorerat)

Dessa måste återskapas på den nya datorn:

| Saknas | Hur du återskapar |
|--------|-------------------|
| `03_artefacts/action/adapter-mac/adapter_model.safetensors` (~60 MB) | Kör `02_training/action/train_mac.ipynb` (träning på MPS, ~5–15 min på M-serien) |
| `03_artefacts/action/adapter-mac/tokenizer.{model,json,_config.json}` | Sparas automatiskt av träningsnotebooken |
| `03_artefacts/action/merged-model/` | Kör `python 02_training/export_to_ollama.py --adapter mac` |
| `03_artefacts/action/functiongemma-action-Q8_0.gguf` | Konvertering med `llama.cpp/convert_hf_to_gguf.py` (se `03_artefacts/EXPORT-OLLAMA.md`) |
| `llama.cpp/` | `git clone https://github.com/ggml-org/llama.cpp.git` (endast om du ska konvertera till GGUF) |
| `02_training/action/outputs/` | Trainer-checkpoints; skapas automatiskt under träning |
| `.venv/` | Återskapas med `python3 -m venv .venv` (se nedan) |

> **Designval:** Vi pushar inte tränade vikter till repot. Träningen är snabb
> nog att köras om från `01_data-prep/<modell>/training_data.jsonl` på en ny maskin,
> vilket håller repot litet och oberoende av Git LFS / HF Hub / Releases.

## Steg 1: System-beroenden (engångsjobb per dator)

På en ny Mac med Apple Silicon:

```bash
# Homebrew (om du inte redan har det)
/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"

# Python 3.10+ (3.10–3.12 är säkrast för transformers/peft; 3.13+ kan funka men är mindre testat)
brew install python@3.12

# Git (om inte redan installerat via Xcode CLT)
xcode-select --install

# Ollama – för att köra modellen lokalt
brew install ollama
```

Valfritt men rekommenderat:

- **JupyterLab Desktop** för att köra notebooks i en separat app:
  [github.com/jupyterlab/jupyterlab-desktop/releases](https://github.com/jupyterlab/jupyterlab-desktop/releases)
- **Cursor** för redigering: [cursor.com](https://cursor.com)

## Steg 2: Klona och installera CLI-beroenden

```bash
git clone https://github.com/ekelundcc/train-functiongemma.git
cd train-functiongemma

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

`requirements.txt` täcker det `02_training/export_to_ollama.py` behöver. Träningsnotebooken
installerar **sina egna** beroenden i första cellen (med `!{sys.executable} -m
pip install ...`), så du behöver inte installera träningsstacken manuellt här.

`04_smoke-tests/action/smoke_test.py` använder bara Pythons standardbibliotek
(urllib) och behöver inga extra paket. `05_demo/`-Streamlit-appen listar sina
beroenden i `05_demo/requirements-demo.txt`; `./05_demo/start.sh` installerar
dem automatiskt om de saknas i `.venv/`.

## Färdig prompt till Cursor (låt agenten kratta manegen)

Öppna projektet i Cursor på den nya datorn och klistra in:

> Det här är en färsk `git clone` på en ny Mac. Läs `AGENTS.md` och `SETUP.md`,
> verifiera systemberoenden (Python 3.10+, Homebrew, Ollama), skapa venv,
> installera `requirements.txt`, och kör Scenario B (träna om LoRA-adaptern via
> `02_training/action/train_mac.ipynb`). Stoppa och fråga om något saknas eller om
> något steg kräver mitt val (t.ex. om jag vill köra Scenario A eller B först).
> Föreslå inte att lägga vikter i repot — det är ett medvetet designval.

Agenten har då all kontext den behöver: vad som följer/inte följer med via
clone, vilka scenarier som finns, och de medvetna designvalen. Den kan köra
de imperativa stegen åt dig och pausa vid val som kräver dig (t.ex.
JupyterLab Desktop vs `jupyter lab` i venv, eller om du vill hoppa direkt
till Scenario C).

## Steg 3: Välj scenario

Beroende på vad du vill göra på den nya maskinen, hoppa till rätt avsnitt:

- [Scenario A – bara köra demon](#scenario-a--bara-köra-demon-mot-ollama) (kräver att GGUF redan finns)
- [Scenario B – träna om från grunden](#scenario-b--träna-om-modellen) (utgångspunkt om du clonat färskt)
- [Scenario C – exportera och importera i Ollama](#scenario-c--exportera-och-importera-i-ollama)

---

## Scenario A — bara köra demon mot Ollama

Förutsätter att du redan har:

- En körande `ollama serve`
- En importerad modell `functiongemma-action` (annars: gå till Scenario B+C först)

```bash
ollama serve &                                              # om den inte redan kör
python3 04_smoke-tests/action/smoke_test.py
python3 -m unittest discover -s 04_smoke-tests/action -v    # körningsoberoende tester
./05_demo/start.sh                                          # interaktiv Streamlit-demo
```

## Scenario B — träna om modellen

Eftersom adapter-vikterna inte ligger i repot börjar du här på en ny dator.

1. (Om du behöver uppdatera datasetet) Öppna `01_data-prep/action/prepare_data.ipynb`
   och kör alla celler — det skriver om `01_data-prep/action/training_data.jsonl`.
2. Öppna `02_training/action/train_mac.ipynb` (i JupyterLab Desktop eller via
   `jupyter lab` i `.venv`).
3. Kör alla celler uppifrån och ner. Första cellen installerar transformers,
   peft, datasets, accelerate, sentencepiece m.fl. i den aktiva Python-miljön.
4. Träningen producerar `03_artefacts/action/adapter-mac/` med
   `adapter_model.safetensors`, tokenizer-filer och `chat_template.jinja`.

Tidsåtgång: ~5–15 min på Apple Silicon (M1–M4) beroende på minne och chip.

Detaljer, gotchas och kritiska val (MPS-precision, label-maskning, tool-format)
finns i `02_training/MAC-TRAINING.md`.

## Scenario C — exportera och importera i Ollama

Förutsätter att du har en LoRA-adapter under `03_artefacts/action/adapter-mac/`
(via Scenario B).

```bash
# 1. Merga LoRA → full HF-modell (kör från repo-roten)
python 02_training/export_to_ollama.py --adapter mac

# 2. Klona llama.cpp för GGUF-konverteraren (engångsjobb)
git clone https://github.com/ggml-org/llama.cpp.git
pip install -r llama.cpp/requirements/requirements-convert_hf_to_gguf.txt

# 3. Patcha tokenizer_config.json med special tokens (KRITISKT — se 03_artefacts/EXPORT-OLLAMA.md steg 3)
#    Utan detta tokeniserar Ollama kontroll-tokens som vanlig text.

# 4. Konvertera till GGUF
python llama.cpp/convert_hf_to_gguf.py 03_artefacts/action/merged-model \
    --outtype q8_0 --outfile 03_artefacts/action/functiongemma-action-Q8_0.gguf

# 5. Importera i Ollama
ollama create functiongemma-action -f 02_training/action/Modelfile

# 6. Röktest
python3 04_smoke-tests/action/smoke_test.py
```

Hela kedjan med felsökning och verifiering finns i `03_artefacts/EXPORT-OLLAMA.md`.
Alternativ för CUDA-maskin (utan GGUF) finns i `03_artefacts/EXPORT-VLLM.md`.

## Vad som **inte** transporteras via GitHub

För att vara explicit: detta tappar du när du byter dator och clonar färskt:

- Cursors chatthistorik och agent-transcripts (lokalt under `~/.cursor/`)
- Lokala Cursor-inställningar och user rules (globala på maskinen)
- Terminalhistorik och lokala Cursor-statefiler
- Eventuella lokala HuggingFace-cachear (`~/.cache/huggingface/`) — laddas ner
  automatiskt på nytt vid första körning av notebooken
- Eventuella experimentella ändringar som inte är commitade

**Projektkunskapen** är dock kodifierad i `AGENTS.md`, `README.md`, `SETUP.md`
och i `02_training/*-TRAINING.md` + `03_artefacts/EXPORT-*.md`, så Cursor-agenten
på den nya datorn får samma orientering som här.

## Sanity-check efter setup

Snabb verifiering att allt sitter ihop på den nya datorn:

```bash
git status                                                  # ren working tree
git log --oneline -5                                        # commits följde med
source .venv/bin/activate
python -c "import torch, transformers, peft; print(torch.backends.mps.is_available())"
ollama list                                                 # ska lista functiongemma-action (efter Scenario C)
python3 -m unittest discover -s 04_smoke-tests/action -v    # 100% pass utan körande Ollama
```

Om `torch.backends.mps.is_available()` returnerar `True` har du MPS-stöd och
kan träna lokalt. Om `False`: kontrollera att du har en Apple Silicon-Mac och
att `torch` är installerat från en wheel som stödjer MPS (standardinstallation
via `pip install torch` brukar räcka på modern macOS).
