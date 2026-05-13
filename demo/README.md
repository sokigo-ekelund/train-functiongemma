# Demos och tester

Runtime-demos som visar hur en tränad FunctionGemma-modell beter sig — separat från träningskoden.

## Filer

| Fil | Roll |
|-----|------|
| `demo_email.py` | CLI-demo: skickar prompt till Ollama (`functiongemma-sidecar`) och visar parsad function call som ett mejl-preview-kort. |
| `test_demo_email.py` | Enhetstester för demo-logiken (parser, formatering). Kör utan körande Ollama. |
| `requirements-demo.txt` | Beroenden för demos. `demo_email.py` använder bara stdlib; framtida demos (t.ex. en Streamlit-app) listar sina paket här. |

## Köra demon

Kräver att `functiongemma-sidecar` är importerad i Ollama (se `../training/docs/EXPORT-OLLAMA.md`):

```bash
ollama serve &
python3 demo_email.py
python3 demo_email.py "Skicka mail till erik@test.se om mötet flyttats till kl 15"
```

## Köra testerna

```bash
# Från repo-roten:
python3 -m unittest discover -s demo -v
```

Testerna har inga externa beroenden och kräver inte att Ollama kör.

## Planerade tillägg

- **Streamlit-app** med tre flikar (Översikt, Aktör, Router) som visar hela träningsresan + interaktiva demos. Beroenden listas i `requirements-demo.txt` när vi börjar bygga.
