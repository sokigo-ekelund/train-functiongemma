# 04_smoke-tests — Verifiera modellen

**Vad steget gör:** Snabba sanity-checkar som kontrollerar att den importerade
modellen faktiskt fungerar end-to-end mot Ollama, samt enhetstester för
parsern som tolkar FunctionGemmas function-call-format.

Inget interaktivt UI — det hör hemma i `../05_demo/`. Här är fokus på "funkar
det?" i ett kommando.

## Modeller

| Mapp | Modell | Smoke-test | Unit-tester |
|------|--------|------------|-------------|
| [action/](action/) | `functiongemma-action` (Ollama) | `action/smoke_test.py` | `action/test_smoke.py` |

Framtida modeller (t.ex. `router/`) läggs som syskonmappar bredvid `action/`.

## Köra smoke-test (kräver Ollama)

Från repo-roten:

```bash
ollama serve &                                              # om den inte redan kör
python3 04_smoke-tests/action/smoke_test.py
python3 04_smoke-tests/action/smoke_test.py "Skicka mail till erik@test.se om mötet flyttats till kl 15"
```

Förutsätter att modellen är importerad (`ollama create functiongemma-action -f 02_training/action/Modelfile`).
Se `../03_artefacts/EXPORT-OLLAMA.md` för fullständig import-guide.

## Köra unit-tester (Ollama behövs inte)

```bash
python3 -m unittest discover -s 04_smoke-tests/action -v
```

Testar parsern, formatteringen och utskriftslogiken — kräver inga externa
beroenden och ingen körande Ollama. Bra som första check när du klonat färskt
("är miljön ens uppe?").

## Vad smoke-testet gör i klartext

1. Skickar en prompt via HTTP till `http://localhost:11434/api/generate` med
   `"model": "functiongemma-action"`.
2. Tar emot råtexten modellen genererar.
3. Parsar `<start_function_call>call:NAME{...}<end_function_call>`-strukturen.
4. Skriver ut function-anropet som ett mejl-preview-kort om det är
   `send_email`, annars som en generisk lista över parametrar.

Om steg 1 misslyckas (Ollama svarar inte) → felmeddelande och `sys.exit`.
Om steg 3 misslyckas (modellen genererade vanlig text) → vanligtvis ett tecken
på att special tokens inte är CONTROL i GGUF-filen; se
`../03_artefacts/EXPORT-OLLAMA.md` steg 3.

## Nästa steg

→ `../05_demo/` — interaktiv Streamlit-app för live-demonstration (planerad).
