# 06_presentation — Backup-presentation och talarmaterial

Backup-mapp för presentationsmaterial när repots Streamlit-app
(`../05_demo/`) inte räcker till — t.ex. om du behöver visa något snabbt
för en publik utan att starta Ollama, eller köra demon på en projektor
utan internet.

## Vad finns här

- **`index.html`** — En self-contained HTML-presentation i Claude/Anthropic
  brand-style. Öppna den i en webbläsare; ingen server, inga beroenden
  utöver Google Fonts (CDN). Slide-deck med tangentbordsnavigation.

## Köra HTML-presentationen

Enklast — dubbelklicka filen, eller från terminal:

```bash
open 06_presentation/index.html
```

Vill du serva via lokal webbserver istället (t.ex. för att presentera från
en annan maskin på samma nät):

```bash
python -m http.server 8080 --directory 06_presentation
# Öppna http://localhost:8080 i webbläsaren
```

### Tangentbordsgenvägar

| Tangent | Funktion |
|---------|----------|
| `↓` `→` `Space` `PageDown` | Nästa slide |
| `↑` `←` `PageUp` | Föregående slide |
| `Home` | Första sliden |
| `End` | Sista sliden |
| Klicka på prick i högermarginalen | Hoppa direkt till slide |

## Innehåll (9 slides)

1. **Hero / Titel** — Vad projektet är, på en mening
2. **Vad** — FunctionGemma 270M, tre verktyg, ingen chattbot
3. **Varför** — Latens, kostnad, integritet, offline, determinism
4. **Tillämpningar** — Var en liten lokal aktionsmodell passar
5. **Vem** — Människan + Claude Opus 4.7 i Cursor
6. **Var** — MacBook Air (primärt) + Google Colab (alternativ)
7. **Hur — pipeline** — Sex steg, en mapp per steg
8. **Hur — stack** — Bibliotek &amp; verktyg per pipelinesteg
9. **Tack** — Avslutning, pekare till repo, demo, smoke-test

## När presentationen är levande

Streamlit-appen i `../05_demo/` är primärt presentationsmaterial. Den här
mappen är för tillfällen där en interaktiv demo inte är möjlig
(icke-teknisk publik, scen utan internet, kort konferenstid där setup
inte hinns med).

## Anpassa

Hela presentationen är en enda `index.html`-fil. Inga build-steg, inga
beroenden. Ändra text, lägg till slides, justera färger:

- **Färgschema** — variabler högst upp i `<style>` (`--bg`, `--accent`,
  `--ink`, `--line` …). Anpassade efter Anthropics brand: cream-bakgrund,
  serif-rubriker, signature-orange för accent.
- **Typografi** — `Fraunces` (serif) och `Inter` (sans) via Google Fonts;
  byt `<link>`-taggen i `<head>` för andra typsnitt.
- **Slide-struktur** — varje `<section class="slide">` är en slide.
  Lägg till nya genom att kopiera ett befintligt block och uppdatera
  `slide-num`-räknaren.
- **Navigation** — JavaScripten längst ner bygger pricknavigationen
  automatiskt utifrån antalet `.slide`-element.
