# Wie `solve()` Symbole zählt

`solve(pdf) -> {Legendenname: Anzahl}` ist ein **Hybrid**: Wenn das PDF Vektorgeometrie enthält, wird exakt aus den
Formen gezählt. Sonst wird die Seite gerendert, OpenCV schlägt Kandidaten vor und ein Vision-Modell klassifiziert sie.

## Pipeline

```mermaid
flowchart TD
    A([PDF-Bytes]) --> B[solve.py<br/>Budget ≤ 4 LLM-Aufrufe · Deadline 240 s]
    B --> C[vector_path.analyse<br/>PyMuPDF get_drawings]
    C --> C1[nur sichtbare Layer<br/>ausgeblendete OCGs + *DEMO*-Layer verwerfen]
    C1 --> C2[legend.py<br/>Textlegenden überall auf dem Blatt finden]
    C2 --> C3[geometry.py<br/>sich berührende Formen clustern · Bruchstücke aufsaugen]
    C3 --> C4[signature.py<br/>40×40-Formsignatur, dreh- und spiegelinvariant]
    C4 --> C5[Cluster ↔ Legendensymbole zuordnen<br/>Symbol-Layer · Größenprüfung · Scope-Polygon]
    C5 --> C6[rules.py<br/>Nx-Multiplikatoren · Buchstaben-Tags WP]
    C6 --> D{vertrauenswürdig?<br/>Textlegende, jeder Eintrag hat ein Symbol,<br/>mindestens ein Treffer}

    D -- ja --> V[Vektor-Zählung]
    V --> V1{ungelöste Einträge?<br/>Türen / Betten / ohne Symbol}
    V1 -- ja --> V2[1 Vision-Aufruf auf Scope-Ausschnitt<br/>zählt nur die ungelösten Namen]
    V1 -- nein --> V3[1 Vision-Aufruf<br/>Gegenprüfung, nur Log]
    V2 --> OUT
    V3 --> OUT

    D -- nein: Bild-PDF, Text als Kurven,<br/>keine Textlegende --> R[raster_path.solve_raster]
    R --> R1[Rendern mit 200 dpi]
    R1 --> R2[Vision-Aufruf 1: Blatt lesen<br/>Legendeneinträge + Symbolboxen, Scope-Box]
    R2 --> R3[OpenCV: farbbewusste Tintenkarte<br/>Template-Matching 7 Größen × 8 Lagen<br/>+ isolierte Farbflecken]
    R3 --> R4[nummeriertes Ausschnitt-Raster]
    R4 --> R5[Vision-Aufruf 2: Ausschnitte klassifizieren<br/>Name · Multiplikator · abgebrochen]
    R2 --> R6[Vision-Aufruf 3: Türen / Fenster / Betten<br/>im Scope zählen, parallel]
    R5 --> OUT
    R6 --> OUT

    OUT([Anzahl für jeden Legendennamen<br/>nicht-negative Ganzzahlen; Teilergebnis bei Timeout/Fehler])
```

## Module (`src/client/`)

| Modul | Aufgabe |
|---|---|
| `solve.py` | Orchestrierung: Pfadwahl, Deadline, Teilergebnisse, blockierende Arbeit über `asyncio.to_thread` |
| `vector_path.py` | Vektor-Zählpipeline (`analyse`) |
| `legend.py` | Findet Legenden überall (mit Titel oder als unbetitelte Spalte aus Beschriftungen mit Symbolen) und führt mehrere zusammen |
| `geometry.py` | Formen, Layer-Sichtbarkeit, Clustering, Aufsaugen von Bruchstücken |
| `signature.py` | Normalisierte Raster-Signatur + Ähnlichkeit über Drehungen und Spiegelungen |
| `rules.py` | Multiplikatoren, Buchstaben-Tags, Scope-Polygon, Layer-Klassen (abgebrochen, Architektur) |
| `raster_path.py` | Rendern, Template- und Fleck-Vorschläge, Ausschnitt-Raster, Vision-Prompts |
| `vision.py` | Anthropic-Aufrufe über das Gateway: Budget, Wiederholung, Token-Zählung, JSON-Parsing |
| `evaluate.py` | Bewertet `dataset/plan-*.pdf` mit der Formel aus dem README |

## Konkretes Beispiel 1: `plan-3.pdf` (Vektorpfad)

plan-3 ist die schwierigste Trainingszeichnung: unterbrochene Linien, ein ausgeblendeter Layer, abgebrochene Elemente,
Multiplikatoren und mehrere Symbole auf einem Layer.

1. **Öffnen und Layer prüfen** (`geometry.visible_layers`, `extract_shapes`)
   - `E-FUTR` ist in der Standardkonfiguration **aus** → wird ignoriert (künftige Installation zählt nicht).
   - `X-DEMO` enthält gestrichelte graue Symbole → als abgebrochen verworfen.
   - Übrig bleiben u. a. `E-POWR`, `E-SWCH`, `E-LITE`, `F-PROT`, `A-GLAZ`, `A-DOOR` sowie Architektur-Layer (`A-*`, `G-*`, `L-SITE`).

2. **Legende finden** (`legend.find_legends`)
   - Die Legende hat **keinen Titel** und steht oben links: Beschriftungen bei x ≈ 83 pt, regelmäßig untereinander.
   - Links davon (x 41–66 pt, Layer `G-ANNO`) liegen die Legendensymbole, ca. 16 pt groß.
   - Ergebnis: 12 Einträge: socket, socket-wp, double-socket, switch, two-way-switch, light, emergency-light,
     extinguisher, call-point, sprinkler, door, window.
   - Formen innerhalb der Legendenbox werden später **nicht mitgezählt**.

3. **Clustern** (`geometry.cluster_shapes`, `absorb_fragments`)
   - Formen, deren Boxen sich berühren (1 pt Toleranz), werden zu einem Symbol zusammengefasst.
   - Unterbrochene Linien hinterlassen Bruchstücke (z. B. der abgebrochene obere Balken eines Feuerlöschers).
     Cluster kleiner als 0,7 × typische Größe werden dem nächsten Cluster auf demselben Layer zugeschlagen.

4. **Signaturen vergleichen** (`signature.similarity`)
   - Jeder Cluster und jedes Legendensymbol wird auf 40 × 40 px gerendert, weichgezeichnet und normiert.
   - Verglichen wird über 8 Drehungen/Spiegelungen plus 45°/135°; der beste Kosinuswert zählt.
   - Die Plansymbole sind nur ca. 10 pt groß (≈ 0,65 × Legende); das spielt keine Rolle, weil alles auf 40 × 40 skaliert wird.
   - Ein Layer gilt als **Symbol-Layer**, wenn ≥ 60 % seiner Cluster ≥ 0,85 erreichen → hier
     `A-GLAZ, E-LITE, E-POWR, E-SWCH, F-PROT`.
   - Gezählt werden Cluster auf Symbol-Layern mit Ähnlichkeit ≥ 0,72, nicht gestrichelt, mit plausibler Größe.

5. **Mehrere Symbole auf einem Layer**
   - `E-POWR` enthält socket, socket-wp **und** double-socket. Die Zuordnung erfolgt pro Cluster über die Signatur,
     nicht über den Layernamen.
   - socket und socket-wp sehen gleich aus (Familie, Ähnlichkeit ≥ 0,9). Unterschieden wird über den
     **Buchstaben-Tag „WP“** neben dem Symbol (`rules.assign_tags`, `_pick_variant`).

6. **Multiplikatoren** (`rules.multiplier`)
   - Texte wie „3x“ werden dem Symbol zugeordnet, das am günstigsten liegt (Abstand + Ausrichtung; zentriert über oder
     unter dem Symbol). Der Ausrichtungsterm verhindert, dass ein „3x“ beim falschen Nachbarsymbol landet.
   - 77 gezählte Cluster ergeben durch die Multiplikatoren 88 Stück.

7. **Scope**: plan-3 hat keine „SCOPE“-Grenze (das kleingeschriebene „scope“ in den Notizen wird ignoriert) → ganzes Blatt.

8. **Entscheidung** (`solve._trusted`): Textlegende ✓, jeder Eintrag hat ein Symbol ✓, Treffer > 0 ✓ → **Vektorpfad**.

9. **Ungelöst: `door`**
   - Türblatt und Bogen sind getrennte Cluster und ähneln dem Legendensymbol zu wenig → `door` bleibt ungelöst.
   - **Ein** Vision-Aufruf (GPT Sol `openai:gpt-6.2-sol`, Seite mit 150 dpi) zählt nur `door` → **4**
     (eine Öffnung ohne Türblatt zählt laut Prompt nicht).

10. **Ergebnis**

    ```json
    {"socket": 9, "socket-wp": 5, "double-socket": 12, "switch": 7, "two-way-switch": 5, "light": 21,
     "emergency-light": 6, "extinguisher": 4, "call-point": 3, "sprinkler": 0, "door": 4, "window": 16}
    ```

    100 % korrekt, ca. 8 s, 1 LLM-Aufruf (~2,5k Eingabe-Tokens).

## Konkretes Beispiel 2: `plan-2.pdf` (Rasterpfad)

1. Das PDF enthält nur ein Bild: keine Layer, keine Formen, kein Text → `_trusted` = nein → **Rasterpfad**.
2. Rendern mit 200 dpi.
3. **Vision-Aufruf 1** liest das Blatt: Legende „SYMBOLS“ unten rechts mit 7 Einträgen und deren Symbolboxen,
   Scope-Box „SCOPE: NORTH WING“.
4. Aus jeder Symbolbox wird ein Template ausgeschnitten und seine Farbe gemessen. Die Symbole sind farbig.
5. **OpenCV** sucht jedes Template in 7 Größen und 8 Lagen auf einer nach Farbe gewichteten Tintenkarte. Fenster mit zu
   wenig oder zu viel Tinte werden verworfen; dazu kommen isolierte Flecken in Legendenfarbe. Ergebnis: ca. 55–60 Kandidaten.
6. Die Kandidaten werden als **nummeriertes Raster** aus Ausschnitten zusammengestellt.
7. **Vision-Aufruf 2** klassifiziert jede Nummer (Name, Multiplikator, abgebrochen ja/nein).
   **Vision-Aufruf 3** zählt parallel die Türen im Scope.
8. Nur Kandidaten innerhalb der Scope-Box zählen → `{"socket": 13, "double-socket": 7, "switch": 7, "light": 9,
   "data": 9, "smoke-detector": 6, "door": 5}`. Bestes Ergebnis 100 %, je nach Lauf ca. 13–31 s, 3 Aufrufe.

## Selbst testen

```bash
cd python
uv run --env-file .env python -m client.evaluate              # alle Pläne, mit LLM (kostet Budget)
uv run --env-file .env python -m client.evaluate plan-3       # nur einzelne Pläne
uv run python -m client.evaluate --no-llm                     # kostenlos, nur Vektorpfad
uv run pytest -q && uv run ruff check && uv run ty check
```

## Ergebnisse auf dem Trainingsset

| Zeichnung | Art | Pfad | Genauigkeit | Zeit | LLM-Aufrufe |
|---|---|---|---|---|---|
| plan-1 | Vektor, ein Layer pro Symbol | Vektor (+1 Gegenprüfung) | 100 % | ~6 s | 1 |
| plan-2 | nur Bild | Raster | 97–100 % | ~13–31 s | 3 |
| plan-3 | Vektor, unterbrochene Linien, ausgeblendete/abgebrochene Layer, geteilte Layer, Multiplikatoren | Vektor + Türen per Vision | 100 % | ~8 s | 1 |

Robustheitstest: plan-1 und plan-3 wurden in reine Bild-PDFs umgewandelt, um den Rasterpfad zu erzwingen.

| Zeichnung als Bild | Vor Farb-Fix | Nach Farb-Fix | Zeit |
|---|---|---|---|
| plan-1 | 0 % | 100 % | ~21 s |
| plan-3 | 47 % | 76 % (double-socket 0/12, socket 15/9) | ~53 s |
| plan-2 (echtes Bild) | 100 % | 97 % (socket 14/13, double-socket 6/7); vielleicht nur Schwankung des LLM | ~31 s |

Der Farb-Fix: dünne, kantengeglättete Linien wirken grau neben einem kräftigen Legendensymbol. Die Farbdistanz gewichtet
die Helligkeit deshalb nur noch mit 0,25.

## Vorteile

- **Exakt, wo möglich.** Vektorgeometrie liefert deterministische, exakte Zahlen ohne LLM (plan-1 und plan-3 mit `--no-llm`).
- **Regeln im Code, nicht im Prompt.** Ausgeblendete Layer, abgebrochene Elemente, Legendenausschluss, Scope-Grenze,
  `Nx`-Multiplikatoren und Buchstabenvarianten (WP) werden durch Code behandelt.
- **Unabhängig von Layernamen.** Legendensymbole werden per Formsignatur zugeordnet; geteilte Layer
  (socket / socket-wp / double-socket auf einem Layer) und nichtssagende Layernamen funktionieren.
- **Legende überall.** Mit oder ohne Titel, an jeder Position; mehrere Legenden werden zusammengeführt.
- **Günstig und schnell.** 1–3 Vision-Aufrufe pro Zeichnung (~2,5–6k Eingabe-Tokens), auf den Trainingsplänen
  6–31 s im normalen Pfad (bis ~53 s im erzwungenen Rasterpfad), unter den Zielen von 0,10 $ und 60 s.
- **Antwortet immer.** Deadline (240 s) und Fehlerbehandlung liefern Teilergebnisse für jeden bekannten Legendennamen;
  LLM-Fehler werden einmal wiederholt, danach wird degradiert.
- **OpenCV findet, Vision urteilt.** Im Rasterpfad klassifiziert das Modell ein nummeriertes Raster, statt ein ganzes
  Blatt zu zählen. Das ist deutlich zuverlässiger als „zähle die Steckdosen“.
- **Messbar.** Offline-Evaluator mit der offiziellen Formel; 18 Offline-Tests mit pytest.

## Nachteile / Risiken

- **Auf drei Zeichnungen abgestimmt.** Schwellwerte (Ähnlichkeit 0,72/0,85, Größenverhältnisse, Peak 0,35) passen
  vielleicht nicht zum Evaluationsset.
- **Fast identische und verschachtelte Symbole** sind ungetestet; bei Vektoren könnte „äußerster Treffer gewinnt“
  legitim verschachtelte Symbole verlieren.
- **Türen, Fenster, Betten** hängen von Vision-Zählungen ab, wenn die Vektorsignatur nicht reicht. Das ist ungenauer
  (die Vision-Zählungen der übrigen Symbole lagen in der Gegenprüfung deutlich daneben).
- **Rasterpfad auf Schwarz-Weiß-Plänen** ist schwächer als auf farbigen: Schraffuren und Text erzeugen viele falsche
  Template-Treffer, und das Kandidatenlimit (180) kann echte Symbole verdrängen. Fast gleiche Symbole werden verwechselt
  (plan-3 als Bild: jede double-socket wurde als socket erkannt).
- **Text als Kurven** macht den Vektorpfad nicht vertrauenswürdig → Rückfall auf den Rasterpfad; der exakte Vektorvorteil geht verloren.
- **Das Modell „denkt“ und verbraucht Tokens.** Sonnet 5.5 denkt standardmäßig; die Token-Limits mussten auf 6000
  steigen, eine schwere Zeichnung kann also mehr kosten als erwartet.
- **Gegenprüfung nur im Log.** Abweichungen zwischen Vektor und Vision werden ausgegeben, aber nicht aufgelöst.
- **Nur eine Seite.** Ausgewertet wird nur Seite 1.
