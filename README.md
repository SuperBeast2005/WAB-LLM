# WAB-LLM

Replikationsprojekt zur Frage, ob ein kleineres, teils nicht quantisiertes
Sprachmodell auf einer 8-GB-Endverbraucher-GPU mit einem größeren,
4-Bit-quantisierten Modell konkurrieren kann.

Verglichen werden **Qwen3.5-2B**, **Qwen3.5-2B-Q4_K_M** und
**Qwen3.5-9B-Q4_K_M** unter lokaler Inferenz mit `llama.cpp` und dem
Vulkan-Backend. Die Untersuchung umfasst drei Benchmarks, drei Messläufe sowie
Messungen zu Durchsatz, Ausführungszeit und Hardwareauslastung.

## Forschungsrahmen

Die zentrale Forschungsfrage lautet:

> Wie unterscheiden sich kleine nicht quantisierte Modelle und große Modelle
> unter 4-Bit-Gewichts- und KV-Cache-Quantisierung am Beispiel der
> Qwen3.5-Modelle hinsichtlich Aufgabenleistung, Inferenzlatenz und
> Speichereffizienz auf einer Endverbraucher-GPU mit 8 GB VRAM?

Der Vergleich adressiert einen praktischen Zielkonflikt: kleinere Modelle
versprechen geringeren Speicherbedarf und höhere Geschwindigkeit, größere
Modelle können aber trotz Quantisierung eine höhere Aufgabenleistung erzielen.
Beim 9B-Modell wird zusätzlich eine `q4_0`-KV-Cache-Quantisierung eingesetzt,
um das Modell mit großen Kontextfenstern auf der begrenzten Hardware betreiben
zu können.

## Untersuchte Modelle

| Modell | GGUF-Quantisierung | Dateigröße |
| --- | --- | ---: |
| Qwen3.5-2B | keine; Referenzmodell | 3,90 GB |
| Qwen3.5-2B-Q4_K_M | K-Gemischtquantisierung, 4 Bit | 1,31 GB |
| Qwen3.5-9B-Q4_K_M | K-Gemischtquantisierung, 4 Bit | 5,78 GB |

Die quantisierten Gewichte wurden aus den unquantisierten Referenzmodellen mit
dem `llama-quantize`-Werkzeug aus `llama.cpp` erzeugt. Die Tabelle enthält
dezimal angegebene Dateigrößen. Gegenüber den jeweiligen unquantisierten
Referenzmodellen ergibt sich eine Größenreduktion von etwa **66,4 %** beim
2B-Modell und **68,6 %** beim 9B-Modell.

Für Benchmarks wurde ein Kontextfenster von 16.384 Tokens verwendet. Für
separate Langkontextversuche mit Kontextfenstern von 128k bis 256k Tokens wurde
der KV-Cache des 9B-Modells mit `q4_0` quantisiert. Diese Langkontext-Konfiguration
gehört nicht zum regulären Benchmark-Durchsatz der drei Messläufe.

## Benchmarks

| Benchmark | Aufgaben | Bewertungsmetrik |
| --- | ---: | --- |
| MATH-500 | 500 | Exact Match / Accuracy |
| HumanEval | 164 | Pass@1 |
| MMLU-Pro | 504 Aufgaben in der gezogenen Stichprobe | Exact Match / Accuracy |

MMLU-Pro wird in diesem Projekt unter der Arbeitsbezeichnung
`MMLU-Pro-500` geführt. Tatsächlich wurden aus dem Test-Split mit Seed `42`
stratifiziert 36 Aufgaben je Fachkategorie gezogen, sodass die verwendete
JSONL-Datei 504 Aufgaben enthält.

## Messergebnisse

Die gemittelten Benchmarkscores aus den vorhandenen drei Läufen sind:

| Modell | MATH-500 | MMLU-Pro | HumanEval |
| --- | ---: | ---: | ---: |
| Qwen3.5-2B | 49,20 % | 26,79 % | 39,63 % |
| Qwen3.5-2B-Q4_K_M | 34,40 % | 28,97 % | 34,15 % |
| Qwen3.5-9B-Q4_K_M | 82,20 % | 51,98 % | 70,12 % |

Das quantisierte 9B-Modell erzielte damit in allen drei Benchmarks den höchsten
Score. Innerhalb der 2B-Varianten verbessert die Quantisierung nur den
MMLU-Pro-Score geringfügig; bei MATH-500 und HumanEval ist das nicht
quantisierte Modell besser.

Die Warm-Up-Messungen mit `llama-bench` bestätigen die relative
Geschwindigkeitsrangfolge überwiegend: Das nicht quantisierte 2B-Modell ist
am schnellsten, gefolgt vom quantisierten 2B-Modell und dem 9B-Modell. Die
quantisierte 2B-Variante war trotz geringeren Speicherbedarfs in dieser
AMD-GPU-Konfiguration langsamer als die nicht quantisierte Variante.

Erfasste Messwerte sind unter anderem:

- Decode-Tokens pro Sekunde
- prompt processing und token generation (`llama-bench`)
- Ausführungsdauer und Sekunden pro Aufgabe
- total verarbeitete Tokens
- VRAM-, RAM-, CPU- und GPU-Auslastung
- GPU-Temperatur und Lüftergeschwindigkeit

Die `llama-bench`-Messung wird getrennt von der Aufgabenleistung ausgewertet:
Sie beschreibt reine Modellgeschwindigkeit, nicht die Antwortqualität.

## Hardware und Laufzeitumgebung

| Komponente | Konfiguration |
| --- | --- |
| CPU | AMD Ryzen 5 3600, 4,2 GHz |
| GPU | AMD Radeon RX 590, 8 GB GDDR5-VRAM, 1545 MHz |
| VRAM-Speichertakt | 2100 MHz |
| Arbeitsspeicher | 16 GB DDR4, 3200 MHz |
| Betriebssystem | Windows 10 Home 22H2 |
| Inferenz | `llama.cpp` mit Vulkan-Backend |
| Evaluation | EleutherAI LM Evaluation Harness |
| Modellierung | GGUF |

Die Benchmark-Umgebung wird zusätzlich durch Prometheus-Metriken überwacht:

- `windows_exporter` erfasst Windows-Systemmetriken.
- Der Metrik-Endpunkt des `llama-server` stellt Inferenzmetriken bereit.
- Prometheus sammelt die Daten.
- Grafana visualisiert die Messreihen.

Rohdaten liegen als CSV, JSON und JSONL in `bench-data` vor.

## Projektstruktur

```text
WAB-LLM/
├── bench-data/
│   ├── Run-0/
│   ├── Run-1/
│   ├── Run-2/
│   ├── mmlu_chart_data/
│   └── evaluation_summary.json
├── bilder/
├── MMLU-Pro/
│   ├── mmlu_pro_custom.yaml
│   └── mmlu_pro_sampled_504_seed_42.jsonl
├── src/
│   ├── evaluate.py
│   ├── llama_bench_table.py
│   ├── benchmark_score_plot.py
│   ├── mmlu_extractor.py
│   ├── model_size_benchmark_table.py
│   └── analyze_mmlu_categories.py
├── gguf-models/
├── llama.cpp/
├── evaluation_summary.json
├── requirements.txt
└── README.md
```

Jeder Lauf enthält für MATH-500, HumanEval und MMLU-Pro-500 getrennte
Modellordner mit Benchmark-Ergebnis, Samples, llama-server-Log und
Systemmetriken.

## Installation

Voraussetzungen sind Python 3.10 oder neuer sowie eine funktionsfähige
Windows-Python-Umgebung. Das Projekt enthält eine virtuelle Umgebung
`.venv`; alternativ kann eine neue Umgebung erstellt werden:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Das Quantisieren und Ausführen der Modelle benötigt zudem eine gebaute
`llama.cpp`-Installation im Repositoryordner `llama.cpp`.

## Auswertung

Vom Projektverzeichnis aus werden alle vorhandenen JSON-, CSV- und
llama-server-Logdaten ausgewertet:

```powershell
python src\evaluate.py
```

Dabei wird der Mittelwert je Lauf berechnet und anschließend über die drei
Messläufe zusammengefasst. Für die meisten Metriken werden Mittelwert,
Stichproben-Standardabweichung und relative Streuung ausgegeben. Bei Temperatur
und Lüftergeschwindigkeit wird zusätzlich der maximale erfasste Wert geführt.

`llama-bench`-Geschwindigkeiten über alle drei Läufe:

```powershell
python src\llama_bench_table.py
```

Die Ausgabe wird unter `bilder\Llama-Bench-Run-0-bis-2.png` gespeichert.

Modellgröße und Makromittel der Benchmarks:

```powershell
python src\model_size_benchmark_table.py
```

Die Ausgabe wird unter
`bilder\Modellgroesse-Benchmarkscore-Makromittel.png` gespeichert.

Eine eigene HumanEval-/MMLU-Pro-Score-Grafik kann mit folgendem Befehl
erzeugt werden:

```powershell
python src\benchmark_score_plot.py
```

Hinweis: Das Skript enthält Vergleichswerte als Beispielkonfiguration und ist
keine direkte Auswertung der JSON-Ergebnisse in `bench-data`.

## MMLU-Pro-Stichprobe

Die Stichprobe wird mit:

```powershell
python src\mmlu_extractor.py
```

aus dem `test`-Split von `TIGER-Lab/MMLU-Pro` erzeugt. Es werden bis zu 36
Aufgaben je Kategorie mit Seed `42` gewählt und als JSONL gespeichert.

Die Kategorieauswertung kann mit:

```powershell
python src\analyze_mmlu_categories.py
```

gestartet werden. Sie erzeugt JSON-Dateien für Excel sowie eine
Kategoriegrafik im Projektverzeichnis.

## Interpretation und Limitierungen

- Die Ergebnisse gelten primär für die untersuchte AMD-Radeon-RX-590-
  8-GB-Konfiguration und die Qwen3.5-Modellfamilie.
- Kein CPU-Offloading wurde eingesetzt. Bei einem begrenzten 8-GB-VRAM kann
  CPU-Offloading zusätzliche PCIe- und RAM-Latenz verursachen.
- Die Benchmarks sind keine vollständige Abbildung praktischer Nutzung.
  Kontextverwaltung, Ladezeit, Systemtemperatur und Stabilität bleiben
  zusätzliche Einflussfaktoren.
- Wegen unterschiedlicher Hardware, Prompt-Konfigurationen und Samplings sind
  Vergleiche mit öffentlichen Leaderboards nur indikativ.
- Für eine allgemeine Aussage über Quantisierung sind weitere Modellfamilien
  und Hardwareplattformen erforderlich.

## Wichtigste Schlussfolgerung

Auf der untersuchten Endverbraucher-GPU bietet das nicht quantisierte
Qwen3.5-2B-Modell für kurze Aufgaben den besten Durchsatz. Das quantisierte
Qwen3.5-9B-Modell erzielt trotz höherer Latenz die höchste Aufgabenleistung.
Die Quantisierung des 2B-Modells reduziert den VRAM-Bedarf deutlich, führt
jedoch nicht zu einer einheitlichen Verbesserung von Geschwindigkeit oder
Aufgabenleistung.
