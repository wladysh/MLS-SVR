# MLS-SVR für geschichtete Materialien

Dieses Projekt trainiert zwei Modelle für den effektiven Permeabilitätstensor eines 32 × 32 großen Materialfelds. Die drei Ausgaben sind Kxx, Kyy und Kxy. [Amandus](https://github.com/wladysh/amandus-bachelorarbeit/tree/final) lädt die exportierten Gewichte und löst das globale Gleichungssystem.

| Modell | Eingabe | Training | Referenz im Haupttest |
|---|---|---:|---|
| Laplace LB2 | 41 Merkmale, zwei Phasen | 4900 Raster | 1400 Q1-FEM-Tensoren |
| Brinkman | 38 Merkmale aus einem binären Raster | 2796 Raster | 180 spektral berechnete Tensoren |

## Brinkman unter WSL und Windows

Alle Befehle beginnen im Projektverzeichnis mit `setup_paths.m`. Das Verzeichnis `runs/` enthält lokale Ergebnisse. Wiederholte Läufe ersetzen Dateien im jeweiligen Unterordner. Bereits vorhandene Versuchsdaten vor dem ersten Lauf sichern.

### 1. Merkmale berechnen

In WSL eine Python-Umgebung mit NumPy und SciPy aktivieren. Der erste Aufruf prüft die Geometrien und die Zuordnung der gespeicherten Raster.

```bash
cd /mnt/c/dok/Bachelor/MLSSVR
python3 -m pip install -r brinkman/requirements.txt
python3 brinkman/generate.py
python3 brinkman/prepare.py
```

### 2. In GNU Octave trainieren

```matlab
cd('C:/dok/Bachelor/MLSSVR')
setup_paths
check_training
b = train_brinkman();
```

`check_training` vergleicht beide optimierten Trainingsverfahren auf kleinen Teilmengen mit den Originalfunktionen in `mlssvr/`. Die Prüfung benötigt die im ersten Schritt erzeugte Datei `runs/brinkman/training.mat`.

### 3. Export prüfen und Lernkurve berechnen

```bash
python3 brinkman/validate.py
python3 brinkman/experiments.py
```

Die Validierung liest den Octave-Export ein und prüft die ersten zehn Trainingsvorhersagen. Erst nach den Genauigkeitsprüfungen schreibt sie die 24 Kontrollzeilen für Amandus. Für die zusätzliche Suche über zehn Parameterkombinationen den letzten Befehl mit `--search` ausführen. Maßgeblich ist der größere der beiden 95. Perzentilwerte der relativen Fehler von K und R auf 100 Validierungsfeldern. Die Suche protokolliert die Ergebnisse in `selection.csv`. Die für das reproduzierbare Training festgelegten Parameter bleiben unverändert.

Unter Linux mit installiertem Octave führt `bash brinkman/run.sh` nach der Installation der Python-Pakete die Merkmalsberechnung, die Trainingsprüfungen, das Training, die Validierung und die Lernkurve aus.

### Ergebnisse einordnen

Auf den 180 Testfeldern betrug der Median des relativen Frobenius-Fehlers von K 0,61 %, das 95. Perzentil 2,50 % und das Maximum 6,01 %. Die Lernkurve verwendet eine feste Reihenfolge mit Seed 411 und verschachtelte Teilmengen. Für jede Größe wird nur anhand ihrer Trainingsfelder normiert. Die Kurve zeigt einen Lauf pro Größe.

![Lernkurve für Brinkman](examples/brinkman/learning_curve.png)

![Brinkman-Vorhersagen und spektrale Referenzen](examples/brinkman/parity.png)

Die weiteren Kontrollen umfassen 24 Orientierungen aus neun FEM-Rechnungen, 29 zusätzliche Geometrien und eine Reihe von 180 Winkeln. Diese Gruppen sind getrennt auszuwerten. Die 413 Prüfungen entsprechen daher nicht 413 unabhängigen FEM-Rechnungen. Auf den 24 FEM-Kontrollen lag der maximale Fehler von K bei 1,46 %. Der Fehler des inversen Tensors R erreichte 8,74 %. Für die Beurteilung des Vorkonditionierers sind zusätzlich Residuum, Lösungsdifferenz und Laufzeit in Amandus erforderlich.

[Datenerzeugung und Modellgrenzen](brinkman/README.md) · [Metriken](examples/brinkman/metrics.csv) · [Parametersuche](examples/brinkman/selection.csv)

## Laplace LB2 für zwei bis acht Schichten

Der [Trainingsablauf](laplace/binary/README.md) erzeugt `runs/laplace_binary/laplace.txt`. Die Koeffizienten liegen zwischen 0,01 und 10. Das Modell verarbeitet das Feld zeilenweise von oben nach unten. Für die Abbildungen nach der Validierung aus dem Projektverzeichnis ausführen

```bash
python3 laplace/binary/curve.py
python3 visualization/plot_lb2.py
```

Die [Beispielgrafiken](examples/laplace_binary/) beruhen auf den 700 unabhängigen Rastern ohne die 210 separaten Extremfälle. Die Lernkurve verwendet eine feste zufällige Reihenfolge, die Skalierung und Kernelparameter des vollständigen Trainings und eine Python-Nachbildung des gekoppelten Lösers. Die Referenzgewichte für die mitgelieferten Grafiken wurden in Python trainiert. Für LB2 lag der mittlere relative Frobeniusfehler bei 0,305 % und das 95. Perzentil bei 1,233 %. Bei festem Kontrast 1000 stiegen diese Werte auf 4,065 % und 14,042 %.

## Übergabe an Amandus

Die Trainingsfunktionen schreiben im jeweiligen Ausgabeverzeichnis eine Binärdatei und eine TXT-Referenz. Die TXT-Dateien dienen nur der lokalen Python-Validierung.

| Quelle | Dateien | Ziel unter machine_learning/models |
|---|---|---|
| runs/brinkman/ | brinkman.bin, brinkman_test.csv | Hauptverzeichnis |
| runs/laplace_binary/ | laplace.bin | Hauptverzeichnis |

Das Binärformat enthält vier Kennbytes (L2B1 oder B3B1), n und d als uint32, den Kernelparameter p und alle weiteren Werte als IEEE-754 binary64, jeweils Little Endian. Reihenfolge der Daten nach p ist Mittelwerte, Skalen, Bias, Trainingszeilen und Gewichtszeilen. Bereits vorhandene TXT-Dateien können ohne erneutes Training mit `python3 common/pack_models.py eingabe.txt ausgabe.bin` konvertiert werden.


Die ursprüngliche [Toolbox von Xu](https://github.com/pzczxs/MLSSVR) ist in `mlssvr/` enthalten. Siehe auch [COPYING](COPYING).
