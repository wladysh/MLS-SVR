# MLS-SVR für geschichtete Materialien

Dieses Projekt trainiert zwei Modelle für den effektiven Permeabilitätstensor eines 32 × 32 großen Materialfelds. Die drei Ausgaben sind Kxx, Kyy und Kxy. [Amandus](https://github.com/wladysh/amandus-bachelorarbeit/tree/final) lädt die exportierten Gewichte und löst das globale Gleichungssystem.

| Modell | Eingabe | Training | Referenz im Haupttest |
|---|---|---:|---|
| Laplace LB2 | 41 Merkmale, zwei Phasen | 4900 Raster | 1400 Q1-FEM-Tensoren |
| Laplace, quick | 1024 positive Koeffizienten | 800 Raster | 200 analytische Tensoren |
| Laplace, full | 1024 positive Koeffizienten | 20 000 Raster | 4000 analytische Tensoren |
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

## Bisheriges Laplace-Modell in GNU Octave

Laplace kann unabhängig von der Python-Umgebung ausgeführt werden. Für den kurzen Funktionstest genügen die ersten zwei Befehle. Der vollständige Lauf benötigt mehrere GB RAM.

```matlab
setup_paths
q = train_laplace('quick');
l = train_laplace('full', 20261230);
```

`laplace/laplace_dataset.m` zieht zwei Permeabilitäten aus einer logarithmisch gleichverteilten Verteilung zwischen 0,01 und 10 Darcy. Die erste Schicht ist 1 bis 31 Zellen breit. Die zweite belegt den Rest der Periode. Acht zufällige Winkel zwischen 0° und 180° gehören gemeinsam zum Trainings- oder Testdatensatz.

Für den Anteil $f=d/32$ und die Permeabilitäten $a,b$ gilt entlang und quer zu den Schichten

$$
K_{\parallel}=fa+(1-f)b,\qquad
K_{\perp}=\left(f/a+(1-f)/b\right)^{-1}.
$$

Mit der Drehmatrix $Q(\theta)$ entsteht $K=Q\,\mathrm{diag}(K_{\parallel},K_{\perp})Q^T$. Bei $a=1$, $b=5$ und gleicher Dicke sind die Hauptwerte 3 und 5/3. Bei 45° ergeben sich $K_{xx}=K_{yy}=7/3$ und $K_{xy}=2/3$. Damit lässt sich auch die Vorzeichenkonvention prüfen.

`train_laplace.m` logarithmiert die 1 024 positiven Rasterwerte. `fit_prefixes.m` trennt Mittelwert und Abweichungen der Ausgaben und nutzt blockweise Cholesky-Zerlegungen. Das vermeidet den direkten Aufbau eines Systems mit 60 000 Zeilen und Spalten. Die Parameter sind fest gewählt mit $p=0{,}0001666191802$, $\gamma=1000/3$ und $\lambda=1$.

## Tensoren und Diagramme

Beide Modelle lernen die Einträge des Matrixlogarithmus eines symmetrischen, positiv definiten Tensors. Die Matrixexponentialfunktion bildet die Vorhersage auf einen positiv definiten Tensor ab. Bei Brinkman werden zuvor die logarithmischen Vorhersagen für Spiegelungen und Achsentausch in das ursprüngliche Koordinatensystem zurücktransformiert und gemittelt.

Nach der Berechnung der jeweiligen Lernkurve kann Octave die gespeicherten Ergebnisse mit einem Grafik-Backend darstellen.

```matlab
setup_paths
plot_results('runs/brinkman')
plot_results('runs/laplace_quick')
```

Alternativ erzeugt `python3 visualization/plot_brinkman.py` mit Matplotlib die beiden Brinkman-Grafiken im Stil der Beispiele. Die mitgelieferten Laplace-Beispiele stammen aus dem bisherigen vollständigen Lauf.

## Übergabe an Amandus

| Quelle | Gewichte | Prüfung |
|---|---|---|
| `runs/brinkman/` | `brinkman.txt` (BKV3) | `brinkman_test.csv` |
| `runs/laplace_full/` | `laplace.bin` (ML3T) | `laplace_test.csv` |

Jeweils beide Dateien einer Zeile zusammen nach `amandus-copy/machine_learning/models/` übernehmen und dort die C++-Tests ausführen. Die Skripte kopieren keine Dateien in andere Repositories. Der kurze Laplace-Lauf verwendet die gleichen Dateinamen und ist nur für lokale Tests vorgesehen.

Die CSV enthält zuerst 1024 Rohwerte, dann drei Vorhersagen in der Reihenfolge xx, yy, xy. Bei Brinkman folgen drei FEM-Werte. Die Indexreihenfolge ist für Brinkman 32·x+y mit nach oben wachsendem y und für Laplace 32·Zeile+Spalte von oben nach unten. Die Laplace-CSV prüft den Export. Die analytischen Referenzen stehen in `evaluation.mat`.

Die ursprüngliche [Toolbox von Xu](https://github.com/pzczxs/MLSSVR) ist in `mlssvr/` enthalten. Siehe auch [COPYING](COPYING).
