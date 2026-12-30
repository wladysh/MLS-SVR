# MLS-SVR • Training in GNU Octave

Dieses Projekt schätzt den effektiven Permeabilitätstensor geschichteter Materialien. Zwei Modelle lernen jeweils drei Komponenten. Laplace verwendet analytische Referenzwerte, Brinkman verwendet Ergebnisse lokaler Finite-Elemente-Rechnungen (FEM). Die trainierten Modelle lassen sich in Amandus ohne Octave ausführen.

## Erster Durchlauf

Den Zweig `final` aus [wladysh/MLS-SVR](https://github.com/wladysh/MLS-SVR/tree/final) verwenden. In GNU Octave das Verzeichnis mit `setup_paths.m` öffnen. Im dokumentierten Windows-Aufbau liegt es unter `C:/dok/Bachelor/MLSSVR`. Bei einem anderen Speicherort die erste Zeile anpassen.

```matlab
cd('C:/dok/Bachelor/MLSSVR')
setup_paths
check_training
b = train_brinkman();
l = train_laplace('quick');
plot_results(b)
plot_results(l)
```

Der Test endet mit `Training checks passed`. Er vergleicht unter anderem das blockweise Training auf kleinen Datensätzen mit der ursprünglichen Implementierung. Die Variablen `b` und `l` enthalten die jeweiligen Ausgabepfade. Für die Diagramme benötigt Octave ein Grafik-Backend.

## Vollständiges Laplace-Modell

```matlab
setup_paths
l = train_laplace('full', 20261230);
plot_results(l)
```

| Modus | Training | Test | Ausgabe |
|---|---:|---:|---|
| Laplace quick | 800 | 200 | `runs/laplace_quick` |
| Laplace full | 20 000 | 4 000 | `runs/laplace_full` |
| Brinkman, finales Modell | 40 | 24 | `runs/brinkman` |

Die Zahlen bezeichnen Raster. Mehrere Drehungen können zum selben Ausgangsmaterial gehören. Der vollständige Lauf benötigt mehrere GB RAM. Ein erneuter Lauf desselben Modus überschreibt die zugehörigen Ergebnisdateien. Frühere Versuche bei Bedarf vorher sichern.

## Ergebnisse erneut anzeigen

```matlab
setup_paths
plot_results('runs/brinkman')
plot_results('runs/laplace_full')
```

`dataset.mat` enthält Eingaben und Referenzen. `evaluation.mat` enthält die ausgewerteten Vorhersagen. Aus diesen Daten entstehen `learning_curve.png` und `parity.png`. In der zweiten Grafik zeigt der Abstand zur Diagonalen den Vorhersagefehler. `learning_curve.csv` enthält die Zahlenwerte. Die Ordner unter `examples/` enthalten bereits ausgewertete Läufe.

## Vom Raster zum Trainingspaar

### Laplace

`laplace/laplace_dataset.m` zieht zwei Permeabilitäten aus einer logarithmisch gleichverteilten Verteilung zwischen 0,01 und 10 Darcy. Die erste Schicht ist 1 bis 31 Zellen breit. Die zweite belegt den Rest der Periode. Acht zufällige Winkel zwischen 0° und 180° gehören gemeinsam zum Trainings- oder Testdatensatz.

Für den Anteil $f=d/32$ und die Permeabilitäten $a,b$ gilt entlang und quer zu den Schichten

$$
K_{\parallel}=fa+(1-f)b,\qquad
K_{\perp}=\left(f/a+(1-f)/b\right)^{-1}.
$$

Mit der Drehmatrix $Q(\theta)$ entsteht $K=Q\,\mathrm{diag}(K_{\parallel},K_{\perp})Q^T$. Bei $a=1$, $b=5$ und gleicher Dicke sind die Hauptwerte 3 und 5/3. Bei 45° ergeben sich $K_{xx}=K_{yy}=7/3$ und $K_{xy}=2/3$. Damit lässt sich auch die Vorzeichenkonvention prüfen.

`train_laplace.m` logarithmiert die 1 024 positiven Rasterwerte. `fit_prefixes.m` trennt Mittelwert und Abweichungen der Ausgaben und nutzt blockweise Cholesky-Zerlegungen. Das vermeidet den direkten Aufbau eines Systems mit 60 000 Zeilen und Spalten. Die Parameter sind fest gewählt mit $p=0{,}0001666191802$, $\gamma=1000/3$ und $\lambda=1$.

### Brinkman

`brinkman/cells.csv` enthält 26 FEM-Rechnungen ohne Kopfzeile. Jede Zeile hat 1 031 Werte in der Reihenfolge Breite, tx, ty, Kxx, Kyy, Kxy, Kyx und 1 024 Widerstandswerte. `brinkman_dataset.m` nimmt zwei Kontrollrichtungen heraus, prüft die Symmetrie und mittelt Kxy und Kyx. Bei Transposition und Spiegelung wird auch der Tensor transformiert. Identische Merkmalsvektoren werden nur einmal übernommen.

Der erste Eingang ist der Flüssigkeitsanteil. Für jede der 25 Kombinationen von dx und dy zwischen −2 und 2 wird das Raster periodisch verschoben. Der Anteil der Zellen, deren Phase sich dadurch ändert, beschreibt die Schichtstruktur. Die Verschiebung (0, 0) liefert immer null. Zusammen ergeben sich 26 Merkmale. Unterschiedliche Geometrien können dieselben Merkmale besitzen.

| Schritt | Breiten in Rasterzellen |
|---|---|
| Training zur Parameterwahl | 8, 16, 24 |
| Validierung | 12, 20 |
| Unabhängig gehaltene Testbreiten | 10, 14, 18 |

`train_brinkman.m` prüft 54 Kombinationen aus $p$, $\lambda$ und $\gamma$. Die kleinste mittlere relative Validierungsabweichung bestimmt die Auswahl in `selection.mat`. Das abschließende Training schließt die Validierungsbreiten ein. Für weitere FEM-Daten benötigt `brinkman/generate_cells.sh` das separate Programm `brinkman3_cell` und seine Parameterdatei. Dieses Programm fehlt in der geprüften Amandus-Fassung. Ein kompatibler Datensatz lässt sich mit `train_brinkman('cells_new.csv')` einlesen.

## Gemeinsames Modell und Export

Die Implementierung in `mlssvr/` basiert auf [MLSSVR von Xu et al.](https://github.com/pzczxs/MLSSVR). Hinweise zu Urheberschaft und Lizenz stehen im Originalprojekt und in `COPYING`. Die Verzeichnisse `laplace/` und `brinkman/` legen die Eingaben fest. `common/` enthält die Tensoroperationen, Auswertung und Dateiausgabe. `visualization/` zeichnet die Ergebnisse. `tests/` prüft Training und Datentrennung.

### Warum der Matrixlogarithmus?

Ein symmetrischer positiv definiter Tensor besitzt positive Eigenwerte. Für $K=Q\,\mathrm{diag}(k_1,k_2)Q^T$ berechnet `tensor_log.m` den Logarithmus der Eigenwerte und setzt die Matrix wieder zusammen. Die drei Trainingsziele sind die Einträge xx, yy und xy dieser Matrix. Auch ein negatives Kxy ist zulässig.

`common/predict_tensor.m` berechnet für einen Merkmalsvektor $x$ die drei Werte

$$
z(x)=b+\sum_{i=1}^{n}\exp(-p\lVert x-x_i\rVert_2^2)W_i.
$$

Aus diesen Werten entsteht eine symmetrische Matrix. Die Matrixexponentialfunktion bildet sie auf einen positiv definiten Tensor ab. Diese Eigenschaft garantiert allein keine hohe Vorhersagegenauigkeit.

### Übergabe an Amandus

`common/export_model.m` schreibt je Lauf ein Modell und die zugehörigen Prüfdaten. Für den regulären Einsatz die Dateien jeweils zusammen übernehmen.

| Verzeichnis | Modell | Prüfdaten |
|---|---|---|
| `runs/laplace_full` | `laplace.bin` | `laplace_test.csv` |
| `runs/brinkman` | `brinkman.bin` | `brinkman_test.csv` |

Das Binärformat verwendet Little Endian. Auf die vier Kennzeichenbytes ML3T oder BR3K folgen Version 1, Anzahl der Trainingsraster und Merkmalszahl als uint32. ML3T enthält zusätzlich die Ausgabezahl 3 als uint32. Danach folgen als double der Kernelparameter p, die Merkmalsmatrix und die Gewichtsmatrix jeweils zeilenweise sowie drei Biaswerte.

Die Testdateien beginnen mit 1 024 Rohwerten und drei Octave-Prognosen in der Reihenfolge Kxx, Kyy, Kxy. Brinkman ergänzt die drei FEM-Werte. Die Laplace-Datei enthält 1 027 Spalten, die Brinkman-Datei 1 030. Die Laplace-Validierung in C++ prüft somit die Übereinstimmung mit Octave. Für die analytische Genauigkeit sind die Referenzen in `evaluation.mat` maßgeblich.

[Weiter zur Integration in Amandus](https://github.com/wladysh/amandus-bachelorarbeit/blob/final/amandus-copy/machine_learning/README.md)
