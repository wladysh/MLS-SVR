# MLS-SVR für geschichtete Materialien

GNU Octave trainiert beide Modelle aus gespeicherten Rastern, Merkmalen und Referenztensoren. Amandus berechnet die Merkmale und die Vorhersage in C++17. Die drei Komponenten sind xx, yy und xy.

| Modell | Merkmale | Training | Kontrollfelder | Modell |
|---|---:|---:|---:|---|
| Laplace | 41 | 4900 | 3360 | laplace.bin |
| Brinkman | 38 | 2796 | 513 | brinkman.bin |

## Ablauf in GNU Octave

Im Projektverzeichnis ausführen. Die Ausgaben liegen unter runs/laplace und runs/brinkman. Vorhandene Ergebnisse in diesen Verzeichnissen können ersetzt werden.

```matlab
setup_paths
check_training
train_laplace()
train_brinkman()
```

Beide Trainingsfunktionen lesen das exportierte Modell erneut ein und validieren es vor der Freigabe. Für vorhandene Modelle sind auch validate_laplace() und validate_brinkman() ohne Training möglich. Als Argument akzeptieren sie einen Pfad zur jeweiligen Binärdatei. Die Tests schreiben metrics.csv und die zugehörigen Kontrollfelder. Die Referenzen der Trainingsdaten bleiben unverändert.

## Reproduzierbarkeit

Die Dateien data/layers.mat enthalten die festen 32 × 32-Raster, Referenzen K, Merkmale F und die Reihenfolge der Teilmengen für die Lernkurve. check_training vergleicht Merkmale stichprobenartig und den gekoppelten Löser mit der Toolbox von Xu im Verzeichnis mlssvr. Die vollständige Neuberechnung aller Merkmale und der Lernkurven ist optional und zeitaufwendig.

```matlab
check_features('laplace')
check_features('brinkman')
plot_results('laplace')
plot_results('brinkman')
```

Die Referenzwerte stammen aus bereits abgeschlossenen numerischen Experimenten. Die ursprüngliche Erzeugung neuer Datensätze, FEM- und Spektralreferenzen sowie die Parametersuche sind im früheren Git-Stand dokumentiert. Die vorhandenen Diagramme zeigen die ursprünglichen Experimente. Die neue Diagrammfunktion verwendet Median, Mittelwert und Maximum.

## Export für Amandus

Pro Modell die BIN-Datei und die zugehörige Datei mit dem Suffix _test.csv nach machine_learning/models übernehmen. Das Format beginnt mit L2B1 oder B3B1, gefolgt von Zeilen- und Merkmalszahl (uint32), Kernelparameter, Mittelwerten, Skalen, Bias, Trainingszeilen und Gewichtszeilen (binary64). Alle Zahlen werden Little Endian gespeichert. Die Vorhersage verwendet vier Symmetrieabbildungen im logarithmischen Tensorraum.
