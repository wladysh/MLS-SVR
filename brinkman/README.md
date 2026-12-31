# Brinkman · Training und Export für Amandus

Das Modul verarbeitet zweiphasige Widerstandsfelder mit 32 × 32 Zellen. Die Flüssigkeit hat Widerstand 0, die zweite Phase 1000. Die Viskosität beträgt 1. Das Modell schätzt die drei unabhängigen Einträge des Matrixlogarithmus von K. Die Matrixexponentialfunktion liefert den symmetrischen Permeabilitätstensor.

## Training mit den gespeicherten Daten

Im Verzeichnis dieses Moduls arbeiten. Voraussetzungen sind Python 3 mit NumPy und SciPy sowie GNU Octave. Getestet mit NumPy 2.3.5, SciPy 1.17.0 und GNU Octave 9.4.0.

```bash
python3 -m pip install -r requirements.txt
bash run.sh
```

Bei einer getrennten Installation von Python unter WSL und Octave unter Windows zuerst in WSL ausführen.

```bash
python3 prepare.py
```

In Windows Octave dasselbe Verzeichnis öffnen und das Training starten.

```octave
train_brinkman
```

Anschließend in WSL prüfen.

```bash
python3 validate.py
```

Die Ausgaben liegen unter ../runs/brinkman/ und werden bei einem erneuten Lauf ersetzt. Nur brinkman.txt und brinkman_test.csv sind für machine_learning/models/ in Amandus bestimmt. Vor der Übernahme die Ergebnisse in metrics.csv und die Tests der C++-Implementierung prüfen. Das Skript verändert Amandus nicht.

## Datensatz und Reproduzierbarkeit

data/layers.npz enthält Binärmasken (fluid), Referenztensoren (K in der Reihenfolge xx, yy, xy) und die ursprünglichen Indizes. Das Raster ist in der Reihenfolge 32*x+y mit nach oben wachsendem y gespeichert. Vier Trainingsfelder wurden wegen identischer Autokorrelationssignaturen mit Kontrollfeldern entfernt.

| Teilmenge | Anzahl | Referenz |
|---|---:|---|
| Training | 2796 | Spektralverfahren mit Extrapolation |
| Validierung | 100 | Spektralverfahren mit Extrapolation |
| Haupttest | 180 | Spektralverfahren mit Extrapolation |
| FEM-Kontrolle | 24 | 9 FEM-Rechnungen mit Symmetrien |
| Weitere Geometrien | 29 | Spektralverfahren, 256 × 256 |
| Winkelreihe | 180 | Spektralverfahren, 192 × 192 |

Die 413 Prüffälle umfassen Haupttest, FEM-Kontrolle, weitere Geometrien und Winkelreihe. Die letzten drei Gruppen sind ergänzende Kontrollen. Die Winkelreihe wechselt zwischen Profilen mit zwei, vier und acht Ausgangsschichten. Bei periodischer Fortsetzung können angrenzende Schichten derselben Phase verschmelzen.

```bash
python3 generate.py
```

Dieser Aufruf rekonstruiert alle Raster und prüft die Aufteilung gegen den gespeicherten Datensatz. Für eine vollständige Neuberechnung der spektralen Referenzwerte optional den folgenden Befehl ausführen. Er ersetzt data/layers.npz. Die 24 Kontrollfelder werden aus neun FEM-Rechnungen in data/cells.csv durch Spiegelung und Transposition rekonstruiert. Die Tensoren werden entsprechend transformiert.

```bash
python3 generate.py --rebuild --workers 4
```

Die ursprünglichen 596 Trainingsfelder, der Haupttest und die Validierung verwenden K192 + 0,8(K192 − K128). Für 2200 zusätzliche Felder wird K128 + (K128 − K64)/3 verwendet. Der Rechenaufwand für diese Referenzen fällt nur bei der Datenerzeugung an.

## Modell und Tests

Die 38 Merkmale bestehen aus Flüssigkeitsanteil, dessen Logit und 36 richtungsabhängigen Momenten auf drei Skalen. Die Standardisierung verwendet nur die Trainingsfelder und ihre Symmetrien. Das MLS-SVR-Training zerlegt das gekoppelte Gleichungssystem in Mittelwert und Abweichungen. Die feste Konfiguration verwendet p = 0,005, λ = 2 und γ = 2/(3·10⁻⁵). check_training vergleicht die Vorhersagen für 24 weitere Zeilen mit der Originalimplementierung von Xu nach dem Training auf 24 Feldern. Die Hyperparameter werden beim Standardlauf nicht neu optimiert.

Die Validierung prüft das Modellformat BKV3, die Orientierung von Kxy, die positive Definitheit und die relativen Frobenius-Fehler von K und R = K⁻¹. Die Grenzwerte für die Regressionstests beziehen sich auf K. Bei der Beurteilung des Vorkonditionierers auch die Fehler von R und die Konvergenz von Multigrid prüfen. Die Validierung in diesem Modul verwendet Python, die C++-Tests laufen separat in Amandus.
