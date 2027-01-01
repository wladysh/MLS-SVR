# Laplace mit zwei Phasen

Dieser zusätzliche Trainingsweg verwendet 41 Merkmale und das Textformat LB2. Die bisherigen Aufrufe train_laplace('quick') und train_laplace('full') bleiben erhalten.

Im Projektverzeichnis unter Linux oder WSL mit Python, NumPy, SciPy und g++ ausführen

    python3 laplace/binary/prepare.py

Anschließend in Octave im Projektverzeichnis ausführen

    setup_paths
    train_laplace_binary()

Den Export unter Linux prüfen

    python3 laplace/binary/validate.py

Mit --reference PFAD lassen sich die Vorhersagen gegen einen zweiten LB2-Export vergleichen. Die Ausgaben liegen in runs/laplace_binary. Die Prüfung umfasst die positive Definitheit und zwei empirische Regressionsgrenzen für den festen Datensatz.

layers.npz enthält Raster a (32 × 32, oberste Zeile zuerst), periodische Q1-Referenzen K in der Reihenfolge xx, yy, xy und Metadaten (Gruppe, Schichtzahl, Winkel, Verschiebung, Koeffizienten, acht Breiten mit Nullauffüllung). Für die letzten 1400 Trainingsfelder wurden die Koeffizienten zur stärkeren Gewichtung hoher Kontraste geändert. Die tatsächlichen Werte stehen im Raster. Die Daten stammen aus Laplace2 mit den Seeds 20270101, 20270102 und 391217. Die Reihenfolge ist fest.

| Gruppe | Anzahl |
|---|---:|
| Training | 4900 |
| Validierung | 700 |
| Test | 1400 |
| Kontrast 1000 | 350 |
| Unabhängiger Test | 700 |
| Unabhängiger Test mit Kontrast 1000 | 210 |

Die Merkmale bestehen aus logarithmischem Kontrast, Phasenanteil, zwölf Tripeln spektraler Korrelationen und drei Komponenten für die periodische Konnektivität. Die Regression schätzt den normierten Matrixlogarithmus. Die Rekonstruktion begrenzt die Eigenwerte auf das Intervall zwischen harmonischem und arithmetischem Mittel. Die Fehlerangaben sind relative Frobeniusnormen in Prozent. Bei großen Kontrasten bleiben erhebliche Einzelfehler möglich.
