# Brinkman · Training und Export für Amandus

Das Modul verarbeitet zweiphasige Widerstandsfelder mit 32 × 32 Zellen. Die Flüssigkeit hat Widerstand 0, die zweite Phase 1000. Die Viskosität beträgt 1. Das Modell schätzt die drei unabhängigen Einträge des Matrixlogarithmus von K. Die Matrixexponentialfunktion liefert den symmetrischen Permeabilitätstensor.
| Gruppe | Anzahl | Referenz |
|---|---:|---|
| Validierung | 100 | Spektralverfahren |
| Haupttest | 180 | Spektralverfahren mit Extrapolation |
| FEM-Kontrolle | 24 | 9 FEM-Rechnungen mit Symmetrien |
| Weitere Geometrien | 29 | Spektralverfahren, 256 × 256 |
| Winkelreihe | 180 | Spektralverfahren, 192 × 192 |

Die 413 Prüffälle umfassen Haupttest, FEM-Kontrolle, weitere Geometrien und Winkelreihe. Die letzten drei Gruppen sind ergänzende Kontrollen. Die Winkelreihe wechselt zwischen Profilen mit zwei, vier und acht Ausgangsschichten. Bei periodischer Fortsetzung können angrenzende Schichten derselben Phase verschmelzen.
Die ursprünglichen 596 Trainingsfelder, der Haupttest und die Validierung verwenden K192 + 0,8(K192 − K128). Für 2200 zusätzliche Felder wird K128 + (K128 − K64)/3 verwendet. Der Rechenaufwand für diese Referenzen fällt nur bei der Datenerzeugung an.
Die 38 Merkmale bestehen aus Flüssigkeitsanteil, dessen Logit und 36 richtungsabhängigen Momenten auf drei Skalen. Die Standardisierung verwendet nur die Trainingsfelder und ihre Symmetrien. Das MLS-SVR-Training zerlegt das gekoppelte Gleichungssystem in Mittelwert und Abweichungen. Die feste Konfiguration verwendet p = 0,005, λ = 2 und γ = 2/(3·10⁻⁵). check_training vergleicht die Vorhersagen für 24 weitere Zeilen mit der Originalimplementierung von Xu nach dem Training auf 24 Feldern. Die Hyperparameter werden beim Standardlauf nicht neu optimiert.

fields enthält die Flüssigkeitsmaske in der Reihenfolge 32*x+y mit nach oben wachsendem y. Der Haupttest umfasst 180 Raster, die FEM-Kontrolle 24 Raster aus neun Rechnungen. Der Export enthält K. Der Fehler des inversen Tensors wird getrennt ausgewertet.
