# Laplace

fields enthält die Maske der höheren Phase in Zeilenreihenfolge von oben nach unten. lo und hi speichern beide Koeffizienten (0,01 bis 10). Die Spalten von meta enthalten Gruppe, Schichtzahl, Winkel, Verschiebung, A, B und bis zu acht Breiten. H und A sind harmonisches und arithmetisches Mittel des Rasters.

Die 41 Merkmale enthalten Kontrast, Phasenanteil, zwölf Tripel aus sechs spektralen Filterschritten und drei Zusammenhangsmerkmale. Die Regression verwendet log(K/H)/log(A/H) und begrenzt die Eigenwerte vor der Rücktransformation. Die letzten 1400 Trainingsfelder decken hohe Kontraste ab.

Nach dem Training folgen Validierung (700), Test (1400), Extremfälle (350), unabhängiger Test (700) und unabhängige Extremfälle (210). Die Q1-Referenzen beziehen sich auf das periodisch wiederholte Raster. Bei Kontrast 1000 können große Einzelfehler auftreten.
