"""Résume les sorties pour la rédaction des rapports : confusions principales par modèle.

Usage : python scripts/resume_resultats.py outputs
Lit outputs/{nlp/camembert-base,vision/cnn,vision/vit}/test_confusion_matrix.csv (sans en-tête ; lignes = vrai, colonnes = prédit,
indices 0..26 = codes produit triés) et affiche les 8 confusions les plus fréquentes.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

CODES = [10, 40, 50, 60, 1140, 1160, 1180, 1280, 1281, 1300, 1301, 1302, 1320, 1560, 1920, 1940, 2060, 2220, 2280,
         2403, 2462, 2522, 2582, 2583, 2585, 2705, 2905]
root = Path(sys.argv[1] if len(sys.argv) > 1 else "outputs")
for name, rel in [("CamemBERT", "nlp/camembert-base"), ("ResNet-50", "vision/cnn"), ("ViT", "vision/vit")]:
    f = root / rel / "test_confusion_matrix.csv"
    if not f.exists():
        print(name, ": fichier absent", f); continue
    cm = np.loadtxt(f, delimiter=",").astype(int)
    n = cm.sum(1)
    off = cm.copy(); np.fill_diagonal(off, 0)
    print(f"\n== {name} : confusions les plus fréquentes (vrai -> prédit)")
    for k in np.argsort(off, axis=None)[::-1][:8]:
        i, j = divmod(k, cm.shape[1])
        print(f"  {CODES[i]} -> {CODES[j]} : {off[i, j]} produits ({off[i, j] / n[i]:.0%} de la classe {CODES[i]})")
