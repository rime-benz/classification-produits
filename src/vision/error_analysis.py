"""B1 - Planche de 20 images mal classées à commenter.

Usage : python -m src.vision.error_analysis --model vit
Produit une grille PNG (numérotée) et un CSV avec colonne `commentaire` à remplir.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

from src.utils import load_config


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["cnn", "vit"], required=True)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--n", type=int, default=20)
    a = ap.parse_args()
    cfg = load_config(a.config)
    d = Path(cfg["paths"]["output_dir"]) / "vision" / a.model
    pred = pd.read_csv(d / "test_predictions.csv")
    err = pred[pred.y_true != pred.y_pred]
    # erreurs à forte confiance d'abord : plus instructives (ambiguïté ou étiquette douteuse)
    sel = err.sort_values("confidence", ascending=False).head(a.n // 2)
    sel = pd.concat([sel, err.drop(sel.index).sample(min(a.n - len(sel), len(err) - len(sel)),
                                                   random_state=cfg["seed"])]).reset_index(drop=True)
    fig, axes = plt.subplots(4, 5, figsize=(15, 13))
    for i, ax in enumerate(axes.flat):
        ax.axis("off")
        if i < len(sel):
            r = sel.iloc[i]
            ax.imshow(Image.open(r.image_path).convert("RGB"))
            ax.set_title(f"#{i+1} réel {r.y_true} → {r.y_pred} ({r.confidence:.2f})", fontsize=9)
    fig.tight_layout()
    fig.savefig(d / "error_analysis_20.png", dpi=130)
    sel.assign(id=range(1, len(sel) + 1), commentaire="").to_csv(d / "error_analysis_20.csv", index=False)
    print(f"{len(sel)} erreurs -> {d}")


if __name__ == "__main__":
    main()
