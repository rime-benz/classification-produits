"""B1 - Cartes d'attention du ViT par attention rollout (Abnar & Zuidema, 2020).

Usage : python -m src.vision.attention --config configs/default.yaml
Sélectionne n images de test (moitié bien classées, moitié erreurs) et sauvegarde
une figure image | carte d'attention superposée dans outputs/vision/vit/attention/.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image

from src.data.loader import load_splits
from src.utils import load_config
from src.vision.common import VIT_MEAN, VIT_STD, ViTWrapper, get_transforms


@torch.no_grad()
def attention_rollout(attentions: tuple, discard_ratio: float = 0.0) -> torch.Tensor:
    """attentions : tuple de L tenseurs (1, H, N, N). Renvoie la carte (grille x grille) du token [CLS]."""
    result = None
    for a in attentions:
        a = a.mean(dim=1)[0]  # moyenne sur les têtes -> (N, N)
        if discard_ratio > 0:
            flat = a.flatten()
            thr = flat.kthvalue(int(flat.numel() * discard_ratio)).values
            a = torch.where(a < thr, torch.zeros_like(a), a)
        a = a + torch.eye(a.size(0))          # connexion résiduelle
        a = a / a.sum(dim=-1, keepdim=True)
        result = a if result is None else a @ result
    mask = result[0, 1:]                      # CLS -> patchs
    g = int(mask.numel() ** 0.5)
    mask = mask.reshape(g, g)
    return (mask - mask.min()) / (mask.max() - mask.min() + 1e-8)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--weights", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    vc = cfg["vision"]
    base = Path(cfg["paths"]["output_dir"]) / "vision" / "vit"
    out = base / "attention"
    out.mkdir(parents=True, exist_ok=True)

    sp = load_splits(cfg["paths"]["splits_csv"])
    n_classes = int(max(s["label"].max() for s in sp.values()) + 1)
    model = ViTWrapper(vc["vit"]["model_name"], n_classes, eager=True)
    model.load_state_dict(torch.load(args.weights or base / "best.pt", map_location="cpu"))
    model.eval()

    pred = pd.read_csv(base / "test_predictions.csv")
    n = vc["attention"]["n_images"]
    rng = np.random.RandomState(cfg["seed"])
    ok = pred[pred.y_true == pred.y_pred]
    ko = pred[pred.y_true != pred.y_pred]
    pick = pd.concat([ok.sample(n // 2, random_state=rng), ko.sample(n - n // 2, random_state=rng)])

    tf = get_transforms(vc["image_size"], False, VIT_MEAN, VIT_STD)
    fig, axes = plt.subplots(len(pick), 2, figsize=(6, 3 * len(pick)))
    for r, (_, row) in enumerate(pick.iterrows()):
        img = Image.open(row.image_path).convert("RGB").resize((vc["image_size"],) * 2)
        x = tf(Image.open(row.image_path).convert("RGB")).unsqueeze(0)
        att = model.model(pixel_values=x, output_attentions=True).attentions
        m = attention_rollout(att)
        m = F.interpolate(m[None, None], size=(vc["image_size"],) * 2, mode="bilinear")[0, 0].numpy()
        axes[r, 0].imshow(img)
        axes[r, 0].set_title(f"réel {row.y_true} / prédit {row.y_pred}", fontsize=8)
        axes[r, 1].imshow(img)
        axes[r, 1].imshow(m, cmap="jet", alpha=0.5)
        axes[r, 1].set_title("attention rollout", fontsize=8)
        for a in axes[r]:
            a.axis("off")
    fig.tight_layout()
    fig.savefig(out / "attention_rollout.png", dpi=150)
    pick.to_csv(out / "attention_images.csv", index=False)
    print(f"{len(pick)} cartes -> {out}")


if __name__ == "__main__":
    main()
