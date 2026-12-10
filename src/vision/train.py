"""B1 - Entraînement du CNN (baseline) et du ViT avec le MÊME protocole.

Usage :
    python -m src.vision.train --model cnn --config configs/default.yaml
    python -m src.vision.train --model vit --config configs/default.yaml
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from src.data.loader import load_splits
from src.utils import class_weights, load_config, save_evaluation, set_seed
from src.vision.common import (IMAGENET_MEAN, IMAGENET_STD, VIT_MEAN, VIT_STD, ProductImages,
                               ViTWrapper, build_cnn, cnn_param_groups, get_transforms, predict,
                               vit_param_groups)


def warmup_cosine(step: int, total: int, warmup: int) -> float:
    if step < warmup:
        return (step + 1) / max(1, warmup)
    p = (step - warmup) / max(1, total - warmup)
    return 0.5 * (1 + math.cos(math.pi * p))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["cnn", "vit"], required=True)
    ap.add_argument("--config", default="configs/default.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    vc = cfg["vision"]
    mc = vc[args.model]
    set_seed(cfg["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(cfg["paths"]["output_dir"]) / "vision" / args.model
    out.mkdir(parents=True, exist_ok=True)

    sp = load_splits(cfg["paths"]["splits_csv"])
    n_classes = int(max(s["label"].max() for s in sp.values()) + 1)
    mean, std = (VIT_MEAN, VIT_STD) if args.model == "vit" else (IMAGENET_MEAN, IMAGENET_STD)
    size = vc["image_size"]
    mk = lambda df, tr: DataLoader(  # noqa: E731
        ProductImages(df, get_transforms(size, tr, mean, std)), batch_size=mc["batch_size"],
        shuffle=tr, num_workers=vc["num_workers"], pin_memory=True, drop_last=tr)
    dl = {"train": mk(sp["train"], True), "val": mk(sp["val"], False), "test": mk(sp["test"], False)}

    if args.model == "cnn":
        model = build_cnn(mc["arch"], n_classes)
        groups = cnn_param_groups(model, mc["lr"], mc["backbone_lr"], mc["weight_decay"])
    else:
        model = ViTWrapper(mc["model_name"], n_classes)
        groups = vit_param_groups(model, mc["lr"], mc["layerwise_decay"], mc["weight_decay"])
    model.to(device)
    opt = torch.optim.AdamW(groups)
    base_lrs = [g["lr"] for g in opt.param_groups]
    total = mc["epochs"] * len(dl["train"])
    warm = int(mc.get("warmup_ratio", 0.05) * total)

    w = None
    if vc["class_weighting"]:
        w = torch.tensor(class_weights(sp["train"]["label"].values, n_classes), dtype=torch.float, device=device)
    crit = nn.CrossEntropyLoss(weight=w, label_smoothing=vc["label_smoothing"])
    scaler = torch.amp.GradScaler(enabled=device == "cuda")

    best, history, step = -1.0, [], 0
    for ep in range(mc["epochs"]):
        model.train()
        run = 0.0
        for x, y in dl["train"]:
            for g, b in zip(opt.param_groups, base_lrs):
                g["lr"] = b * warmup_cosine(step, total, warm)
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device_type=device, enabled=device == "cuda"):
                loss = crit(model(x), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            run += loss.item()
            step += 1
        lg, ys = predict(model, dl["val"], device)
        from src.utils import compute_metrics
        vm = compute_metrics(ys.numpy(), lg.argmax(1).numpy())
        history.append({"epoch": ep + 1, "train_loss": run / len(dl["train"]),
                        "val_weighted_f1": vm["weighted_f1"], "val_accuracy": vm["accuracy"]})
        print(history[-1])
        if vm["weighted_f1"] > best:  # sélection du meilleur epoch sur la validation uniquement
            best = vm["weighted_f1"]
            torch.save(model.state_dict(), out / "best.pt")
    pd.DataFrame(history).to_csv(out / "training_log.csv", index=False)

    model.load_state_dict(torch.load(out / "best.pt", map_location=device))
    lg, ys = predict(model, dl["test"], device)
    probs = torch.softmax(lg, 1)
    y_pred = lg.argmax(1).numpy()
    m = save_evaluation(ys.numpy(), y_pred, out, "test", list(range(n_classes)))
    print(json.dumps({k: v for k, v in m.items() if k != "f1_per_class"}, indent=2))
    pd.DataFrame({"image_path": sp["test"]["image_path"], "y_true": ys.numpy(), "y_pred": y_pred,
                  "confidence": probs.max(1).values.numpy()}).to_csv(out / "test_predictions.csv", index=False)


if __name__ == "__main__":
    main()
