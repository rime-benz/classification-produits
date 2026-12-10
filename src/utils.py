"""Utilitaires communs : config, graine, métriques, poids de classes."""
from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import yaml
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score


def load_config(path: str | Path = "configs/default.yaml") -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def compute_metrics(y_true, y_pred, labels=None) -> dict:
    """F1 pondéré, accuracy, F1 par classe (exigés par le sujet)."""
    labels = sorted(set(y_true) | set(y_pred)) if labels is None else list(labels)
    per_class = f1_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    return {
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_per_class": {str(l): float(v) for l, v in zip(labels, per_class)},
    }


def save_evaluation(y_true, y_pred, out_dir: str | Path, name: str, labels=None) -> dict:
    """Écrit metrics.json, rapport par classe et matrice de confusion (png + csv)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    labels = sorted(set(y_true) | set(y_pred)) if labels is None else list(labels)
    metrics = compute_metrics(y_true, y_pred, labels)
    (out / f"{name}_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    report = classification_report(y_true, y_pred, labels=labels, zero_division=0)
    (out / f"{name}_classification_report.txt").write_text(report, encoding="utf-8")

    cm = confusion_matrix(y_true, y_pred, labels=labels)
    np.savetxt(out / f"{name}_confusion_matrix.csv", cm, fmt="%d", delimiter=",")
    cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(11, 9))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=90, fontsize=6)
    ax.set_yticklabels(labels, fontsize=6)
    ax.set_xlabel("Prédit")
    ax.set_ylabel("Réel")
    ax.set_title(f"Matrice de confusion normalisée - {name}")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(out / f"{name}_confusion_matrix.png", dpi=150)
    plt.close(fig)
    return metrics


def class_weights(labels: np.ndarray, n_classes: int, power: float = 0.5) -> np.ndarray:
    """Poids inverses de la fréquence^power, normalisés (moyenne = 1).

    power=1 -> équilibrage complet (instable pour les classes très rares),
    power=0.5 -> compromis retenu par défaut.
    """
    counts = np.bincount(labels, minlength=n_classes).astype(float)
    w = (counts.sum() / np.maximum(counts, 1)) ** power
    return w / w.mean()
