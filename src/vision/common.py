"""Dataset, augmentations et construction des modèles (CNN et ViT) pour B1."""
from __future__ import annotations

import torch
from PIL import Image
from torch import nn
from torch.utils.data import Dataset
from torchvision import models, transforms as T

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
# google/vit-base-patch16-224 a été pré-entraîné avec mean/std = 0.5
VIT_MEAN = (0.5, 0.5, 0.5)
VIT_STD = (0.5, 0.5, 0.5)


def get_transforms(size: int, train: bool, mean=IMAGENET_MEAN, std=IMAGENET_STD):
    """Prétraitements : redimensionnement + normalisation ; augmentations légères en train.

    Pas de flip vertical (orientation des produits) ; RandomResizedCrop avec échelle
    minimale 0.6 pour ne pas rogner l'objet principal.
    """
    norm = T.Normalize(mean, std)
    if train:
        return T.Compose([
            T.RandomResizedCrop(size, scale=(0.6, 1.0), ratio=(0.85, 1.18)),
            T.RandomHorizontalFlip(),
            T.ColorJitter(0.2, 0.2, 0.2),
            T.ToTensor(), norm,
        ])
    return T.Compose([T.Resize((size, size)), T.ToTensor(), norm])


class ProductImages(Dataset):
    def __init__(self, df, transform):
        self.paths = df["image_path"].tolist()
        self.labels = df["label"].tolist()
        self.tf = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(self.paths[i]).convert("RGB")
        return self.tf(img), self.labels[i]


def build_cnn(arch: str, n_classes: int) -> nn.Module:
    if arch == "resnet50":
        m = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
        m.fc = nn.Linear(m.fc.in_features, n_classes)
    elif arch == "efficientnet_b0":
        m = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, n_classes)
    else:
        raise ValueError(arch)
    return m


class ViTWrapper(nn.Module):
    """Enveloppe HF ViT pour renvoyer directement les logits."""

    def __init__(self, model_name: str, n_classes: int, eager: bool = False):
        super().__init__()
        from transformers import AutoModelForImageClassification

        kw = {"attn_implementation": "eager"} if eager else {}
        self.model = AutoModelForImageClassification.from_pretrained(
            model_name, num_labels=n_classes, ignore_mismatched_sizes=True, **kw)

    def forward(self, x):
        return self.model(pixel_values=x).logits


def vit_param_groups(model: ViTWrapper, lr: float, decay: float, wd: float):
    """Layer-wise learning rate decay : les couches basses bougent moins.

    La profondeur est déduite du nom des paramètres (``...layer.<i>....``), ce qui
    fonctionne quelle que soit la version de transformers (``encoder.layer`` ou ``layer``).
    """
    import re

    pat = re.compile(r"\.layer\.(\d+)\.")
    depths = {}
    n_layers = 0
    for name, _ in model.named_parameters():
        m = pat.search(name)
        if m:
            n_layers = max(n_layers, int(m.group(1)) + 1)
    buckets: dict[int, list] = {}
    for name, p in model.named_parameters():
        m = pat.search(name)
        if "classifier" in name or (not m and "embeddings" not in name):
            d = 0                       # tête et layernorm final : lr plein
        elif m:
            d = n_layers - 1 - int(m.group(1))
        else:
            d = n_layers                # embeddings : lr le plus faible
        buckets.setdefault(d, []).append(p)
    return [{"params": ps, "lr": lr * decay ** d, "weight_decay": wd} for d, ps in buckets.items()]


def cnn_param_groups(model: nn.Module, head_lr: float, backbone_lr: float, wd: float):
    head_names = ("fc.", "classifier.")
    head, back = [], []
    for n, p in model.named_parameters():
        (head if n.startswith(head_names) else back).append(p)
    return [{"params": head, "lr": head_lr, "weight_decay": wd},
            {"params": back, "lr": backbone_lr, "weight_decay": wd}]


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    logits, ys = [], []
    for x, y in loader:
        logits.append(model(x.to(device, non_blocking=True)).float().cpu())
        ys.append(y)
    return torch.cat(logits), torch.cat(ys)
