"""Chargement du jeu Rakuten France Multimodal (challenge n°35, ENS Challenge Data).

Fichiers attendus dans data/raw/ :
    X_train.csv   colonnes : (index), designation, description, productid, imageid
    Y_train.csv   colonnes : (index), prdtypecode
    images/image_training/image_<imageid>_product_<productid>.jpg
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd


def image_path(raw_dir: str | Path, imageid: int, productid: int) -> Path:
    return Path(raw_dir) / "images" / "image_training" / f"image_{imageid}_product_{productid}.jpg"


def load_raw(raw_dir: str | Path) -> pd.DataFrame:
    raw = Path(raw_dir)
    # tolère les noms de la plateforme (X_train_update.csv, Y_train_CVw08PX.csv, ...)
    xf = sorted(raw.glob("X_train*.csv"))[0]
    yf = sorted(raw.glob("Y_train*.csv"))[0]
    x = pd.read_csv(xf, index_col=0)
    y = pd.read_csv(yf, index_col=0)
    df = x.join(y).reset_index(drop=True)
    df["description"] = df["description"].fillna("")
    df["image_path"] = [
        str(image_path(raw, i, p)) for i, p in zip(df["imageid"], df["productid"])
    ]
    return df


def load_splits(splits_csv: str | Path) -> dict[str, pd.DataFrame]:
    """Charge le découpage commun (identique pour B1 et B2)."""
    df = pd.read_csv(splits_csv, keep_default_na=False, dtype={"description": str})
    return {s: df[df["split"] == s].reset_index(drop=True) for s in ("train", "val", "test")}
