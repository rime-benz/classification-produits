"""Sous-échantillonnage et découpage stratifiés, partagés par B1 et B2.

Usage : python -m src.data.split --config configs/default.yaml
Produit data/splits.csv (colonne `split` in {train,val,test}, colonne `label` 0..K-1).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src.data.loader import load_raw
from src.utils import load_config


def stratified_subsample(df: pd.DataFrame, n: int | None, seed: int) -> pd.DataFrame:
    if n is None or n >= len(df):
        return df
    sub, _ = train_test_split(df, train_size=n, stratify=df["prdtypecode"], random_state=seed)
    return sub


def make_splits(df: pd.DataFrame, val_size: float, test_size: float, seed: int) -> pd.DataFrame:
    df = df.copy()
    trainval, test = train_test_split(
        df, test_size=test_size, stratify=df["prdtypecode"], random_state=seed
    )
    rel_val = val_size / (1.0 - test_size)
    train, val = train_test_split(
        trainval, test_size=rel_val, stratify=trainval["prdtypecode"], random_state=seed
    )
    train = train.assign(split="train")
    val = val.assign(split="val")
    test = test.assign(split="test")
    out = pd.concat([train, val, test]).sort_index()
    codes = sorted(out["prdtypecode"].unique())
    code2label = {c: i for i, c in enumerate(codes)}
    out["label"] = out["prdtypecode"].map(code2label)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    df = load_raw(cfg["paths"]["raw_dir"])
    if cfg["data"].get("require_images", False):
        # utile si seule une partie des images est disponible : B1 et B2 gardent le même jeu
        ok = df["image_path"].map(lambda p: Path(p).exists())
        print(f"{int(ok.sum())} produits avec image sur {len(df)}")
        df = df[ok].reset_index(drop=True)
    df = stratified_subsample(df, cfg["data"]["sample_size"], cfg["seed"])
    out = make_splits(df, cfg["data"]["val_size"], cfg["data"]["test_size"], cfg["seed"])
    path = Path(cfg["paths"]["splits_csv"])
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)
    print(out["split"].value_counts().to_string())
    print(f"{out['prdtypecode'].nunique()} classes -> {path}")


if __name__ == "__main__":
    main()
