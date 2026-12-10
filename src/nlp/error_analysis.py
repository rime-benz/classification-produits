"""Sélection de 20 textes mal classés (échantillon stratifié par classe réelle) à commenter.

Usage : python -m src.nlp.error_analysis --pred outputs/nlp/camembert-base/test_predictions.csv
Le fichier CSV produit contient une colonne `commentaire` vide à remplir à la main dans le rapport.
"""
from __future__ import annotations

import argparse

import pandas as pd


def sample_errors(pred: pd.DataFrame, n: int = 20, seed: int = 42) -> pd.DataFrame:
    err = pred[pred["y_true"] != pred["y_pred"]].copy()
    if len(err) <= n:
        return err
    # on répartit sur les classes réelles les plus touchées pour couvrir plusieurs causes
    per_class = err.groupby("y_true", group_keys=False)
    picked = per_class.apply(lambda g: g.sample(1, random_state=seed))
    if len(picked) >= n:
        return picked.sample(n, random_state=seed)
    rest = err.drop(picked.index).sample(n - len(picked), random_state=seed)
    return pd.concat([picked, rest])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    pred = pd.read_csv(a.pred, keep_default_na=False)
    pred["y_true"] = pred["y_true"].astype(int)
    pred["y_pred"] = pred["y_pred"].astype(int)
    s = sample_errors(pred, a.n)
    s["commentaire"] = ""
    s["texte_court"] = s["text"].str.slice(0, 200)
    out = a.out or a.pred.replace("test_predictions.csv", "error_analysis_20.csv")
    s.drop(columns=["text"]).to_csv(out, index=False)
    print(f"{len(s)} erreurs -> {out}")


if __name__ == "__main__":
    main()
