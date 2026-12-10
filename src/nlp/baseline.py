"""B2 - Baseline TF-IDF + modèle linéaire, avec termes discriminants.

Usage : python -m src.nlp.baseline --config configs/default.yaml
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

from src.data.loader import load_splits
from src.nlp.preprocess import add_text_columns
from src.utils import load_config, save_evaluation, set_seed


def build_model(cfg: dict):
    b = cfg["nlp"]["baseline"]
    vec = TfidfVectorizer(
        max_features=b["max_features"],
        ngram_range=tuple(b["ngram_range"]),
        sublinear_tf=True,
        min_df=2,
        strip_accents=None,
    )
    if b["model"] == "linearsvc":
        clf = LinearSVC(C=b["C"], class_weight=b["class_weight"])
    else:
        clf = LogisticRegression(
            C=b["C"], class_weight=b["class_weight"], max_iter=1000
        )
    return vec, clf


def top_terms(vec, clf, label_names: list, k: int = 15) -> pd.DataFrame:
    terms = np.array(vec.get_feature_names_out())
    rows = []
    for ci, name in enumerate(label_names):
        idx = np.argsort(clf.coef_[ci])[::-1][:k]
        rows.append({"class": name, "top_terms": ", ".join(terms[idx]),
                     "weights": ", ".join(f"{clf.coef_[ci][j]:.2f}" for j in idx)})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    out = Path(cfg["paths"]["output_dir"]) / "nlp" / "tfidf"
    out.mkdir(parents=True, exist_ok=True)

    sp = {k: add_text_columns(v) for k, v in load_splits(cfg["paths"]["splits_csv"]).items()}
    vec, clf = build_model(cfg)
    xtr = vec.fit_transform(sp["train"]["text"])
    clf.fit(xtr, sp["train"]["label"])

    labels = sorted(sp["train"]["label"].unique())
    code_of = dict(zip(sp["train"]["label"], sp["train"]["prdtypecode"]))
    # validation (pour le réglage) puis test (évaluation finale unique)
    val_pred = clf.predict(vec.transform(sp["val"]["text"]))
    save_evaluation(sp["val"]["label"].values, val_pred, out, "val", labels)
    pred = clf.predict(vec.transform(sp["test"]["text"]))
    metrics = save_evaluation(sp["test"]["label"].values, pred, out, "test", labels)
    print(json.dumps({k: v for k, v in metrics.items() if k != "f1_per_class"}, indent=2))

    # Impact des descriptions vides : métriques séparées
    mask = sp["test"]["has_description"].values
    for name, m in (("avec_description", mask), ("sans_description", ~mask)):
        if m.sum():
            acc = float((pred[m] == sp["test"]["label"].values[m]).mean())
            print(f"accuracy {name}: {acc:.3f} (n={int(m.sum())})")

    top_terms(vec, clf, [code_of[l] for l in clf.classes_]).to_csv(
        out / "top_terms_per_class.csv", index=False)
    pd.DataFrame({"idx": sp["test"].index, "y_true": sp["test"]["label"], "y_pred": pred,
                  "text": sp["test"]["text"]}).to_csv(out / "test_predictions.csv", index=False)
    joblib.dump((vec, clf), out / "tfidf_model.joblib")


if __name__ == "__main__":
    main()
