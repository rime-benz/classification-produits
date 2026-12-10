import numpy as np
import pandas as pd

from src.data.split import make_splits, stratified_subsample
from src.nlp.preprocess import build_text, clean_text
from src.utils import class_weights, compute_metrics


def _df(n=3000, k=6, seed=0):
    rng = np.random.RandomState(seed)
    p = np.array([0.4, 0.25, 0.15, 0.1, 0.07, 0.03])
    return pd.DataFrame({"prdtypecode": rng.choice(np.arange(k) * 10 + 10, n, p=p),
                         "designation": "d", "description": ""})


def test_split_disjoint_and_stratified():
    df = stratified_subsample(_df(), 2000, 42)
    out = make_splits(df, 0.15, 0.15, 42)
    assert len(out) == 2000
    assert out.index.is_unique
    sizes = out["split"].value_counts(normalize=True)
    assert abs(sizes["test"] - 0.15) < 0.01 and abs(sizes["val"] - 0.15) < 0.01
    share = out.groupby("split")["prdtypecode"].value_counts(normalize=True).unstack(0)
    assert (share.max(axis=1) - share.min(axis=1)).max() < 0.03


def test_split_is_deterministic():
    a = make_splits(_df(), 0.15, 0.15, 42)
    b = make_splits(_df(), 0.15, 0.15, 42)
    assert a["split"].tolist() == b["split"].tolist()


def test_clean_html_and_entities():
    assert clean_text("<p>Livre&nbsp;<b>NEUF</b> &amp;eacute;t&eacute;</p>") == "livre neuf été"
    assert clean_text(float("nan")) == ""


def test_empty_description_is_handled():
    t, has = build_text("Chaise bois", float("nan"))
    assert t == "chaise bois" and has is False
    t, has = build_text("Chaise bois", "<br/>Pieds en <i>chêne</i>")
    assert t == "chaise bois . pieds en chêne" and has is True
    t, _ = build_text("Chaise", "chaise")
    assert t == "chaise"


def test_metrics_and_weights():
    y = [0, 0, 1, 1, 2]
    m = compute_metrics(y, [0, 1, 1, 1, 2])
    assert 0 < m["weighted_f1"] < 1 and m["accuracy"] == 0.8
    w = class_weights(np.array([0] * 90 + [1] * 10), 2)
    assert w[1] > w[0] and abs(w.mean() - 1) < 1e-9


def test_mojibake():
    assert clean_text("caf\u00c3\u00a9") == "café"
    assert clean_text("Déjà bien") == "déjà bien"


def test_mojibake_repair():
    assert clean_text("cafÃ©") == "café"
    assert clean_text("déjà bien") == "déjà bien"
