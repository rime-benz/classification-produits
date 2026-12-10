"""B2 - Fine-tuning d'un transformer francophone (CamemBERT par défaut).

Usage : python -m src.nlp.finetune --config configs/default.yaml [--model xlm-roberta-base]
Gère : longueur de séquence (troncature + padding dynamique, max_length en config),
déséquilibre (perte pondérée), sélection du meilleur epoch sur le F1 pondéré de validation.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          DataCollatorWithPadding, Trainer, TrainingArguments)

from src.data.loader import load_splits
from src.nlp.preprocess import add_text_columns
from src.utils import class_weights, compute_metrics, load_config, save_evaluation, set_seed


class TextDataset(torch.utils.data.Dataset):
    def __init__(self, enc, labels):
        self.enc, self.labels = enc, labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        item = {k: v[i] for k, v in self.enc.items()}
        item["labels"] = int(self.labels[i])
        return item


class WeightedTrainer(Trainer):
    def __init__(self, *a, class_w=None, **kw):
        super().__init__(*a, **kw)
        self.class_w = class_w

    def compute_loss(self, model, inputs, return_outputs=False, **kw):
        labels = inputs.pop("labels")
        out = model(**inputs)
        w = self.class_w.to(out.logits.device) if self.class_w is not None else None
        loss = nn.functional.cross_entropy(out.logits, labels, weight=w)
        return (loss, out) if return_outputs else loss


def hf_metrics(p):
    pred = p.predictions.argmax(-1)
    m = compute_metrics(p.label_ids, pred)
    return {"weighted_f1": m["weighted_f1"], "accuracy": m["accuracy"]}


def length_stats(tokenizer, texts, max_length) -> dict:
    lens = np.array([len(x) for x in tokenizer(list(texts), add_special_tokens=True)["input_ids"]])
    return {"mean": float(lens.mean()), "p50": float(np.percentile(lens, 50)),
            "p95": float(np.percentile(lens, 95)), "max": int(lens.max()),
            "share_truncated": float((lens > max_length).mean())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--model", default=None, help="surcharge nlp.transformer.model_name")
    args = ap.parse_args()
    cfg = load_config(args.config)
    tc = cfg["nlp"]["transformer"]
    model_name = args.model or tc["model_name"]
    set_seed(cfg["seed"])
    tag = model_name.split("/")[-1]
    out = Path(cfg["paths"]["output_dir"]) / "nlp" / tag
    out.mkdir(parents=True, exist_ok=True)

    sp = {k: add_text_columns(v, lowercase=False) for k, v in
          load_splits(cfg["paths"]["splits_csv"]).items()}
    n_classes = int(max(s["label"].max() for s in sp.values()) + 1)
    tok = AutoTokenizer.from_pretrained(model_name)

    stats = length_stats(tok, sp["train"]["text"], tc["max_length"])
    (out / "token_length_stats.json").write_text(json.dumps(stats, indent=2))
    print("Longueurs (tokens):", stats)

    def encode(df):
        enc = tok(list(df["text"]), truncation=True, max_length=tc["max_length"])
        return TextDataset(enc, df["label"].values)

    ds = {k: encode(v) for k, v in sp.items()}
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=n_classes)
    cw = None
    if tc["class_weighting"]:
        cw = torch.tensor(class_weights(sp["train"]["label"].values, n_classes), dtype=torch.float)

    steps_per_epoch = -(-len(ds["train"]) // tc["batch_size"])
    warmup_steps = int(tc["warmup_ratio"] * steps_per_epoch * tc["epochs"])
    args_tr = TrainingArguments(
        output_dir=str(out / "checkpoints"),
        per_device_train_batch_size=tc["batch_size"],
        per_device_eval_batch_size=tc["batch_size"] * 2,
        num_train_epochs=tc["epochs"], learning_rate=tc["lr"],
        weight_decay=tc["weight_decay"], warmup_steps=warmup_steps,  # warmup_ratio retiré en transformers v5
        eval_strategy="epoch", save_strategy="epoch", save_total_limit=1,
        load_best_model_at_end=True, metric_for_best_model="weighted_f1",
        fp16=bool(tc["fp16"]) and torch.cuda.is_available(),
        seed=cfg["seed"], report_to="none", logging_steps=50,
    )
    trainer = WeightedTrainer(model=model, args=args_tr, train_dataset=ds["train"],
                              eval_dataset=ds["val"], data_collator=DataCollatorWithPadding(tok),
                              compute_metrics=hf_metrics, class_w=cw)
    trainer.train()
    pd.DataFrame(trainer.state.log_history).to_csv(out / "training_log.csv", index=False)

    pred = trainer.predict(ds["test"]).predictions
    y_pred = pred.argmax(-1)
    labels = list(range(n_classes))
    m = save_evaluation(sp["test"]["label"].values, y_pred, out, "test", labels)
    print(json.dumps({k: v for k, v in m.items() if k != "f1_per_class"}, indent=2))
    probs = torch.softmax(torch.tensor(pred), -1).numpy()
    pd.DataFrame({"y_true": sp["test"]["label"], "y_pred": y_pred,
                  "confidence": probs.max(1), "text": sp["test"]["text"]}
                 ).to_csv(out / "test_predictions.csv", index=False)
    trainer.save_model(str(out / "best_model"))
    tok.save_pretrained(str(out / "best_model"))


if __name__ == "__main__":
    main()
