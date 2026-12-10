# Classification multimodale de produits e-commerce (Rakuten France)

Rattrapage MD5 - modules **B1 (Computer Vision : ViT)** et **B2 (NLP)**.
Le même découpage stratifié train/val/test (`data/splits.csv`) est utilisé par B1 et B2.

## Installation

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

## Données (non versionnées)

Télécharger le jeu d'entraînement du challenge n°35 sur https://challengedata.ens.fr
(compte requis) et le placer dans `data/raw/` :

```
data/raw/X_train.csv
data/raw/Y_train.csv
data/raw/images/image_training/image_<imageid>_product_<productid>.jpg
```

## Reproduction (une GPU de 16 Go suffit ; CamemBERT et ViT : ~20-40 min / run sur 20 000 produits)

```bash
# 0. découpage stratifié commun (graine 42, sous-échantillon de 20 000 produits)
python -m src.data.split --config configs/default.yaml

# B2 - NLP
python -m src.nlp.baseline    --config configs/default.yaml     # TF-IDF + régression logistique
python -m src.nlp.finetune    --config configs/default.yaml     # CamemBERT
python -m src.nlp.error_analysis --pred outputs/nlp/camembert-base/test_predictions.csv

# B1 - Vision
python -m src.vision.train --model cnn --config configs/default.yaml   # ResNet-50 (baseline)
python -m src.vision.train --model vit --config configs/default.yaml   # ViT-B/16
python -m src.vision.error_analysis --model vit
python -m src.vision.attention --config configs/default.yaml           # attention rollout

pytest -q    # tests unitaires (découpage, prétraitement, métriques)
```

Tous les hyperparamètres sont dans `configs/default.yaml`. Les sorties (métriques JSON,
matrices de confusion, prédictions, figures) vont dans `outputs/` ; copier les figures utiles
dans `reports/`.

## Choix de protocole (résumé)

| Sujet | Choix |
|---|---|
| Découpage | 70/15/15 stratifié, graine 42, identique B1/B2, test utilisé une seule fois |
| Sélection de modèle | meilleur epoch sur le F1 pondéré de **validation** |
| Déséquilibre | perte pondérée (poids ∝ fréquence^-0,5) ; F1 pondéré + F1 par classe reportés |
| NLP | HTML/entités retirés, descriptions vides réduites à la désignation, `max_length` choisi via le percentile 95 des longueurs en tokens |
| Vision | mêmes prétraitements/augmentations/optimiseur pour CNN et ViT ; ViT avec layer-wise LR decay |
| Interprétation | attention rollout (ViT), top termes TF-IDF, 20 erreurs commentées par modèle |

## Structure

Voir l'arborescence imposée par le sujet ; `src/training/`, `src/api/` et `docker/` sont réservés
au module B3 (non traité ici).


## Rapports et scripts
- `reports/` : rapports B1/B2 et fiche de rendu (HTML source + PDF), `reports/figures/`.
- `scripts/make_figures.py` : figures des rapports ; `scripts/resume_resultats.py outputs` : confusions principales par modèle.

Résultats test (3 000 produits) : TF-IDF 0,774 · CamemBERT 0,814 · ResNet-50 0,622 · ViT 0,643 (F1 pondéré).
