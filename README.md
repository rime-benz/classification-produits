# Classification multimodale de produits e-commerce (Rakuten France)

**Rattrapage MD5 - Rime Benzouine** - modules **B1 (Computer Vision : ViT)** et **B2 (NLP)**.
Challenge ENS n°35 : prédire la catégorie (`prdtypecode`, 27 classes) d'un produit à partir de sa désignation, de sa description et de son image.
Le même découpage stratifié train/val/test (`data/splits.csv`) est utilisé par B1 et B2.

## Résultats en un coup d'oeil (test : 3 000 produits)

| Modèle | Modalité | F1 pondéré | F1 macro | Accuracy |
|---|---|---|---|---|
| TF-IDF (1-2 grammes) + régression logistique | texte | 0,774 | 0,761 | 0,775 |
| **CamemBERT** (max_length 128) | texte | **0,814** | 0,779 | 0,819 |
| ResNet-50 (baseline) | image | 0,622 | 0,574 | 0,626 |
| **ViT-B/16** (fine-tuné) | image | 0,643 | 0,594 | 0,647 |

![Comparaison des modèles](reports/figures/comparaison_modeles.png)

Points marquants :
- Le texte est nettement plus informatif que l'image (0,81 contre 0,64). Sans description, l'accuracy du TF-IDF tombe de 0,826 à 0,683.
- Le ViT dépasse le ResNet-50 sur 19 classes sur 27 (gains : 2220 +0,14, 1940 +0,12, 2522 +0,07 ; pertes : 2905 -0,10, 60 -0,05, 1320 -0,04).
- CamemBERT ne gagne que +0,04 de F1 pondéré sur le TF-IDF mais corrige beaucoup de classes proches ; la classe 1180 reste à F1 = 0 (très rare).

### F1 par classe

![F1 par classe](reports/figures/f1_par_classe.png)

### Courbes d'apprentissage

![Courbes](reports/figures/courbes.png)

## Méthode

### Découpage commun
Sous-échantillon de 20 000 produits, split 70/15/15 stratifié (graine 42) : 14 000 train / 3 000 val / 3 000 test. Le test n'est utilisé qu'une fois, après sélection du meilleur epoch sur la validation.

### B2 - NLP
- Nettoyage : suppression du HTML et des entités, correction des caractères mal encodés, descriptions vides remplacées par la désignation.
- Baseline : TF-IDF (1-2 grammes, sublinéaire, 200 000 attributs) + régression logistique (C=10, classes équilibrées), avec les termes les plus discriminants par classe.
- CamemBERT : `max_length=128` (choisi avec la distribution des longueurs en tokens : médiane 83, p95 452 ; 39,9 % des textes sont tronqués), 4 epochs, lr 3e-5, fp16, perte pondérée (poids ∝ fréquence^-0,5) et label smoothing 0,1.

### B1 - Vision
- ResNet-50 : lr 1e-3 sur la tête, 1e-4 sur le backbone, 8 epochs, warmup 5 % puis cosinus.
- ViT-B/16 (`google/vit-base-patch16-224`) : layer-wise LR decay 0,75, lr 3e-5, weight decay 0,05, 8 epochs, warmup 10 %.
- Mêmes augmentations et mêmes données pour les deux modèles, afin que la comparaison soit équitable.
- Interprétation : attention rollout sur 8 images, et analyse de 20 images mal classées.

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