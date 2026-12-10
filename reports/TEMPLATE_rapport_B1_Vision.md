# Rapport B1 - Computer Vision : ViT (8 pages max.)

1. **Données et découpage** : identique à B2 ; exemples d'images, distribution des classes.
2. **Protocole commun** : redimensionnement 224, augmentations (RandomResizedCrop 0,6-1, flip horizontal, ColorJitter), normalisation (ImageNet pour ResNet, 0,5 pour ViT), AdamW, cosine + warmup, label smoothing, perte pondérée, précision mixte.
3. **Baseline ResNet-50** : poids ImageNet, LR tête 1e-3 / backbone 1e-4, résultats test.
4. **ViT-B/16** : poids pré-entraînés, layer-wise LR decay 0,75, hyperparamètres justifiés, courbes (`training_log.csv`), contrôle du surapprentissage.
5. **Évaluation et comparaison** : F1 pondéré, accuracy, F1 par classe, matrices de confusion des deux modèles ; classes gagnantes/perdantes ; coût (paramètres, temps).
6. **Analyse d'erreurs (20 images)** : `error_analysis_20.png` + `.csv`, commentaire de chaque cas, causes (classes visuellement proches, fond/packshot, image peu informative, étiquette ambiguë).
7. **Cartes d'attention (>= 6)** : `attention/attention_rollout.png` ; interpréter (objet ou fond ? texte sur l'emballage ? cas d'erreur).
8. **Limites** : image seule vs texte, pistes (fusion multimodale).
