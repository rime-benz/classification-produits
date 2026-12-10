# Rapport B2 - NLP (8 pages max.)

1. **Données et découpage** : taille du sous-échantillon, nombre de classes, répartition train/val/test, distribution des classes (figure), % de descriptions vides.
2. **Prétraitement** : balises HTML, entités doublement encodées, normalisation, descriptions vides -> justification de chaque choix (avant/après sur 2 exemples).
3. **Baseline TF-IDF + régression logistique** : paramètres, F1 pondéré / accuracy / F1 par classe (test), `outputs/nlp/tfidf/top_terms_per_class.csv` -> commenter 4-5 classes (termes attendus ? termes parasites ?).
4. **CamemBERT** : choix du modèle justifié (français natif vs XLM-R multilingue), `token_length_stats.json` -> justifier `max_length`, perte pondérée, hyperparamètres, courbes (`training_log.csv`).
5. **Résultats et comparaison** : tableau des deux modèles, matrices de confusion, classes où l'écart est le plus grand, performance avec/sans description, coût (temps, taille).
6. **Analyse d'erreurs (20 textes)** : `error_analysis_20.csv`, regrouper par cause (catégories voisines, texte trop court, étiquette discutable, langue étrangère, bruit).
7. **Limites et pistes** : déséquilibre résiduel, fusion image+texte.
