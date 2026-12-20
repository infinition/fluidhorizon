# Conservation du contexte visuel

Hypothèse exploratoire fixée avant entraînement. Le contraste de mouvement seul peut favoriser le bras au détriment de la cible. Régresser directement dans les 48 premiers canaux de chaque cellule une image RGB locale réduite et standardisée sur le lot par position. Cette perte auxiliaire, appliquée aussi aux prédictions futures, change le caractère purement latent du modèle. Elle ne reçoit ni les positions ni les masques de la cible. Pondération 0,15, contraste 0,2. Comparaison avec motion-pde, graines 17, 29 et 43. Même entraînement de 500 mises à jour de 16 épisodes sur 10 pas.

Mesurer séparément la sonde MLP à 10 pas sur la pince et la cible, la fraction de bonnes actions préférées aux actions permutées, le rang effectif centré du lot de validation et la réponse à un changement de but visuel à pose fixe. L’objectif est de réduire l’erreur cible sans augmenter celle de la pince. La validation a déjà servi à concevoir la perte. Confirmer tout résultat positif sur des scènes indépendantes. Le rang seul est insuffisant.

## Résultat local

Lancer `bash scripts/anchor.sh` puis `.venv/bin/python -m fluidhorizon.diagnostic` après les trois entraînements motion. Mesure sur 196 épisodes pour les sondes à dix pas, rang effectif par entropie du spectre centré sur une autre sélection de fenêtres des mêmes épisodes. Pour le test par paires, 128 poses supplémentaires (90000 à 90127), deux rendus de chaque pose avec cible réfléchie sur Y. Ajuster une régression ridge sur les 64 premières paires et comparer les scores droite/gauche dans chacune des 64 autres. La sensibilité divise la distance latente moyenne entre deux cibles à pose fixe par la distance moyenne entre poses successives de même côté cible.

| Moyenne de trois graines | Pince mm | Cible mm | Actions reconnues | Rang | Sensibilité | Ordre des paires |
|---|---:|---:|---:|---:|---:|---:|
| Mouvement | 104,97 | 142,37 | 86,2 % | 52,48 | 0,189 | 99,0 % |
| + contexte | 107,93 | 138,74 | 83,7 % | 50,56 | 0,178 | 99,0 % |

Critère non atteint. Sur 16 départs reach, graine modèle 17, planification courte, 3 succès avec contexte contre 2 sans. Le test de côté porte sur l’encodage initial de la tâche reach. Il ne valide ni la précision métrique, ni la persistance du signal pendant la prédiction, ni le cas du cube. Voir [données](results/diagnostic.json).
