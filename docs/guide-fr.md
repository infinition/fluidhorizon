# FluidHorizon sur Mac

Ouvre FluidHorizon depuis Applications. La fenêtre affiche un SO-101 simulé. Le logiciel n’envoie aucune commande au bras physique.

## Regarder un geste

1. Dans Simulation, lance la lecture avec le triangle ou la barre d’espace. Fais glisser la scène pour tourner autour du bras. Défile pour zoomer.
2. Coche « Autre geste ». Sur le même départ, la trajectoire rose montre ce qui change si le modèle choisit une démonstration en regardant uniquement le but. Le geste sélectionné avec les deux images finit à 8 mm du centre. L’autre finit à 179 mm.
3. Déplace le curseur. La ligne verte suit la pince simulée. Les points violets estiment ses prochaines positions si on rejoue les commandes enregistrées. Ils utilisent une conversion apprise sur les données d’entraînement. Ils ne représentent ni une certitude ni toutes les actions envisagées.
4. Dans le menu au-dessus du bras, choisis « La fausse prise ». Regarde le cube pendant chacune des deux fermetures. Une seule le soulève.

## Lire les résultats

Dans Comparaisons, choisis « Pointage en autonomie ». Le modèle doit cette fois produire ses propres commandes. Il atteint la cible 2 fois sur 16 pour le champ simplifié, 4 fois sans diffusion et 5 fois pour le Transformer. Échantillon trop petit pour une conclusion générale. FluidVLA n’a pas été évalué.

Sur « Deux fermetures, une seule prise », conserver l’ordre de trois actions aide à choisir une séquence préparée. Les images lissées donnent 176 succès sur 192 contre 169 avec dix périodes sans pauses. Une règle manuelle atteint aussi 176. En choisissant « Image encodée par FluidWorld », le résultat de la méthode à trois actions tombe à 75. Cette expérience vise une difficulté précise.

Dans Perception, le modèle distingue le côté du but dans environ 99 % des paires. Après 0,4 seconde, la position de la cible déduite des prédictions est pourtant fausse de 14 cm en moyenne. Reconnaître la direction ne suffit pas pour guider le bras avec précision.

Le réflexe rejoue un mouvement entier. Il réussit 96 fois sur 96 dans les conditions habituelles, puis seulement 3 fois sur 48 quand le but est déplacé. Son filtre aurait demandé de l’aide 40 fois sur ces 48. Le secours connaît les positions exactes. Il ne faut pas attribuer ses réussites au modèle.

## Essayer un modèle

Dans Laboratoire, commence avec motion-pde, Atteindre la cible, plan court, image normale et départ 21008. Lance la simulation. La relecture apparaît à la fin. Garde le même numéro et change un seul réglage pour comparer. Les nouvelles scènes et les poids disponibles apparaissent dans Historique. Les perturbations affectent les images utilisées par le contrôleur. La visualisation 3D et les prédictions faites après coup utilisent la scène sans perturbation.

Les entraînements et nouvelles simulations nécessitent le dépôt local ~/Coding/FluidHorizon, son environnement Python, les modèles et les données de travail. Les six démonstrations et les tableaux sont intégrés à l’application. Une interruption ne sauvegarde pas les poids d’un entraînement inachevé.

## Ce qui mérite un prochain essai

Vérifier si le cube accompagne la pince avant de poursuivre le transport. Comparer un geste joué en entier, une vérification à heure fixe et une vérification déclenchée par le mouvement observé. Compter les dépôts réussis, les arrêts inutiles et le temps perdu sur des scènes inconnues, avec des prises qui glissent. Comparer également à une règle simple et au calcul géométrique du bras. Le résultat de ce test reste inconnu.
