# Test d’une fermeture à vide

Le premier essai distingue surtout une rotation pince fermée d’une rotation pince ouverte. Dans une seconde famille de mouvements, deux rotations opposées ont lieu toutes les deux avec une consigne de pince fermée. Une seule fermeture a lieu en bas. L’autre se fait en hauteur à vide. Le bras revient à la position de départ. Le candidat doit attribuer la rotation au cube uniquement si elle suit la bonne fermeture.

Hypothèse fixée avant mesure. Les incréments et aires du chemin sont identiques à vitesse de transfert opposée. Des intégrales itérées d’ordre trois peuvent conserver l’ordre descente, fermeture, rotation. Utiliser toutes les permutations de trois axes distincts. Aucune information de hauteur, de contact ou d’identité des axes fournie lors de la régression.

* Entraîner sur 37 départs, petits déplacements de 0,16 rad et trois durées. Varier l’ordre du geste réel et du geste à vide. Les deux rotations ne s’annulent pas systématiquement pendant l’apprentissage.
* Tester sur 32 nouveaux départs de la graine 65819, sept choix allant de -0,72 à +0,72 rad par pas de 0,24, six buts par scène. Inverser l’ordre des deux boucles dans la moitié des scènes et varier leur durée. Inclure la faisabilité physique et vérifier numériquement les collisions entre descripteurs.
* Comparer deux et dix fenêtres, aires, ordre trois, et une règle connaissant les axes. Mesure principale sur les pixels lissés, qui ont obtenu la meilleure performance au pilote. Conserver les autres descripteurs comme ablations. Même score de dépôt que le pilote.
* Un comportement sensible à la séquence des consignes ne garantit pas la détection d’un glissement. La tâche est conçue pour mettre en évidence une limite de l’ordre deux. Elle ne constitue pas un échantillon de toutes les manipulations.

## Résultat

Avec l’image lissée, 176 réussites sur 192 pour l’ordre trois et pour la règle écrite à la main. Le découpage en dix fenêtres après retrait des pauses atteint 169 réussites. L’ordre trois gagne sur huit scènes, perd sur trois et finit à égalité sur vingt et une. L’intervalle exploratoire à 95 % du gain va de 0 à 7,8 points. Rééchantillonnage de 32 scènes avec remise, 10 000 tirages, graine NumPy 42. Chaque scène contient six buts dépendants.

Avec l’encodeur gelé du modèle de manipulation, le même calcul d’ordre trois ne réussit que 75 fois. Le score de 176 ne mesure donc pas une performance de FluidWorld. Les séquences ont été préparées. Le système ne découvre pas seul comment saisir ni quand réagir à un échec.

Reproduction après la préparation du modèle cube-pde.

```sh
.venv/bin/python -m fluidhorizon.loops learn
.venv/bin/python -m fluidhorizon.loops decoy
.venv/bin/python -m fluidhorizon.matched decoy
```

Le fichier produit est work/effects/decoy.csv. La version utilisée pour l’application est conservée dans docs/results.
