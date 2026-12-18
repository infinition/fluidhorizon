# Transfert de mouvements courts vers des gestes longs

## Hypothèse et protocole fixés avant le test

Deux suites de commandes revenant à la même pose articulaire peuvent avoir des effets opposés sur un cube. Leur différence est portée par le trajet dans l’espace des commandes. Estimer, sur des embranchements depuis une image commune, une direction de changement visuel qui covarie avec les intégrales d’ordre deux des commandes. Aucun contact, aucune position, aucun angle de départ ni angle cible fourni au modèle. On teste une abstraction d’action ordonnée, associative et insensible aux pauses en commande. La physique peut rester sensible aux pauses.

Le script de prise et de relâchement est fourni. Le bras démarre au-dessus du cube à rayon fixe. Un objectif est une photo du cube, bras garé. La photo finale est prise après retrait du bras vers le même parking. La retraite est commune aux candidats du test. Le planificateur reçoit une liste de commandes candidates, pas le générateur. Le succès impose prise, hauteur supérieure à 55 mm au contact, dépôt stable et erreur finale inférieure à 26 mm. La moyenne porte sur des départs indépendants. Les objectifs issus d’un même départ restent groupés.

* Développement de la mécanique sur trois départs. Apprentissage sur 37 départs dans [-0,97, 0,97] rad et sept interventions par départ, de zéro à 0,16 rad par rotation. Trois durées sans attente ajoutée.
* Test unique principal sur 48 départs tirés avec la graine 93172, neuf candidats en ordre mélangé. Quatre paires de buts opposés, de 0,21 à 0,84 rad de déplacement. Les commandes tournent avec le cube puis reviennent à vide. Deux durées inédites avec pauses. Le bras et la pince reviennent à la même pose finale. Chaque candidat est réellement exécuté depuis une copie du départ. Le score est calculé par réutilisation des branches déterministes.
* Mesures principales sur les buts de 0,63 et 0,84 rad, tous hors de la plage de déplacement apprise. Mesures secondaires sur tous les buts et taux de réussite des deux sens pour chaque paire. Rapporter séparément les buts hors du domaine des positions vues. Vérifier la faisabilité par le meilleur geste disponible.
* Témoins avec les mêmes paires et la même tête de prédiction, somme des incréments, découpages temporels réguliers, encodeur gelé de FluidWorld et pixels. Ajouter une comparaison géométrique exploitant la couleur du cube. Une réussite ne démontre ni l’invention des signatures de chemins, ni l’efficacité des EDP, ni l’apprentissage des gestes moteurs. Ne pas régler le modèle sur les scènes de test.

## Contrôle temporel supplémentaire

Durant le développement, le découpage en deux moitiés retrouve la rotation en charge sur des gestes peu déformés. Un second test ajoute donc un aller-retour à vide avant ou après le geste. Il rapproche ou éloigne le passage en charge du milieu de la séquence. La pince est ouverte durant la boucle parasite. La même boucle est utilisée pour tous les candidats d’un même départ. Mesurer aussi la variante après suppression de toutes les commandes nulles. Les résultats restent distincts du test principal. Utiliser 32 nouveaux départs de la graine 18509. Aucun réentraînement entre les deux tests.

En plus des vues préenregistrées, évaluer le premier étage convolutif gelé et son témoin initialisé aléatoirement, et des descripteurs de premier moment spatial. Les résultats des variantes exploratoires seront présentés séparément. Les données de développement ont servi à vérifier la lisibilité de l’angle, sans exécuter de mesure de réussite sur les départs de test.
