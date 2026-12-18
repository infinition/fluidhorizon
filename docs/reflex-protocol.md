# Test de transfert de Paradigm Factory

Hypothèse fixée avant mesure. Une démonstration validée peut se terminer trop tôt quand elle est rejouée sur une autre scène. Tester le même geste à la fin de la démonstration et après 20 pas supplémentaires de maintien. La décision de maintien est systématique. Le signal de réussite de MuJoCo sert exclusivement à la notation. Comparer sur une scène donnée la récupération par le changement latent et la récupération RGB.

La banque est figée sur 32 scènes de 30000 à 30031. Aucune sortie du réflexe ne rejoint la banque. Calibrer sur 128 scènes de 80000 à 80127. Appliquer le seuil gelé à 96 scènes de 81000 à 81095 et 48 de 82000 à 82047 avec dépôt plus éloigné en angle de 0,30 radian. Les commandes et la caméra sont inchangées.

La confiance est l’opposé de la distance quadratique à la démonstration choisie dans l’espace de sélection. Reprendre les seuils de Paradigm Factory pour le geste complet, 98,5 % de réussite empirique et 20 % de couverture, 50 gestes acceptés minimum en calibration. Grouper les ex æquo avant le choix. Sans région admissible, refuser tout. La solution de repli est le script privilégié, évalué indépendamment sur le même départ. Mesurer aussi la réussite de la sélection seule et les latences hors rendu. Aucune promotion physique.
