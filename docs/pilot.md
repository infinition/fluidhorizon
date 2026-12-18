# FluidHorizon | Résultats du pilote SO-101

18 décembre 2026 · Simulation MuJoCo · Mac Apple M5, 24 Go · PyTorch MPS

**La piste utile est de représenter explicitement le changement demandé.** La comparaison visuelle de gestes connus s’améliore. Les résultats actuels ne permettent pas de conclure à un avantage de la diffusion, à une planification hiérarchique fiable ou à un transfert sur le bras réel.

## Ce qui marche pour le dépôt

Une bibliothèque contient 32 démonstrations de prise, transport et dépôt générées par cinématique inverse avec accès aux positions exactes. Sur une scène nouvelle, chaque méthode choisit une séquence puis la rejoue sans retour visuel. Le cube est libre, soumis à la gravité et aux contacts. La réussite exige que son centre dépasse 55 mm de hauteur en contact avec le bras, puis qu’il reste à moins de 26 mm du centre de la zone, posé et relâché, à moins de 4 cm/s pendant six pas. Le premier comptage s’arrêtait à la dernière commande. Pour corriger ce biais, j’ai rejoué les mêmes séquences avec une fenêtre de stabilisation de 20 pas maximum, sans changer les consignes.

| Sélection du geste, mêmes 64 départs | Fin de séquence | Après stabilisation | Bonne direction des deux côtés |
|---|---:|---:|---:|
| Image but, distance latente | 36/64 | 43/64 | 27/64 |
| Changement latent normalisé | 51/64 | 64/64 | 64/64 |
| Image but, distance RGB | 53/64 | 64/64 | 64/64 |

Pour le changement latent, calculer la différence entre les encodages du but et du départ, puis la normaliser. Choisir la démonstration dont la différence est la plus proche. Cette méthode utilise l’encodeur du modèle adapté au cube. Le prédicteur temporel reste inactif pendant la sélection. La comparaison apporte aussi une image supplémentaire à la méthode par différence. Une comparaison conditionnée sur les mêmes deux images reste à faire.

Le test de direction inverse le côté de la zone de dépôt en conservant la position initiale de la pince et du cube. La direction est évaluée sur les deux versions. Le dépôt physique est mesuré sur la première. La cible et le cube varient dans un espace réduit avec caméra fixe. Le cube démarre sur une ligne de 13 mm, la pince est déjà au-dessus et le but est à gauche ou à droite. Les tâches de recherche et de préhension arbitraire restent ouvertes.

Sur les 64 départs 70000 à 70063, les 13 échecs apparents de la méthode par différence deviennent des réussites après seulement un ou deux pas supplémentaires, soit 40 à 80 ms. Le critère de stabilité sur six pas était encore en cours à la fin du geste. Le cas 70002 de la vidéo a été sélectionné pour montrer la différence, de 179 mm à 8 mm. Les mesures globales sont dans docs/results/change.csv et settle.csv.

## Ce qui bloque le modèle prédictif

Au délai initial sur un premier lot de 32 scènes, le modèle adapté au cube prédit l’effet de chaque geste de la bibliothèque avec des sauts de dix commandes. Il réussit 17 dépôts. Il choisit le même geste 25 fois sur 32. Le modèle sans adaptation au cube en réussit 14. Sur ce lot, l’encodeur adapté seul en réussit 24, la comparaison RGB 30 et la première démonstration fixe 4. Après stabilisation, le choix par sauts de dix du modèle adapté reste à 17/32, la comparaison RGB atteint 32/32 et le geste fixe 12/32. En poussée au délai initial, la comparaison RGB n’en réussit que 6 contre 4 avec la démonstration fixe.

Quand on inverse le but sur les 32 scènes, les planificateurs par sauts de cinq ou dix commandes ne changent jamais de direction. La corrélation moyenne entre les scores des 32 gestes avant et après inversion dépasse 0,998. Le test montre une insensibilité au but dans ce protocole. Il ne permet pas de localiser la cause entre la représentation, l’accumulation d’erreur et le critère de sélection.

En commande directe, le CEM de court horizon et sa variante hiérarchique ont échoué chacun sur quatre prises et quatre poussées. Cela représente 16 essais et huit couples tâche-départ distincts. La même image finale peut être compatible avec une poussée ou une prise. Pour exiger une prise, le contrôleur devra représenter aussi le passage par un état soulevé. Le critère de succès du simulateur impose déjà cette condition.

## Prédiction et contrôle

Le premier jeu comprend 54 018 transitions, dont 44 183 pour l’apprentissage et 9 835 pour les sondes tenues à part. La séparation porte sur 884 et 196 épisodes. Les mini-lots échantillonnent des fenêtres, sans garantie de passage sur chaque transition. Le réglage expérimental a été guidé par ces résultats. Il faut donc considérer ces sondes comme une validation exploratoire. Les essais de contrôle utilisent des numéros de scènes distincts.

Les cinq variantes partagent un encodeur convolutif, FiLM, une prédiction résiduelle, une supervision intermédiaire, un objectif inverse et deux projections de commandes ordonnées. Le champ fin mesure 4 × 4 × 192. Un niveau grossier de 2 × 2 utilise un prédicteur MLP avec des sauts appris de 5 et 10 commandes. La durée de ces sauts est définie à la main. Le test adaptatif compare le saut direct avec deux demi-sauts et retient les demi-sauts sur la moitié des candidats les plus discordants. Il calcule les deux chemins. Les planificateurs ne sont donc pas à coût égal.

Les modèles ont entre 2,43 et 2,46 millions de paramètres. La première série compare le champ simplifié, le même sans Laplacien, un prédicteur Transformer, le BeliefField avec DeltaNet et Titans et sa variante EMA avec termes de variance et covariance. Le champ complet utilise le code amont avec une trace hebbienne par trajectoire, une initialisation commune de la mémoire, un pas d’évolution et des adaptateurs distincts du papier. Plusieurs écritures mémoire sont détachées en amont. L’égalité approximative des paramètres ne garantit pas l’égalité des gradients actifs. Les modèles sont entraînés depuis zéro, sans poids du papier.

| Variante | Erreur pince à 10 pas | Erreur cible à 10 pas | Meilleure prédiction avec actions correctes |
|---|---:|---:|---:|
| Réaction-diffusion simplifiée | 127,2 mm | 100,9 mm | 71,4 % |
| Même modèle avec contraste du mouvement | 105,0 mm | 142,4 mm | 86,2 % |
| Sans Laplacien avec contraste | 106,9 mm | 144,9 mm | 85,5 % |
| Transformer avec contraste | 105,8 mm | 137,5 mm | 84,0 % |

Moyennes sur trois initialisations 17, 29 et 43. Chaque entraînement utilise 500 mises à jour de 16 fenêtres de 10 commandes. Chaque sonde MLP est entraînée sur des observations encodées du jeu d’apprentissage. Elle estime les coordonnées à partir des états prédits sans nouvelle observation. La dernière colonne compare l’erreur latente obtenue avec les bonnes actions à celle obtenue en permutant les actions entre épisodes. Cette mesure peut aussi refléter les corrélations entre scène et politique de collecte. Les sondes linéaires, les contrôles de persistance et les résultats détaillés sont dans docs/results/probes.json.

La perte contrastive rapproche les changements prédits des changements observés du même épisode et les distingue des autres éléments du lot. Elle améliore la prédiction de la pince sur deux initialisations sur trois et dégrade en moyenne celle de la cible. Les erreurs des trois prédicteurs avec contraste se recouvrent. Aucune supériorité du Laplacien n’est établie.

Sur 16 nouveaux départs de pointage sans obstacle, les contrôleurs de court horizon avec contraste réussissent 2 fois pour le champ simplifié, 4 fois sans Laplacien et 5 fois pour le Transformer. Ces essais utilisent uniquement les poids de l’initialisation 17. Le seuil est de 35 mm pendant trois commandes. Le CEM teste 64 candidats sur deux itérations, puis exécute cinq commandes avant de replanifier. Les 40 essais de corruption et de référence utilisent seulement deux départs par condition et par modèle. Ils servent à vérifier le protocole. Les temps de calcul ont été mesurés avec des charges concurrentes variables.

## Le test du détour

Sur 32 paires de scènes, les deux trajectoires de référence aboutissent à moins de 35 mm sans obstacle. Avec la barrière, le trajet direct échoue 32 fois et le détour réussit 32 fois. Les commandes et les poses initiales restent identiques entre les scènes jumelles. Le modèle avec contraste par sauts de cinq préfère le détour 32 fois sur 32 dans les deux cas. En boucle fermée, sur quatre scènes avec obstacle, aucun des cinq réglages du planificateur n’a réussi. Les essais par embranchements comparent en plus 16 trajectoires de 30 pas depuis chaque état initial sur 32 scènes par tâche. Les résultats sont dans docs/results/shortcut.csv et forks.csv.

## Transfert de Paradigm Factory

J’ai adapté le protocole de validation et de refus de paradigm_factory, révision 55b30f7. Le réflexe représente ici un geste entier, sans décision intermédiaire. Les 32 gestes proviennent uniquement de démonstrations réussies. Les sorties du système ne réentraînent pas la bibliothèque. La confiance est l’opposé de la distance quadratique à la démonstration choisie. Le seuil est le plus permissif qui atteint 98,5 % de réussite empirique et 20 % de couverture, avec au moins 50 acceptations sur 128 scènes de calibration. Les ex æquo restent groupés. Le seuil est ensuite gelé.

| Test de dépôt | Réussite sans filtre | Gestes acceptés | Échecs acceptés | Appels de repli | Réussite avec repli |
|---|---:|---:|---:|---:|---:|
| Changement latent, distribution habituelle | 96/96 | 95 | 0 | 1 | 96/96 |
| RGB, distribution habituelle | 96/96 | 96 | 0 | 0 | 96/96 |
| Changement latent, cible décalée de 0,30 rad | 3/48 | 8 | 6 | 40 | 42/48 |
| RGB, cible décalée de 0,30 rad | 2/48 | 22 | 20 | 26 | 28/48 |

Le repli est un script qui connaît la géométrie exacte. Il réussit les 144 scènes quand il agit seul. Pour mesurer les deux alternatives, le banc exécute indépendamment le script et le réflexe depuis le même état. Les appels du tableau indiquent le chemin qu’aurait choisi la règle. Les 42 réussites hors distribution du changement latent incluent donc 40 interventions du script. Le filtre refuse plus de gestes que la référence RGB, mais 6 des 8 gestes qu’il accepte échouent. Il ne satisfait pas le niveau de fiabilité requis hors distribution.

Sur les 96 scènes habituelles, le temps médian de sélection hors rendu vaut 3,67 ms pour le changement latent et 0,30 ms pour les pixels. Le calcul de la première commande du script prend 0,86 ms. Ces mesures locales portent sur des calculs différents. Aucun gain de latence de bout en bout n’est démontré. Les données par scène sont dans docs/results/reflex.csv. Le protocole est dans docs/reflex-protocol.md.

## Transfert de s101_sim

J’ai repris la séparation état seul, but seul et combinaison des deux de s101_sim, révision a295ada. Les scènes précédentes montraient déjà le disque de destination dans l’image courante. Le nouveau test masque le disque au départ. La photo du but utilise une pose commune du bras. Les contrôles vérifient que l’image de départ reste identique pour plusieurs buts et réciproquement. Les 36 couples de démonstration et les 25 couples de test utilisent des angles disjoints. Descriptif dans docs/crossed.md.

Le modèle de décision est une régression ridge qui estime uniquement la rotation à exécuter. La prise, la levée, le transfert et la dépose utilisent les mêmes primitives scriptées pour toutes les méthodes. Les angles mesurés sont des cibles de supervision. Les entrées de la régression sont visuelles.

| Entrée | Encodeur FluidWorld gelé | Pixels bruts |
|---|---:|---:|
| État seul | 8/25 | 6/25 |
| But seul | 7/25 | 7/25 |
| État et but | 17/25 | 23/25 |

La référence à angle exact réussit 25/25. Cinq couples ont un déplacement angulaire nul et exigent quand même le soulèvement. L’erreur angulaire absolue moyenne avec les deux images vaut 0,102 rad pour les représentations apprises et 0,062 rad pour les pixels. Le test confirme l’utilité des deux entrées dans ce cadre restreint. Le prédicteur temporel reste inactif. Détails dans docs/results/crossed.csv.

## Hypothèse à tester ensuite

Apprendre deux représentations complémentaires. La première conserve l’objet, la zone de dépôt et l’obstacle. La seconde représente le changement demandé. À chaque geste, prédire la probabilité d’atteindre le prochain événement et sa durée, avec retour visuel après contact. Construire des paires où la même image finale impose des chemins différents selon la présence d’une barrière ou l’obligation de soulever.

Comparer au même budget la planification à pas fixes, la bibliothèque de gestes, une variante sans diffusion et une référence RGB utilisant départ et but. Réserver de nouvelles positions, orientations, caméras et largeurs de barrière avant d’ajuster le modèle. Le critère principal doit être le dépôt correct avec le chemin demandé. Une meilleure similarité latente seule ne suffit pas.

## Reproduction et références

Le dossier local est ~/Coding/FluidHorizon. Le fichier scripts/reproduce.sh contient les commandes exactes. Le deuxième jeu de 5 349 transitions physiques est réparti sur 40 épisodes de poussée et de dépôt. La variante cube poursuit l’apprentissage du champ simplifié avec contraste pendant 300 mises à jour sur la partition d’apprentissage de ces épisodes. Les fichiers de poids, les trajectoires et les données restent sur le Mac. Aucun moteur réel n’a été commandé.

[FluidWorld](https://arxiv.org/abs/2603.21315) motive l’ablation de la diffusion. [LeJEPA](https://arxiv.org/abs/2511.08544) et [LeWorldModel](https://arxiv.org/abs/2603.19312) motivent la régularisation des représentations. [V-JEPA 2.1](https://arxiv.org/abs/2603.14482) inspire la supervision intermédiaire. Les pertes du pilote sont des adaptations.

[Hierarchical Planning with Latent World Models](https://arxiv.org/abs/2604.03208), [H-JEPA](https://arxiv.org/abs/2610.06805) et [ExAbs-JEPA](https://arxiv.org/abs/2612.07358) traitent déjà plusieurs échelles et la faisabilité des sous-buts. La nouveauté du pilote reste à établir. Le travail de Fabien Polly sur [les rotations composées](https://arxiv.org/abs/2607.06634) devient pertinent pour une tâche avec orientation imposée. Les travaux sur [les mises à jour spectrales](https://arxiv.org/abs/2609.26811) et [les adaptateurs](https://arxiv.org/abs/2607.05300) ne sont pas évalués ici.
