<div align="center">
<img src=".github/FluidHorizon.png" width="160" alt="SO-101"/>

# FluidHorizon
Visual planning and manipulation on a simulated SO-101 follower

![License](https://img.shields.io/badge/license-MIT-blue)
![Platform](https://img.shields.io/badge/macOS-arm64-black)
![Language](https://img.shields.io/badge/Swift%20%2B%20Python-3.12-green)
[![CI](https://github.com/infinition/fluidhorizon/actions/workflows/ci.yml/badge.svg)](https://github.com/infinition/fluidhorizon/actions/workflows/ci.yml)
[![Release](https://github.com/infinition/fluidhorizon/actions/workflows/release.yml/badge.svg)](https://github.com/infinition/fluidhorizon/actions/workflows/release.yml)

[English](#english) | [Français](#francais)
</div>

## English

![Native viewer](docs/screenshots/simulation.png)

FluidHorizon for Apple Silicon requires macOS 14 or newer. Copy the app to Applications. The ad-hoc build contains six offline replays with recorded MuJoCo transforms. For a trusted build blocked by quarantine, run `xattr -cr /Applications/FluidHorizon.app`. No camera, microphone or accessibility permissions are needed.

Open Simulation and press Space. Drag to orbit. Compare the observed tip path with a conditional prediction over the next ten recorded commands. The Lab calls Python from `~/Coding/FluidHorizon/.venv`. Keep your models and datasets in that project's work directory. SwiftUI handles controls, SceneKit draws the robot, and the dashboard exporter fits the position readout on training data only. Run `bash scripts/build_app.sh --install --dmg` after setting up the environment and robot assets below. The package includes converted SO-101 meshes under their [original license](docs/SO101-LICENSE.txt).

This Python research harness runs MuJoCo on the CPU and PyTorch on Apple MPS. Simulation only. The package has no motor driver or serial connection. Results and limitations are in [the pilot report](docs/pilot.md).

![Scripted physical grasp](docs/screenshots/place.png)

### Project map

| Location | Contents |
| --- | --- |
| [Sources/FluidHorizon](Sources/FluidHorizon) and [locales](locales) | Native macOS app and translations |
| [fluidhorizon](fluidhorizon) | MuJoCo simulation, learning and evaluation |
| [docs](docs) | [Pilot report](docs/pilot.md), [results](docs/results), [3D replays](docs/replays) and [videos](docs/videos) |
| [scripts](scripts) and [tests](tests) | Setup, builds, experiments and checks |
| `work/` | Local datasets, weights, robot assets and runs, excluded from Git |
| `dist/` | Local app, installers, archives and checksums, excluded from Git |

For a fresh checkout, place the repository in `~/Coding/FluidHorizon`. Use the setup commands below. Run `.venv/bin/python -m fluidhorizon.collect` before training in the Lab. Offline replays work without collecting data.

### Installation and source build

On Apple Silicon, install uv and optionally FFmpeg for video. Run these commands in the repository. The Python sources run directly in the locked environment.

```sh
uv sync --frozen
.venv/bin/python scripts/assets.py
sh scripts/field.sh
.venv/bin/python -m fluidhorizon.check
.venv/bin/python -m pytest -q
FH_LANG=en .venv/bin/mjpython -m fluidhorizon.view --task place
```

The first viewer example uses a scripted controller with privileged pose information. Use the mouse to move the camera, Space to pause, Right to step and R to replay. Interactive viewing requires mjpython on macOS. Run training, recording and tests with ordinary Python.

### Architecture and reproduction

Arm and Cube implement the Gymnasium API. The policy receives only current and goal RGB at 64×64. The six float commands are bounded increments relative to the previous servo targets, ordered by shoulder pan, shoulder lift, elbow flex, wrist flex, wrist roll and gripper. Radial scales are in env.py. Each decision step advances 20 × 2 ms. A separate info dictionary exposes physical state for evaluation. Goal frames are rendered from reference configurations. A real user would have to provide or specify the visual goal.

The training path in models.py and train.py separates a shared encoder, a fine predictor, two command embeddings and a pooled predictor. probes.py evaluates frozen encoders. control.py implements batched CEM. See [the reproduction script](scripts/reproduce.sh) for the complete matrix. It writes data and checkpoints under work/. Use a fresh directory to preserve previous runs with the same names. Scripts require a working directory at the repository root. No hardware calibration is implied.

### Legal Notice

Independent project. No affiliation with or endorsement by TheRobotStudio, Hugging Face, Google DeepMind or Meta. The MIT license covers original harness code. External [SO-101 files](https://github.com/TheRobotStudio/SO-ARM100/tree/141aea7bcac2744d92998e30268c413202a56f96/Simulation/SO101) and [FluidWorld](https://github.com/infinition/FluidWorld/tree/3327721701265cc257187884179283bd16343ac1) are retrieved separately and retain their licenses. FluidWorld is CC BY-NC-SA 4.0. Its full field is loaded only for full and v1.

<a id="francais"></a>
## Français

![Comparaisons](docs/screenshots/planning.png)

[Guide de prise en main](docs/guide-fr.md) · [Test de la fausse prise](docs/order-protocol.md) · [Perception](docs/anchor-protocol.md)

Sur Mac Apple Silicon avec macOS 14 ou plus récent, copier l’application dans Applications. Pour une version de confiance signée localement et bloquée par la quarantaine, utiliser `xattr -cr /Applications/FluidHorizon.app`. Aucune permission caméra ou accessibilité requise. Après installation des dépendances Python et des fichiers du robot, compiler avec `bash scripts/build_app.sh --install --dmg`. Les maillages convertis sont fournis sous leur licence d’origine.

SwiftUI gère le tableau de bord. SceneKit affiche les positions enregistrées dans MuJoCo. Le module Python dashboard calcule les prévisions. Les six relectures fonctionnent hors ligne. Les nouveaux calculs nécessitent le dossier de travail décrit dans le guide.

Le laboratoire simule un SO-101 follower sans connexion au bras réel. Le scénario de pointage utilise un repère rouge sans collision. Les tâches push et place utilisent un cube libre soumis aux contacts et à la gravité. Le cercle vert matérialise la zone de dépôt.

![Pointage](docs/screenshots/reach.png)

### Où trouver les fichiers

Le projet se trouve dans `~/Coding/FluidHorizon`. Pour ouvrir le tableau de bord déjà installé, lance FluidHorizon depuis Applications. Le raccourci [Voir-SO101.command](scripts/Voir-SO101.command) ouvre la prise enregistrée dans MuJoCo si elle est disponible, sinon il ouvre le tableau de bord.

| Dossier | Contenu |
| --- | --- |
| [Sources/FluidHorizon](Sources/FluidHorizon) et [locales](locales) | Application macOS et traductions |
| [fluidhorizon](fluidhorizon) | Simulateur, entraînement et évaluation |
| [docs](docs) | [Rapport](docs/pilot.md), [résultats](docs/results), [relectures 3D](docs/replays) et [captures](docs/screenshots) |
| [scripts](scripts) et [tests](tests) | Installation, compilation, expériences et vérifications |
| `work/` | Données, modèles entraînés et essais locaux, hors Git |
| `dist/` | Application, installateurs, archives et sommes de contrôle, hors Git |

Les modèles et essais personnels restent dans `work/`. Sauvegarde ce dossier séparément pour les conserver sur un autre Mac. Sur une installation neuve, exécute `.venv/bin/python -m fluidhorizon.collect` après la configuration Python et avant le premier entraînement.

### Démonstrations vidéo

[Avant et après](docs/videos/FluidWorld-avant-apres.mp4) · [Pointage](docs/videos/FluidWorld-pointage.mp4) · [Commande directe](docs/videos/FluidWorld-essai-direct.mp4) · [Sélection du geste](docs/videos/FluidWorld-selection.mp4) · [Dépôt](docs/videos/SO101-depot.mp4) · [Imitation](docs/videos/SO101-imitation.mp4)

### Installation depuis les sources

Exécuter les commandes de la section anglaise depuis ce dossier. Le code Python fonctionne directement dans l’environnement uv. FFmpeg est requis uniquement pour les vidéos. Sur le Mac déjà configuré, double-cliquer sur SO101.command lance la démonstration scriptée. Espace met en pause, R recommence, la flèche droite avance d’un pas. La souris oriente la caméra.

```sh
cd ~/Coding/FluidHorizon
./SO101.command --task detour
./SO101.command --task relay
./SO101.command --live work/motion-pde.pt --task reach --seed 21008 --speed .4
./SO101.command --live work/cube-pde.pt --task place --mode adaptive
./SO101.command --trace work/confirm/motion-pde-short-reach-clean-21008.npz --speed .4
./SO101.command --trace work/imitation/place-nearest-40000.npz
FH_LANG=fr .venv/bin/python -m fluidhorizon.view --task place --video work/demo.mp4
```

### Architecture et expériences

Le contrôleur voit deux images de 64 × 64 pixels, la scène et la pose souhaitée. Les commandes font varier les six consignes articulaires précédentes. Les incréments maximaux en radians figurent dans env.py. La simulation avance de 40 ms par pas. Le contrôleur CEM du pilote exécute cinq pas entre deux décisions. Le rendu de contrôle est distinct du rendu de présentation.

Pour ajouter une politique, fournir une fonction qui prend le dictionnaire d’images et renvoie six nombres entre -1 et 1. Exemple de témoin immobile avec une décision par pas.

```python
import numpy as np
from fluidhorizon.control import episode
from fluidhorizon.cube import Cube

with Cube("place") as env:
    actions, metrics = episode(env, lambda obs: np.zeros(6), 70000, "clean", repeat=1)
    np.savez("work/trace.npz", task="place", seed=70000, a=actions, label="zero")
```

Les poids, vidéos et données locales restent dans work/. Le [script complet](scripts/reproduce.sh) réutilise les épisodes présents et remplace les poids des expériences de même nom. Le [rapport du pilote](docs/pilot.md) distingue les résultats du modèle, les scripts privilégiés et l’imitation. Les actions simulées ne sont pas des commandes matérielles LeRobot.

### Mention légale

Projet indépendant de TheRobotStudio, Hugging Face, Google DeepMind et Meta. Les fichiers externes conservent leurs licences. Le code original du banc de test est sous licence MIT. Le champ complet importé depuis FluidWorld est sous CC BY-NC-SA 4.0.

### Sélection d'un geste complet

Pour revoir le choix du modèle parmi les démonstrations, lancer la première commande. La deuxième rejoue un essai du planificateur qui produit les commandes directement.

```sh
./SO101.command --trace work/options-cube-pde/macro10-40000.npz
./SO101.command --trace work/cube-control/cube-pde-short-place-clean-41000.npz
```

Le test mirror inverse la direction du but avec la même position initiale. Le test change compare trois méthodes de recherche dans la bibliothèque de démonstrations. Seul le bras simulé est utilisé.

Pour revoir les deux essais filmés sur la même scène, lancer séparément les commandes suivantes.

```sh
./SO101.command --trace work/change/latent-70002.npz
./SO101.command --trace work/change/change-70002.npz
```

Les protocoles [Paradigm Factory](docs/reflex-protocol.md) et [s101_sim](docs/crossed.md) sont adaptés au simulateur MuJoCo. La commande suivante prolonge la dernière consigne durant au plus 20 pas pour laisser le critère de stabilité aboutir.

```sh
./SO101.command --trace work/change/change-70000.npz --hold 20
```
