<div align="center">

# Apprendre à une IA à jouer au JCC Pokémon

[English](README.md) / **Français**

**Jouez au Jeu de Cartes à Collectionner Pokémon dans votre navigateur contre une IA qui apprend en jouant,<br>et aidez-la à découvrir des decks auxquels personne n’a encore pensé.**

<a href="https://alois-de-la-comble.github.io/ptcg-rl/index.fr.html"><img alt="Lire la documentation en français" src="https://img.shields.io/badge/Docs_en_fran%C3%A7ais-%E2%86%92-ffcb05?style=for-the-badge&labelColor=3c5aa6&logo=bookstack&logoColor=white" height="40"></a>

[Visite guidée](https://alois-de-la-comble.github.io/ptcg-rl/walkthrough.fr.html) · [Comment l’IA apprend](https://alois-de-la-comble.github.io/ptcg-rl/ppo.fr.html) · [Catalogue de modèles](#catalogue-de-modèles) · [Expériences archivées sur la banque](docs/bank/README.fr.md) · [La suite du projet](#la-suite-du-projet) · [Contribuer](#contribuer)

</div>

![Un match miroir Absolutions dans le navigateur, avec le plateau à gauche et vos choix à droite](docs/images/play.jpg)

## Pourquoi ce projet

**Comme joueur**, vous pouvez affronter un adversaire de bon niveau à tout moment et découvrir à ses côtés de nouvelles façons de jouer.

**Côté développement**, le JCC Pokémon offre un problème concret pour apprendre. Il combine informations cachées, hasard, planification à long terme et centaines d’effets de cartes. Entraîner une IA pour ce jeu mêle apprentissage automatique (apprentissage par renforcement, réseaux neuronaux, recherche) et génie logiciel (moteur de règles, application web, chaîne d’entraînement). Il reste beaucoup à faire, [des nouveaux decks aux nouveaux formats](#la-suite-du-projet). N’hésitez pas à contribuer ou à proposer votre propre piste :D

**À terme**, le projet vise à découvrir de nouveaux decks et à proposer aux joueurs une nouvelle façon de progresser. L’IA cherche les meilleures lignes de jeu et listes de cartes, puis vous les explique pendant la partie.

## Fonctionnalités

- 🎮 **Une interface immersive pour jouer rapidement.** Le plateau complet affiche les vraies images des cartes et rejoue les actions adverses une par une (Espace pour mettre en pause, Échap pour passer l’animation). Vous pouvez enchaîner les parties en peu de temps.
- 🧓 **Les conseils du Professeur Chen.** Lorsque vous affrontez un modèle entraîné, il évalue chacun de vos coups. S’il juge un coup mauvais, le Professeur Chen intervient, vous montre ce que le modèle aurait joué et vous permet de revenir en arrière. Vous pouvez annuler autant de coups que vous le souhaitez pour rejouer un tour jusqu’à le comprendre.
- 🧪 **Un terrain d’expérimentation pour l’apprentissage automatique.** Le simulateur applique fidèlement les règles de 2007, testées carte par carte. Tous les joueurs (agent aléatoire, heuristique écrite à la main, réseau neuronal, vous) passent par la même interface et accèdent uniquement aux informations visibles à la table. Ajoutez un réseau, une récompense ou une méthode d’entraînement, puis évaluez votre approche en la faisant jouer contre les autres.
- 🤖 **Des modèles entraînés prêts à jouer.** Choisissez un modèle du [catalogue](#catalogue-de-modèles) dans le menu **Opponent**. Les archives distribuées incluent les modèles. Si vous lancez le jeu depuis le code source, il télécharge chaque modèle à sa première utilisation. Vous avez entraîné un meilleur modèle ? [Publiez-le](docs/publishing-models.fr.md) en trois commandes pour qu’il apparaisse avec votre nom.

## Jouer sans installer Python

[Téléchargez la dernière version](https://github.com/alois-de-la-comble/ptcg-rl/releases/latest) pour Windows x64, macOS Apple Silicon, ou Linux x64 ou ARM64. Décompressez toute l’archive, puis ouvrez `ptcg-play.app` sous macOS, `ptcg-play.exe` sous Windows ou `ptcg-play` sous Linux.

Le jeu s’ouvre dans votre navigateur par défaut. Pour affronter un modèle entraîné, sélectionnez-le dans **Opponent**, puis cliquez sur **New game**. Cliquez sur **Quitter** pour arrêter l’application. Si vous fermez le dernier onglet, vous avez 30 secondes pour le rouvrir avant de perdre la partie.

## Jouer depuis le code source en trois commandes

Installez [uv](https://docs.astral.sh/uv/), qui se charge d’installer Python et les dépendances.

```bash
git clone https://github.com/alois-de-la-comble/ptcg-rl.git && cd ptcg-rl
uv sync
uv run python scripts/play.py
```

Le jeu s’ouvre automatiquement à l’adresse http://127.0.0.1:8000 par défaut. Ajoutez `--port 0` pour utiliser un port libre ou `--no-browser` pour désactiver l’ouverture du navigateur. Pour arrêter le serveur, appuyez sur Ctrl+C dans le terminal. Les images des cartes se téléchargent pendant votre première partie. Ensuite, le jeu fonctionne hors ligne.

Pour partager le jeu avec des personnes qui n’ont pas Python, [créez une archive Windows, macOS ou Linux avec les modèles entraînés](docs/build-play.fr.md).

## Cinq énigmes à partir d’un checkpoint

La première commande génère une série pour le miroir Absolutions et ouvre le jeu. La seconde rouvre le fichier enregistré sans recalcul. Utilisez `--no-play` pour générer la série sans lancer le serveur, `--seed` pour changer les parties et `--out` pour conserver plusieurs séries.

```bash
uv run create puzzles --checkpoint runs/ppo/latest.pt
uv run python scripts/play.py --puzzles runs/puzzles.json
```

Le professeur Chen compare tous les coups légaux par leur résultat moyen **Q** sur 128 parties par coup (`--rollouts`), avec les mêmes redistributions des cartes cachées et le réseau aux deux places. Une victoire vaut +1, une défaite −1 et un nul 0. Le professeur indique aussi le favori de la politique π s’il diffère. Seule la première réponse compte dans le score de l’onglet.

Le générateur exclut les graines des 15 énigmes de test. Par partie, il retient la décision où le meilleur V après un coup dépasse le plus la moyenne pondérée par π. Il simule ensuite tous les coups et exige un écart de Q supérieur à 0,15 entre les deux premiers, la tolérance du jeu de test. Les 128 simulations reprennent aussi ce protocole. Les limites de 2 à 5 libellés distincts et de 3 lots de 10 parties sont des choix pratiques non calibrés. Ces estimations dépendent du modèle et du hasard.

## Catalogue de modèles

Chaque modèle est entraîné sur un ensemble de **matchups**, chacun opposant un deck à un autre. Le navigateur propose le modèle uniquement pour les matchups sur lesquels il a été entraîné. Pour le moment, un seul matchup est disponible, le **match miroir Absolutions**. Les deux joueurs utilisent les 60 mêmes cartes du [deck Absolutions de Tom Roos](https://www.ptcglegends.com/tournaments/2007_WORLDS/masters/Tom%20Roos-FI) aux Championnats du monde 2007.

Les modèles ci-dessous sont répertoriés dans [`data/models.json`](data/models.json).

<!-- model-zoo:start -->
| Modèle | Auteur | Matchups (deck contre adversaire) | Notes |
|---|---|---|---|
| [`alois-destiny-mirror-v1`](https://huggingface.co/aloisDeLaComble/ptcg-rl-models/tree/787f3adb4bc029fafa34fd7551db969488871733/alois-destiny-mirror-v1) | [aloisDeLaComble](https://huggingface.co/aloisDeLaComble) | Absolutions contre Absolutions | Premier essai. Après clonage de greedy, 5 450 itérations de PPO et deux baisses manuelles du taux d’apprentissage sur plateau. 83 % de victoires contre greedy sur 2 000 parties. |
<!-- model-zoo:end -->

Deux adversaires jouent tous les decks sans téléchargement. `random` choisit un coup légal au hasard et `greedy` joue selon une **heuristique** codée à la main avec un joueur du JCC Pokémon. Le premier objectif pour un modèle entraîné est de battre `greedy` dans plus de 60 % des parties. `alois-destiny-mirror-v1` atteint 83 %.

## La suite du projet

### Objectif 1 · Trouver un deck inédit pour le format 2007

1. **Implémenter les decks des [Championnats du monde 2007](https://www.ptcglegends.com/tournaments/2007_WORLDS/masters)** un par un, avec les cartes et leurs tests, puis l’heuristique adaptée à chaque nouveau deck. Entraîner ensuite un seul modèle sur tous les matchups à la fois et vérifier qu’il joue chacun aussi bien qu’un modèle spécialisé sur ce matchup.
2. **Implémenter des decks construits autour de cartes prometteuses** qui étaient autorisées en 2007 et absentes des listes des Championnats du monde. Elles pourraient servir de base à un deck inédit.
3. **Mettre au point un algorithme d’apprentissage pour construire des decks.** Algorithmes génétiques ou autre piste ? Une revue de la littérature fait partie du travail.

### Objectif 2 · Prendre en charge d’autres formats

1. **Séparer les règles et les decks par format.** Le moteur suit aujourd’hui les règles de 2007. Chaque format devrait avoir ses propres règles et son ensemble de cartes.
2. **Implémenter des matchups propres à ces formats** pour que les joueurs d’autres époques aient eux aussi un partenaire d’entraînement.

### Objectif 3 · Améliorer l’existant

- **Recherche en apprentissage automatique.** Donner au réseau les chiffres qu’un joueur calcule d’un coup d’œil, comparer les agents à armes égales en rejouant chaque distribution avec les places inversées et essayer la recherche arborescente. Le [mémo sur l’apprentissage par renforcement](docs/rl-memo.fr.md) rassemble les mesures et les pistes à explorer.
- **Expérience utilisateur.** Rendre l’interface plus utile tout en gardant sa simplicité.
- **Développement.** Restructurer le code et accélérer le moteur et l’entraînement.
- **Documentation.** Faciliter l’apprentissage. Un passage difficile à comprendre est aussi un défaut à corriger.

### Améliorer PTCG Play

La [version portable](docs/build-play.fr.md) regroupe Python, le jeu et les modèles entraînés grâce à PyInstaller.
ONNX Runtime exécute les modèles sur CPU dans la version portable. L’entraînement et le jeu depuis les sources restent sous PyTorch.
Pour tester directement un checkpoint de confiance, lancez `uv run python scripts/play.py --agent policy:checkpoint=runs/ppo1/latest.pt`.
Seul [l’export pour publication](docs/publishing-models.fr.md) demande le groupe `export`.

- [ ] **Mesurer ce qui prend de la place sous Windows et Linux.** Suivez le [guide de build](docs/build-play.fr.md) et relevez la taille de l’archive avant et après extraction, les bibliothèques les plus volumineuses et la taille des fichiers du modèle.
- [ ] **Essayer une fenêtre dédiée avec pywebview.** Réutilisez le [serveur local](ptcg_rl/web/server.py) et l’interface actuelle. Gardez le [lancement dans le navigateur](scripts/play.py) comme solution de repli. Vérifiez que le rechargement préserve la partie et que la fermeture de la fenêtre ou le bouton **Quitter** arrête le serveur.
- [ ] **Comparer les performances sur d’autres CPU.** Comparez les latences et le meilleur coup de PyTorch et ONNX Runtime sur les mêmes positions. Faites varier le nombre d’options légales et indiquez le nombre de threads.
- [ ] **Tester un installateur signé sur une plateforme.** Documentez l’installation, la mise à jour et la désinstallation sur une machine sans Python. Vérifiez qu’on peut toujours jouer hors ligne contre un modèle entraîné et relancer le jeu après une mise à jour interrompue.
- [ ] **Mesurer le coût des mises à jour.** Pour une version où seul le modèle change, comparez le téléchargement de l’archive complète à celui des seuls fichiers du modèle. Mesurez le volume transféré et le pic d’espace disque occupé. Vérifiez le comportement du jeu si le modèle est incompatible ou si le contrôle d’intégrité échoue.

Indiquez dans un ticket ou une pull request le commit, le système, l’architecture du processeur, les étapes de reproduction et les résultats. Une comparaison qui justifie de garder la solution actuelle est aussi utile.

## Contribuer

Le projet grandit grâce aux personnes qui y jouent et à celles qui le développent. Toute aide compte.

- **Jouez et signalez ce qui vous paraît étrange.** Une erreur de règles est à un clic de devenir un test. Utilisez **Export** dans le navigateur et joignez le fichier à un ticket.
- **Choisissez un point de la feuille de route**, comme un deck des Championnats du monde 2007, un format, une idée d’apprentissage automatique ou une amélioration de l’interface.
- **Aidez à [améliorer PTCG Play](#améliorer-ptcg-play).** Vous pouvez commencer par mesurer la taille de l’application sur votre plateforme.
- **Entraînez et partagez un modèle** pour le faire apparaître dans le catalogue.
- **Proposez une nouvelle direction.** Ouvrez un ticket avec votre idée pour enrichir la feuille de route.

Ouvrez un ticket pour en discuter ou soumettez directement une pull request. La [documentation](https://alois-de-la-comble.github.io/ptcg-rl/index.fr.html) décrit le fonctionnement du moteur, des agents et de l’entraînement. Vous pouvez lancer les tests avec `uv run pytest` avant de proposer du code.

## Remerciements

- [**PTCG Legends**](https://www.ptcglegends.com) pour les listes de decks des anciens tournois, dont les Championnats du monde 2007, et pour les règles par époque. Ce site m’a aussi redonné le goût des formats rétro en me faisant découvrir beaucoup de decks que je ne connaissais pas !
- [**Pokémon TCG API**](https://pokemontcg.io) pour les données et les images des cartes.
- [**PokéGym**](https://compendium.pokegym.net) pour son recueil d’interprétations des règles, sur lequel s’appuie le moteur (voir les [clarifications de règles](docs/rulings.fr.md)). J’y ai passé beaucoup de temps ces dernières années !
- [**Hugging Face**](https://huggingface.co) pour l’hébergement des modèles partagés.
- **Tom Roos**, dont le deck Absolutions a servi au premier matchup appris par l’IA.
- [PyTorch](https://pytorch.org) et [uv](https://docs.astral.sh/uv/), sur lesquels repose le projet.

---

<sub>Ce projet de fans est destiné à la recherche et à l’enseignement. Il est non officiel, sans affiliation avec Nintendo, The Pokémon Company, Game Freak ou Creatures, et ne bénéficie ni de leur approbation ni de leur parrainage. Pokémon et les noms des cartes sont des marques de leurs propriétaires respectifs. Le dépôt ne contient aucune illustration de carte. L’interface de jeu les télécharge sur votre machine.</sub>
