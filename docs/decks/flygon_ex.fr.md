# Flygon EX

[English](flygon_ex.md) / **Français**

Steffen From, finaliste de la catégorie Masters des Championnats du Monde 2007. La [liste du deck](flygon_ex.txt) correspond au périmètre DX–DP du projet et à [l’archive du tournoi sur Pokumon](https://pokumon.com/2007-pokemon-world-championships/). Le lien source dans le JSON du deck est la référence d’origine de PTCG Legends. Les [décisions d’arbitrage](../rulings.fr.md) détaillent les choix du simulateur.

**Pokémon (22)**

| Qté | Carte | Particularités |
|---|---|---|
| 3 | Flygon ex (Legend Maker 87), Niveau 2, 150 PV | **Emerge Charge** permet, lorsque la carte est jouée depuis la main pour faire évoluer un Pokémon, d’attacher jusqu’à 2 cartes Énergie *depuis la défausse*. Le choix dépend des cartes Énergie qui s’y trouvent. **Reactive Blast** (L C, 40+) permet d’en défausser autant de React Energy que souhaité, avec +30 par carte. Dragon Claw (G L C C C, 100). Faiblesse Incolore ×2. |
| 2 | Vibrava δ (Holon Phantoms 54) | Knock Away ajoute 10 dégâts sur face. |
| 4 | Trapinch δ (Holon Phantoms 84) | Big Bite empêche le Pokémon Défenseur de battre en retraite au prochain tour de l’adversaire. |
| 2 | Nidoqueen δ (Dragon Frontiers 7), Niveau 2, 100 PV | **Invitation**, Poké-Power activable une fois par tour, permet de chercher puis de révéler un Pokémon de Base ou une carte Évolution. **Vengeance** (C C C, 30+) ajoute 10 dégâts par Pokémon de Base et par carte Évolution dans votre défausse, jusqu’à +60. |
| 2 | Nidoran ♀ δ (Dragon Frontiers 56) | Sur face, Tail Whip empêche le Pokémon Défenseur d’attaquer durant le prochain tour de l’adversaire. La liste évolue en Nidoqueen via Rare Candy et ne contient pas Nidorina. |
| 2 | Magcargo (Deoxys 20), Niveau 1 | **Smooth Over**, Poké-Power activable, permet de chercher n’importe quelle carte dans le deck et de la placer au-dessus. Le joueur connaît sa prochaine pioche, qui reste cachée à l’adversaire. Knock Over permet de défausser le Stade. |
| 2 | Slugma (Deoxys 74) | Collect permet de piocher une carte. |
| 4 | Holon's Castform (Holon Phantoms 44) | Déjà présent dans le moteur (Pokémon ou Énergie spéciale). |
| 1 | Holon's Magnemite (Delta Species 70) | Ce Pokémon peut être attaché comme Énergie spéciale Incolore, à la manière de Holon's Voltorb. Linear Attack inflige 10 dégâts à n’importe quel Pokémon. |

**Dresseurs (27)**

| Qté | Carte | Particularités |
|---|---|---|
| 3 | TV Reporter (Dragon Frontiers 82) | Piocher 3 cartes, puis en défausser 1. |
| 2 | Holon Mentor | Déjà présent dans le moteur. |
| 1 | Holon Scientist | Déjà présent dans le moteur. |
| 1 | Holon Adventurer | Déjà présent dans le moteur. |
| 1 | Holon Farmer (Delta Species 91) | Défausser 1 carte, reprendre 3 Énergies de base et 3 cartes parmi les Pokémon de Base et les Évolutions de la défausse, les placer au-dessus du deck et mélanger. Holon Transceiver peut trouver ce Supporter Holon. |
| 1 | Holon Researcher (Delta Species 95) | Défausser 1 carte et chercher une Énergie Métal, un Pokémon de Base δ ou une carte Évolution δ. C’est un Supporter Holon. |
| 4 | Holon Transceiver | Déjà présent dans le moteur. Il y a désormais cinq Supporters Holon au choix. |
| 4 | Rare Candy (Holon Phantoms 90) | Base → Niveau 1 ou Niveau 2. Il a été décidé que Rare Candy déclenche Emerge Charge de Flygon ex. |
| 3 | Windstorm | Déjà présent dans le moteur. Les Outils Pokémon n’existent pas encore dans le moteur et Windstorm ne défausse donc toujours que les Stades. |
| 2 | PlusPower (Diamond & Pearl 109) | **Dresseur attaché à un Pokémon**. Confère +10 à l’Actif avant Faiblesse et Résistance, puis est défaussé en fin de tour. PlusPower suit le Pokémon auquel il est attaché jusque sur le Banc s’il bat en retraite. |
| 2 | Warp Point (Diamond & Pearl 116) | Chaque joueur change d’Actif. **L’adversaire choisit** son nouvel Actif pendant notre tour. |
| 1 | Switch (Diamond & Pearl 119) | Échange le Pokémon Actif. |
| 2 | Giant Stump | Déjà présent dans le moteur. |

**Énergies (11)**

| Qté | Carte | Particularités |
|---|---|---|
| 4 | Boost Energy (Dragon Frontiers 87) | Réservée aux Pokémon Évolués, fournit C C C, empêche le Pokémon de battre en retraite et est défaussée à la fin du tour où elle a été attachée. Avec Emerge Charge, elle permet de payer Dragon Claw en un tour. |
| 3 | Rainbow Energy (Legend Maker 81) | Fournit tous les types, à raison d’un à la fois. Place 1 marqueur de dégâts quand elle est attachée depuis la main. |
| 3 | React Energy (Legend Maker 82) | Énergie Incolore qui alimente Reactive Blast. |
| 1 | Lightning Energy | Énergie de base. |

## Journal d’implémentation

### Deck et arbitrage · 20 décembre 2026

- La liste de 60 cartes contient 26 cartes distinctes, dont huit déjà dans le catalogue. L’API configurée a renvoyé HTTP 500. J’ai appelé `ptcg_rl.cardpool.add_deck` et `save` comme dans `scripts/add_deck_cards.py`, en fournissant les 18 entrées manquantes tirées des [fichiers JSON des extensions en amont](https://github.com/PokemonTCG/pokemon-tcg-data/tree/master/cards/en), avec leurs métadonnées. Aucun scan n’a été téléchargé.
- J’ai exécuté `python -m ptcg_rl.rl.vocab`. À relancer après avoir enregistré les Pokémon utilisés comme Énergie et les Dresseurs attachés.
- Le compendium EX et la page du tournoi ont renvoyé HTTP 403. J’ai vérifié des reproductions de l’époque et indiqué leurs sources dans le tableau d’arbitrage. L’exception sur le moment où Rare Candy peut s’appliquer et la récupération partielle par Holon Farmer comptent dans cette liste, qui ne contient qu’une seule Énergie de base.
- La liste initiale et les décisions d’arbitrage ont pris environ quatre minutes.

### Moteur et observations · 20 décembre 2026

- J’ai d’abord écrit les tests des extensions et lancé `python -m pytest -q tests/cards`. L’export d’origine se trouve dans `docs/decks/flygon_ex.txt`. Les tests de l’importateur partent du seul catalogue Absolutions pour que les 18 cartes manquantes exercent toujours le chemin de récupération.
- J’ai ajouté le raccourci d’évolution, normalisé les noms des Pokémon sources avec δ et séparé les Dresseurs attachés des Énergies. Emerge Charge et Holon Farmer identifient la défausse comme zone. Un nouveau test de Devo Flash conserve une action principale légale, car en l’absence d’autre choix le moteur finit automatiquement le tour et défausse Boost.
- Smooth Over a besoin à la fois de la vraie carte du dessus et d’une trace de ce que son propriétaire sait. Les recherches, mélanges et tirages actualisent cette trace. Un choix privé doit aussi rester caché dans l’événement du replay web, la sélection et la trace.
- J’ai lancé `python -m ptcg_rl.rl.vocab`, `python -m pytest -q tests/test_rl.py` et `node --check ptcg_rl/web/static/app.js`. J’ai ajouté la zone de la carte du dessus connue, les nombres de cartes attachées et trois indicateurs d’emplacement. Les lots antérieurs nécessitent un décalage d’un indice des pointeurs de Pokémon non nuls. Les anciens checkpoints ignorent les nouveaux indicateurs et la zone vide de la carte du dessus.
- J’ai vérifié les 200 anciennes empreintes de l’encodeur en inversant le remplissage par des zéros et le décalage des pointeurs. Les nouvelles empreintes de `tests/golden/replays.json` doivent être commitées séparément à la fin de la phase 4. Les coups et résultats enregistrés restent identiques.
- Environ cinq minutes pour les effets initiaux et l’encodeur, puis environ deux minutes pour les indicateurs de tour supplémentaires et les contrôles de compatibilité.

### Robustesse et navigateur · 20 décembre 2026

- J’ai lancé `python scripts/fuzz.py --games 300000 --workers 7 --matchup flygon_ex:flygon_ex --matchup flygon_ex:absolutions --matchup absolutions:flygon_ex`. Le script assigne chaque graine à une seule confrontation, soit 100 000 parties par confrontation. La première exécution a fini en 713 secondes sans erreur. Avec l’ordre final du deck, les 300 000 parties ont à nouveau réussi sans erreur en 1 058 secondes.
- Pour commencer un miroir local depuis le worktree Flygon, lancez `PYTHONPATH=. python scripts/play.py --deck flygon_ex --agent-deck flygon_ex --agent random --seed 62 --port 8040` dans l’environnement du projet. La graine 62 ouvre avec Trapinch δ, Rare Candy, Flygon ex, Boost et React. Le premier serveur local utilisait directement `Session.new` et `serve` pour éviter de précharger les images.
- J’ai vérifié les points d’accès locaux à l’état et à l’export. Sur dix sessions automatisées distinctes en alternant les places, chaque export a reproduit le même historique et le même vainqueur. La mise en place et les vérifications ont pris environ une minute. Les essais humains restent ouverts. Utilisez l’export sur une décision suspecte et ajoutez un test de régression pour chaque problème confirmé.

### Première version de l’heuristique · 20 décembre 2026

- J’ai ajouté `ptcg_rl/decks/flygon_ex.py` et les modèles par extension. Le planificateur essaie les pouvoirs activables une fois par emplacement, considère les deux voies d’évolution vers le Niveau 2 et utilise la défausse réelle pour Vengeance et les React attachées pour Reactive Blast. Les pouvoirs de recherche contribuent à la valeur future tant que le Pokémon qui les utilise a des chances de survivre.
- J’ai lancé `python -m pytest -q tests/cards tests/test_card_coverage.py tests/test_decks.py`. Le test ciblé de la combinaison gagne à partir d’un Trapinch qui vient d’être joué, avec Rare Candy, deux Énergies dans la défausse et Boost en main. Les tests entre decks exercent les deux côtés avec des observations publiques.
- J’ai lancé `python scripts/simulate.py --games 2 --workers 1 --agents greedy random --matchup flygon_ex:flygon_ex`. Une partie a été perdue par épuisement du deck. Une trace distincte avec un agent rapide a montré des dégâts de Rainbow qui s’accumulaient sur un Castform seul alors qu’un Pokémon de secours restait en main. J’ai augmenté la valeur d’un Pokémon de Base de secours, réduit l’incitation à accumuler les Énergies et pénalisé la pioche excessive. J’ai revérifié les graines d’ouverture.
- Environ dix minutes pour le premier profil et les modèles, simulations ciblées comprises. L’agent approxime les lancers de pièce et le choix adverse de Warp Point. Aucun correctif propre à une confrontation n’a été appliqué.

### Validation · 20 décembre 2026

- `OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python -m pytest -q --tb=short` a réussi les 254 tests en 369 secondes. La première exécution a chevauché le changement des indicateurs de tour et un worker a chargé une entrée de largeur différente de celle du processus parent. J’ai relancé la suite dans un nouveau processus. La régénération du vocabulaire, la syntaxe JavaScript, les contrôles d’import Python et de noms inutilisés, et `git diff --check` ont réussi.
- Un pilote a utilisé `ptcg_rl.arena.play_match(["greedy", "random"], 20, workers=3, chunk_size=1, matchup=pair)` sur les graines 0 à 19 en alternant les places. Greedy a gagné 20/20 avec Flygon contre Flygon (100 secondes), 20/20 avec Flygon contre Absolutions (190 secondes) et 20/20 avec Absolutions contre Flygon (75 secondes). Ces échantillons sont petits. Revérifiez l’objectif de 95 % sur un échantillon plus grand après les essais humains.
- Deux parties complètes greedy contre greedy, avec un contrôle d’invariants à chaque décision, se sont terminées sans décision non gérée. Chaque deck a gagné une fois. Après les essais humains, lancez `python scripts/simulate.py --games 2000 --workers 7 --agents greedy greedy --matchup flygon_ex:absolutions` pour la comparaison prévue.

### Revue du profil · 20 décembre 2026

- Le responsable du deck a fixé les scores de l’Actif de départ à 7 pour Slugma et 5 pour Trapinch δ. Leurs valeurs de base en main restent de 6 et 8. TV Reporter vaut 7 en main.
- J’ai remplacé les 20 points inconditionnels pour un Pokémon de secours par 2 points par Pokémon δ en jeu lorsque Holon's Castform est Actif. Seul le sommet de chaque pile compte. Le risque générique de n’avoir qu’un seul Pokémon en jeu s’applique toujours à tous les decks.
- Le responsable a choisi un bonus unique de 6 points pour une combinaison complète en main. Attribuez-le au Pokémon de Base si la main contient son évolution directe ou le Niveau 2 correspondant avec Rare Candy. L’implémentation alloue d’abord les évolutions directes et partage les Rare Candy disponibles entre les paires restantes, en donnant la priorité aux premières copies avant les doublons décotés. Le bonus existant d’une évolution dont le prédécesseur est déjà en jeu reste disponible. Cette allocation porte uniquement sur la valeur de la main. La prévision d’attaque continue à évaluer séparément les voies d’évolution envisageables.
- Nidoqueen et Magcargo conservent leurs valeurs de recherche provisoires de 10 et 8. Estimez le nombre de coups auxquels le Pokémon survivra par la partie entière de (PV restants moins un) divisé par les plus gros dégâts adverses projetés. Ajoutez une occasion d’utiliser le pouvoir, sauf si le Pokémon de soutien est Actif et que l’adversaire agit en premier. Par défaut, plafonnez à trois occasions et appliquez un facteur d’actualisation de 0.5 par tour. En l’absence de dégâts projetés, utilisez tout l’horizon. L’approximation estime les dégâts dirigés contre un soutien sur le Banc comme s’il était Actif.
- Selon la stratégie retenue par le responsable, un Jirachi ex Actif adverse annule toute valeur de recherche future, quelles que soient ses Énergies ou le nom du deck. Un pouvoir inutilisé et légal immédiatement compte toujours. En partie, seul un vrai Shield Beam désactive les pouvoirs. Le modèle de transition lève désormais ce blocage à la fin du tour affecté.

### Revue des essais de greedy

- Dans l’ancienne expérience sur la seule valeur de la main, les positions ont été rejouées indépendamment depuis l’historique d’origine. Au tour 3, Mentor défausse Switch (60 points de main) à la place de Vibrava δ (54). Au tour 7, il défausse un doublon de Boost Energy (72) à la place de Nidoqueen δ (64.5). Les deux recherches prennent Trapinch δ, Slugma et Nidoran ♀ δ. Ce sont des décisions locales dans les positions d’origine. Jouer un coup différent change la suite de la partie.
- Aux tours 9, 11 et 13, greedy fait évoluer un Trapinch δ du Banc en Vibrava δ avant l’attaque d’origine. Le responsable a demandé un réglage par défaut commun. Les exceptions pour la victoire immédiate, les dégâts et le raccourci vers le Niveau 1 relèvent de l’heuristique. Voir la [planification du tour](../heuristic.fr.md#35-scores-des-options-pour-le-clonage-comportemental).
- Aux tours 14 et 16, la victoire manquée venait du choix de Nidoran ♀ δ comme nouvel Actif. Dans les deux contrefactuels, l’agent promeut désormais Flygon ex, lui attache Boost Energy et prend deux Récompenses avec Dragon Claw pour 200 dégâts. Un test dédié à Nidoqueen δ couvre une victoire avec Vengeance après l’attachement de Boost Energy.
### Φ global et Emerge Charge

- Le responsable a choisi Φ après planification pour Mentor et Researcher dans tous les decks. Conservez la recherche exhaustive sur les choix légaux. Le terme de main conserve son poids de 0.1.
- Le responsable a choisi une compensation provisoire de 4 points et un bonus de 4 par Énergie récupérable. Comptez au maximum 1 Boost, 3 React et 2 Rainbow ou Lightning au total. Castform et Magnemite ne comptent jamais dans la défausse. Le bonus exige que l’attachement ait été utilisé ou qu’un remplacement soit légal dans la main connue. Voir les limites dans [l’évaluation du plateau](../heuristic.fr.md).
- En rejouant les décisions d’origine avec ce profil, au tour 3 la profondeur 1 défausse Switch et la profondeur 2 défausse Boost. Au tour 7 les deux défaussent Holon Researcher et gardent Nidoqueen. La première Boost se trouvait déjà dans la défausse, une deuxième n’apporte donc aucune valeur. Les deux promotions qui avaient manqué la victoire mènent toujours à Dragon Claw.
- Une position construite avec Nidoqueen et seulement Boost, Vibrava et Trapinch en main révèle un problème restant. Après Invitation, attaquer pour 30 consomme la dernière Boost et réduit les menaces futures estimées. Φ préfère encore passer, même sans le terme de défausse. Suivez ce cas lorsque vous comparerez les planificateurs et l’évaluation générale de la main et du plateau.
- Sur 21 décisions de défausse issues de deux miroirs Flygon à profondeur 2 à partir de la graine 2 × 10¹⁵, rejouées avec la compensation de 4 points dans les deux conditions, le bonus supplémentaire de 4 points a changé cinq décisions. Les cinq ont basculé vers la défausse d’une carte Énergie. Ce sont des choix appariés sur les mêmes positions. L’impact sur les résultats des parties n’a pas été estimé.
- [Comparez les clones](../rl-memo.fr.md#profondeur-de-planification-de-lenseignant) avant de choisir la profondeur de l’enseignant.
