# Mémo pour la phase d’apprentissage par renforcement

[English](rl-memo.md) / **Français**

Ce mémo s’adresse à la personne qui mettra en œuvre la phase 5 du [plan](../PLAN.fr.md), dont l’objectif est d’entraîner en autojeu un agent qui bat l’heuristique dans plus de 60 % des cas sur 10 000 parties. Il laisse ouverte la conception détaillée de cet agent et recense ce que les phases 1 à 4 fournissent déjà, l’usage de chaque brique et les pièges rencontrés. La [présentation du projet](index.fr.html) montre ces mêmes briques en action.

## 1. L’environnement

**La boucle de décision constitue toute l’interface.** `ptcg_rl/engine/game.py` contient le code correspondant.

```python
game = Game(seed=seed, keep_log=False)     # keep_log=False for speed
while not game.done:
    decision = game.pending                # Decision(player, kind, prompt, options)
    observation = observe(game, decision.player)
    game.step(index)                       # index into decision.options
game.winner, game.end_reason               # winner None on a draw
```

- **Les actions sont des indices d’options.** La taille de la liste d’options varie à chaque décision. Le moteur résout automatiquement celles qui n’ont qu’une option (`auto_resolve=True`), de sorte que l’agent ne reçoit que de vrais choix.
- **Chaque option est décrite** par `kind`, `label` (libellé lisible), `card` (la carte concernée) et `target` (`(owner, position)`, où 0 désigne l’Actif et i+1 le Pokémon i du Banc). Voir `ptcg_rl/engine/decisions.py`.
  - Types d’option → `play_basic`, `evolve`, `attach`, `play_trainer`, `use`, `retreat`, `attack`, `end_turn`, `card`, `target`, `count`, `skip`.
  - Types de décision → `main`, `setup_active`, `setup_bench`, `promote`, `use_power`, `search`, `choose_card`, `choose_target`, `discard`, `discard_bench`, `discard_energy`, `choose_count`.
- **Fins de partie** (`end_reason`). Les motifs `all prizes taken`, `no Pokémon left` et `deck out` désignent une victoire. La limite de tours (`turn limit`, `max_turns=200`) et une victoire simultanée donnent un match nul.

**L’observation masque les informations inaccessibles au joueur** et ajoute ce qu’un joueur attentif peut déduire. Voir `ptcg_rl/engine/observe.py` et la section 1 de la [note sur l’heuristique](heuristic.fr.md) pour les champs.

- `me.hand` contient toute la main. `opponent.known_hand` contient les cartes que l’adversaire a placées dans sa main à la vue du joueur.
- `unseen_cards` compte, pour chaque camp, les cartes que l’observateur ne peut pas localiser, sous la forme `{name: count}`. Ce décompte évite de révéler l’ordre du deck.
- `me.prize_cards` devient connu après une recherche dans le deck.
- Les indicateurs du dernier tour de chaque camp sont `energy_attached`, `supporter_played`, `stadium_played`, `retreated`, `powers_locked`.
- Pour chaque Pokémon, l’observation donne les dégâts, les Énergies, la pile d’évolution, l’état spécial, `protected`, `turn_played` et `turn_evolved`.
- `observation["decision"]` contient la question en attente, sans les données internes des options du moteur.

**Cartes.** `data/decks/absolutions.json` contient la liste de 60 cartes, dont 26 distinctes, commune aux deux joueurs. `data/cards.json` contient le texte des cartes. `card_db()` fournit leurs définitions avec les PV, le type, la Faiblesse, les attaques et leurs coûts, ainsi que les Poké-Powers et Poké-Bodies. Les noms identifient les cartes.

**Reproductibilité.**

- Une partie dépend uniquement de sa graine et des réponses.
- `game.history` énumère les réponses. `Game.clone()` rejoue la graine et l’historique.
- `clone()` connaît l’ordre réel du deck. Une recherche du point de vue du joueur exigerait de reconstruire une partie en échantillonnant les cartes cachées à partir de `unseen_cards`. Cette reconstruction reste à implémenter (section 5 de la [note sur l’heuristique](heuristic.fr.md)).

**Fiabilité et vitesse.**

- Les règles sont couvertes par des tests unitaires par carte (`tests/`), un fuzzer qui vérifie les invariants avant chaque décision (`scripts/fuzz.py`) et des [décisions d’arbitrage documentées](rulings.fr.md).
- Avec des réponses aléatoires et une observation à chaque décision, le débit est d’environ 250 parties par seconde et par cœur (`scripts/bench.py --mode training`). Le plan prévoit un portage en Rust si la collecte descend sous environ 200 parties par seconde et par cœur.

## 2. Adversaires et mesures de référence

Les **agents** implémentent `ptcg_rl/agents/base.py` avec `start_game(player, seed)`, puis `choose(observation) -> index`. Une politique entraînée exposée via un `Agent` s’intègre à tous les outils ci-dessous. Une fois inscrite dans `AGENTS`, elle est également jouable dans le navigateur (`scripts/play.py --agent <name>`). Les parties jouées contre l’heuristique dans le navigateur ont été la principale source d’améliorations.

| Spécification de l’agent | Description | Coût CPU sur une machine occupée |
|---|---|---|
| `random` | Distribution uniforme sur les options | Négligeable |
| `greedy` | Heuristique actuelle, avec son réglage par défaut (`plan_depth=1`) | Environ 3 s par partie pour un camp |
| `greedy:plan_depth=0` | Heuristique sans planification du tour, légèrement plus faible | Environ 0,6 s par partie pour un camp |
| `greedy_v2`, `greedy_v1` | Versions antérieures figées de l’heuristique, utilisées comme adversaires de référence | Comparable à greedy |

- **Niveau de l’heuristique.** Environ 86 % de victoires contre random, 91 % contre `greedy_v1` et 55 % contre `greedy_v2`.
- **Objectif.** « Battre l’heuristique dans plus de 60 % des cas » désigne vraisemblablement le `greedy` actuel avec ses réglages par défaut.
- **Réglages.** Le format est `greedy:name=value,...`. `ptcg_rl/heuristic/settings.py` énumère les paramètres et leurs valeurs par défaut. Un nom inconnu est rejeté. On obtient ainsi facilement des variantes, par exemple un adversaire plus faible en début d’entraînement ou un ensemble d’adversaires.

**Matchs.** Voir `ptcg_rl/arena.py`.

- `play_match([a, b], games, workers, first_seed)` joue les parties en parallèle et inverse les places une partie sur deux. `summarize` affiche le taux de victoire avec sa marge à 95 %, les Récompenses, les tours et les fins par épuisement du deck.
- Près de 50 %, la marge vaut environ ±2,2 points sur 2 000 parties et ±3,1 sur 1 000.
- `scripts/sweep_mirror.py` compare des variantes à un adversaire fixe sur les mêmes graines. Le protocole est décrit dans la [note sur l’heuristique](heuristic.fr.md), à la section « Un deuxième adversaire de référence ».

## 3. L’heuristique comme enseignant et source de caractéristiques

L’heuristique est composée de couches qui lisent uniquement l’observation. Chacune peut ainsi resservir à l’apprentissage. Voir « Pourquoi cette structure » dans la [note sur l’heuristique](heuristic.fr.md).

| Brique | Emplacement | Résultat |
|---|---|---|
| `evaluate(observation)` | `ptcg_rl/heuristic/evaluation.py` | `Evaluation(phi, components, values)` |
| `features(observation)` | `ptcg_rl/heuristic/evaluation.py` | Φ, ses composantes, leurs valeurs brutes et les informations sur les attaques de chaque camp |
| `GreedyAgent.option_scores(observation)` | `ptcg_rl/agents/greedy.py` | Un score par option |
| `position_from_observation` | `ptcg_rl/heuristic/position.py` | Modèle léger de la position, facile à copier, avec `content_key()` pour la mise en cache |
| Modèle de transition, planification et réponse | `ptcg_rl/heuristic/forward.py`, `planner.py`, `reply.py` | Appliquer une option, planifier la suite du tour et simuler la prochaine attaque adverse |

### Φ

- **Propriétés**
  - Φ est antisymétrique. Mon Φ est l’opposé de celui de l’adversaire.
  - Une partie terminée vaut ±100 (`PHI_GAME_OVER`).
  - Une position en cours reste typiquement à quelques unités de 0.
  - Une évaluation coûte environ 0,3 ms.
- **Usages prévus dans la note sur l’heuristique.** Façonner la récompense avec γ·Φ(s′) − Φ(s) et préentraîner une tête de valeur.
- **Prédiction du vainqueur.** L’ajustement décrit dans « Ajustement des poids » dans la [note sur l’heuristique](heuristic.fr.md) a été effectué au début de chaque tour d’autojeu de greedy. Après remise à l’échelle, Φ prédit le vainqueur avec une perte logarithmique de 0,644 et 66 % de bonnes prédictions. Les poids ajustés pour la prédiction jouent moins bien. La composante de la main prédit la victoire, mais chercher à grossir sa main pousse à piocher excessivement et à épuiser le deck. Φ donne une estimation de valeur raisonnable, avec du bruit.

### Scores des options

`option_scores` a été conçu pour resservir au clonage comportemental. L’échelle dépend du type de décision.

- **Les décisions traitées par le modèle de transition** (actions principales, cibles, recherches, pouvoirs) prennent comme score le meilleur Φ de fin de tour, plus 10⁻⁶ × Φ juste après l’option.
- **Des règles écrites à la main modifient certains scores.**
  - La règle « attacher avant de terminer le tour » place les options de fin de tour exactement 1 point sous le meilleur attachement.
  - Garder Absol ex et Jolteon ★ en main place l’option de les poser sur le Banc sous la fin de tour.
  - Choisir un nouvel Actif à retraite gratuite rapporte +100.
- **À la mise en place**, le score suit des règles propres à ces décisions.
- **`choose_count`** attribue le score −|n − target|.
- **Les décisions inconnues du modèle** reçoivent le score de la position inchangée. Elles sont comptées dans `agent.unhandled`.

Un softmax sur ces scores exige une température par type de décision, ou une cible fondée sur le rang.

### Données d’autojeu

`scripts/fit_weights.py` joue déjà des parties de greedy en autojeu et enregistre les composantes de Φ au début de chaque tour avec le résultat final. Ce script illustre une collecte fonctionnelle de positions étiquetées.

## 4. Pièges rencontrés

- **Aléa du hachage Python.** L’heuristique parcourt par endroits des ensembles de noms de cartes et le hachage des chaînes varie selon les processus. Deux processus peuvent donc départager différemment des égalités et produire des parties différentes avec la même graine. Fixer `PYTHONHASHSEED` pour reproduire exactement une partie. Chaque processus du pool reçoit sa propre graine de hachage.
- **Épuisement du deck.** Piocher paraît toujours avantageux à une fonction de valeur qui compte les cartes en main. La première version de l’heuristique perdait toutes ses parties en épuisant son deck (section « Agent greedy » de la [note sur l’heuristique](heuristic.fr.md)). Une politique apprise risque de suivre la même stratégie.
- **Mêmes graines pour toutes les variantes.** Une comparaison sur des graines différentes exige plusieurs fois plus de parties pour la même marge.
- **Coût de l’heuristique comme adversaire.** Le moteur joue une partie en quelques millisecondes et greedy en quelques secondes. L’adversaire limite donc le débit de collecte. Sans la planification, greedy est environ 5 fois plus rapide et perd peu en niveau.
- **Modèle de transition approximatif.** `attacks.py` ignore les effets autres que les dégâts (Paralysie, défausse d’Énergie et blocage des pouvoirs). Le moteur reste nécessaire pour une simulation complète.

## 5. Difficultés d’intégration possibles

La revue d’architecture du 05/12/2026 a relevé ces difficultés en vue des besoins futurs. Deux ont depuis été résolues (section 6).

- **Greedy identifie les décisions par le texte de la question** et analyse certains libellés. *Résolu pour les agents en apprentissage* grâce aux champs structurés de la vue de décision (section 6). Greedy continue de lire les textes d’origine.
- **La traduction d’une décision en ses conséquences** (`_outcomes`, `_main_action`, `_target`, `_power`, `_choose_card` dans `greedy.py`) réside dans l’agent. Elle pourrait passer dans `ptcg_rl/heuristic/` si un agent en apprentissage doit accéder aux conséquences estimées par l’heuristique indépendamment de sa politique.
- **Point d’extension par décision dans `arena.play_game`.** *Résolu.* `play_game(..., on_decision=hook)` appelle `hook(game, decision, observation, choice)` avant d’appliquer chaque réponse. `fit_weights.py` s’en sert.
- **Les données propres au deck** sont réparties entre plusieurs modules de l’heuristique (valeurs des cartes, pouvoirs, cartes Dresseur de recherche). Certaines constantes de règles sont dispersées entre le moteur et l’heuristique. Cela concerne surtout les autres decks et les règles d’autres années.

## 6. État de la phase 5 — environnement, encodeur et réseau

**Décisions structurées.** `Decision` possède deux nouveaux champs, copiés dans la vue de décision de `observe`.

- `source` désigne l’effet de carte qui pose la question (carte Dresseur, attaque ou Poké-Power). Il vaut None pour les questions du jeu lui-même, comme l’action principale, la mise en place, le choix du nouvel Actif, la pioche après un mulligan et le paiement du coût de retraite.
- `subject` désigne le Pokémon concerné, `(owner, position)`, lorsque les options ne le précisent pas. Par exemple, le Pokémon dont Cursed Eyes retire les marqueurs ou celui qui perd une carte Énergie. Avant l’ajout de ce champ, l’observation seule ne permettait pas de répondre à la deuxième question de Cursed Eyes. Greedy mémorise lui-même la première réponse.

Les options ont gagné `attack` (le nom de l’attaque, tandis que `card` désigne la carte qui la porte), `count` (pour les options de type `count`) et `zone` (`deck` ou `discard` pour Holon Transceiver). Les questions et les libellés ont été conservés. Greedy joue les mêmes parties, comme le confirme la comparaison des historiques sur 8 graines avec `PYTHONHASHSEED=0`.

**`ptcg_rl/rl/`**, avec le groupe de dépendances `rl` (numpy, torch), installé par défaut avec `uv sync`.

| Module | Rôle |
|---|---|
| `vocab.py` | Indices des cartes, des attaques, des sources d’effet, des types de décision et d’option et des zones. Les vocabulaires de cartes sont dans `data/vocab.json` et ne grandissent que par ajout en fin de liste (section 11). Un nom inconnu déclenche une erreur. |
| `encode.py` | `encode(observation) -> Encoded` produit un jeton par Pokémon en jeu, 11 jetons de zone (décomptes de cartes en main, dans la défausse, parmi les cartes non localisées, les Récompenses connues, la zone Supporter et la zone de résolution, par camp), des valeurs globales, la décision et les options avec un pointeur vers le jeton de leur cible. `collate` complète les dimensions d’un lot. Environ 26 µs par observation. |
| `network.py` | `PolicyValueNet` applique un transformeur à [résumé, zones, Pokémon], puis un MLP note chaque option à partir du résumé (−∞ pour les options illégales). Une tête de valeur produit une sortie dans [−1, 1]. Par défaut, largeur 128, 3 couches et 0,7 M de paramètres. |
| `env.py` | `GameBatch` exécute plusieurs parties simultanément. Chaque place appartient à un `Learner` (réponses groupées par le réseau) ou à une spécification d’agent (réponses calculées dans l’environnement). Il enregistre les étapes des agents en apprentissage et renvoie les parties terminées sous forme d’instances d’`Episode` avec `outcome(player)`. |
| `policy.py` | `act` / `act_on_requests` (échantillonnage ou argmax, avec log-probabilité et valeur) et `PolicyAgent`. L’agent est aussi inscrit sous le format `policy:checkpoint=path[,sample=1][,temperature=…]`, qui permet de jouer avec un point de contrôle dans `simulate.py`, dans l’arène et dans `play.py`. |

**Pourquoi un jeton par zone.** Un jeton par carte pour la main, la défausse et les cartes non localisées portait certaines positions à 90 jetons. La première version (2 M de paramètres) prenait 160 ms pour un lot de 256 sur CPU. Les jetons par zone ramènent la séquence à environ 25 jetons. Avec 0,7 M de paramètres, le lot prend 21 ms (8 ms sur MPS).

**Débit** (`scripts/bench_rl.py`, réseau non entraîné, autojeu, un processus sur le M5).

- CPU, 128 parties simultanées → environ 6 700 décisions de l’agent en apprentissage par seconde (38 parties par seconde), le réseau occupant environ la moitié du temps.
- MPS est plus lent à cette taille, avec 3 900 décisions par seconde à 128 parties et 5 800 à 256. Les transferts et les coûts fixes par appel dépassent le temps de calcul.
- Cette mesure a motivé la première version avec inférence locale sur CPU. La section 13 décrit le mode CUDA actuel.
- 10⁸ décisions représentent environ 4 heures sur un processus, hors mise à jour et sans adversaire greedy, dont le coût se compte en secondes par partie.

**Suite.** Mettre en place l’entraînement PPO (section 8), puis l’initialisation à partir de greedy (section 9).

Le [tutoriel PPO](ppo.fr.html) présente PPO depuis les bases, avec le plan d’implémentation dans ce dépôt et une comparaison avec Deep Monte Carlo et AlphaZero.

**Machine d’entraînement.** Deux machines sont disponibles, l’une sous Ubuntu avec une RTX 3070 et un Intel Core i7, l’autre sous Windows avec une RTX 3060 et un Ryzen 7 6000. Ubuntu a été retenu (section 8). Sous Linux, les distributions binaires PyTorch de PyPI incluent CUDA, donc `uv sync` installe une version GPU sans modifier `pyproject.toml`. La 3070 est aussi la carte la plus rapide. Le code tourne également sous Windows, car les processus de travail sont toujours lancés avec « spawn » et les scripts comportent la garde `if __name__ == "__main__":`.

## 7. Pistes à reprendre quand l’entraînement donne de bons résultats

Idées relevées initialement le 05/12/2026.

- **Détection de tactiques.** Jouer quelques milliers de parties en autojeu et enregistrer les décisions où l’option préférée de l’agent diffère de celle de greedy et où la valeur de l’agent est ensuite nettement plus élevée. Les regrouper par carte et type de décision, avec des parties rejouables dans le navigateur.
- **Évaluation de vos coups par l’agent dans le navigateur.** Après chaque décision, afficher la probabilité que l’agent attribuait à votre option et celle qu’il préférait. Signaler les désaccords marqués, quand votre option est sous quelques pourcents et que son option préférée se situe bien au-dessus. Afficher sa valeur avant et après.
- **Affichage des coups adverses dans le navigateur.** Quand l’adversaire agit, afficher pendant environ 2 secondes la carte utilisée et son effet. Pour un effet entre deux Pokémon, les afficher avec une flèche. Pour Cursed Eyes, indiquer l’origine et la destination des marqueurs et la quantité de dégâts déplacée. Appliquer le même principe aux dégâts infligés par une attaque à chaque cible, aux attachements d’Énergie, aux évolutions et aux retraites. Le moteur doit fournir des événements structurés avec l’auteur, l’action, l’origine, la destination et la quantité.
- **Évaluation en parties appariées.** Jouer deux fois chaque graine en inversant les places pour que les deux agents reçoivent les mêmes mains et Récompenses de départ. Aujourd’hui, `play_match` inverse les places sur des graines successives, ce qui donne des distributions différentes et élargit les marges par l’effet du hasard.
- **Valeur qui voit les cartes cachées (critique asymétrique).** La valeur sert uniquement pendant l’entraînement et peut donc lire les deux decks, les Récompenses et la main adverse. Elle évalue alors les décisions avec moins de bruit lié au hasard. À essayer si ce bruit ralentit l’apprentissage.
- **Caractéristiques calculées pour les options et les Pokémon.** Implémentées (section 13).
- **Caractéristiques imprimées sur les cartes.** Facultatives. La section 14 détaille les entrées et la comparaison.

## 8. L’entraîneur PPO et la durée estimée de l’entraînement

**Fonctionnement.** `scripts/train_ppo.py` exécute la boucle décrite à la section 8 du [tutoriel PPO](ppo.fr.html).

- `rollout.py` calcule le GAE pour la trajectoire de chaque joueur et stocke les étapes complétées en int16 et float16.
- `ppo.py` effectue la mise à jour avec la perte PPO écrêtée sur les options légales, la perte de valeur, le bonus d’entropie et un arrêt anticipé lorsque la divergence KL par rapport à la politique de collecte dépasse 0,05.
- `workers.py` collecte les données dans les processus de travail et tire un adversaire par partie dans un `OpponentMix` (autojeu, instantané passé ou spécification d’agent). Il joue aussi les parties d’évaluation.
- `train.py` exécute la boucle et écrit `metrics.jsonl`, `evaluations.jsonl`, les courbes TensorBoard (`board.py`, commande `uv run tensorboard --logdir runs`) et les points de contrôle. Un point de contrôle sert aussi d’agent via `policy:checkpoint=runs/<name>/latest.pt`.

**Choix d’implémentation.**

- **Parties en cours.** Les processus conservent leurs parties en cours d’une mise à jour à l’autre, pour les jouer jusqu’au bout. Chaque étape conserve la log-probabilité de la politique qui l’a jouée. Les données vieillissent en conséquence. Avec `workers × games_in_flight` parties en cours, une partie s’étend sur environ `workers × games_in_flight × 90 / decisions_per_iteration` mises à jour. Les réglages par défaut (8 × 64 parties, 65 536 décisions) donnent environ 0,7. Le journal l’affiche sous « lag ».
- **Greedy coûte cher comme adversaire d’entraînement.** Sur le M5 avec 8 processus, l’autojeu pur collecte environ 22 000 décisions par seconde. Avec greedy (`plan_depth=0`) dans 5 % des parties, le débit descend à 12 600, puis à 6 100 à 15 %. Le réglage par défaut est 5 %. L’évaluation suit de toute façon les progrès contre greedy.
- **Évaluation.** L’agent joue son option la plus probable, comme contre un humain, sur les graines fixes issues de `eval_seed`. Par défaut, 400 parties contre `greedy:plan_depth=0` sont jouées toutes les 50 itérations, avec un point de contrôle toutes les 20. Un `greedy` à pleine puissance coûte environ 3 s par partie pour son camp, d’où une évaluation occasionnelle avec `--eval-opponent greedy`.

**Exécution sur la machine Ubuntu.** Le [guide d’entraînement sous Ubuntu](training-on-ubuntu.fr.md) détaille les étapes depuis l’installation du pilote jusqu’à la partie contre l’agent obtenu.

**Estimation approximative de la durée.** Les estimations combinent des mesures sur le M5 et des rapports de performance matériels publiés. Le test rapide de l’étape 6 du guide donne les durées réelles de `collect` et `update` par itération sous Ubuntu.

| | M5 (mesuré) | Ubuntu, i7 + RTX 3070 (estimé) |
|---|---|---|
| Collecte, 8 processus, 5 % de greedy | 12 600 décisions/s | 8 000 à 15 000 décisions/s, selon la génération du i7 |
| Mise à jour (propagation avant + rétropropagation), par échantillon | 8 000 échantillons/s sur MPS | 40 000 à 80 000 échantillons/s |
| Une itération de 65 536 décisions, 4 époques | 5 s + 33 s | 4 à 8 s + 3 à 7 s |
| Débit d’entraînement | Environ 1 700 décisions/s | 4 000 à 9 000 décisions/s, soit 15 à 30 millions de décisions ou 100 000 à 200 000 parties par heure |

Le nombre de décisions nécessaires reste la principale inconnue. Les évaluations devront confronter les hypothèses suivantes.

- **Dans la première heure**, l’agent cesse de perdre par épuisement du deck et bat facilement random.
- **Vers 10⁸ décisions, entre 3 et 7 heures**, il devient pertinent de le comparer à `greedy:plan_depth=0`.
- **À 10⁹ décisions, entre 1,5 et 3 jours**, on atteint l’ordre de grandeur que prévoit le plan pour battre l’heuristique. Le résultat reste incertain. Si les progrès contre greedy plafonnent, les prochains leviers sont une meilleure initialisation (section 9) et un réseau plus grand.

**Premier test d’apprentissage sur le M5 (05/12/2026).** 40 itérations de 16 384 décisions, 6 processus × 96 parties, mise à jour sur MPS. Les adversaires étaient répartis en 70 % d’autojeu, 10 % d’instantanés et 20 % de random. La collecte de 690 000 décisions a pris 8 minutes.

- **La boucle apprend.** La valeur, d’abord peu informative, est devenue prédictive. Sa variance expliquée est passée de 0,07 à l’itération 5 à 0,80 à l’itération 30. L’entropie a lentement baissé (1,52 → 1,24). La KL est restée autour de 0,007 et la fraction écrêtée autour de 0,1, deux valeurs satisfaisantes. En entraînement, le taux de victoire contre random est passé d’environ 50 % à près de 100 %.
- **L’agent a trouvé un raccourci.** 90 à 99 % de ses parties finissent toujours par épuisement du deck. En jouant son option la plus probable, il bat random dans 78 à 98 % des cas et greedy (`plan_depth=0`) 0 fois sur 120 à chaque évaluation. Il a appris à gagner la course à la dernière carte. C’était prévisible car les parties entre joueurs quasi aléatoires ne se terminent jamais aux Récompenses, donc la récompense ne renseigne jamais sur la valeur d’une attaque.
- **Âge des données.** 96 parties par processus pour 16 384 décisions par itération donnaient un décalage d’environ 2,6 mises à jour. Le réglage par défaut est donc passé à 64 parties par processus pour 65 536 décisions.
- **Conséquence pour les longs entraînements.** Partir de l’initialisation de la section 9 pour obtenir dès la première itération des parties qui se terminent aux Récompenses. Jouer plus souvent contre greedy ou ajouter temporairement un bonus par Récompense prise (phase 5 de [PLAN.fr.md](../PLAN.fr.md)) constituent les autres leviers. Un long entraînement depuis des poids aléatoires demanderait probablement beaucoup de parties avant que l’agent découvre seul l’intérêt d’attaquer.

Deux accélérations restent à implémenter. Collecter le lot suivant pendant la mise à jour GPU pourrait presque doubler la vitesse des itérations. Un modèle plus grand utiliserait aussi mieux le GPU.

## 9. Initialisation par clonage de greedy, puis PPO avec ancrage

**Motivation.** Le premier test d’apprentissage (section 8) partait de poids aléatoires et a découvert le raccourci de l’épuisement du deck. Des joueurs quasi aléatoires ne prennent jamais six Récompenses, donc la récompense ne leur montre jamais l’intérêt d’attaquer. Avec un réseau qui joue déjà comme greedy, certaines parties se terminent aux Récompenses dès la première itération. Un schéma l’illustre à la section 9 du tutoriel PPO, [« Le démarrage par imitation en pratique »](ppo.fr.html#warm).

**Implémentation** (`ptcg_rl/rl/clone.py`, `scripts/clone.py`).

- `record` fait jouer l’enseignant contre lui-même et conserve chaque décision, sa réponse et le résultat du joueur, actualisé par γ pour chaque décision ultérieure comme dans les cibles de PPO. Les fichiers de 100 parties sont écrits dans `runs/<data>/shard_XXXXX.npz`. Un enregistrement interrompu reprend en conservant ceux déjà écrits. Les graines de l’enseignant commencent à 2 × 10¹⁵, loin des graines d’entraînement et d’évaluation.
- `fit` optimise l’entropie croisée sur les réponses de l’enseignant et la perte de valeur, avec Adam et un taux d’apprentissage selon une courbe cosinus. Une partie sur 20 est mise de côté pour mesurer l’accord sur des parties inédites pour le réseau. Des parties d’évaluation contre `greedy:plan_depth=0` terminent l’entraînement.
- `scripts/train_ppo.py --init runs/clone/latest.pt` initialise PPO avec le clone (les dimensions de son réseau remplacent `--width` et `--layers`) et ajoute `anchor_weight × KL(clone ‖ current)` à la perte. Le poids part de 0,5 (`--anchor`) et décroît linéairement jusqu’à 0 sur 200 itérations (`--anchor-iterations`). Après cela, la propagation avant de l’ancre est omise. `--resume` retrouve l’ancre dans le point de contrôle.

### Profondeur de planification de l’enseignant

**Expérience à mener avant de passer à l’échelle.** Comparer les enseignants `greedy:plan_depth=1` (par défaut) et `greedy:plan_depth=2`. Inclure la profondeur 0 comme témoin de vitesse. À profondeur 2, l’enseignant peut prévoir de poser un Pokémon de base puis de jouer Rare Candy après une recherche. Mesurer si ces actions supplémentaires améliorent suffisamment le clone pour justifier le coût d’enregistrement.

Le planificateur s’exécute pendant `record`. La cible de la politique est l’indice de l’action choisie. Le clone apprend par entropie croisée et joue directement avec son réseau en inférence. L’adversaire d’évaluation de `fit` se choisit indépendamment de l’enseignant. Un adversaire à profondeur 0 ne fixe donc pas la profondeur de l’enseignant.

Pour un essai reproductible, enregistrer les mêmes graines dans des dossiers distincts. Les 100 parties ci-dessous servent à vérifier le déroulement du processus. Choisir la taille de l’échantillon comparatif selon la précision visée.

```bash
for depth in 0 1 2
do
  uv run python scripts/clone.py record --matchup flygon_ex:flygon_ex \
    --teacher "greedy:plan_depth=$depth" --games 100 --shard-games 10 \
    --data "runs/flygon-d$depth-games"
  uv run python scripts/clone.py fit --data "runs/flygon-d$depth-games" \
    --run "runs/flygon-d$depth-clone" --eval-opponent greedy:plan_depth=1
done
```

- Fixer les decks opposés, l’initialisation du modèle, le budget d’optimisation et les graines d’évaluation. Répéter en miroir Absolutions et sur des matchups entre decks différents. Noter les décisions par seconde, les étapes d’entraînement et le coût de calcul total. À nombre de parties égal, le nombre de décisions peut varier.
- Comparer les enseignants sur les mêmes observations réservées pour distinguer l’effet sur le choix d’action de l’effet sur la trajectoire. Examiner les défausses, les recherches, les séquences d’évolution et les attaques rendues possibles par un seul attachement. Comparer l’accord des clones sur un ensemble de référence commun et avec leur propre enseignant.
- Évaluer les clones face aux mêmes adversaires sur des graines appariées, avec les places inversées. Rapporter les écarts de taux de victoire et leur incertitude. Enregistrer la spécification de l’enseignant sélectionné avec l’entraînement. Utiliser de nouveaux dossiers après toute modification de l’heuristique, même à spécification égale.

**Vérification du processus.** Deux parties en miroir Flygon, à partir de la graine 2 × 10¹⁵, ont produit 303 décisions à profondeur 2. Le rejeu de ces positions a retrouvé les 303 actions enregistrées. La profondeur 1 a donné 23 choix différents. Une époque sur CPU avec un réseau de largeur 32 et une couche a vérifié le parcours d’entraînement. La comparaison du niveau de jeu reste à faire.

### Mesures antérieures de clonage

**Coûts historiques.** Ces chiffres précèdent la recherche exhaustive avec Φ de fin de tour planifié. Remesurer le débit avant de prévoir un enregistrement.

- Enseignant sur le M5 → environ 5 s par partie pour les deux camps avec `greedy` complet, et 0,9 s avec `greedy:plan_depth=0`. Une partie fournit environ 110 décisions.
- Mémoire → environ 2 Ko par décision une fois les dimensions complétées. 10 000 parties (1,1 M de décisions) demandent donc environ 2,5 Go pendant le clonage.

**Mesure sur le M5 (05/12/2026) avec l’enseignant plus rapide `greedy:plan_depth=0`.**

| Étape | Réglages | Durée | Résultat |
|---|---|---|---|
| Enregistrement | 4 000 parties, 9 processus | 12,5 min | 425 365 décisions, 808 Mo sur disque |
| Clonage | 8 époques, lots de 1 024, MPS | 7 min | 69,2 % d’accord sur les parties réservées (59,8 % après une époque), variance expliquée de la valeur de 0,25 |
| PPO à partir du clone | 30 itérations de 16 384 décisions, 8 processus × 32 parties, MPS | 10 min | Épuisement du deck dans 0 à 2 % des parties, contre 90 à 99 % depuis des poids aléatoires. Parties de 17 à 20 tours |

Taux de victoire contre `greedy:plan_depth=0`, en jouant l’option la plus probable, sur les mêmes 400 distributions.

- **Depuis des poids aléatoires (section 8)** → 0 %.
- **Clone** → 39,0 % ± 4,8 %.
- **Après 30 itérations PPO** → 43,0 % ± 4,9 % (42,0 % à l’itération 10, 43,2 % à l’itération 20). PPO a maintenu le niveau du clone et a peut-être ajouté quelques points. 30 itérations courtes ne suffisent pas pour trancher.

**Interprétation des mesures.**

- **Accord par type de décision** (époque 4). Les actions principales représentent 60 % des décisions et sont les plus difficiles, avec 60 % d’accord. Greedy les choisit en anticipant jusqu’à la fin du tour. Une seule propagation avant doit reproduire ce choix. Les pouvoirs, les cibles et le choix d’un nouvel Actif atteignent 75 à 86 %, et la mise en place atteint 97 à 98 %. Le moteur énumère chaque option distincte une seule fois, ce qui exclut les doublons comme cause de désaccord.
- **Davantage de données aideraient.** L’accord sur les parties réservées continuait de monter et restait proche de l’accord d’entraînement (69,2 % contre 72,7 %), ce qui suggère que le réseau ne mémorise pas encore.
- **PPO reste stable depuis le clone.** Entropie de 0,72 à 0,77 (la moitié de l’entraînement depuis des poids aléatoires), KL autour de 0,014, fraction écrêtée de 0,14 et variance expliquée de la valeur de 0,6 à 0,7 dès la première itération. La KL par rapport à l’ancre est lentement passée de 0,014 à 0,038, avec un poids compris entre 0,43 et 0,5.

**Pour l’entraînement sur Ubuntu.** Enregistrer 10 000 parties avec `greedy` complet, l’enseignant le plus fort et celui qui reflète le jeu du propriétaire du dépôt. À environ 5 s × 10 000 / 8 processus, cela représente près de 2 heures sur le i7. Entraîner ensuite le clone, puis lancer un long entraînement PPO depuis celui-ci, avec des évaluations contre `greedy:plan_depth=0` et parfois contre `greedy`.

**Anomalies corrigées.**

- **NaN dans le dernier mini-lot.** La mise à jour PPO découpait chaque époque en mini-lots de 4 096 et un reste. Avec une seule étape restante, la normalisation des avantages utilisait un écart-type indéfini, produisait des NaN et corrompait les poids. `np.array_split` produit désormais des mini-lots de tailles équilibrées.
- **`--resume` avec des instantanés sur GPU.** Le point de contrôle était chargé sur GPU. Les instantanés arrivaient donc sous forme de tenseurs GPU dans les processus CPU, ce qui échouait. Le point de contrôle est désormais chargé sur CPU. Le réseau et l’optimiseur déplacent chacun leur état.
- **Mémoire saturée sur MPS après 21 itérations.** Le cache des différentes formes de mini-lots atteignait 8 Go. Il est désormais vidé après chaque mise à jour MPS. L’allocateur de CUDA réutilise mieux les blocs. Surveiller tout de même `nvidia-smi` la première heure.

## 10. Accélérations avant l’entraînement sur Ubuntu (06/12/2026)

Le profil de la boucle sur M5 (processus CPU, mise à jour MPS) suggère que collecte et mise à jour prendraient à peu près autant de temps sur la 3070 en s’exécutant l’une après l’autre.

- **Collecte.** Pour 5 % des parties, le calcul de greedy occupe 46 % du temps d’un processus. La propagation avant du réseau occupe 33 % et l’encodage 10 %. Les échanges interprocessus sont négligeables.
- **Mise à jour.** Environ 480 ms par mini-lot de 4 096, dont 90 % dans l’encodeur. La construction des mini-lots et leur copie vers le GPU représentent environ 1 %.

| Changement | Mesure sur le M5 | Effet sur l’entraînement |
|---|---|---|
| Les processus partagent un objectif total de décisions (`CollectTask.shared`) | Collecte de 8,3 s → 6,2 s par itération (−25 %), les processus rapides compensant les plus lents | Le rythme d’exécution détermine combien joue chaque processus. `--reproducible` rétablit les quotas fixes |
| Calcul des probabilités de l’ancre une fois par mise à jour, sur tout le lot | Surcoût de l’ancre de 35 % → 9 % de la mise à jour | Le clone reste figé |
| Autocast fp16 et GradScaler pour la mise à jour sur GPU (`PPOConfig.amp`, `--no-amp`) | 1,3 fois plus rapide sur MPS (512 → 400 ms par mini-lot). Un gain supérieur est attendu sur les Tensor Cores et la mémoire d’activation est divisée par deux | KL et norme du gradient égales à 4 chiffres près. Les pertes restent en fp32 |
| Évaluation toutes les 50 itérations au lieu de 20, sauvegarde toujours toutes les 20 | Part de l’évaluation dans le temps total de 10 à 25 % → 4 à 10 % | Aucun |

**Échantillonnage reproductible dans les processus de travail.** Chaque processus lancé par spawn attribuait une graine aléatoire au générateur global de torch, qui était utilisé pour échantillonner les coups. Les mêmes `--seed` donnaient donc des parties différentes. Chaque processus a désormais son propre générateur, initialisé à partir de la graine de l’entraînement et de l’indice du processus.

Les mesures ont conduit à écarter `torch.compile` pour l’inférence dans les processus (9 % plus rapide, 11 s de compilation par processus), la mémoire épinglée (environ 1 ms par mini-lot), davantage de parties en cours (le coût de la propagation avant par décision plafonne dès 16 parties) et bf16 sur CPU (8 fois plus lent).

À reprendre si l’entraînement est trop lent.

- Faire chevaucher collecte et mise à jour. On économise la durée de la phase la plus courte, soit 35 à 40 %, et les parties utilisent un réseau avec une mise à jour de retard supplémentaire.
- Réduire le coût de l’heuristique greedy.
- Réduire les instantanés par processus. La répartition des lots d’inférence par adversaire représente 10 à 13 % de la collecte.
- Accélérer l’encodeur. Au plus 9 %.

## 11. Points de contrôle compatibles avec un catalogue de cartes élargi (06/12/2026)

**Avant**, chaque vocabulaire était construit à partir de la liste du deck, triée par nom. Ajouter une carte rompait la compatibilité des points de contrôle de deux manières. Les tables de plongement et deux couches linéaires changeaient de taille (`load_state_dict` échouait), et l’indice des cartes suivantes par ordre alphabétique se décalait d’un cran. Même à taille égale, une carte aurait donc reçu la ligne d’une autre.

**Implémentation actuelle.**

- `data/vocab.json` énumère dans un ordre fixe les noms des cartes, des attaques, des sources d’effet et des cartes attachables comme Énergie. Les nouveaux noms s’ajoutent uniquement en fin de liste. `uv run python -m ptcg_rl.rl.vocab` ajoute ceux requis par `data/cards.json`. L’import de l’encodeur échoue si un nom manque.
- Les deux couches dont les entrées étaient indexées par carte sont devenues des tables avec une ligne par nom. `zone_counts = Linear(C + 1)` est devenue `zone_card` (une ligne par carte, pondérée par son décompte) et `zone_total` (la taille de la zone). Les décomptes des Énergies attachées sont passés de `token_floats` à `energy`, avec une ligne par carte Énergie. La somme pondérée des lignes donne le même calcul qu’une couche linéaire sur les décomptes. Le changement porte sur le stockage.
- Un point de contrôle enregistre ses vocabulaires (`"vocab"`). `PolicyValueNet.from_checkpoint` déplace chaque ligne à l’indice de son nom dans les vocabulaires actuels (`adapt_state`) et initialise de nouvelles lignes pour les noms inconnus. Le catalogue détermine environ 22 700 des 711 000 paramètres. Le transformeur et les têtes en sont indépendants.
- Les anciens points de contrôle (sans `"vocab"`) se chargent toujours. Leurs vocabulaires correspondent aux premiers noms des vocabulaires actuels. `_upgrade_layers` convertit les deux anciennes couches linéaires en tables. Les fichiers de parties de l’enseignant enregistrés avec moins de cartes reçoivent des zéros pour les nouvelles (`encode.upgrade_arrays`). Les fichiers qui précèdent les caractéristiques calculées (section 13) ne peuvent pas être complétés et doivent être enregistrés à nouveau.
- Reprendre un entraînement depuis un point de contrôle ancien ou muni d’autres vocabulaires convertit les poids et les instantanés, puis réinitialise les moments d’Adam. Leur stockage dépend de l’ordre et de la forme des paramètres, qui ont changé.

**Vérifications.** Sur 1 156 observations issues de 6 parties aléatoires, les points de contrôle convertis de `runs/clone0`, `runs/warm-check` et `runs/mac-check` donnent les mêmes logits et valeurs qu’avant (écart maximal de 1e-5, mêmes choix). Sur 3 fichiers d’anciennes parties de l’enseignant, le clone converti est d’accord avec greedy dans 72,2 % des cas, soit un niveau comparable à celui de sa dernière époque d’entraînement (72,7 %).

**Transfert lors de l’ajout de cartes.** Les poids se chargent et les nouvelles cartes partent de lignes fraîchement initialisées. Le réseau doit apprendre ces cartes en jouant, car il connaît une carte par sa ligne de paramètres et ignore son texte imprimé. Il a aussi joué uniquement le match miroir. Ses connaissances générales (Récompenses, tempo, Énergies en jeu) devraient aider. Un nouveau clone entraîné avec greedy sur le catalogue élargi reste nécessaire. Les caractéristiques imprimées de la section 7 permettraient d’initialiser les nouvelles cartes avec un vecteur porteur d’information.

## 12. Modèles partagés (09/12/2026)

Les réseaux entraînés sont partagés sur le Hugging Face Hub. `data/models.json` les recense avec les matchups joués par chacun (`deck` contre `against`). Voir le [guide de publication des modèles](publishing-models.fr.md). La liste réside dans le dépôt car un réseau ne se charge qu’avec le code d’entraînement correspondant. Par exemple, `runs/clone-feat` et `runs/clone-nofeat`, entraînés dans une branche qui propose le réglage `computed_features`, ne se chargent pas sur `main`. Les fichiers partagés sont des safetensors épinglés par commit et sha256, ce qui permet d’intégrer un modèle tiers sans exécuter son code. Un modèle partagé joue avec la spécification `policy:model=<id>`. Pour le matchup choisi, le navigateur propose les agents intégrés et les modèles capables de jouer le camp concerné.

## 12b. Inférence GPU pour les processus de collecte (13/12/2026)

**Motivation.** Le profil d’un processus en autojeu pur sur le M5 attribue 46 % du temps à la propagation avant du réseau, 27 % à l’encodage, 13 % au moteur, 8 % à `observe` et 3 % à la constitution du lot. Le moteur seul prend 6 à 8 µs par décision. Un portage en Rust ou en C++ rapporterait donc quelques pourcents au maximum tant que le réseau tourne sur les CPU des processus de collecte. Le déplacer vers le GPU est prioritaire. L’accélération du moteur et de l’encodeur vient ensuite.

**Implémentation** (`ptcg_rl/rl/workers.py`, `scripts/train_ppo.py --gpu-inference`, `scripts/bench_collect.py`).

- Le processus principal, inactif pendant la collecte, héberge les réseaux (politique courante et instantanés) sur le dispositif de la mise à jour. Chaque processus de collecte envoie son lot. Le processus principal fusionne les lots dans une propagation avant par réseau (`encode.merge`) et renvoie les log-probabilités et les valeurs. Chaque processus échantillonne avec son propre générateur initialisé par graine, comme auparavant.
- Chaque processus répartit ses parties en deux moitiés. L’une attend la réponse du GPU pendant que le processus joue les coups de l’autre.
- Les réponses passent par un thread d’envoi par processus de collecte. L’envoi depuis le thread principal d’une réponse plus grande que le tampon du canal bloquait les deux côtés si le processus envoyait en même temps sa requête suivante. Le problème a été observé avec 128 parties par processus sous macOS.
- Greedy reste sur CPU. Avec CUDA et au moins un processus de collecte, le serveur est actif par défaut. Utilisez `--no-gpu-inference` pour garder l’inférence sur CPU. Avec MPS, utilisez `--device mps --gpu-inference` pour activer le serveur.

**Mesures sur le M5** (8 processus, `scripts/bench_collect.py`, décisions par seconde sur 3 itérations de 131 072).

| Réseau | Adversaires | CPU de chaque processus, 64 parties | Inférence sur MPS, 128 parties | Occupation du serveur MPS |
|---|---|---|---|---|
| 128 × 3 (0,71 M) | Autojeu | 21 000 | 19 300 (14 700 avec 64 parties) | 83 % |
| 128 × 3 | 5 % de greedy | 12 400 | 12 700 | 85 % |
| 256 × 4 | Autojeu | 6 600 | 7 300 | 93 % |

Sur le Mac, le bilan est mitigé. Le processus principal attend MPS environ 17 ms par propagation avant de 500 lignes (59 % de son temps dans le profil), donc le serveur limite le débit. La 3070 devrait traiter le même lot en quelques millisecondes. La mesure décisive sera `scripts/bench_collect.py --inference cuda` sur Ubuntu. Si le serveur reste saturé, les prochaines pistes sont l’autocast fp16 pour l’inférence et le chevauchement de la propagation avant avec la lecture des requêtes suivantes.

**Âge des données.** Davantage de parties en cours donnent de meilleurs lots au GPU, mais vieillissent les étapes. Avec 8 processus × 128 parties pour 65 536 décisions par itération, le décalage est d’environ 1,4 mise à jour (0,7 avec 64 parties). Augmenter `--decisions` en même temps que `--games-in-flight`.

**Mesure complémentaire sur le miroir Absolutions.** La collecte est passée d’environ 18 à 16,5 secondes par itération dans la configuration testée, soit 1,5 seconde ou 8,3 % de temps de collecte en moins. Le gain sur une itération complète reste à mesurer. Le serveur et ses files d’envoi sont isolés dans `ptcg_rl/rl/inference.py`. Comparez les deux modes avec les mêmes paramètres de `scripts/bench_collect.py`. Les deux demi-lots changent la suite des graines.

## 13. Caractéristiques calculées à partir de l’heuristique (07/12/2026)

**Motivation.** À partir des seuls identifiants de carte, le réseau doit apprendre, pour chaque attaquant et défenseur, combien de dégâts une attaque inflige après Faiblesse et Résistance, si elle met K.O. et combien d’Énergies lui manquent encore. Greedy fonde ses décisions sur ces mêmes valeurs. `rl/features.py` les calcule avec les fonctions de l’heuristique (`heuristic/attacks.py`) et les ajoute aux entrées.

| Emplacement | Valeurs |
|---|---|
| Chaque Pokémon en jeu, face à l’Actif adverse | Énergies manquantes pour l’attaque la moins coûteuse, dégâts qu’il peut infliger maintenant et possibilité de K.O., dégâts une fois chargé, dégâts que l’Actif adverse peut lui infliger maintenant (comme s’il était Actif) et possibilité de K.O. |
| Option d’attaque | Dégâts au Pokémon Défenseur, K.O. et Récompenses correspondantes (meilleure cible pour une attaque qui en choisit une) |
| Attachement d’Énergie | Nombre d’Énergies manquantes économisées pour pouvoir attaquer et possibilité d’attaquer après l’attachement |

Ces valeurs ignorent, comme l’heuristique, les États Spéciaux qui empêchent d’attaquer et les effets autres que les dégâts. Elles utilisent uniquement les informations visibles. Leur ajout à la fin de `token_floats` et de `option_floats` permet de charger les anciens points de contrôle avec des poids nuls sur ces entrées et de jouer exactement comme avant. `NetConfig.computed_features=False` les lit comme des zéros pour les comparaisons (`scripts/clone.py fit --no-computed-features`).

**Expérience.** 4 000 parties de `greedy:plan_depth=0` enregistrées une fois (425 529 décisions, `runs/greedy0f-games`), puis deux clones avec et sans ces caractéristiques, entraînés avec les mêmes réglages et la même graine que `runs/clone0` (8 époques, mini-lots de 1 024, MPS). L’évaluation a joué 405 parties contre `greedy:plan_depth=0` sur les mêmes distributions.

| | Sans (`runs/clone-nofeat`) | Avec (`runs/clone-feat`) |
|---|---|---|
| Accord avec greedy sur les parties réservées | 70,9 % | 72,7 % |
| Entropie croisée sur les parties réservées | 0,770 | 0,724 |
| Taux de victoire contre greedy | 34,6 % ± 4,6 | **44,0 % ± 4,8** |

`runs/clone0`, entraîné avant l’ajout de ces caractéristiques sur des parties enregistrées de la même façon, a gagné 35,6 % du temps, en ligne avec l’autre clone sans caractéristiques. Le gain est d’environ 9 points de taux de victoire, soit environ 2,7 erreurs-types, avec une seule graine d’entraînement par variante.

Accord sur les données réservées par type d’option choisie par greedy, pour les décisions à plusieurs options. Le gain se concentre sur les choix directement renseignés par ces caractéristiques.

| Choix de greedy | Décisions | Avec | Sans |
|---|---|---|---|
| Retraite | 447 | 51,2 % | 43,2 % |
| Attachement | 3 110 | 60,2 % | 55,6 % |
| Attaque | 2 412 | 79,3 % | 75,4 % |
| Fin du tour | 945 | 77,0 % | 74,2 % |
| Carte, Dresseur, cible, Pokémon de base, évolution, etc. | 14 838 | +0,7 point en moyenne | |

Le taux de victoire progresse donc plus que l’accord global. Les caractéristiques changent peu de décisions, mais celles-ci décident des parties, comme le choix de l’attaque, du Pokémon à charger ou du moment où battre en retraite.

**Coût.** L’encodage passe de 26 à 86 µs par décision, essentiellement dans les calculs des dégâts et des menaces par Pokémon. Enregistrer les parties de greedy a pris 7 % de plus, car greedy y domine le temps. En collecte PPO, où l’encodage représentait environ 10 % du temps d’un processus, prévoir un ralentissement d’environ 20 % tant que les caractéristiques ne sont pas mises en cache. Les mêmes paires de Pokémon reviennent à chaque décision du tour, ce dont l’heuristique tire déjà parti.

**Décision.** Les caractéristiques sont activées par défaut. Initialiser PPO depuis un clone qui les utilise. Pour l’entraînement sur Ubuntu, réenregistrer les parties de l’enseignant, car les anciens fichiers sont refusés faute de ces caractéristiques.

## 14. Attributs imprimés sur les cartes

`card_attributes` est désactivé par défaut. Une fois activé, chaque carte reçoit un vecteur additif partagé entre ses rôles de Pokémon, de base d’une pile d’évolution, d’option, de source de décision, de carte attachée ou de carte dans une zone. Pour une carte c, ce vecteur vaut `attributes(c) @ W`. Pour une défausse, l’entrée supplémentaire est la somme de ces vecteurs, chacun pondéré par le nombre d’exemplaires divisé par quatre, comme pour les identifiants de carte appris. La projection est initialisée à zéro et ne consomme aucun tirage aléatoire. À largeur 128, elle ajoute 79 × 128 = 10 112 paramètres entraînables. L’architecture peut apprendre une direction partagée pour les décomptes de Pokémon, à condition d’apprendre à l’exploiter en entraînement.

Les 31 premières entrées de `rl/attributes.py` sont trois indicateurs de catégorie principale, trois indicateurs de niveau d’évolution, les PV divisés par 100, les indicateurs ex et δ, deux indicateurs distincts pour Poké-Power et Poké-Body, les Récompenses divisées par deux (zéro hors Pokémon), neuf types de Pokémon, un nombre d’unités d’Énergie et neuf nombres d’unités qui fournissent chaque type. Les PV et les Récompenses suivent les échelles déjà utilisées par les entrées de Pokémon et d’attaque. Ces conventions n’ont pas été calibrées contre le taux de victoire.

Le catalogue actuel ajoute 48 entrées. Tous les coûts sont exprimés en unités d’Énergie brutes. Les dégâts et la Résistance utilisent la même échelle que les PV. Ces échelles ne sont pas calibrées.

| Champ imprimé | Entrées | Encodage |
|---|---:|---|
| Faiblesse | 9 | Un indicateur par type. Toutes les Faiblesses imprimées du catalogue actuel valent ×2. |
| Résistance | 9 | Dégâts évités par type, divisés par 100. Vibrava δ vaut 0,3 pour Électrique et 0,3 pour Combat. Le simulateur applique la réduction qui correspond au type de l’attaquant. |
| Retraite | 1 | Nombre d’unités d’Énergie. |
| Sous-type de Dresseur | 3 | Supporter, Stade, Objet. |
| Sous-type d’Énergie | 2 | Énergie de base ou spéciale. Les deux indicateurs valent zéro pour un Pokémon attachable comme Énergie. |
| Attaques | 24 | Deux attaques dans l’ordre imprimé, chacune avec un indicateur de présence, les dégâts de base divisés par 100, un indicateur pour le signe + et neuf décomptes du coût par type. Les entrées d’une attaque absente valent toutes zéro. |

Reactive Blast donne 0,4 et un indicateur positif pour le signe +. Une case de dégâts vide donne zéro même si le texte de l’attaque inflige des dégâts. Le nombre d’emplacements d’attaque suit le nombre maximum d’attaques sur une carte du catalogue. De nouveaux emplacements ajoutent des colonnes à la fin. Les points de contrôle existants reçoivent des poids nuls sur les nouvelles lignes pour pouvoir les apprendre à partir des mêmes enregistrements. À la reprise de PPO, le contrôle de forme existant réinitialise les moments d’Adam lorsque la projection grandit.

Le moteur calcule les unités d’Énergie comme si la carte était attachée seule. Une Rainbow Energy fournit une unité de plusieurs types possibles. Multi Energy peut fournir des types différents selon les autres cartes attachées. Holon's Castform est un Pokémon dans la défausse, même s’il peut fournir deux unités une fois attaché. Les effets conditionnels et les résultats des attaques relèvent des entrées distinctes provenant de l’heuristique. Le [guide d’expérience](../configs/README.fr.md) montre comment activer ou désactiver indépendamment les deux groupes.
