# ptcg-rl — apprendre à jouer au JCC Pokémon par reinforcement learning

[English](PLAN.md) / **Français**

## Objectif

Entraîner un agent qui joue le deck **Absolutions** (Tom Roos, champion du monde Masters 2007, format DX-DP) en miroir : les deux joueurs ont exactement la même liste de 60 cartes.

On avance en cinq phases. Chacune se termine par un critère de validation vérifiable, et on ne passe à la suivante qu'une fois ce critère atteint.

| Phase | Livrable | Critère de validation |
|---|---|---|
| 1. Moteur de jeu | Simulateur complet des règles 2007 et des 26 cartes du deck | Tous les tests de cartes et de règles passent ; 100 000 parties aléatoires sans erreur ni état illégal |
| 2. Agent aléatoire | Agent qui choisit uniformément parmi les actions légales | Parties aléatoires reproductibles à seed donné ; mesure du débit (parties/s) |
| 3. Interface | Interface web pour jouer contre l'agent aléatoire | On joue une dizaine de parties à la main sans trouver de bug de règle |
| 4. Heuristique | Bot scripté, conçu ensemble | Bat l'agent aléatoire à plus de 95 % |
| 5. PPO | Agent entraîné en self-play | Bat l'heuristique à plus de 60 % sur 10 000 parties |

## Le deck

Source : <https://www.ptcglegends.com/tournaments/2007_WORLDS/masters/Tom%20Roos-FI>

Les données complètes (textes, attaques, PV, faiblesses, illustrations) sont dans [data/cards.json](data/cards.json), la liste dans [data/decks/absolutions.json](data/decks/absolutions.json). Elles viennent de l'API pokemontcg.io.

**Pokémon (22)**

| Qté | Carte | Ce qui la rend délicate à implémenter |
|---|---|---|
| 4 | Absol ex | Cursed Eyes : déclencheur quand on la pose sur le Banc depuis la main ; déplacement de marqueurs de dégâts |
| 2 | Rayquaza ex δ | Rage Aura : coût d'attaque qui dépend du nombre de Récompenses restantes ; dégâts sur le Banc |
| 2 | Mew ex | **Versatile : peut utiliser les attaques de tous les Pokémon en jeu** (des deux côtés). La carte la plus complexe du deck |
| 3 | Jolteon ex | Déclencheur à l'évolution depuis la main ; dégâts qui dépendent des marqueurs |
| 1 | Espeon ex | Devo Flash : dé-évolue un Pokémon adverse ; Psyloop compte les cartes Dresseur adverses en jeu |
| 1 | Vaporeon ex | Evolutionary Swirl : l'adversaire mélange sa main et repioche (touche l'information cachée) ; Fastwave ignore les effets défensifs |
| 4 | Eevee | Call for Family : recherche dans le deck |
| 1 | Jirachi ex | Star Light : réduction de coût conditionnelle ; Shield Beam bloque les Poké-Powers adverses pendant un tour |
| 1 | Jolteon ★ | Limite d'une carte Star ; Agility annule l'attaque suivante sur pile ou face |
| 1 | Lickitung δ | Simple |
| 1 | Holon's Castform | **Se joue soit comme Pokémon, soit comme Énergie spéciale** (2 énergies de n'importe quel type, en renvoyant une énergie en main) |
| 1 | Holon's Voltorb | Se joue soit comme Pokémon, soit comme Énergie spéciale Incolore |

**Dresseurs (22)**

| Qté | Carte | Type |
|---|---|---|
| 3 | Professor Elm's Training Method | Supporter |
| 2 | Mary's Request | Supporter |
| 2 | Holon Mentor | Supporter |
| 1 | Holon Scientist | Supporter |
| 1 | Holon Adventurer | Supporter |
| 1 | Scott | Supporter |
| 4 | Holon Transceiver | Objet |
| 4 | Super Scoop Up | Objet |
| 3 | Windstorm | Objet |
| 1 | Giant Stump | Stade (Banc limité à 3) |

**Énergies (16)** : 7 Électrique, 4 Psy, 3 Obscurité, 2 Multi Energy (spéciale).

## Règles à implémenter (format 2007, après Diamant & Perle)

Source : <https://www.ptcglegends.com/rules-by-era>, période 2007-2010.

- Deck de 60 cartes, main de départ de 7, 6 cartes Récompense, Banc de 5 maximum.
- Mise en place : chaque joueur pose un Actif et jusqu'à 5 Pokémon de Base sur le Banc. Pile ou face **après** la mise en place ; le gagnant commence obligatoirement.
- Mulligan : si la main ne contient aucun Pokémon de Base, on la montre, on remélange et on repioche ; l'adversaire peut piocher 1 carte par mulligan.
- Premier joueur : pioche au premier tour, **ne peut jouer ni Supporter, ni Objet, ni Stade**, peut attaquer.
- Pas d'évolution d'un Pokémon le tour où il est posé, ni au premier tour de chaque joueur.
- Par tour : 1 attachement d'énergie, 1 Supporter, 1 Stade, 1 retraite ; Objets et Pokémon sans limite ; l'attaque termine le tour.
- Pokémon-ex : l'adversaire prend 2 Récompenses. Pokémon Star : 1 maximum par deck.
- Faiblesse et Résistance telles qu'imprimées sur la carte (×2 et −30 pour ce deck). Pas de Faiblesse ni de Résistance sur le Banc.
- États spéciaux : Endormi, Paralysé, Confus, Brûlé, Empoisonné, avec les vérifications entre les tours.
- Poké-Power (activable, bloqué par les États spéciaux) et Poké-Body (passif) sont deux mécanismes distincts.
- Fin de partie : toutes les Récompenses prises, plus de Pokémon en jeu chez l'adversaire, ou l'adversaire ne peut pas piocher en début de tour.

**Points de règle** : les décisions prises et leurs sources sont dans [docs/rulings.fr.md](docs/rulings.fr.md). En cas de doute : le [compendium EX](https://compendium.pokegym.net/compendium-ex.html), sinon on tranche ensemble.

## Phase 1 — Moteur de jeu

**Choix technique.** Moteur en Python pur dans un premier temps : on itère vite et on débogue facilement, ce qui compte plus que la vitesse tant que les règles ne sont pas justes. On mesure le débit en phase 2. Si on est sous ~200 parties/s par cœur au moment de lancer PPO, on porte le cœur du moteur en Rust (via PyO3) en gardant la même API et les mêmes tests.

**Architecture** (telle qu'implémentée, voir [README.fr.md](README.fr.md)) : `game.py` porte le déroulement et les primitives (chercher, piocher, dégâts…), `cards/<extension>.py` les effets des cartes, un fichier par extension, enregistrés par nom auprès de `registry.py`. Un seul `random.Random(seed)` par partie est l'unique source d'aléa.

**Clonage.** Comme la partie tourne dans un générateur Python, on ne copie pas l'état : `Game.clone()` rejoue la seed et l'historique des choix. C'est suffisant pour le PPO. Une recherche arborescente (ISMCTS) demanderait un état copiable directement, ce qui irait avec le portage Rust.

**Le principe central : le moteur pose toujours une question.** À tout moment, l'état contient une `Decision` en attente : quel joueur doit choisir, quel type de choix (action principale, cible, carte à chercher, défausse…) et la liste fermée des options légales. Un agent répond par l'indice d'une option. Cela donne :

- une interface identique pour l'agent aléatoire, l'heuristique, l'humain dans l'interface et PPO ;
- un masquage d'actions naturel pour le RL (vecteur d'options de taille fixe, options illégales masquées) ;
- des effets de carte écrits comme des générateurs Python qui `yield` une Decision quand ils ont besoin d'un choix, ce qui garde le code de chaque carte lisible.

**Information cachée.** Le moteur connaît tout. Une fonction `observe(state, player)` renvoie uniquement ce que le joueur voit : sa main, les cartes en jeu, les défausses, le nombre de cartes en main, deck et Récompenses de l'adversaire. Les agents ne reçoivent que cette vue.

**Tests.**

- Un test par carte, sur des états construits à la main (« Jolteon ex évolue, l'adversaire a 3 Pokémon, chacun prend 1 marqueur »).
- Des tests de règles (premier tour, mulligan, KO simultanés, deck vide).
- Un test de fuzzing : 100 000 parties aléatoires avec vérification d'invariants après chaque action (toujours 60 cartes par joueur, PV ≥ 0, au plus 5 sur le Banc, ou 3 avec Giant Stump…).
- Une partie entièrement journalisée (log lisible) pour relire ce qui s'est passé.

## Phase 2 — Agent aléatoire

- `RandomAgent` : choisit uniformément parmi les options de la Decision en attente.
- Script `simulate.py` : N parties, seed fixée, statistiques (taux de victoire du premier joueur, durée moyenne en tours et en décisions, répartition des conditions de victoire).
- Benchmark du débit (parties/s, décisions/s) qui décidera du portage en Rust.

## Phase 3 — Interface pour jouer contre l'agent

- Backend FastAPI qui héberge une partie et expose l'état observé et la Decision en attente.
- Front web simple (HTML et JS, sans framework au départ) avec les illustrations de `images.pokemontcg.io` : plateau, main, Banc, Récompenses, défausses, compteur de dégâts et d'énergies.
- Les options de la Decision s'affichent comme boutons ou cartes cliquables ; l'agent aléatoire joue l'autre côté.
- Journal de partie visible, et bouton « exporter l'état » pour transformer un bug trouvé en test unitaire.
- Mode « les deux mains visibles » pour le débogage.

## Phase 4 — Heuristique, conçue ensemble

Conception complète dans [docs/heuristic.fr.md](docs/heuristic.fr.md). En bref :

- Trois couches qui ne lisent que `observe()`, pour être réutilisables par le PPO : des features, une évaluation de position Φ (façonnage de la récompense, pré-entraînement de la tête de valeur) et un score par option (clonage de comportement, puis ancre KL).
- Φ = somme pondérée de log(moi / adversaire) sur trois composantes : Récompenses avec progression (les dégâts comptent comme une fraction de Récompense), main, et menaces sur le plateau (planning d'attaques sur les prochains tours selon l'énergie disponible). Les poids sont ajustés par régression logistique sur le vainqueur.
- Planification du tour : attaques candidates (y compris via Prof. Elm et Holon Mentor, avec ou sans Poké-Powers), défense par sacrifice ou par fuite (Giant Stump, Super Scoop Up), évaluées après la réponse attendue de l'adversaire ; on rejoue le plan après chaque événement aléatoire.

L'heuristique sert de référence d'évaluation, d'adversaire fixe et de professeur pour le démarrage du PPO.

## Phase 5 — PPO en self-play

- **Observation** : encodage par entités (chaque carte visible = un vecteur : identité de la carte, zone, dégâts, énergies attachées, états) plus des scalaires globaux (Récompenses, tailles de main et de deck, numéro de tour, flags « Supporter déjà joué » etc.). Encodeur transformer léger de 1 à 5 M de paramètres.
- **Actions** : indice d'option dans la Decision en attente, avec masque. Chaque option est encodée (type d'action, carte concernée, cible) et scorée par le réseau : ça évite un espace d'actions énorme et fixe.
- **Récompense** : +1 victoire, −1 défaite. Éventuellement un petit bonus par Récompense prise au début, retiré ensuite.
- **Self-play** : l'agent joue contre un pool de ses versions passées et contre l'heuristique, pour éviter les cycles.
- **Évaluation** : taux de victoire contre aléatoire et heuristique, Elo entre checkpoints, et un agent « best response » entraîné contre l'agent figé pour mesurer son exploitabilité.
- **Matériel** : 1 GPU et 16 à 64 cœurs CPU pour les simulations. Ordre de grandeur : 10⁸ décisions, soit de l'ordre d'un million de parties, en 1 à 3 jours si le moteur est rapide. À affiner avec le benchmark de la phase 2.

## Avancement

- **Phase 1 — faite (28/11/2026).** Les 26 cartes et les règles 2007 sont implémentées, avec 46 tests. 100 000 parties aléatoires tournent sans erreur ni invariant violé. Débit mesuré (invariants vérifiés à chaque décision) : ~245 parties/s par cœur (~44 000 décisions/s), soit ~2 000 parties/s sur 8 cœurs. `scripts/bench.py` mesure le débit d'un seul processus, en mode fuzz et en mode entraînement (`observe` à chaque décision, sans invariants). Les points de règle sont tous tranchés dans [docs/rulings.fr.md](docs/rulings.fr.md).
- **Phase 2 — faite (28/11/2026).** Interface `Agent` (elle ne reçoit que `observe`), `RandomAgent`, `ptcg_rl/arena.py` (parties entre deux agents A et B qui alternent les sièges, en parallèle, reproductibles à seed donné) et `scripts/simulate.py`.
  - Sur 10 000 parties aléatoire contre aléatoire, A gagne 50,2 % ± 1,0 % et la partie dure 56 tours en moyenne (179 décisions).
  - Le premier joueur ne gagne que 47,7 % des parties, parce que 98,6 % d'entre elles finissent par deck vide et que c'est lui qui pioche en premier.
  - Seulement 0,3 Récompense prise par joueur en moyenne : l'agent aléatoire n'attaque presque jamais, car « Fin du tour » n'est qu'une option parmi beaucoup d'autres.
  - Débit avec `observe` à chaque décision : ~540 parties/s sur un cœur, ~2 500 parties/s sur 8. C'est suffisant pour démarrer le PPO en Python ; on reconsidérera Rust si la collecte devient le goulot.
- **Phase 3 — faite (29/11/2026).** `uv run python scripts/play.py`, puis http://127.0.0.1:8000.
  - Serveur HTTP de la bibliothèque standard plutôt que FastAPI : un seul joueur local, aucune dépendance à ajouter. `ptcg_rl/web/session.py` tient la partie, fait jouer l'agent jusqu'à la prochaine décision humaine, garde un point de retour à chaque décision humaine (bouton Annuler) et exporte la partie.
  - Plateau avec les illustrations, dégâts, énergies, états spéciaux (carte tournée), Récompenses, deck et défausse consultables. Les options sont des boutons (raccourcis 1 à 9) ; on peut aussi cliquer une carte de la main puis sa cible.
  - Journal avec les choix de chaque joueur, nouvelles lignes surlignées. « Show hidden cards » montre les deux mains, les decks et les Récompenses.
  - Export : la partie en JSON (rechargeable avec Load) et un squelette de test qui rejoue la position.
- **Phase 4 — en cours.** Conception écrite dans [docs/heuristic.fr.md](docs/heuristic.fr.md) (29/11/2026).
  - Étape 1 faite : `observe()` donne ce qu'un bon joueur sait. Les drapeaux du dernier tour adverse (énergie, Supporter, Stade, retraite), les cartes vues entrer dans la main adverse (recherches, cartes revenues du jeu), et les cartes non localisées de chaque côté (`unseen_cards`, en `{nom: nombre}`, jamais en liste pour ne pas trahir l'ordre du deck). Elles s'y ajoutent avec mes Récompenses une fois mon deck fouillé (`prize_cards`).
  - Coût : ~3 µs de plus par `observe`, soit ~410 parties/s au lieu de ~540 en mode entraînement avec l'agent aléatoire. C'est négligeable devant l'encodage par le réseau.
  - Étape 2 faite : `ptcg_rl/heuristic/` calcule Φ et des features à partir d'une observation, en 0,3 ms.
    - Les trois composantes sont en place : Récompenses avec progression, main, et planning d'attaques.
    - Le planning d'attaques fait ce qui était voulu : un deuxième attaquant prêt ne vaut rien quand l'énergie abonde, et compte quand elle manque.
    - Les parties aléatoires ne valident pas Φ, car elles finissent par deck vide : Φ y prédit même le perdant. Le calage se fera sur des parties de l'heuristique.
  - Étape 3 faite : `GreedyAgent` (`--agent greedy`) joue l'option qui maximise Φ, grâce à un modèle avant (`ptcg_rl/heuristic/forward.py`). Il bat l'aléatoire 78,0 % ± 4,1 % (400 parties) et prend 4,4 Récompenses par partie.
    - Toutes ses défaites sont des decks vides.
    - Deux défauts en sont la cause : il pioche compulsivement (chaque carte en main augmente la valeur de la main), et il recule sans cesse en défaussant ses énergies. Voir docs/heuristic.fr.md.
  - Corrections (voir docs/heuristic.fr.md) :
    - les Basiques redondants en main valent 1 ;
    - l'énergie attachée ce tour doit être du bon type ;
    - le poids de la main est abaissé ;
    - l'énergie restante (non défaussée) compte avec le plateau ;
    - option `attack_value=marginal` : une attaque vaut la progression qu'elle ajoute.
  - Avec main 0,1, marginal et 8 points par énergie, greedy bat l'aléatoire 98,0 % ± 1,6 % (6 défaites par deck vide sur 300, contre 70 au départ). L'aléatoire ne départage plus les réglages.
  - Balayage des paramètres en miroir contre une copie figée (`greedy_v1`, `ptcg_rl/heuristic_v1/`) : aucun ne s'écarte du témoin au-delà de la marge. Les gains doivent venir de meilleures décisions.
  - Améliorations contre `greedy_v1` (400 parties chacune, détail dans docs/heuristic.fr.md) : 52,8 % → 86,5 % ± 3,3 %.
    - comparer les options en fin de tour (attaquer termine le tour) ;
    - 8 points par énergie attachée ;
    - promouvoir un Pokémon sans coût de retraite après un KO ;
    - risque de perdre le dernier Pokémon en jeu ;
    - planificateur de tour (`ptcg_rl/heuristic/planner.py`, profondeur 1 par défaut, 4,4 s par partie au lieu de 0,7 s).
  - Poids calés par régression logistique (`scripts/fit_weights.py`) : rejetés, 77,7 % contre 82,1 %. Une grosse main prédit la victoire, mais la viser fait piocher compulsivement.
  - Réponse adverse (`reply=1`) : 84,4 % contre 82,1 % à profondeur 0. Option, pas encore par défaut.
  - Observations du propriétaire après une partie (29/11) :
    - Darkness Energy est une Énergie spéciale : +10 à l'Actif pour un attaquant Obscurité (corrigé dans les données, le moteur et le modèle) ;
    - Giant Stump n'est joué que s'il améliore strictement la fin de tour ;
    - bases d'évolution (4 points par Pokémon en jeu qui peut encore évoluer) : Eevee n'est plus gardé en main, 86,9 % contre 83,2 %.
  - Avec les bases d'évolution, l'agent par défaut (profondeur 1) gagne 91,7 % contre `greedy_v1` (1000 parties). La réponse adverse aide encore à profondeur 0 (88,5 % contre 86,9 %) mais plus à profondeur 1 (91,2 %) : elle reste une option.
  - Observations du propriétaire après une deuxième partie (30/11, jouée contre `greedy_v1`) :
    - coût de bascule : un attaquant du Banc coûte l'énergie qui manque à la retraite de l'Actif tant que celui-ci est devant ; 90,3 % contre 86,9 % à profondeur 0 ;
    - Absol ex reste en main à la mise en place (règle du propriétaire, sans effet mesurable) ; une valeur de réserve pour Cursed Eyes est rejetée (87,5 %).
  - `greedy_v2` gelé (l'agent par défaut du 30/11) : à 90 % contre `greedy_v1`, les parties restantes se jouent surtout sur la pioche ; les changements suivants se mesurent contre `greedy_v2`, `greedy_v1` restant un contrôle.
  - Attacher une énergie à chaque tour (règle du propriétaire, avec son exception : une seule énergie en main qui préparerait deux attaquants peut attendre) : 53,2 % contre 48,8 % face à `greedy_v2` sans plan ; avec le plan des deux côtés, 50,8 % contre 50,0 % (dans la marge) ; 90,5 % contre `greedy_v1` sans plan, inchangé. Gardée comme règle du propriétaire.
  - Jouer un Supporter à chaque tour (règle du propriétaire, avec Holon Transceiver pour en chercher un) : sans effet mesurable (54,2 % contre 53,2 % sans plan, 49,7 % contre 50,8 % avec), 10 decks vides sur 2000 parties : option `always_supporter=1`, désactivée par défaut.
  - Progression par attaques économisées (les dégâts ne comptent que s'ils économisent une attaque avant le KO, observation du propriétaire sur Super Scoop Up et Cursed Eyes) : bien pire (40,1 % sans plan, 33,0 % avec) : rejetée, option `progress=attacks` désactivée par défaut.
  - Garder Absol ex et Jolteon ★ en main tant que leur Poké-Power n'est pas utile (règle du propriétaire, sauf s'ils attaqueront, reçoivent l'énergie du tour ou si l'Actif est seul) : gaspillages divisés par deux, 52,5 % contre 53,2 % sans plan, 52,0 % contre 50,8 % avec (dans la marge) : `hold_powers`, activée par défaut.
  - Holon Mentor : choisir la défausse après la recherche (`mentor_discard=after_search`) : sans effet mesurable (53,3 % sans plan, 50,5 % avec) ; option désactivée par défaut. Jolteon ex vaut 5 en main même à côté d'Évoli : la vraie correction est dans la valeur de main.
  - Main adverse : Vaporeon ex attend surtout pour ne pas prendre l'Évoli d'un futur Jolteon ex ; Swirl est joué. Poids de main plus fort (`hand=0.2/0.3` : 46,9 / 45,9 %) ou poids séparé sur la main adverse (`opponent_hand=0.3` : 52,6 % sans plan, 48,2 % avec) : rejetés, le poids reste 0,1.
  - Test « attaques économisées » sur les seuls Poké-Powers (Cursed Eyes, Yellow Ray ; Super Scoop Up via le plan) : 53,8 % sans plan, 54,8 % avec ; activé par défaut (`power_progress=attacks`).
  - Évolution en main à côté d'un Évoli (+6, `evolution_pair`) avec la défausse de Mentor après la recherche : le cas « défausser Jolteon ex pour chercher Évoli » passe de 48 à 12 sur 400 parties ; 53,9 % sans plan, 55,0 % avec ; activés par défaut.
  - Absol ex sur le Banc comme cibles : 0,19 Récompense concédée par partie, rien à corriger.
  - Swirl : l'hypothèse « pas de Supporter » ne couvre plus les 4 cartes piochées (correctif par défaut) ; la règle 4 (`swirl_rule=1`) n'aide pas (52,1 % / 51,4 %), désactivée.
  - Tout ensemble (nouveau défaut) : 55,2 % sans plan (contrôle 52,5), 55,5 % avec (contrôle 52,0) ; 91,2 % contre greedy_v1 (était 90,5). Les gains s'additionnent.
  - Lickitung δ (n'attaque pas sans menace adverse) : mis de côté, faute de position pour le reproduire.
  - Heuristique jugée suffisante pour l'instant (05/12/2026).
- **Avant la phase 5 (05/12/2026).**
  - Performance : les agents greedy (et greedy_v2) sont ~2,5 fois plus rapides à décisions identiques (mémoïsation de fonctions pures, copies par constructeur, table de transpositions des valeurs de fin de tour). Vérifié en rejouant des parties à graine fixe (`PYTHONHASHSEED=0`) : historiques identiques.
  - Reproductibilité : l'heuristique itère sur des ensembles de noms de cartes ; le hachage des chaînes change d'un processus à l'autre, donc les égalités peuvent se départager différemment. Fixer `PYTHONHASHSEED` pour rejouer une partie à l'identique.
  - Refactorisation sans changement de comportement : réglages et défauts réunis dans `ptcg_rl/heuristic/settings.py` (un réglage inconnu est refusé), limite du Banc et petites règles répétées factorisées.
  - Documentation : visite guidée `docs/index.fr.html` (pour GitHub Pages) et mémo pour la phase RL `docs/rl-memo.fr.md`.
- **Phase 5 — en cours (05/12/2026).** Détail dans [docs/rl-memo.fr.md](docs/rl-memo.fr.md), section 6.
  - Étape 1 faite : environnement, encodeur et réseau (`ptcg_rl/rl/`).
    - Chaque question d'un effet de carte porte sa `source`, et au besoin son `subject` (le Pokémon concerné). Les options d'attaque portent le nom de l'attaque. Greedy joue les mêmes parties.
    - `arena.play_game` accepte un crochet par décision.
    - Encodage : un jeton par Pokémon en jeu, un par zone (comptes de cartes) ; ~26 µs par observation. Un jeton par carte faisait ~90 jetons et rendait le réseau 7 fois plus lent.
    - Réseau : transformer de 0,7 M de paramètres qui score chaque option légale, plus une tête de valeur.
    - `GameBatch` fait jouer des centaines de parties à la fois, contre soi-même, un instantané ou un agent, et enregistre les trajectoires.
    - Débit en self-play sur un processus : ~6 700 décisions/s sur CPU. MPS est plus lent à cette taille : la collecte se fera sur CPU.
    - Un réseau entraîné se joue par `policy:checkpoint=…` partout où l'on nomme un agent.
  - Tutoriel PPO : [docs/ppo.fr.html](docs/ppo.fr.html), avec la comparaison PPO, Deep Monte Carlo et AlphaZero.
  - Machine d'entraînement : Ubuntu (RTX 3070, Core i7) plutôt que Windows (RTX 3060, Ryzen 7) : sous Linux, PyTorch depuis PyPI inclut déjà CUDA, et la 3070 est plus rapide. Collecte sur CPU, mise à jour sur le GPU.
  - Étape 2 faite : l'entraîneur PPO (`ptcg_rl/rl/rollout.py`, `ppo.py`, `workers.py`, `train.py`, `scripts/train_ppo.py`).
    - GAE par trajectoire de joueur, perte PPO tronquée sur les options légales, perte de valeur, bonus d'entropie, arrêt anticipé si le KL dépasse 0,05.
    - Collecte dans des processus (« spawn » partout) ; chaque processus garde ses parties en cours d'une itération à l'autre, et chaque pas garde la log-probabilité de la politique qui l'a joué. Le retard moyen des pas est affiché.
    - Adversaires tirés par partie : soi-même, un instantané passé, ou un agent. Greedy coûte cher : à 15 % des parties, la collecte est 3,6 fois plus lente ; 5 % par défaut.
    - Évaluation régulière sur graines fixes, coup le plus probable ; points de contrôle jouables avec `policy:checkpoint=…`, reprise avec `--resume`.
    - Mesures sur le M5 : collecte ~22 000 décisions/s avec 8 processus en self-play pur ; mise à jour ~8 000 échantillons/s sur MPS (une RTX 3070 devrait en faire plusieurs fois plus). Estimation du temps d'entraînement dans docs/rl-memo.fr.md, section 8.
    - Premier essai sur le M5 (40 itérations, 690 000 décisions, 8 minutes) : la mécanique fonctionne (variance expliquée 0,07 → 0,80, KL ~0,007), mais l'agent a trouvé un raccourci : gagner la course au deck vide (90 à 99 % des parties). 0 victoire sur 120 contre `greedy:plan_depth=0`. Des parties entre joueurs presque aléatoires ne finissent jamais aux Récompenses : il faut le démarrage par imitation de greedy avant un long entraînement.
  - Étape 3 faite : le démarrage par imitation de greedy (`ptcg_rl/rl/clone.py`, `scripts/clone.py`, `scripts/train_ppo.py --init`).
    - `record` : greedy joue contre lui-même ; chaque décision est gardée avec la réponse de greedy et le résultat du joueur. Par paquets de 100 parties, reprise possible.
    - `fit` : entropie croisée sur la réponse de greedy, plus la perte de valeur. Une partie sur 20 est mise de côté pour mesurer l'accord.
    - PPO part du réseau cloné et paie anchor × KL(clone ‖ courant) ; le poids part de 0,5 et tombe à 0 en 200 itérations.
    - Essai sur le M5 avec `greedy:plan_depth=0` comme professeur : 4 000 parties (425 000 décisions) en 12,5 min ; accord 69,2 % sur les parties mises de côté ; 39,0 % de victoires contre ce même greedy sur 400 donnes, puis 43,0 % après 30 itérations de PPO. Plus aucune partie ne finit au deck vide (90 à 99 % sans imitation).
    - Corrigés en route : NaN sur un dernier mini-lot d'un seul pas, `--resume` avec des instantanés sur GPU, mémoire MPS saturée après 21 itérations.
    - Avant le prochain clonage à grande échelle, comparer les professeurs `greedy:plan_depth=1` et `greedy:plan_depth=2`, avec la profondeur 0 comme témoin. Mesurer le coût de collecte et la force des clones à graines appariées. Voir le [protocole](docs/rl-memo.fr.md#profondeur-de-planification-de-lenseignant). Le premier test de bout en bout sur Flygon valide le passage des actions au clone. Le choix de la profondeur reste ouvert.
    - Sur Ubuntu, enregistrer 10 000 parties avec la profondeur retenue, cloner, puis lancer un long PPO à partir du clone.
  - Suites, une fois de bons résultats obtenus (détail dans docs/rl-memo.fr.md, section 7) : détecteur d'astuces, l'agent qui juge mes coups dans le navigateur, affichage animé des coups adverses (carte jouée, flèche et dégâts déplacés pour Cursed Eyes), évaluation dupliquée, valeur qui voit les cartes cachées.
