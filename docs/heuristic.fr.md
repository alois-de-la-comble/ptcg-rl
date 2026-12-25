# Agent heuristique (phase 4)

[English](heuristic.md) / **Français**

Conçu le 29/11/2026 et implémenté sous le nom `greedy` (`ptcg_rl/agents/greedy.py`, `ptcg_rl/heuristic/`). Les sections 1 à 6 décrivent la conception. Les suivantes retracent l’implémentation et les mesures. Les réglages communs figurent dans `ptcg_rl/heuristic/settings.py` et les réglages propres au deck dans `ptcg_rl/decks/absolutions.py`. Voir la [présentation du projet](index.fr.html) pour une visite guidée.

Les valeurs signalées comme *(proposition)* restent à confirmer. Les autres sont arrêtées.

## Pourquoi cette structure

L’heuristique sert à PPO d’adversaire fixe, de référence pour l’évaluation et d’enseignant au début de l’entraînement. Ses trois couches lisent uniquement `observe()`. Chacune peut ainsi resservir à PPO.

| Couche | Contenu | Réutilisation par PPO |
|---|---|---|
| `features(observation)` | Indicateurs nommés, par exemple la possibilité de mettre l’Actif K.O. ce tour, les dégâts nécessaires, les Énergies manquantes pour une attaque et l’écart de Récompenses. | Entrées supplémentaires de l’encodeur d’observations. |
| `evaluate(observation)` → Φ | Qualité de la position pour l’observateur (section 2). | Façonnage de la récompense par `γ·Φ(s') − Φ(s)`, qui préserve la politique optimale, et préentraînement de la tête de valeur en ajustant Φ au logit de la probabilité de victoire. |
| `score(option, observation)` | Une valeur par option légale (section 3.5). | Clonage comportemental sur `softmax(scores / temperature)`, puis divergence KL vers la politique clonée, dont le poids décroît jusqu’à zéro en début d’entraînement. |

Deux règles en découlent.

- **Même accès à l’information.** L’élève ne peut imiter un enseignant qui voit des informations cachées.
- **Scores souples.** Une action à éviter reçoit un score fortement négatif. PPO peut passer outre.

### Modèles de cartes et profils de deck

Le planificateur et greedy utilisent les mêmes modèles de cartes. Chaque extension dans `ptcg_rl/heuristic/cards/` enregistre ses modèles via `registry.py`. Un modèle de Dresseur décrit les résultats possibles après que la carte a quitté la main. Un modèle de pouvoir renvoie les positions obtenues en l’utilisant. Le moteur indique à l’heuristique à quel moment le pouvoir se déclenche. Les dégâts des attaques sont traités séparément des effets comme la pioche, ce qui permet au calendrier d’attaques de les estimer sans simuler le tour jusqu’au bout. Les choix consécutifs utilisent le type et la source de la décision. Pour Agility et Thundershock, seuls les dégâts imprimés comptent encore dans l’heuristique.

Un profil dans `ptcg_rl/decks/` définit la valeur de chaque carte du deck, les décisions de mise en place et la stratégie. Chaque camp d’une position possède son propre profil, choisi à partir des noms publics des decks. Le profil de l’observateur fixe les poids de Φ. Un profil peut renvoyer une sous-classe via `against(opponent_deck)` pour appliquer un ajustement mesuré sur le matchup. Les paramètres explicites, par exemple `greedy:hand=0.5,stump_rule=0`, priment sur les réglages par défaut du profil.

`tests/test_card_coverage.py` vérifie les modèles et les valeurs pour chaque deck. `tests/test_profiles.py` applique deux stratégies aux mêmes cartes pour vérifier que chaque main et chaque plateau sont évalués du point de vue du bon camp.

## 1. Informations disponibles

En plus du plateau, des mains et des défausses, `observe()` fournit les champs suivants à l’heuristique.

| Champ | Signification |
|---|---|
| `opponent.energy_attached`, `supporter_played`, `stadium_played`, `retreated` | Indicateurs du tour en cours ou du dernier tour adverse. Pendant notre tour, ils indiquent ce que l’adversaire a fait au tour précédent. |
| `opponent.known_hand` | Cartes que nous avons vues entrer dans sa main. Les recherches révèlent la carte trouvée (Prof. Elm, Holon Mentor, Scott, Holon Transceiver), et Super Scoop Up, Holon's Castform et Devo Flash renvoient des cartes visibles. Une carte piochée ou une Récompense prise est cachée. |
| `opponent.unseen_cards` | Décompte `{name: count}` des cartes adverses que nous ne pouvons pas localiser, dans la partie inconnue de sa main, le deck et les Récompenses. En match miroir, les deux listes sont publiques. On soustrait donc les cartes visibles à sa liste. |
| `me.unseen_cards` | Décompte `{name: count}` de mon deck et de mes Récompenses réunis. |
| `me.prize_cards` | Mes Récompenses sous forme de `{name: count}` après une recherche dans mon deck. Vaut `None` auparavant. Un bon joueur mémorise le deck à la première recherche et déduit les Récompenses par soustraction. Le deck est alors `unseen_cards − prize_cards`. |
| `me.limbo`, `opponent.limbo` | Cartes jouées dont l’effet est en cours de résolution. |
| `turn_played`, `turn_evolved` de chaque Pokémon | Permettent de déterminer si le Pokémon peut évoluer ce tour. |
| `powers_locked` pour chaque camp | Shield Beam bloque les Poké-Powers maintenant et pendant le prochain tour de ce joueur. |
| `protected` de chaque Pokémon | Agility le protège des attaques pendant ce tour et le suivant. Auparavant, l’indicateur restait vrai après la fin de la protection. |

## 2. Évaluation de la position Φ

```
Φ = Σᵢ wᵢ · log( max(mineᵢ, ε) / max(theirsᵢ, ε) )
```

- **Moyenne géométrique de rapports.** Φ est le logarithme d’une moyenne géométrique pondérée des rapports entre mes valeurs et celles de l’adversaire. Une composante proche de zéro tire donc tout le score vers le bas.
- **Antisymétrie.** Mon Φ = −Φ pour l’adversaire.
- **Plancher ε.** Il maintient un score fini pour les mauvaises positions et permet au planificateur de les classer.
- **Poids.** Les wᵢ des composantes seront ajustés (section 6). En attendant, ils valent 1 pour les Récompenses, 0,1 pour la main et 1 pour le plateau, d’après les essais contre random (section « Agent greedy » ci-dessous). Les valeurs en points à l’intérieur d’une composante sont fixées à la main.

Unité de mesure → **1 Récompense = 20 points = 5 marqueurs de dégâts** (4 points par marqueur).

### 2.1 Récompenses et progression

Les dégâts sur le plateau comptent comme une progression vers les Récompenses. Un K.O. ne réduit donc jamais le score.

```
progress(Pokémon) = prize_value × points(damage) / points(HP)
points(d)         = 4 per counter in d
                    + 3 when 20 < HP left < 50   (6 for an ex)
                    + 4 when HP left ≤ 20        (8 for an ex)
                    (one bonus at most: they don't add up)
need(player)      = prizes left to take − progress on the opposing Pokémon
component         = log( need(opponent) / need(me) )
```

Au K.O., la progression atteint la valeur de la Récompense, ce qui assure une transition continue. Les bonus à l’approche du K.O. favorisent les dégâts concentrés sur un Pokémon presque K.O. par rapport aux dégâts répartis. Jolteon ★ et Absol ex sont puissants, mais dispersent leurs dégâts.

Les dégâts sur mes Pokémon comptent aussi, comme progression pour l’adversaire.

### 2.2 Main

La valeur de la main est la somme des valeurs des cartes ci-dessous. Elles dépendent du plateau et les pénalités de besoin s’appliquent en plus.

| Carte | Valeur |
|---|---|
| Absol ex | 7 |
| Rayquaza ex δ | 7, ou 9 si nous sommes derrière ou sur le point de l’être aux Récompenses. Nous avons alors plus de Récompenses à prendre que l’adversaire (condition de Rage Aura), ou autant alors qu’il dispose d’une menace de niveau 1 capable de mettre notre Actif K.O. |
| Eevee | 7 |
| Jirachi ex | 2 |
| Jolteon ★ | 5 |
| Lickitung δ | 3 |
| Mew ex | 3 |
| Jolteon ex, Vaporeon ex, Espeon ex | 5 |
| Professor Elm's Training Method | 5, ou 7 si nous avons besoin d’une Évolution au prochain tour |
| Mary's Request | 5 |
| Holon Mentor | 6, ou 4 si Eevee et Absol ex sont déjà en jeu, ou 7 si nous n’avons encore joué aucun Supporter de la partie |
| Holon Scientist | −1 + 2 par carte qu’il ferait piocher (3 cartes → 5) |
| Holon Adventurer | 5 |
| Scott | 5 |
| Holon Transceiver | 7 |
| Super Scoop Up | 6 + 3 × dégâts / PV de notre Pokémon ex le plus endommagé parmi ceux qui n’attaqueront pas ce tour, Actif compris (jusqu’à 9 quand il est sur le point d’être mis K.O.) |
| Windstorm | 3, ou 6 si Giant Stump nous empêche de poser sur le Banc un Pokémon de base que nous voulons jouer |
| Giant Stump | 3, ou 6 si un joueur a au moins 4 Pokémon en jeu. *(Proposition)* Prendre 6 + 3 × dégâts / PV de notre Pokémon de Banc le plus endommagé si cette valeur est supérieure, sur le même principe que Super Scoop Up |
| Holon's Castform (comme Énergie) | 10 |
| Holon's Voltorb (comme Énergie) | 4 |
| Multi Energy | 8 |
| Darkness Energy | 6 |
| Lightning Energy | 5 |
| Psychic Energy | 4 |

La valeur de Super Scoop Up et de Giant Stump fondée sur les dégâts compte uniquement au-delà de l’horizon de planification. Lorsque le planificateur regarde jusqu’à la fin de notre prochain tour, le renvoi en main ou la défausse apparaît directement dans Φ, car les dégâts sortent de la progression adverse vers les Récompenses.

**Pokémon de base redondants.** Un Pokémon de base en main vaut 1 lorsque le Banc est plein ou que deux exemplaires sont déjà en jeu.

Pénalités de besoin.

- −10 si aucun Supporter ne sera disponible à la prochaine occasion d’en jouer un.
- −10 si aucune Énergie ne sera disponible au prochain attachement.
- −5 par carte manquante pour atteindre 6 dans notre deck *(proposition pour le 5)*. L’épuisement du deck est rare dans ce matchup, dont les parties se terminent aux Récompenses, mais doit être anticipé. Cette pénalité remplace une composante de taille du deck dans Φ.

Exemplaires.

- *(Proposition)* Le k-ième exemplaire d’une carte compte pour (1/2)^(k−1) de sa valeur. Le quatrième Transceiver vaut donc moins de 7.

Main adverse.

- Les cartes de `known_hand` comptent à leur propre valeur.
- Chaque carte inconnue vaut la moyenne des cartes de `unseen_cards` de l’adversaire.

**Jouer une carte** transfère de la valeur de la main vers le plateau. Le planificateur compare Φ avant et après le coup, ce qui prend en compte le compromis. Pour que l’heuristique cesse de garder en main un Pokémon de base, il doit valoir davantage sur le Banc que dans la main.

**Choisir une carte lors d’une recherche** s’appuie sur la valeur marginale `Φ(with the card in hand) − Φ(without)`. Elle dépend de l’état par construction. Jolteon ex ne vaut beaucoup qu’avec Eevee en jeu, via le facteur d’évolution de la section 2.3.

### 2.3 Menaces sur le plateau

Une **menace** est un Pokémon qui pourra bientôt attaquer.

| Niveau | Signification | Poids |
|---|---|---|
| Niveau 1 | Peut attaquer ce tour | 1 |
| Niveau 2 | Il manque une Énergie | γ |
| Niveau 3 | Il manque deux Énergies | γ² |

γ reste à régler. Il démarre à 0,5.

Valeur d’une attaque.

- 1 000 si elle prend les dernières Récompenses. Le planificateur joue directement ce coup gagnant et Φ le représente par une grande valeur finie.
- Sinon, 20 points par Récompense de progression *ajoutée* (section 2.1). Un K.O. ajoute la part qui n’était pas déjà comptée par les dégâts, et les dégâts ajoutent leur part des Récompenses. C’est le réglage par défaut (`attack_value=marginal`). La première table comptait 20 par Récompense prise plus 4 par marqueur de dégâts (`attack_value=printed`). Comme la composante Récompenses comptabilisait déjà les dégâts sur le plateau, une cible proche du K.O. comptait deux fois et greedy retardait un K.O. disponible.

Pour un Pokémon de base qui doit évoluer pour attaquer, on applique un **facteur d’évolution**.

| Situation | Facteur |
|---|---|
| L’Évolution est absente de la main | 0,5 |
| Elle est en main, mais il faut attendre le prochain tour pour évoluer | 0,75 |
| Un Prof. Elm suffit à l’obtenir (Elm en main et possibilité de jouer un Supporter ce tour) | 0,8 |
| Elle est en main et conservée pour utiliser son Poké-Power au meilleur moment | 1 |

**Le nombre de menaces de niveau 1 utiles dépend de l’Énergie en main.** Avec beaucoup d’Énergie, un attaquant prêt suffit. Mieux vaut laisser les autres à une Énergie de leur attaque, car charger entièrement le deuxième gaspille de l’Énergie. Avec une seule Énergie en main, un deuxième attaquant prêt permet de continuer à attaquer au tour suivant si le premier est mis K.O.

Les menaces sont donc évaluées par un **calendrier d’attaques** sur les H prochains tours (H = 3).

- Ressources d’Énergie → un attachement par tour, avec les Énergies en main en priorité, puis la pioche attendue selon la proportion d’Énergies dans `unseen_cards`.
- À chaque tour, le meilleur attaquant prêt attaque.
- Un attaquant susceptible d’être mis K.O. par la réponse adverse peut disparaître selon sa probabilité de survie (section 4).
- Valeur = Σₜ γᵗ × valeur de l’attaque au tour t.

Les niveaux ci-dessus correspondent au cas le plus simple de ce calendrier.

Risque de manquer de Pokémon → −20 lorsqu’il ne reste qu’un Pokémon en jeu et aucun Pokémon de base en main. Ce terme est passé de la main au plateau.

**Énergie restante.** 8 points par carte Énergie encore disponible (attachée, en main ou non localisée). L’attachement la conserve. La défausser pour battre en retraite ou pour Thunder Blast la consomme. Cette mesure a corrigé la boucle de retraites et apporté le plus gros gain contre random.

**Emerge Charge (Flygon EX uniquement).** La valeur des cartes défaussées compte au plus une Boost Energy, trois React Energy et deux Rainbow Energy ou Lightning Energy au total. Holon's Castform et Holon's Magnemite ne peuvent pas être récupérés. Le responsable du projet a choisi des valeurs provisoires de 4 points de plateau par carte admissible pour compenser `energy_left`, auxquels s’ajoutent 4 points (`emerge_charge_bonus`) si le joueur a déjà attaché une Énergie ou dispose encore d’une Énergie connue avec une cible légale. En l’absence de cette possibilité, seule la compensation s’applique. Si elle est présente, six cartes admissibles donnent 48 points de plateau bruts, dont 24 points de compensation. Récupérer une carte retire sa contribution au fur et à mesure que la défausse change.

Les plafonds estiment les ressources disponibles sur plusieurs évolutions à venir. Emerge Charge attache au plus deux cartes par évolution. La prime est un potentiel calculé sur l’ensemble de la réserve actuelle. Perdre la dernière option d’attachement légale peut donc changer cette prime pour plusieurs cartes à la fois. Le plan compare les attaques possibles aux autres attachements selon Φ. Une prime positive ne garantit pas une défausse particulière et ne force pas l’attaque.

## 3. Plan du tour

L’heuristique fixe un objectif pour le tour et joue les cartes qui permettent de l’atteindre.

### 3.1 Nouvel Actif après un K.O.

Lorsqu’une attaque adverse ou un effet de fin de tour impose de choisir un nouvel Actif, avancer le modèle jusqu’à notre tour pour chaque Actif possible. Réinitialiser les indicateurs du tour, dont celui de l’attachement, puis piocher une carte inconnue, sauf si celle du dessus du deck est déjà connue. Le réglage par défaut `plan_depth=1` peut alors anticiper un attachement suivi d’une attaque. Un K.O. provoqué par un pouvoir en cours de tour conserve le joueur actif et le tour en cours. L’indicateur public `turn_ending` dans la décision de choix d’un nouvel Actif distingue ces cas.

Le plan gagnant est prioritaire sur le bonus de retraite gratuite. En son absence, la préférence existante pour une retraite gratuite s’applique. Ces règles couvrent aussi bien un Flygon ex qui peut gagner avec Boost Energy et Dragon Claw qu’une Nidoqueen δ qui peut gagner avec Boost Energy et Vengeance.

### 3.2 Plans candidats

Les **plans d’attaque** partent de chaque menace de niveau 1 ou 2 que les Énergies en main permettent de faire attaquer ce tour.

- **Pokémon accessibles.** Les Pokémon que l’on peut chercher via Prof. Elm ou Holon Mentor sont inclus. Avec un Eevee en jeu qui a une Énergie et Elm en main, Jolteon ex, Vaporeon ex et Espeon ex sont tous candidats.
- **Retraite.** Un Pokémon du Banc est candidat seulement si l’Actif peut battre en retraite, attachement du tour compris. Φ tient compte de la menace perdue avec l’Énergie défaussée.
- **Poké-Powers.** Chaque plan est essayé avec et sans chaque combinaison de Poké-Powers qu’il peut déclencher (Evolutionary Thunder, Cursed Eyes), en utilisant Elm et Mentor pour les obtenir.

**Défense par sacrifice.** Envoyer en Actif un Pokémon qui n’attaquera pas et sera probablement mis K.O. ce tour ou le suivant.

**Défense par retrait.** Envoyer un Pokémon qui survit à l’attaque et le retirer ensuite sans céder de Récompense.

- **Giant Stump** (en main ou dans le deck avec Scott en main) le défausse depuis le Banc. Les dégâts qu’il subit au prochain tour adverse sont ignorés.
- **Super Scoop Up** le renvoie en main au prochain tour. Ses dégâts sont pondérés par la probabilité d’obtenir au moins un résultat face, 1 − 0.5ⁿ avec n Super Scoop Up.

### 3.3 Choix

Le plan retenu maximise Φ après notre tour et la réponse adverse attendue (section 4).

La suite consiste à chercher plus loin, jusqu’à la fin de notre prochain tour. La courbe en fonction de la profondeur (section 6) permettra de mesurer le gain éventuel.

### 3.4 Exécution

1. Jouer les coups du plan dans l’ordre Supporter, Énergie, retraite, évolution, attaque.
2. Jouer d’abord les Supporters de pioche, car ils lèvent l’incertitude. Replanifier après tout événement aléatoire (pioche, recherche, lancer de pièce) en tenant compte du fait que le Supporter a été joué.
3. Utiliser les actions du tour qui ne font pas partie du plan pour préparer la suite. Attacher l’Énergie là où elle renforce le plus les menaces, en écartant les Pokémon qui seront mis K.O. ce tour.

### 3.5 Scores des options pour le clonage comportemental

Les actions principales prennent la valeur du meilleur plan qui commence par chaque option. La mise en place, les choix de quantité et certains choix consécutifs suivent leurs propres règles. L’échelle des scores dépend du type de décision.

**Faire évoluer avant la fin du tour.** Tous les profils greedy utilisent `evolve_before_ending=1` par défaut. Si attaquer ou passer arrive en tête, privilégier l’évolution admissible la mieux classée. Une attaque immédiatement gagnante reste prioritaire. Pour l’évolution de l’Actif, comparer les dégâts maximaux immédiatement infligeables à l’Actif adverse, plafonnés à ses PV restants. Si ces dégâts baissent, l’évolution suit la planification habituelle. Les évolutions ordinaires sont admissibles. Un raccourci consommable l’est si son meilleur résultat projeté atteint le Niveau 2. Un raccourci vers le Niveau 1 reste disponible dans la planification ordinaire. La priorité utilise la valeur représentable qui suit immédiatement le score de fin retenu. Elle change donc l’argmax sans introduire de poids calibré, avec un effet négligeable sur le softmax. `evolve_before_ending=0` désactive cette priorité.

**Défausse avant une recherche.** Pour choisir de jouer Holon Mentor ou Holon Researcher, décider quelle carte défausser et choisir les cartes à prendre, maximiser le Φ de fin de tour planifié après la recherche. Pour chaque défausse, énumérer les combinaisons légales en autorisant les exemplaires multiples et l’arrêt anticipé. Mentor prend jusqu’à trois Pokémon de base à 100 PV maximum chacun. Researcher prend au plus une carte admissible. Le poids habituel de 0,1 pour la main s’applique avec les composantes de plateau et de Récompenses.

Le planificateur suit un seul chemin glouton sur au plus `plan_depth` actions supplémentaires et conserve la meilleure fin rencontrée. À profondeur 2, il peut poser Nidoran ♀ δ sur le Banc et jouer Rare Candy pour obtenir Nidoqueen δ avant d’attaquer. Lorsqu’une recherche survient dans une action future simulée, ses résultats sont classés par Φ immédiat pour éviter de relancer le planificateur récursivement. L’agent recalcule le plan complet à la prochaine décision réelle. Voir [l’expérience de clonage](rl-memo.fr.md#profondeur-de-planification-de-lenseignant).

Avant la première recherche, l’estimation considère les exemplaires non localisés comme disponibles, dans la limite de la taille du deck. Une fois les Récompenses connues, elles sont exclues. Chaque choix réel tient compte des cartes déjà prises, qui se trouvent temporairement hors de la main et du deck. Les égalités suivent l’ordre des options. L’ancien réglage `mentor_discard=before_search` reste disponible. Les mesures précédentes avec `after_search` utilisaient des estimations séquentielles de Φ global et précèdent cette modification.

### 3.6 Deux options indépendantes pour la collecte

Les deux options sont désactivées par défaut. Régler les booléens de `greedy_teacher` dans la [recette](../configs/README.fr.md) pour la collecte et ceux de `train.greedy_eval` pour l’évaluation PPO. Un réglage explicite dans la chaîne d’un agent est prioritaire. Garder les mêmes adversaires d’évaluation pour comparer les variantes.

| Variante | Agent |
|---|---|
| Référence | `greedy` |
| Défausse prioritaire seule | `greedy:priority_discards=1` |
| Présélection de la défausse de Mentor seule | `greedy:fast_mentor_discard=1` |
| Les deux | `greedy:priority_discards=1,fast_mentor_discard=1` |

**Priorités de défausse de Holon Mentor (`priority_discards`).** Les règles suivantes s’appliquent en simulation et lors de la défausse réelle, dans les deux modes de `mentor_discard`, uniquement contre Absolutions et Flygon ex. Elles ne changent pas la sélection des Pokémon.

- **Absolutions** privilégie Windstorm si Giant Stump est absent, puis Espeon ex.
- **Flygon ex** privilégie une carte Énergie récupérable par Emerge Charge, puis Windstorm. Parmi les Énergies admissibles, Greedy défausse celle de plus faible valeur selon le profil Flygon, puis la première en main à égalité. Avant l’attachement du tour, il conserve au moins un attachement légal sur le plateau actuel si possible, y compris lors de la recherche ordinaire en l’absence de Windstorm. Deux exemplaires comptent séparément. Les Pokémon de Holon attachables peuvent assurer cet attachement mais ne figurent pas parmi les Énergies à défausser en priorité. Une évolution ou une pioche future ne compte pas.

Sans priorité applicable, Greedy compare les défausses restantes. Ces priorités sont des hypothèses stratégiques à tester.

**Présélection de la défausse (`fast_mentor_discard`).** Pour Holon Mentor uniquement, Greedy applique les priorités du matchup si elles sont activées, puis protège le dernier attachement légal du tour et les évolutions présentes en un seul exemplaire en main. Si ces protections se contredisent, il conserve l’attachement. Si seules des évolutions uniques restent candidates, il les compare. Les doublons restent disponibles et une défausse obligatoire reste toujours possible.

Greedy choisit la carte qui laisse le meilleur Φ immédiat après la défausse, avant de chercher les Pokémon. À égalité, la première carte en main l’emporte. Il explore ensuite toutes les combinaisons légales de zéro à trois Pokémon pour cette seule défausse. Cette règle s’applique en simulation et lors des choix réels. Elle prend le dessus sur `mentor_discard=before_search`, qui chercherait les Pokémon un par un. Elle peut manquer une synergie qui apparaît seulement après la recherche.

## 4. Modèle de l’adversaire

**Son prochain tour** est simulé avec les cartes que nous lui connaissons (`known_hand`). Pour chaque carte cachée, la probabilité qu’elle soit une Énergie ou un Supporter vient de `unseen_cards`, avec un ajustement pour la taille de sa main.

**Inférence d’après son dernier tour.**

- S’il n’a attaché aucune Énergie, supposer qu’il n’en avait pas en main. Seule la carte qu’il pioche au prochain tour peut en être une.
- Appliquer le même raisonnement aux Supporters.

**Épuisement des ressources.** Un adversaire qui n’a joué aucun Supporter au dernier tour risque de manquer bientôt de ressources. Éviter de renouveler sa main avec Evolutionary Swirl de Vaporeon ex. *(Implémenté via `swirl_rule=1`, désactivé par défaut. L’adversaire a souvent un Supporter malgré tout, voir le tableau de la troisième partie.)*

## 5. Modèle de transition

**D’abord un modèle analytique.** Le planificateur applique l’attachement, l’évolution, la retraite et les dégâts d’attaque à une copie légère de l’observation, à partir des données des cartes (coûts, PV, dégâts et Faiblesse). La vitesse compte, car le clonage comportemental demande des millions de décisions.

**Un moteur complet ensuite.** La profondeur 2 et les recherches de PPO nécessiteront un véritable `Game` reconstruit avec les informations du joueur, en échantillonnant les cartes cachées dans `unseen_cards`. `Game.clone()` rejoue la graine réelle et révélerait donc l’ordre du deck.

## 6. Ajustement et mesures

- **Poids.** Jouer des parties heuristiques, enregistrer les composantes à la fin de chaque tour et ajuster une régression logistique sur le vainqueur. Les wᵢ font de Φ le logit de la probabilité de victoire. Ajouter une courbe de calibration (taux de victoire prédit et observé) au document.
- **Courbes.** Mesurer les taux de victoire contre random, greedy contre le planificateur, aux profondeurs 0 / 1 / 2 et pour plusieurs valeurs de γ. Utiliser `ptcg_rl.arena.play_match` pour toutes ces mesures.

98,8 % des parties aléatoires se terminent par épuisement du deck. Le joueur à qui il reste le plus de cartes gagne, et l’écart de taille des decks prédit le vainqueur avec une AUC de 0,87 au tour 40. Les valeurs de la main et du plateau prédisent au contraire la défaite (AUC de 0,38 à 0,48 entre les tours 10 et 40), car une grande main et un plateau rempli indiquent que le joueur a davantage pioché. L’ajustement et les courbes exigent donc des parties jouées par l’heuristique.

## 7. Ordre d’implémentation

1. Champs d’observation de la section 1 (fait).
2. Caractéristiques et Φ avec les tables ci-dessus (fait dans `ptcg_rl/heuristic/`, 0,3 ms par évaluation).
3. Agent greedy qui maximise Φ après l’action (fait avec `GreedyAgent`, voir ci-dessous).
4. Planificateur du tour.
5. Réponse adverse, puis courbe en fonction de la profondeur.
6. Ajustement des poids et calibration.

## Notes d’implémentation (étape 2)

Le code réside dans `ptcg_rl/heuristic/`.

- `position.py` construit un modèle de position à partir de l’observation.
- `attacks.py` calcule le coût des attaques, l’Énergie manquante et les dégâts par cible.
- `evaluation.py` fournit Φ et `features()`.

Choix effectués dans le code.

- **Les bonus requièrent des dégâts.** Les bonus de proximité du K.O. de la section 2.1 s’appliquent aux Pokémon endommagés. Sinon, un Holon's Voltorb intact (40 PV) compterait déjà dans la progression vers les Récompenses.
- **Effets des attaques.** Seuls les dégâts entrent dans le score. La Paralysie de Thundershock, l’Énergie défaussée par Thunder Blast, le blocage de Shield Beam, la pioche et les recherches sont ignorés.
- **Les ressources d’Énergie sont comptées en unités, avec contrôle du type pour l’attachement du tour.** Pour nos Pokémon, une attaque à une Énergie n’est prête ce tour que si une carte en main couvre son coût. Les tours suivants supposent que l’Énergie à venir a le bon type. Avant ce contrôle, une Darkness Energy en main faisait paraître disponible chaque tour Delta Mind (Psy) de Lickitung δ, et greedy reculait sans cesse pour le faire entrer en Actif.
- **Dégâts adverses.** La meilleure attaque adverse est celle qu’un Pokémon peut utiliser avec au plus une Énergie de plus (zéro si l’adversaire n’en a probablement aucune). Elle est appliquée à chaque tour, de manière déterministe.
- **Premier attaquant.** Un Pokémon du Banc ne peut attaquer en premier que si l’Actif peut battre en retraite (attachement du tour compris) ou sera d’abord mis K.O.
- **Condition « ne sera pas l’attaquant principal » pour Super Scoop Up.** Elle écarte le premier attaquant du calendrier. Un Actif endommagé qui n’attaquera pas reste éligible. Le renvoyer en main libère la place pour l’attaquant suivant.
- **Condition « premier Supporter joué dans la partie » de Holon Mentor.** Elle signifie que nous n’avons pas encore joué de Supporter.
- **Planchers.** ε vaut 1 point pour la main et le plateau, et 0,05 pour les Récompenses à prendre.

## Agent greedy (étape 3)

`ptcg_rl/agents/greedy.py` s’appuie sur `ptcg_rl/heuristic/forward.py`.

- **Méthode.** À chaque décision, l’agent applique chaque option à une copie de la position et joue celle qui maximise le Φ obtenu (l’espérance de Φ si un lancer de pièce décide de l’issue).
- **Choix à l’intérieur d’une option.** Si une option contient ses propres choix (carte à chercher, Poké-Power ou cible de Snap Tail), son évaluation retient le meilleur choix.
- **Pioches cachées.** Une carte piochée est une carte inconnue en main, évaluée à la moyenne des cartes non localisées.
- **Règles de mise en place.** Φ n’est pas encore défini. Des règles tranchent.
  - Actif → le plus de PV pour la plus faible valeur en main.
  - Banc → tous les Pokémon de base sauf Holon's Castform et Holon's Voltorb.
- **Nombre de cartes piochées** (Delta Draw, pioches supplémentaires après mulligan). La pioche s’arrête quand il reste 6 cartes dans le deck.
- **Scores.** `option_scores()` renvoie un score par option que le clonage comportemental pourra réutiliser.
- **Une partie gagnée vaut Φ = ±100.** Ce score dépasse celui de toute position en cours. Un K.O. gagnant est donc toujours joué.

Contre random (400 parties), **78,0 % ± 4,1 %**, 4,4 Récompenses prises par partie contre 0,1, environ 1,3 s par partie sur un cœur (6 parties/s sur 8 processus). **Toutes les défaites viennent de l’épuisement du deck.** Les parties rejouées révèlent deux défauts.

1. **Pioche excessive.** Chaque carte en main ajoute de la valeur. Piocher paraît donc toujours avantageux, ce qui conduit à jouer Lap Up au lieu d’attaquer ou à chercher trois Pokémon de base à chaque Holon Mentor. La pénalité de −5 par carte sous 6 arrive trop tard.
2. **Énergie gaspillée en retraites.** L’agent change sans cesse de Pokémon Actif pour placer le plus robuste devant l’attaque attendue. L’Énergie défaussée coûte peu en Φ, car le calendrier attribue peu de valeur à une Énergie attachée à un Pokémon loin de pouvoir attaquer. Lors d’une défaite, il a battu en retraite 12 fois et pris zéro Récompense en 44 tours.

### Pourquoi il cesse d’attaquer — analyse d’une boucle de retraites (graine 5, greedy en place 1, tours 20 à 30)

1. **Absol ex n’a plus d’Énergie.** Elle a été défaussée lors de retraites précédentes.
2. **Le calendrier choisit Lickitung δ.** Delta Mind peut mettre K.O. le Rayquaza ex δ adverse (20 PV restants) où qu’il se trouve, pour 2 Récompenses. La Darkness Energy en main semblait payer le coût Psy de Delta Mind, car les types étaient ignorés. Le contrôle a depuis été ajouté pour l’attachement du tour.
3. **Greedy fait battre Absol ex en retraite au profit de Lickitung**, en défaussant l’Énergie qu’il vient d’attacher.
4. **Lickitung joue ensuite Lap Up au lieu du K.O.** Avec 20 PV, Rayquaza compte déjà pour 85 % de ses 2 Récompenses dans la progression, *et* comme K.O. à 40 points dans les menaces. Le K.O. ajoute les derniers 15 % de progression et supprime la menace de 40 points. Φ préfère donc garder le K.O. disponible et piocher.
5. **Au tour suivant**, Absol ex, plus robuste, repasse devant l’attaque à venir et la boucle recommence.

Modifications qui ont suivi.

- Vérifier le type de l’attachement du tour (notes d’implémentation).
- Donner une valeur de 1 aux Pokémon de base redondants en main (section 2.2).
- Ajouter le réglage `attack_value=marginal`. Une attaque vaut la progression qu’elle *ajoute* (20 points par Récompense), pour éviter de recompter des dégâts déjà inclus dans la composante Récompenses. À ce stade, le premier tableau reste le réglage par défaut (`printed`).
- Compter l’Énergie encore disponible dans le score du plateau (ci-dessous).

### Réglages contre random (300 parties par ligne, ± représente la marge à 95 %)

Le poids de la main a été réduit pour déterminer quelle valeur met fin à la pioche excessive. Toutes les défaites restent dues à l’épuisement du deck.

| Poids de la main | Valeur des menaces | Victoires (%) | ± | Défaites par épuisement du deck | Récompenses par partie |
|---|---|---|---|---|---|
| 1 | printed | 76,7 | 4,8 | 70 | 4,35 |
| 0,5 | printed | 79,7 | 4,6 | 61 | 4,39 |
| 0,25 | printed | 84,3 | 4,1 | 47 | 4,25 |
| 0,1 | printed | 82,7 | 4,3 | 52 | 4,25 |
| 1 | marginal | 72,0 | 5,1 | 84 | 4,00 |
| 0,5 | marginal | 81,0 | 4,4 | 57 | 4,49 |
| 0,25 | marginal | 82,0 | 4,3 | 54 | 4,35 |
| 0,1 | marginal | 86,3 | 3,9 | 41 | 4,57 |

Un poids de main de 0,25 ou moins est nettement meilleur que 1. Entre 0,25 et 0,1, ainsi qu’entre les deux valeurs de menace, les écarts restent dans la marge.

L’idée suivante a été de compter l’Énergie restante dans le plateau. Chaque carte Énergie encore disponible (attachée, en main ou non localisée) ajoute des points au plateau. Attacher conserve le décompte et battre en retraite le réduit.

| Points par Énergie | Poids de la main | Valeur des menaces | Victoires (%) | ± | Défaites par épuisement du deck | Récompenses par partie | Tours |
|---|---|---|---|---|---|---|---|
| 0 | 0,25 | printed | 84,0 | 4,1 | 48 | 4,22 | 30,7 |
| 1 | 0,25 | printed | 87,3 | 3,8 | 38 | 4,56 | 27,9 |
| 2 | 0,25 | printed | 90,7 | 3,3 | 28 | 4,76 | 26,7 |
| 4 | 0,25 | printed | 92,3 | 3,0 | 23 | 4,78 | 25,6 |
| 8 | 0,25 | printed | 91,7 | 3,1 | 25 | 4,96 | 25,6 |
| 16 | 0,25 | printed | 95,0 | 2,5 | 15 | 5,09 | 26,7 |
| 0 | 0,1 | marginal | 86,0 | 3,9 | 42 | 4,56 | 31,5 |
| 1 | 0,1 | marginal | 91,7 | 3,1 | 25 | 4,78 | 26,5 |
| 2 | 0,1 | marginal | 93,0 | 2,9 | 21 | 4,79 | 24,9 |
| 4 | 0,1 | marginal | 97,0 | 1,9 | 9 | 5,01 | 22,4 |
| 8 | 0,1 | marginal | 98,0 | 1,6 | 6 | 5,03 | 21,2 |
| 16 | 0,1 | marginal | 98,0 | 1,6 | 5 | 5,12 | 22,6 |

- **L’Énergie restante apporte le plus gros gain.** Les défaites par épuisement du deck passent de 42 à 6 et les parties raccourcissent d’un tiers.
- **La valeur marginale des menaces est meilleure quand l’Énergie est comptabilisée.** 97 à 98 %, contre 92 à 95 %.
- **Random ne départage plus les réglages.** À partir de 8 points, les écarts restent dans la marge. Les prochaines comparaisons opposeront des variantes de greedy.

### Comparaison en match miroir contre la première heuristique

La première heuristique est figée sous le nom de `greedy_v1` (`ptcg_rl/heuristic_v1/`, `ptcg_rl/agents/greedy_v1.py`, commit 1417487), afin de mesurer chaque version ultérieure contre le même adversaire. Chaque ligne oppose le greedy actuel, avec un seul réglage modifié, à `greedy_v1` sur 400 parties et les mêmes graines. Le témoin utilise des réglages identiques des deux côtés.

| Réglage | Victoires (%) | ± | Récompenses prises / concédées | Tours | Fins par épuisement du deck |
|---|---|---|---|---|---|
| (témoin) | 52,8 | 4,9 | 3,75 / 3,59 | 24,5 | 29 |
| hand=0.05 | 49,5 | 4,9 | 3,60 / 3,67 | 23,1 | 15 |
| hand=0.2 | 45,5 | 4,9 | 3,54 / 3,83 | 25,0 | 32 |
| prizes=0.5 | 52,0 | 4,9 | 3,76 / 3,60 | 25,4 | 33 |
| prizes=2 | 48,0 | 4,9 | 3,48 / 3,71 | 23,9 | 29 |
| board=0.5 | 46,8 | 4,9 | 3,47 / 3,79 | 24,5 | 24 |
| board=2 | 54,0 | 4,9 | 3,73 / 3,47 | 24,4 | 34 |
| gamma=0.3 | 51,7 | 4,9 | 3,69 / 3,62 | 24,5 | 27 |
| gamma=0.7 | 51,2 | 4,9 | 3,74 / 3,74 | 24,4 | 25 |
| horizon=2 | 49,8 | 4,9 | 3,58 / 3,67 | 24,9 | 41 |
| horizon=4 | 55,5 | 4,9 | 3,87 / 3,52 | 24,4 | 25 |
| energy_left=4 | 51,2 | 4,9 | 3,74 / 3,61 | 24,8 | 33 |
| energy_left=16 | 51,5 | 4,9 | 3,69 / 3,71 | 24,4 | 26 |
| copy_discount=0.25 | 50,7 | 4,9 | 3,66 / 3,59 | 24,6 | 32 |
| copy_discount=1 | 50,0 | 4,9 | 3,56 / 3,54 | 23,7 | 31 |
| need_penalty=5 | 51,2 | 4,9 | 3,64 / 3,65 | 24,8 | 32 |
| need_penalty=20 | 45,8 | 4,9 | 3,60 / 3,82 | 25,3 | 33 |
| low_deck=0 | 52,8 | 4,9 | 3,74 / 3,58 | 24,4 | 33 |
| low_deck=15 | 53,0 | 4,9 | 3,73 / 3,62 | 24,5 | 29 |
| points_floor=5 | 50,2 | 4,9 | 3,69 / 3,66 | 24,5 | 36 |

**Tous les résultats restent dans la marge du témoin.** Près de ces valeurs par défaut, le réglage des paramètres change peu les résultats. Les gains restants doivent venir de meilleures décisions. Les valeurs par défaut sont conservées.

### Améliorations contre la première heuristique

L’objectif est d’augmenter le taux de victoire contre `greedy_v1`, en testant une idée à la fois, chaque idée venant de parties observées. Chaque ligne correspond à 400 parties contre `greedy_v1` sur les mêmes graines, avec la marge à 95 % après ±, et conserve les modifications des lignes précédentes.

| Changement | Observation à l’origine du changement | Victoires contre `greedy_v1` (%) |
|---|---|---|
| Témoin | — | 52,8 ± 4,9 |
| Comparer les options en fin de tour | 62 % des attaques précédaient l’attachement du tour. Une attaque met fin au tour et était comparée à des positions où le tour continuait | 62,7 ± 4,7 |
| Compter l’Énergie attachée dans le plateau (8 points par carte) | 43 % des attaques précédaient encore l’attachement et des tours se terminaient avec de l’Énergie en main. Φ lui attribuait la même valeur en main et en jeu, alors qu’on n’en attache qu’une par tour | 78,8 ± 4,0 (2 points → 74,5, 4 → 76,8, 16 → 79,5) |
| Choisir un Actif à retraite gratuite après un K.O. (section 3.1) | Conception initiale | 79,0 ± 4,0 (aucun effet mesurable, conservé) |
| Risque lié au dernier Pokémon, 20 Φ × probabilité que notre seul Pokémon soit mis K.O. au prochain tour | 15 défaites sur 42 venaient du manque de Pokémon. Un Pokémon de base en main comptait comme protection même après notre tour | 83,8 ± 3,6 (5 → 83,5) |
| Plan du tour à une action d’avance (`plan_depth=1`, section 3) | Conception initiale. Une option vaut le tour qu’elle ouvre, par exemple une retraite vaut l’attaque après le prochain attachement | 86,5 ± 3,3 (profondeur 2 → 87,5 ± 3,2) |

**Comparaison des options en fin de tour.** Une option qui laisse le tour ouvert vaut sa meilleure fin possible, en passant ou en attaquant immédiatement. Si les fins sont à égalité, l’option au meilleur Φ immédiat l’emporte, ce qui évite de retarder une attaque gagnante à cause d’un Transceiver.

**Plan du tour** (`ptcg_rl/heuristic/planner.py`). Après une option, le planificateur essaie chaque action à résultat visible (pose sur le Banc, évolution, attachement, retraite, Dresseurs de recherche, Stades) et conserve celle qui donne la meilleure fin, jusqu’à `plan_depth` fois. L’option vaut la meilleure fin rencontrée. Les Supporters de pioche et Super Scoop Up ne sont envisagés qu’en première action. Une fois leur résultat connu, la décision suivante replanifie. Comme chaque décision replanifie, le plan fixe l’objectif du tour. Les cartes qui en sont absentes peuvent être jouées si elles améliorent Φ.

Le plan concède moins de Récompenses (1,75 par partie contre 2,14). Une partie prend 4,4 s à profondeur 1 et 6,7 s à profondeur 2, contre 0,7 s sans planification. La profondeur 1 est celle par défaut. `greedy:plan_depth=0` rétablit l’agent rapide, par exemple pour produire beaucoup de parties de clonage comportemental.

**Fin de cette série d’essais (29/11/2026, 20:00).** Le taux de victoire passe de 52,8 % à 86,5 % contre `greedy_v1`. Chaque gain des dernières étapes reste inférieur à la marge sur 400 parties. Les idées suivantes exigent donc des échantillons plus grands (2 000 parties pour ±1,5 %). Les deux prochaines sont ci-dessous.

**Protocole des mesures suivantes.** Le plan multiplie la durée d’une partie par environ 6, et 2 000 parties à profondeur 1 prendraient des heures. Chaque idée est donc comparée à `plan_depth=0` sur 2 000 parties contre `greedy_v1`, à un témoin évalué sur les mêmes graines. Les idées qui aident sont ensuite confirmées avec le plan.

### Ajustement des poids

Les poids des composantes (Récompenses 1, main 0,1, plateau 1, dernier Pokémon 20) ont été fixés à la main et par des séries d’essais. La section 6 prévoyait de les ajuster à l’issue des parties, comme le font les moteurs d’échecs pour leur fonction d’évaluation.

- **Données.** Parties du greedy actuel contre lui-même. Au début de chaque tour, prendre les composantes de Φ vues par le joueur qui joue (logarithmes des rapports de Récompenses, de main et de plateau, et différence des risques liés au dernier Pokémon). Étiqueter 1 si ce joueur gagne.
- **Modèle.** Régression logistique sans constante, P(win) = σ(Σ wᵢ · componentᵢ). Cette formulation préserve l’antisymétrie de Φ. Inverser les joueurs inverse chaque composante et la prédiction.
- **Usage.** Les wᵢ ajustés remplacent les poids. Φ devient alors le logit de la probabilité de victoire, ce qui donne un sens à son échelle. Une partie terminée reste à ±100.
- **Vérification.** Mesurer sur des parties inédites la prédiction du vainqueur (perte logarithmique et taux de bonnes prédictions comparés aux poids manuels), puis jouer en miroir contre `greedy_v1`.

L’ajustement favorise les composantes qui *prédisent* le vainqueur avec le jeu actuel. Le match contre `greedy_v1` révèle si les maximiser aide à gagner.

**Résultat** (`scripts/fit_weights.py`, 2 000 parties, 32 000 positions pour l’ajustement, 8 000 pour le test).

| Poids | Récompenses | Main | Plateau | Dernier Pokémon | Perte logarithmique en test | Prédictions correctes |
|---|---|---|---|---|---|---|
| Manuels (remis à l’échelle optimale) | 0,46 | 0,05 | 0,46 | 9,1 | 0,644 | 66,3 % |
| Ajustés | 0,40 | 0,25 | 0,69 | 1,27 | 0,634 | 65,9 % |

Contre `greedy_v1` (2 000 parties, `plan_depth=0`).

| Variante | Victoires (%) | Récompenses prises / concédées | Fins par épuisement du deck |
|---|---|---|---|
| Témoin | 82,1 ± 1,7 | 5,01 / 2,23 | 24 |
| Poids ajustés (Récompenses 1, main 0,63, plateau 1,71, dernier Pokémon 3,2) | 77,7 ± 1,8 | 4,84 / 2,56 | 46 |
| Plateau seul à 1,71 | 82,0 ± 1,7 | 5,01 / 2,19 | 32 |

**Les poids ajustés sont rejetés.** Ils améliorent à peine la prédiction et jouent moins bien. Une main fournie prédit la victoire, car le joueur qui a bien pioché mène, mais chercher à la grossir réintroduit la pioche excessive et double les fins par épuisement du deck. Modifier seulement le poids du plateau ne change rien. Les poids manuels sont conservés.

### Réponse de l’adversaire

Le calendrier des menaces tient déjà compte des attaques adverses par le nombre de nos attaques qui leur survivent. Pour savoir quels Pokémon sont mis K.O., quels dégâts restent sur le Banc et si l’Actif est à portée, la réponse joue le tour adverse sur le modèle.

- **Options adverses.** Éventuellement attacher une Énergie au Pokémon qui attaquera, éventuellement battre en retraite vers le Banc, puis attaquer avec l’Actif ou s’abstenir. L’adversaire choisit la réponse qui minimise notre Φ, ce qui maximise le sien par antisymétrie.
- **Cartes cachées.** La main adverse est majoritairement inconnue. L’adversaire attache avec la probabilité d’avoir une Énergie (carte connue ou proportion d’Énergies dans ses cartes non localisées) et choisit le type le plus adapté parmi les types possibles. La valeur est p · (meilleure réponse avec une Énergie) + (1 − p) · (meilleure réponse sans Énergie). La réponse ignore Supporters de pioche, évolutions et Dresseurs.
- **Choix de la réponse.** Évaluer Φ après chaque réponse coûtait environ 23 évaluations par fin et multipliait la durée des parties par 13. L’adversaire choisit désormais la réponse qui progresse le plus vers ses Récompenses, en privilégiant une victoire, puis le nombre de Récompenses qu’il lui reste à prendre, puis l’Énergie qu’il conserve. Seule cette réponse reçoit une évaluation Φ.
- **Périmètre.** Le plan sélectionne son chemin avec la valeur de fin simple. Seules les fins atteintes par chaque option (passer ou chaque attaque) reçoivent la réponse. Le réglage `reply=1` (`ptcg_rl/heuristic/reply.py`) allonge le temps de 40 % à profondeur 0.

**Résultat.** Contre `greedy_v1` sur 2 000 parties à `plan_depth=0`, **84,4 ± 1,6** contre 82,1 ± 1,7 pour le témoin et 2,02 Récompenses concédées par partie contre 2,23. Les fins par épuisement du deck passent de 24 à 44. Une fois la réponse adverse connue, un tour sans attaque paraît plus sûr, ce qui incite l’agent à piocher en attendant.

**Avec les bases d’évolution et le plan.** Mesure refaite après les observations de la section suivante.

| Variante | Parties | Victoires (%) | Récompenses concédées | Tours | Fins par épuisement du deck | Durée |
|---|---|---|---|---|---|---|
| `plan_depth=0` (témoin) | 2 000 | 86,9 ± 1,5 | 1,92 | 18,9 | 6 | 411 s |
| `plan_depth=0,reply=1` | 2 000 | 88,5 ± 1,4 | 1,79 | 20,0 | 18 | 632 s |
| Réglage par défaut (`plan_depth=1`) | 1 000 | **91,7 ± 1,7** | 1,52 | 16,9 | 0 | 1 819 s |
| `reply=1` (`plan_depth=1`) | 1 000 | 91,2 ± 1,8 | 1,48 | 18,0 | 4 | 2 156 s |

La réponse aide toujours l’agent sans plan. À profondeur 1, le plan trouve déjà l’essentiel du gain. L’agent concède légèrement moins de Récompenses, gagne autant, joue des parties plus longues, épuise plus souvent son deck et prend 20 % de temps en plus. L’option reste désactivée par défaut.

### Observations après une partie contre l’agent (29/11/2026)

Une partie a été jouée contre l’agent de 20:14 (profondeur 1, sans réponse). Les comportements ont été comptés avec un script jetable sur 200 parties contre `greedy_v1`, puis corrigés un à un.

| Observation | Résultat des 200 parties | Changement | Résultat (2 000 parties, `plan_depth=0`) |
|---|---|---|---|
| Darkness Energy n’ajoute pas 10 dégâts | Les données décrivaient une Énergie de base sans texte | Énergie spéciale. +10 par carte sur l’Actif pour un attaquant Obscurité. Multi Energy devient Incolore à ses côtés. Voir les [décisions d’arbitrage](rulings.fr.md) | Nouveau témoin, 83,2 ± 1,6 |
| Giant Stump joué sans amélioration stricte de la position | 24 de ses 65 utilisations étaient à égalité en fin de tour avec une autre option et gagnaient au départage immédiat | Jouer Giant Stump uniquement si sa fin de tour vaut mieux que celle de toute autre option (`stump_rule`) | 83,3 ± 1,6 sans la règle. Effet non mesurable, règle conservée. Les égalités passent à 0 |
| Eevee conservé en main toute la partie | Gardé malgré une place disponible sur le Banc pendant 5,6 tours par partie, et ≥ 5 tours dans 126 parties sur 200 | **Bases d’évolution.** 4 points de plateau par Pokémon en jeu encore évoluable (Évolution en main ou non localisée). Une fois sur le Banc, Eevee peut évoluer au prochain tour, alors que depuis la main il doit attendre un tour de plus. Le calendrier d’attaques ignorait cet effet quand l’Énergie limitait les options | **86,9 ± 1,5** (8 → 86,5, 16 → 87,2). Eevee gardé 2,5 tours par partie et ≥ 5 tours dans 29 parties. Fins par épuisement du deck 13 → 6 |
| Lickitung δ n’a pas attaqué alors que l’adversaire n’avait aucune menace | Seuls 11 tours sur 200 parties se sont terminés avec une attaque dont le coût pouvait être payé. Aucun avec Lickitung δ | Mis de côté faute de position reproductible | — |
| Deux Absol ex posés sur le Banc sans utiliser Cursed Eyes | Posés 435 fois, dont seulement 34 sans marqueur à déplacer et 300 comme 2ᵉ Absol ex ou au-delà | À faire. La valeur d’Absol ex en main devrait préserver celle du pouvoir jusqu’à ce qu’il prépare un K.O. | — |
| Cursed Eyes déplace des dégâts sur une menace qu’il ne peut pas mettre K.O. | — | À faire. Valoriser les dégâts selon les attaques qu’ils économisent avant le K.O. | — |

### Observations après une deuxième partie (30/11/2026)

La partie a été jouée sur le serveur au port 1234, qui exécute `greedy_v1`. Les comportements ont été comptés avec un script jetable sur 200 parties pour chaque agent. Les corrections ont été appliquées à l’agent actuel, et `greedy_v1` reste figé comme adversaire de référence.

| Observation | `greedy_v1` (200 parties) | Agent actuel (200 parties) | Changement | Résultat (2 000 parties, `plan_depth=0`) |
|---|---|---|---|---|
| Considère un Pokémon du Banc comme menace principale sans le coût de son passage en Actif | — | Le calendrier des menaces permettait à un attaquant du Banc de prendre gratuitement le relais après le premier tour alors que l’Actif était encore en place. La position du joueur (Absol ex Actif sans Énergie, Eevee avec une Lightning Energy sur le Banc, Jolteon ex et une Énergie en main) valait exactement autant qu’avec Eevee Actif | **Coût de changement d’Actif** (`switch_cost`). Tant que l’Actif est en place, le passage à un attaquant du Banc coûte l’Énergie qui manque pour battre en retraite, prélevée sur les ressources. Le changement est gratuit une fois l’Actif mis K.O., après son attaque ou par une attaque adverse attendue | **90,3 ± 1,3** contre 86,9 ± 1,5 |
| Après un K.O., choix d’Absol ex sans Énergie plutôt que d’Eevee avec une Lightning Energy | 85 des 245 choix ont porté sur un Pokémon sans Énergie alors qu’un autre en avait | 52 sur 157 | Même coût de changement d’Actif | (Même résultat) |
| Place tous les Absol ex sur le Banc en début de partie | 56 Absol ex posés à la mise en place | 56, tous les Pokémon de base étant posés | Absol ex reste en main à la mise en place, sauf si l’Actif serait seul (`setup_absol)). Cursed Eyes n’a alors rien à déplacer | 90,5 ± 1,3. Aucun effet mesurable, règle conservée |
| (Absol ex de la deuxième partie, proposition issue de la première) | — | 243 des 368 Absol ex posés à côté d’un autre | **Réserve de Cursed Eyes.** Points de plateau pour chaque Absol ex en main, dont le pouvoir reste disponible (`cursed_eyes_reserve`) | 6 → 87,5 ± 1,4, 12 → 87,3 ± 1,5. Moins bon, rejeté |
| N’attache pas d’Énergie pendant son tour (important) | 1 320 des 2 384 tours avec attachement possible se sont terminés sans attachement | 331 sur 1 749. Sur 60 parties, 88 sur 533 hors attaques gagnantes, surtout tard (tour ≥ 9). Attacher la seule Énergie en main coûte environ 18 points de main (carte et pénalité d’absence d’Énergie en main) et le calendrier la compte de toute façon dans les ressources du prochain tour. Φ ignore le tempo d’un attachement immédiat | **Attacher à chaque tour** (règle manuelle, `always_attach`). La fin du tour, en passant ou en attaquant, attend tant qu’une Énergie peut être attachée. Les scores choisissent laquelle et où. Une Énergie seule en main qui rendrait une attaque possible sur deux Pokémon différents peut attendre afin de choisir l’attaquant au prochain tour. Une attaque gagnante est toujours jouée immédiatement | Contre `greedy_v2` sans plan des deux côtés, témoin 48,8 ± 2,2, cartes Énergie seules 52,0 ± 2,2, **Castform et Voltorb inclus 53,2 ± 2,2** (par défaut). Avec le plan des deux côtés (1 000 parties), 50,8 ± 3,1 contre 50,0 ± 3,1 sans la règle. L’écart reste dans la marge, le plan attachant déjà la plupart du temps. Contre `greedy_v1` sans plan, 90,5 ± 1,3 comme avant. Règle conservée |
| (Après la règle d’attachement, 02/12/2026) Termine des tours avec un Supporter jouable en main | — | Avec le plan, 420 tours sur 2 382 finissent avec un Supporter jouable hors attaque gagnante. Surtout Professor Elm's Training Method (127 sur 137 avec une Évolution dans le deck) et Holon Mentor (54 sur 55 avec un Pokémon de base restant), dont deux tiers à partir du tour 9. Φ évalue l’échange d’un Supporter contre la carte cherchée comme un gain quasi nul et ignore l’occasion perdue de jouer un Supporter | **Jouer un Supporter à chaque tour** (règle manuelle, `always_supporter=1`). La fin du tour attend tant qu’un Supporter est jouable. Si aucun n’est disponible ni joué ce tour, jouer Holon Transceiver pour en chercher un. Les scores choisissent lequel. Une attaque gagnante est prioritaire | Sans plan des deux côtés (2 000 parties), 54,2 ± 2,2 contre 53,2. Avec le plan (1 000 parties), 49,7 ± 3,1 contre 50,8. Effet non mesurable et 10 fins par épuisement en 2 000 parties sans plan. Option conservée, désactivée par défaut |
| Pose Holon's Castform alors que le Banc est plein, sans Giant Stump en main | 20 Castform posés sur le Banc, dont 11 remplissent le Banc et 10 de ceux-ci sans Giant Stump | Jamais posé comme Pokémon | Aucun | — |

### Un deuxième adversaire de référence — `greedy_v2` (30/11/2026)

À 90 % contre `greedy_v1`, la plupart des parties restantes se décident probablement à la pioche. Une vraie amélioration déplace le taux de victoire d’un point ou deux, à l’intérieur de la marge. Nous avons choisi de figer les réglages actuels sous le nom de `greedy_v2` (`ptcg_rl/heuristic_v2/`, `ptcg_rl/agents/greedy_v2.py`, agent du commit 915929e à profondeur 1), puis de mesurer les modifications suivantes contre lui. Près de 50 %, la même amélioration déplace davantage le taux de victoire, et l’adversaire applique déjà les corrections ci-dessus. `greedy_v1` reste un second contrôle (`OPPONENT=greedy_v1`), qui permet de repérer une modification utile seulement contre `greedy_v2`. Un contrôle de la copie donne des scores identiques pour les deux agents sur 289 décisions de six parties.

Les idées sont toujours comparées sans planification des deux côtés (`OPPONENT=greedy_v2:plan_depth=0`, variante à `plan_depth=0`), puis confirmées avec le plan.

### Observations après une troisième partie (02/12/2026)

La troisième partie a été jouée contre `greedy:always_supporter=1` avec le plan. Les mesures suivent le protocole précédent contre `greedy_v2`, d’abord sans le plan des deux côtés (2 000 parties, témoin 53,2 ± 2,2), puis avec le plan (1 000 parties, témoin 50,8 ± 3,1).

| Observation | Cause | Changement | Résultat |
|---|---|---|---|
| Super Scoop Up sur Jolteon ★ pour rejouer Yellow Ray et Cursed Eyes pour déplacer 1 ou 2 marqueurs gaspillent la carte ou le pouvoir quand aucun K.O. n’est préparé. Déplacer les marqueurs d’un Pokémon qui sera de toute façon mis K.O. ce tour avec Cursed Eyes est excellent | Chaque marqueur compte dans la progression vers les Récompenses (section 2.1). 10 dégâts sur chaque Actif valent donc un peu, quel que soit le K.O. auquel ils mènent | **Progression en attaques économisées** (`progress=attacks`). Les dégâts comptent uniquement lorsqu’ils économisent une attaque avant le K.O. Les dégâts par attaque viennent des Pokémon adverses en jeu (`incoming_damage` avec 3 Énergies). Avec des attaques à 60, 30 dégâts sur un Pokémon à 100 PV ne font pas progresser et 50 économisent une attaque | Sans plan, **40,1 ± 2,1**. Avec plan, **33,0 ± 2,9**. Les Récompenses prises baissent (3,66 et 3,35 contre environ 4). Rejeté car nettement plus faible. En l’appliquant à toute l’évaluation, on perd aussi la valeur des petits dégâts de nos attaques et des attaques adverses, dont le plan dépend. Option conservée, désactivée par défaut |
| Absol ex et Jolteon ★ posés tôt sur le Banc, leur pouvoir gaspillé, alors qu’ils pourraient attendre l’occasion d’utiliser le pouvoir, de recevoir une Énergie pour attaquer, d’éviter le manque de Pokémon, de se sacrifier ou de permettre une retraite | Sur 400 parties sans le plan, 102 des 786 Absol ex et 14 des 160 Jolteon ★ ont été posés depuis la main avec un pouvoir sans effet. Un pouvoir conservé pour plus tard n’a pas de valeur dans l’évaluation | **Conserver les Poké-Powers** (règle manuelle, `hold_powers`). Poser Absol ex ou Jolteon ★ reçoit un score inférieur à la fin de tour, sauf si le pouvoir améliore la valeur de fin, si ce Pokémon sera l’attaquant prévu ou recevra l’Énergie du tour, ou si notre Actif est seul (ce qui couvre aussi sacrifice et retraite). Seule l’option immédiate de pose sur le Banc est pénalisée. Le plan d’une autre option peut toujours les poser | Poses gaspillées, 44 sur 752 pour Absol ex et 4 sur 141 pour Jolteon ★. Sans plan, 52,5 ± 2,2. Avec plan, **52,0 ± 3,1** contre 50,8. Écarts dans la marge des deux côtés. Règle manuelle conservée, activée par défaut car plus logique et légèrement meilleure avec le plan |
| Défausse Jolteon ex pour Holon Mentor, puis cherche Eevee | Sur 400 parties sans plan, 48 des 514 défausses de Mentor ont jeté l’Évolution du Pokémon de base ensuite cherché. La défausse était choisie avant la recherche et la petite main après Mentor donnait le même score à chaque défausse (sous `points_floor`). La première carte listée gagnait | **Évaluer la défausse après la recherche** (`mentor_discard=after_search`). Pour chaque carte en main, la défausser, jouer la meilleure recherche et évaluer le résultat, dans le modèle de transition et lors du choix réel | 38 sur 518. L’égalité a disparu, mais Jolteon ex vaut toujours 5 en main avec Eevee et part donc avant Super Scoop Up (6) ou le dernier accès à un Supporter. Sans plan, 53,3 ± 2,2. Avec plan, 50,5 ± 3,1. Effet non mesurable, option désactivée par défaut. Une correction de fond valoriserait l’Évolution avec son Pokémon de base en main ou en jeu |
| Les Eevee sont préparés pour Jolteon ex alors que Vaporeon ex peut défaire la main adverse avec Swirl. Espeon ex est généralement faible en miroir. La main adverse compte-t-elle ? | Sur 200 parties avec plan, Swirl utilisé sur 67 des 70 Vaporeon ex joués (6,9 cartes adverses en moyenne, pouvoir ignoré seulement à 4 ou 5). Vaporeon ex a évolué à 41 des 84 tours possibles, contre 138 sur 161 pour Jolteon ex. Dans 24 des 43 cas où Vaporeon ex a attendu, l’Eevee est devenu une autre Évolution, principalement Jolteon ex, l’attaquant du deck. Vaporeon ex n’obtient de l’Énergie Eau que de Multi Energy et Holon's Castform. Eevee non préparés à 18 % des tours pour Vaporeon ex et 14 % pour Jolteon ex. Espeon ex a évolué 19 fois sur 109 et a toujours passé Devo Flash. La main adverse compte avec le même poids de 0,1 que la nôtre | **Poids de la main plus élevé**, soit `hand` pour les deux mains, soit un poids distinct pour la main adverse (`opponent_hand`, branche `worktree-agent-a53b4bb410c781abe`, commit fbbd697, non fusionné) | Sans plan, `hand=0.2` à 46,9, `hand=0.3` à 45,9 (nettement moins bon car notre pioche compte davantage aussi), `opponent_hand=0.2` à 52,8, `opponent_hand=0.3` à 52,6. Avec plan, `opponent_hand=0.3` à 48,2 ± 3,1. À 0,3, Vaporeon ex évolue 97 fois contre 70 et utilise Swirl 95 fois contre 67, sans gagner davantage. Rejeté, le poids reste 0,1 |
| (Suite de Super Scoop Up et Cursed Eyes) | — | **Attaques économisées pour les pouvoirs seulement** (`power_progress=attacks`). Cursed Eyes ou Yellow Ray est conservé si l’utilisation augmente la valeur de fin de tour calculée avec les attaques économisées. Sinon, le score est celui d’un pouvoir non utilisé. Les marqueurs retirés d’un Pokémon que notre attaque met de toute façon K.O. ce tour ne coûtent rien si l’attaque prend les mêmes Récompenses. Le plan applique le même filtre. Super Scoop Up perd donc la valeur d’un pouvoir rejoué qui échoue au test. Les attaques continuent de compter tous les marqueurs | Sur 400 parties sans plan, utilisations de Yellow Ray 137 → 96, suivies d’un K.O. 56 % → 70 %. Cursed Eyes 707 → 579, puis K.O. 67 % → 74 %. Absol ex rejoué le tour de son retour en main 53 → 29. Sans plan, 53,8 ± 2,2 contre 52,5. Avec plan, **54,8 ± 3,1** contre 52,0. Écarts dans la marge et au-dessus des deux témoins. **Activé par défaut** |
| (Suite de Holon Mentor) | Jolteon ex vaut 5 en main même avec Eevee | **Évolution avec son Pokémon de base** (`evolution_pair`, points). Une Évolution en main vaut 6 de plus si un Pokémon dont elle évolue est en main ou en jeu. Un bonus par carte Évolution, avec décote pour les exemplaires multiples | Évolution défaussée suivie d’une recherche de son Pokémon de base en 400 parties, 48 pour le témoin, 37 avec `after_search`, 43 avec le bonus 6 seul, **12 avec les deux**. Sans plan, bonus 3 seul 53,6, les deux avec 3 à 52,8, **les deux avec 6 à 53,9** contre 52,5. Avec plan et les deux avec 6, **55,0 ± 3,1** contre 52,0. **Activé par défaut avec `mentor_discard=after_search`**. Les Eevee gardés en main avec une Évolution restent à 14–15 % des tours, le bonus étant le même en main et en jeu |
| Trop d’Absol ex sur le Banc deviennent des cibles de Rayquaza ex et Psychic Pulse | Special Circuit (Rayquaza ex δ) inflige 50 à un Pokémon avec un Poké-Power, où qu’il soit. Psychic Pulse (Absol ex) inflige 10 à chaque Pokémon de Banc endommagé. Sur 400 parties sans plan, 39 Absol ex mis K.O. sur notre Banc, pour 74 Récompenses (0,19 par partie, moins de 5 % des Récompenses concédées), dont 16 avec au moins 2 Absol ex posés. Même constat pour `greedy_v2` et avec le plan. Φ compte le premier Absol ex du Banc comme cible, car la menace conserve uniquement sa meilleure cible | Une règle contre un deuxième Absol ex sur le Banc économiserait tout au plus environ 0,08 Récompense par partie, sous le seuil détectable par ces essais | — |
| (Suite sur la main adverse) Adversaire qui n’a pas joué de Supporter au dernier tour, règle 4 de la section 2 | Pendant notre tour, les cartes inconnues de l’adversaire étaient supposées sans Supporter (ni Énergie) après un tour sans en jouer, y compris les 4 cartes piochées via Swirl. La règle elle-même restait à implémenter | **Correction.** L’inférence porte uniquement sur les cartes en main à la fin du tour adverse (`unknown_cards_drawn_since_their_turn`), activée par défaut. 7 parties sur 200 changent par le seul départage. Témoins inchangés (52,5, 52,0). **Règle 4** (`swirl_rule=1`). Passer Swirl si l’adversaire n’a joué aucun Supporter au dernier tour, n’en a aucun de connu en main et n’a rien pioché depuis | 52,1 ± 2,2 sans plan, 51,4 ± 3,1 avec. Parmi les adversaires qui ont subi Swirl après un tour sans Supporter, 14 sur 23 en avaient quand même un en main. Désactivé par défaut. Reste à corriger le retrait par Swirl des cartes connues de l’ensemble des cartes non localisées, quand elles devraient être remélangées |

**Résultat combiné.** Les nouveaux réglages par défaut (`hold_powers`, `power_progress=attacks`, `evolution_pair=6` avec `mentor_discard=after_search`, et la correction de Swirl) contre `greedy_v2` donnent **55,2 ± 2,2** sans plan (2 000 parties, témoin 52,5) et **55,5 ± 3,1** avec (1 000 parties, témoin 52,0), avec 4,40 / 3,89 puis 4,41 / 3,96 Récompenses prises. Chaque modification isolée restait dans la marge, mais ensemble elles gagnent environ 3 points aux deux profondeurs. Contre `greedy_v1` sans plan, 91,2 ± 1,2 contre 90,5 auparavant.

## Points ouverts

Valeurs encore signalées comme *(proposition)*.

- Pénalité d’épuisement du deck (−5 par carte sous 6).
- Valeur de Giant Stump fondée sur les dégâts.
- Décote des exemplaires supplémentaires d’une carte.

Les courbes de la section 6 permettront de les fixer à partir de mesures.

Décisions du 29/11/2026.

- **Épuisement du deck.** Pénalité sous 6 cartes, puisque le matchup se termine aux Récompenses.
- **Rayquaza.** La condition décrite ci-dessus.
- **Super Scoop Up.** Valeur continue selon les dégâts, car un Pokémon ex endommagé peut aussi compter en fin de partie.
- **Bonus de dégâts.** Ils ne se cumulent pas.
