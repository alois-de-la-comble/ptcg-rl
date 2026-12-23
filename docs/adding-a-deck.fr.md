# Ajouter un deck

[English](adding-a-deck.md) / **Français**

Ce guide couvre le parcours d’une liste exportée jusqu’à un deck jouable, puis le passage à la conception de la stratégie. Le [journal de Flygon EX](decks/flygon_ex.fr.md) retrace la première intégration, y compris les recherches infructueuses, les résultats des tests et les travaux en cours. Appuyez-vous sur le format de tournoi et les sources propres au deck.

## 1. Identifier la liste et les cartes manquantes

Travaillez à la racine Git du worktree prévu. Vérifiez `git status --short --branch` avant toute modification. Enregistrez l’export d’origine sous `docs/decks/<deck_id>.txt` et créez `docs/decks/<deck_id>.md` en indiquant le joueur, le tournoi, le format, la source et un tableau des quantités et des effets. Consignez au fil de l’eau les décisions, commandes, résultats, durées et questions ouvertes.

Utilisez des identifiants en minuscules séparés par des underscores. Dans les commandes suivantes, affectez le nouvel identifiant à `deck`. Vous pouvez exécuter cet inventaire en lecture seule sur `flygon_ex` pour vérifier la procédure.

```bash
deck=flygon_ex
uv run python - "$deck" <<'PY'
import json
import sys
from pathlib import Path
from ptcg_rl.cardpool import CARDS_FILE, parse_decklist

entries = parse_decklist(Path(f"docs/decks/{sys.argv[1]}.txt").read_text())
pool = json.loads(CARDS_FILE.read_text())
ids = {entry.card_id for entry in entries}
print(sum(entry.count for entry in entries), "cards,", len(ids), "printings")
print("Missing printings", sorted(ids - pool.keys()))
PY
```

L’analyseur vérifie que la liste contient 60 cartes. Faites correspondre chaque ligne à son extension et à son numéro de collection. Conservez l’ordre de l’export. À graine de mélange identique, réordonner les cartes change la main de départ. Vérifiez les interactions entre cartes existantes et nouvelles cartes, même si la liste des cartes manquantes est vide.

## 2. Importer et vérifier

Pour un nouveau deck, remplacez la valeur d’exemple de `deck` et renseignez `title`, `player`, `event`, `format` et `source` d’après les archives du tournoi. L’importateur écrit le catalogue, le deck et le vocabulaire. Il essaie aussi de mettre les images en cache localement dans le dossier ignoré `data/images/`.

```bash
uv run python scripts/add_deck_cards.py "docs/decks/$deck.txt" \
  --name "$deck" --title "$title" --player "$player" \
  --event "$event" --format "$format" --source "$source"
uv run pytest -q tests/test_cardpool.py tests/test_decks.py
```

- Vérifiez l’identifiant, la quantité, le nom résolu dans le catalogue et l’ordre des lignes dans `data/decks/<deck_id>.json`. Une seconde impression du même nom exige une clé distincte, par exemple `--rename 'ex15-99=Eevee (DF)'`. Vérifiez les noms des Pokémon dont les cartes évoluent, y compris les suffixes δ.
- Pour un deck existant, comparez l’export aux données enregistrées avant d’envisager un écrasement. Si l’API échoue, vérifiez d’abord quels fichiers ont changé. Pour Flygon, nous avons passé à `ptcg_rl.cardpool.add_deck(..., fetch=...)` des entrées vérifiées, indexées par identifiant d’impression, fourni les métadonnées des extensions et appelé `save`. Consignez la source de remplacement et les écarts. Gardez les fixtures de l’importateur indépendantes du catalogue qui s’enrichit au fil du temps.
- Exécutez `uv run pytest -q tests/test_card_coverage.py` pour inventorier les règles, modèles et valeurs manquants. Suivez chaque lacune séparément. Signalez explicitement qu’un profil est incomplet si ses scores restent à définir.

## 3. Trancher les règles avant de coder

Lisez l’impression utilisée et les décisions d’arbitrage de l’époque du tournoi. Ajoutez une ligne dans les [décisions d’arbitrage](rulings.fr.md) pour chaque ambiguïté. Indiquez la source, sa date si elle est connue et une conséquence concrète. Signalez les témoignages indirects et les conventions propres au simulateur. Si des sources se contredisent, expliquez les interprétations possibles et leurs effets sur les parties.

Pour chaque effet, identifiez le déclencheur, le coût, les cibles admissibles, le joueur qui choisit, les choix facultatifs, la visibilité, le moment d’application, l’expiration et les interactions avec les effets existants. Rare Candy dans la liste Flygon montre pourquoi l’époque compte. Un Pokémon de Base qui vient d’être placé sur le Banc peut évoluer au deuxième tour de la partie, et faire évoluer Flygon ex depuis la main déclenche Emerge Charge. Warp Point montre pourquoi le joueur actif et celui qui répond à une question peuvent différer.

## 4. Tester un effet à la fois

Construisez une position légale minimale dans `tests/cards/test_<set>.py`. Utilisez `tests/helpers.py` pour prendre de vraies cartes dans le bon deck. La fixture `game` de `tests/cards/conftest.py` crée un miroir Flygon. Fournissez une fixture pour les decks visés. Avant d’implémenter une règle, reproduisez le comportement manquant et vérifiez la cause de l’échec du test.

```bash
uv run pytest -q tests/cards/test_ex13.py -k candy
```

Suivez l’exemple des [tests de Rare Candy](../tests/cards/test_ex13.py) et du [module de l’extension](../ptcg_rl/engine/cards/ex13_holon_phantoms.py). Testez un coup légal et un choix bloqué ou passé. Le moteur résout automatiquement une option unique. Gardez une autre action légale disponible pour examiner l’état avant le nettoyage de fin de tour.

- Enregistrez les effets dans `ptcg_rl/engine/cards/<set>.py`. Importez les modules des nouvelles extensions dans le `__init__.py` de ce paquet. Étendez les points d’extension génériques dans `engine/registry.py` seulement si l’effet l’exige. Réservez les noms des cartes aux modules dédiés.
- Vérifiez la conservation des cartes à travers les zones temporaires, l’attachement, les changements de Pokémon Actif, l’évolution, la désévolution et la défausse. Un Pokémon utilisé comme Énergie peut redevenir un Pokémon dans la défausse. Testez toutes les zones concernées.
- Préservez un ordre déterministe des options. Utilisez le générateur aléatoire du jeu pour les mélanges et lancers de pièce. Vérifiez les observations des deux joueurs lors des décisions qui révèlent ou cachent des informations.

## 5. Vérifier les observations et la compatibilité

Suivez le nouvel état dans `engine/observe.py`, la session web, les états enregistrés du replay, la représentation heuristique de la position et `rl/encode.py`. Pour une carte du dessus connue du seul propriétaire, testez son prochain tirage, la vue adverse, l’invalidation par mélange et les libellés du replay. Un choix dans la défausse publique doit indiquer la carte et sa zone.

```bash
uv run python -m ptcg_rl.rl.vocab
uv run pytest -q tests/cards tests/test_rl.py tests/test_golden.py
node --check ptcg_rl/web/static/app.js
```

Régénérez le vocabulaire après avoir enregistré les cartes attachables, y compris les Pokémon à double usage et les Dresseurs attachés. Préservez les indices existants. Lorsque vous ajoutez une zone ou une caractéristique de token, testez la migration des anciens enregistrements et checkpoints, les pointeurs de cible non nuls et le remplissage. Pour les modifications d’empreintes voulues, montrez que vous retrouvez les anciennes empreintes en retirant les dimensions ajoutées et en inversant les décalages de pointeurs. Vérifiez séparément les changements aux parties enregistrées et isolez toute mise à jour justifiée des références de test dans son propre commit.

## 6. Exercer chaque confrontation et passer la main à un joueur

Le plan Flygon prévoyait 100 000 parties aléatoires par confrontation. Cet exemple en couvre trois avec un adversaire existant. Si vous ajoutez des adversaires, incluez les deux ordres pour chacun et multipliez le nombre de confrontations par le nombre de parties voulu par confrontation. Le script répartit les graines entre les confrontations indiquées. Vérifiez le nombre d’erreurs affiché et rejouez les échecs avec `--seed` et les mêmes arguments de confrontation dans le même ordre.

```bash
other=absolutions
uv run python scripts/fuzz.py --games 300000 --workers 7 \
  --matchup "$deck:$deck" --matchup "$deck:$other" --matchup "$other:$deck"
uv run python scripts/play.py --deck "$deck" --agent-deck "$deck" --agent random --seed 62
```

Choisissez une graine qui expose une interaction importante. La graine 62 ouvre sur la combinaison Rare Candy avec l’ordre de Flygon enregistré. Notez la place du joueur humain et les deux decks. Le plan Flygon prévoit une dizaine de parties humaines contre random. Utilisez la fonction d’export sur une décision suspecte, rejouez-la et ajoutez un test de régression pour chaque bug confirmé. Les contrôles automatisés de rejeu et les parties humaines répondent à des questions différentes.

## 7. Expliciter les choix de stratégie

Partagez les décisions proposées avant de les implémenter. Pour chaque choix important, consignez les alternatives, les valeurs numériques et leur origine, une position où le coup change et une façon de comparer les résultats. Identifiez séparément les choix de l’utilisateur, les règles sourcées, les résultats mesurés et les estimations provisoires.

Par exemple, une Rare Candy peut servir à Trapinch ou à Nidoran. Le moteur la dépense une seule fois. Une prévision qui évalue les deux évolutions indépendamment peut surestimer le plateau. Comparez la prévision aux suites légales avec une Rare Candy en main, puis avec deux. Cela teste l’allocation de la ressource indépendamment de la valeur attribuée à chaque attaquant.

Consultez le [guide de l’heuristique](heuristic.fr.md) pour l’évaluation actuelle. Placez les comportements de carte communs dans `ptcg_rl/heuristic/cards/` et les valeurs propres à chaque deck dans `ptcg_rl/decks/`. Évaluez les choix à partir des observations publiques. Lorsqu’un contributeur prépare les scores, laissez ouverts le tableau des scores et les bonus associés. Indiquez que les réglages exploratoires sont provisoires. La couverture vérifie que chaque carte dispose d’un modèle et d’une valeur. La calibration demande des mesures distinctes.

### Vérifier les règles communes de greedy

- Donnez un K.O. à l’adversaire et vérifiez quel Pokémon devient Actif avec en main une Énergie dont l’attachement permet de gagner. Couvrez séparément un K.O. en cours de tour provoqué par un pouvoir.
- Vérifiez une évolution ordinaire avant une attaque ou une fin de tour, une attaque gagnante et un Actif dont l’évolution réduirait les dégâts infligés. La préférence commune peut être désactivée avec `evolve_before_ending=0`.
- Pour une défausse suivie d’une recherche qui ajoute des cartes à la main, enregistrez les cibles légales et la limite avec `@discard_search`. Testez la main prévue et les choix effectifs en tenant compte des sélections précédentes, des limites de doublons et des Récompenses connues. La recherche énumère toutes les combinaisons légales. Vérifiez donc son coût pour des limites de recherche plus élevées.
- Avant le clonage, [comparez les profondeurs de planification de l’enseignant](rl-memo.fr.md#profondeur-de-planification-de-lenseignant) sur les mêmes observations et vérifiez que les actions enregistrées comme étiquettes correspondent au planificateur spécifié. Incluez au moins une combinaison de plusieurs actions du nouveau deck.

### Diagnostiquer un deck épuisé à partir du plan d’attaque

Quand greedy épuise son deck, remontez au premier tour où il pouvait avancer vers un K.O. Le seul constat du deck épuisé ne justifie pas d’augmenter la pénalité du plateau pour un deck presque vide.

- **Une attaque était possible.** Comparez le coup choisi à une attaque qui inflige des dégâts, y compris les séquences qui nécessitent d’abord une retraite, Switch ou un attachement. Vérifiez les dégâts réellement infligés après l’application de la protection et des autres effets. Repérez quels termes de Φ ont favorisé l’attente ou la pioche.
- **Aucun attaquant n’était prêt.** Remontez les choix de Pokémon, d’évolutions, d’attachements d’Énergie et de cartes de changement d’Actif. Repérez la première décision qui a retardé l’attaque et rejouez une alternative à partir de cette position.

Consignez la position, l’occasion manquée ou la ressource absente. Testez la correction proposée sur ce tour.

### Vérifications avant de terminer

Avant de considérer le deck comme complet, vérifiez le journal, les règles, les tests, le vocabulaire, la couverture, les résultats du fuzzing, les retours humains et les résultats de greedy pour chaque confrontation. Le plan Flygon vise plus de 95 % contre random et prévoit une comparaison distincte de 2 000 parties face à Absolutions. Indiquez les effectifs, les graines, l’alternance des places et l’incertitude. Distinguez les essais pilotes de la validation après réglage.

```bash
uv run pytest -q tests/test_card_coverage.py
uv run python scripts/simulate.py --games 2000 --agents greedy greedy --matchup "$deck:$other"
```
