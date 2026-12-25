# Expériences sur la banque de positions difficiles

[English](README.md) / **Français**

**Cette expérience ne fait pas partie de PPO sur main et nous ne la recommandons pas par défaut. Les paramètres et les exemples de code ci-dessous concernent la révision expérimentale 67d7915, sauf mention contraire.**

Après environ 1 650 itérations supplémentaires sur le miroir Absolutions, en repartant de la v1 déjà entraînée par PPO sur Hugging Face, le taux de victoire moyen rapporté contre alois-destiny-mirror-v1 restait inférieur à 50 %. Le gain observé est faible. Sans comparaison appariée avec une reprise PPO seule, on ne peut pas isoler l’effet de la banque ni extrapoler à d’autres situations.

Pour reproduire les essais, utilisez un répertoire séparé. Remplacez 67d7915 par ea34594 uniquement pour bank-1 et son témoin. Les commandes de reprise supposent un checkpoint complet pour les anciennes versions.

```bash
git worktree add --detach ../ptcg-bank 67d7915
cd ../ptcg-bank && uv sync
```

## Bank-3 · Apprentissage supervisé des préférences

Pour la nouvelle expérience, utilisez `--bank-preferences` seul. Gardez `--bank` pour la méthode de référence qui rejoue les positions. Les deux modes sont désactivés par défaut. Partez du même **checkpoint sain** que le témoin, dans un répertoire neuf. Exécutez le bloc ci-dessous dans Bash à la racine du dépôt dans le répertoire expérimental. Saisissez le chemin du fichier `latest.pt` qui a servi à lancer bank-1 et bank-2. Les performances se sont dégradées dans les deux cas, évitez donc leurs checkpoints finaux.

L’exemple part de l’itération 5 450 et ajoute 1 000 itérations. Ajustez `--iterations` si vous démarrez ailleurs. Pour reprendre bank-3, relancez uniquement la ligne `uv run python scripts/train.py`. Le premier lancement crée un répertoire et s’arrête si celui-ci existe déjà.

**Ancien checkpoint.** Copiez le fichier PyTorch dans `latest.pt` comme ci-dessous. Avec `--resume`, les poids sont obligatoires. Si l’état d’Adam, le scaler ou les adversaires historiques manquent, seuls les éléments absents repartent à neuf. Si le fichier d’ancrage enregistré est introuvable pendant la période d’ancrage, le programme le signale et continue sans pénalité KL.

TensorBoard reprend à l’itération enregistrée + 1. **Sans champ `iteration`, il commence à 1 avec les poids chargés.** Dans ce cas, utilisez `--iterations 1000` pour 1 000 mises à jour supplémentaires, pour bank-3 et pour le témoin. Gardez cette cible lors des reprises. Les nouveaux fichiers `iteration_XXXXXX.pt` conservent le compteur. Les courbes antérieures restent dans leur répertoire d’origine.

```bash
set -o pipefail
read -r -p "Path to the original healthy latest.pt? " checkpoint &&
test -s "$checkpoint" &&
mkdir -p runs &&
mkdir runs/bank-3 &&
cp -- "$checkpoint" runs/bank-3/latest.pt &&
uv run python scripts/train.py --run runs/bank-3 --resume --iterations 6450 --learning-rate 1e-4 --workers 8 --device cuda --eval-opponent greedy:plan_depth=0 --eval-opponent policy:model=alois-destiny-mirror-v1 --bank-preferences 2>&1 | tee -a runs/bank-3.log
```

### Témoin pour bank-3

Réutilisez control-1 s’il a atteint la même itération à partir du même checkpoint avec les mêmes réglages. Sinon, exécutez ce bloc dans le même terminal après bank-3. Il réutilise le chemin du checkpoint d’origine saisi plus haut.

```bash
mkdir runs/control-3 &&
cp -- "$checkpoint" runs/control-3/latest.pt &&
uv run python scripts/train.py --run runs/control-3 --resume --iterations 6450 --learning-rate 1e-4 --workers 8 --device cuda --eval-opponent greedy:plan_depth=0 --eval-opponent policy:model=alois-destiny-mirror-v1 2>&1 | tee -a runs/control-3.log
```

Comparez les résultats des parties complètes face aux deux adversaires, les positions de test réservées à l’évaluation et le temps écoulé. Les expériences précédentes utilisaient `--bank`. Par rapport à bank-1, bank-2 ajoute un arrêt anticipé sur la divergence KL et réduit le poids des exemples supplémentaires dans PPO.

### Interpréter les résultats de bank-3

Comme auparavant, les processus de collecte cherchent les désaccords entre politique et valeur. Avec `--bank-rollouts 64`, 32 simulations par option servent à choisir une alternative, puis 32 nouvelles simulations appariées la comparent au coup favori de la politique. Le gain de l’alternative doit dépasser strictement `--bank-threshold` (0,15) plus deux erreurs standards de la différence appariée. Le test ne s’applique qu’une fois. Si le budget est impair, la simulation supplémentaire sert à la confirmation.

Après la mise à jour PPO ordinaire, on écarte les paires dont le favori a changé. On retient au plus une paire par partie d’origine, utilisée une seule fois, pour un unique pas de descente de gradient stochastique (SGD) supervisée. On ne reprend aucune partie en cours, on n’ajoute aucun exemple à PPO et on ne sauvegarde aucune paire. Ce mode ignore `bank.jsonl`. Voir [la perte par paire et le contrôle de la divergence KL](../bank.fr.html#preferences).

| Option | Défaut | Justification pour la première expérience |
|---|---:|---|
| `--preference-pairs` | 8 | Nombre maximal de paires et diviseur fixe K de la perte, pour huit processus qui vérifient chacun un candidat. Avec moins de paires, le pas est plus petit. |
| `--preference-lr` | 0.0001 | Taux d’apprentissage SGD distinct, initialement égal au taux PPO de l’exemple. Changer le taux PPO ne modifie pas celui-ci. |
| `--preference-probe` | 512 | Nombre maximal de décisions ordinaires tirées sans remise pour mesurer la divergence KL à faible coût. |
| `--preference-kl` | 0.001 | Annuler le pas supervisé si la divergence KL moyenne depuis la politique obtenue après PPO dépasse ce budget ou si elle n’est pas finie. |

Ces valeurs de départ ne sont pas calibrées. Le contrôle porte sur un échantillon et ne permet pas d’exclure une dérive cumulative. Dans `metrics.jsonl`, comparez `preference_candidates`, `preference_confirmed`, `preference_stale` et `preference_pairs` (paires utilisées lors des tentatives). Les compteurs `preference_applied` et `preference_rejected` portent sur les pas. À chaque tentative, `preference_loss` donne la perte moyenne par paire avant le pas, `preference_gain` le gain moyen à la confirmation et `preference_kl` la divergence provoquée par le pas proposé, même si on l’annule.

## Bank-1 et bank-2 · Rejouer les positions

Avec `--bank`, les processus de collecte cherchent les décisions où la politique et la tête de valeur divergent. Ils simulent plusieurs fois chaque coup candidat en remélangeant les cartes cachées. Les erreurs confirmées alimentent une banque. L’entraînement reprend certaines parties depuis ces positions et ajoute un exemple PPO par option évaluée. Le [guide illustré](../bank.fr.html) détaille une itération.

Les deux expériences utilisaient la même option. **La version du code détermine l’algorithme de rejeu.** La révision 67d7915 implémente bank-2. À cette révision, nommer un dossier `bank-1` lancera aussi bank-2.

### Vérifier le checkpoint de départ

Exécutez ces commandes Bash à la racine du dépôt. Pour chaque expérience, utilisez une copie distincte du même fichier `latest.pt` sain. Il contient les poids du réseau, l’état d’Adam, les instantanés et l’itération. Inspectez les réglages sauvegardés et redonnez en ligne de commande toutes les options qui diffèrent des valeurs par défaut, en particulier `--learning-rate`. Les exemples supposent 5 450 itérations terminées et un objectif de 6 450.

```bash
set -o pipefail
read -r -p "Path to the original healthy latest.pt? " checkpoint &&
test -s "$checkpoint" &&
uv run python -c "import sys, torch; c = torch.load(sys.argv[1], map_location='cpu', weights_only=False); print(c.get('iteration', 0)); print(c.get('train_config', {}))" "$checkpoint"
```

Les blocs de lancement ci-dessous utilisent la variable `$checkpoint` définie à cette étape. Lancez une expérience à la fois pour comparer les durées.

### Bank-1 · Rejeu initial et control-1

Pour reproduire l’expérience historique, utilisez le code antérieur au correctif du rejeu (par exemple le commit `ea34594`). Dans la configuration initiale, chacun des 32 exemples de la banque ajoutés à un mini-lot de 4 096 décisions ordinaires pesait autant que 64 exemples ordinaires. Seules les décisions ordinaires pouvaient déclencher l’arrêt anticipé sur la KL. Les performances se sont effondrées pendant l’entraînement.

```bash
mkdir -p runs &&
mkdir runs/bank-1 &&
cp -- "$checkpoint" runs/bank-1/latest.pt &&
uv run python scripts/train.py --run runs/bank-1 --resume --iterations 6450 --learning-rate 1e-4 --workers 8 --device cuda --eval-opponent greedy:plan_depth=0 --eval-opponent policy:model=alois-destiny-mirror-v1 --bank 2>&1 | tee -a runs/bank-1.log
```

Lancez le témoin avec les mêmes poids de départ, rejeu désactivé.

```bash
mkdir runs/control-1 &&
cp -- "$checkpoint" runs/control-1/latest.pt &&
uv run python scripts/train.py --run runs/control-1 --resume --iterations 6450 --learning-rate 1e-4 --workers 8 --device cuda --eval-opponent greedy:plan_depth=0 --eval-opponent policy:model=alois-destiny-mirror-v1 2>&1 | tee -a runs/control-1.log
```

### Bank-2 · Poids réduit et arrêt anticipé sur la KL

Utilisez la branche qui contient le correctif du rejeu (`67d7915`). Par défaut, `--bank-weight 1` donne à chaque exemple de la banque le même coefficient qu’à un exemple ordinaire. Quand la KL moyenne sur les positions de la banque dépasse `target_kl`, PPO saute les époques restantes et attribue la valeur 1 à `stopped_by_branch`.

Partez d’un nouveau répertoire. Reprendre une expérience de rejeu qui a échoué rechargerait à la fois son réseau dégradé et son fichier `bank.jsonl`. Réutilisez control-1 s’il est terminé et si le checkpoint et les réglages correspondent.

```bash
uv sync &&
mkdir -p runs &&
mkdir runs/bank-2 &&
cp -- "$checkpoint" runs/bank-2/latest.pt &&
uv run python scripts/train.py --run runs/bank-2 --resume --iterations 6450 --learning-rate 1e-4 --workers 8 --device cuda --eval-opponent greedy:plan_depth=0 --eval-opponent policy:model=alois-destiny-mirror-v1 --bank 2>&1 | tee -a runs/bank-2.log
```

### Lire les journaux de rejeu

Chaque itération indique la taille de la banque, les positions ajoutées (`+`), retirées car résolues (`s`) ou trop anciennes (`a`), ainsi que les candidats vérifiés et acceptés. Parmi les candidats rejetés, `pi` et `v` comptent les fois où la politique ou la tête de valeur a choisi le meilleur coup mesuré. Bank-2 indique aussi le nombre d’exemples de la banque, la fraction écrêtée et la KL correspondantes, et affiche `stopped` si la banque a déclenché l’arrêt anticipé.

Chaque évaluation mesure les performances sur les 15 [positions de test](../../data/puzzles) réservées. Leurs graines sont exclues de la collecte de candidats. Pour comparer les checkpoints, exécutez la commande suivante. Remplacez `bank-1` par `bank-2` pour la deuxième expérience.

```bash
uv run python scripts/puzzles.py --checkpoint runs/bank-1/latest.pt --checkpoint runs/control-1/latest.pt --details
```
