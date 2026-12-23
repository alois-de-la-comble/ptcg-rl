# Entraîner un agent au match miroir Absolutions sur Ubuntu

[English](training-on-ubuntu.md) / **Français**

Ce guide vous accompagne depuis l’installation sur une machine Ubuntu équipée d’un GPU NVIDIA jusqu’à votre première partie contre le réseau entraîné. Il a été écrit pour une RTX 3070 avec un Intel Core i7. La démarche reste la même sur les autres cartes NVIDIA, seul le temps de calcul change.

L’entraînement se déroule en trois étapes, toutes lancées depuis ce dépôt.

1. **Enregistrer** environ 10 000 parties de l’agent heuristique `greedy` contre lui-même (environ 2 heures).
2. **Cloner** greedy en entraînant le réseau à choisir la même option que lui à chaque décision (quelques minutes).
3. **Entraîner avec PPO** en laissant le réseau progresser par le jeu à partir du clone (de quelques heures à quelques jours).

Pour plusieurs matchups, utilisez [un seul fichier d’expérience](../configs/README.fr.md) avec `scripts/train_end_to_end.py` ou passez-le tel quel à chaque étape avec `--config`. L’[exemple Absolutions et Flygon](../configs/absolutions-flygon.json) utilise `cosine` pour le clonage et `plateau` pour PPO. Ce dernier réduit le taux d’apprentissage quand le taux de victoire moyen en évaluation cesse de progresser.

La section 9 du [tutoriel PPO](ppo.fr.html) explique le rôle des deux premières étapes et le fonctionnement de PPO. En bref, un réseau qui démarre en jouant au hasard n’apprend jamais à prendre des Récompenses. Les sections 8 et 9 du [mémo RL](rl-memo.fr.md) donnent les résultats mesurés.

| Étape | Matériel utilisé | Durée indicative sur i7 + RTX 3070 |
|---|---|---|
| Enregistrer 10 000 parties de greedy | CPU, 8 processus | Environ 2 heures |
| Cloner en 8 époques | GPU | 5 à 15 minutes, plus 1 minute pour les parties d’évaluation |
| Entraîner avec PPO pendant 1 000 itérations (65 millions de décisions) | Les processus CPU jouent, le GPU entraîne le réseau | 2 à 5 heures |

Ces durées sont des estimations extrapolées à partir d’un Mac. Les mesures sur votre machine commencent à l’étape 5.

## 1. Vérifier la machine

**Pilote NVIDIA.** Le fichier de verrouillage installe une version de PyTorch compilée pour CUDA 13, qui nécessite le pilote 580 ou une version ultérieure.

```bash
nvidia-smi
```

En haut à droite, la commande doit afficher `CUDA Version: 13.x` ou une version ultérieure. Si la commande est absente ou si la version de CUDA est inférieure à 13, installez un pilote plus récent.

```bash
sudo ubuntu-drivers list          # drivers available for this card
sudo apt install nvidia-driver-580   # or a newer number from the list
sudo reboot
```

Si votre version d’Ubuntu ne propose aucun pilote de version 580 ou supérieure, consultez la section « Dépannage » à la fin de ce guide.

**Outils.** Installez git pour récupérer le code, curl pour installer uv et tmux pour poursuivre l’entraînement après la fermeture du terminal.

```bash
sudo apt update && sudo apt install -y git curl tmux
```

**Espace disponible.** Prévoyez environ 8 Go sur le disque, dont 5 à 6 Go pour PyTorch avec CUDA et 2 Go pour les parties enregistrées. Avec 16 Go de RAM, vous aurez de la marge. Le clonage garde les parties en mémoire, soit environ 2,5 Go pour 10 000 parties.

**Cœurs.** Le nombre de cœurs physiques détermine combien de processus peuvent jouer en parallèle.

```bash
lscpu | grep -E "^Core|^Socket|^Model name"
```

Le nombre de cœurs physiques est le produit de « Core(s) per socket » par « Socket(s) ». Soustrayez un cœur pour le processus principal et passez le résultat à `--workers`. Adaptez la valeur 8 des commandes ci-dessous à votre machine.

## 2. Installer le dépôt

[uv](https://docs.astral.sh/uv/) installe la version de Python indiquée dans `.python-version` (3.13) et toutes les dépendances du fichier de verrouillage.

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
source ~/.local/bin/env          # or open a new terminal
git clone https://github.com/alois-de-la-comble/ptcg-rl.git
cd ptcg-rl
uv sync
```

Sous Linux, le paquet PyTorch de PyPI inclut déjà CUDA. La commande `uv sync` suffit. Si le dépôt est privé, connectez-vous d’abord à GitHub avec `gh auth login`, ou clonez le dépôt avec une clé SSH.

## 3. Vérifier le fonctionnement

```bash
uv run python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name())"
```

Vous devriez obtenir `True NVIDIA GeForce RTX 3070`. Si vous voyez `False`, PyTorch ne détecte pas le pilote. Revenez à l’étape 1.

```bash
uv run pytest -q
```

Ces quelque 140 tests prennent moins d’une minute et comprennent une version miniature des trois étapes.

## 4. Enregistrer les parties de greedy

Exécutez les tâches longues dans tmux pour qu’elles continuent même si vous fermez le terminal ou perdez la connexion SSH.

```bash
tmux new -s train
```

Pour vous détacher de la session, tapez `Ctrl+B` puis `D`. Revenez avec `tmux attach -t train`.

```bash
uv run python scripts/clone.py record --data runs/greedy-games --games 10000 --workers 8
```

- Le programme affiche une ligne toutes les 100 parties avec le temps restant.
- En cas d’interruption, relancez la même commande. Les lots déjà écrits sur disque sont conservés.
- Git ignore `runs/`, donc ces fichiers restent hors des commits.
- Avec `--teacher greedy:plan_depth=0`, vous enregistrez environ 5 fois plus vite les parties d’un greedy plus faible, sans planification du tour. La version complète de `greedy` est le choix par défaut car elle joue mieux et ressemble davantage au joueur qui l’a conçue.

## 5. Cloner greedy

```bash
uv run python scripts/clone.py fit --data runs/greedy-games --run runs/clone --workers 8
```

Le programme affiche une ligne par époque, puis joue 400 parties d’évaluation contre `greedy:plan_depth=0`.

- **« agrees »** mesure la fréquence à laquelle l’option la plus probable du réseau est celle de greedy sur des parties tenues à l’écart de l’entraînement. Sur Mac, avec 4 000 parties du greedy plus faible, l’accord a atteint 69 %. On s’attend ici à un résultat comparable ou supérieur.
- **L’évaluation** a donné 39 % de victoires sur Mac. Un taux nettement supérieur à 0 % indique que le clone parvient à jouer de vraies parties.
- Le résultat se trouve dans `runs/clone/latest.pt`. Vous pouvez déjà l’affronter dans le navigateur (étape 9).

## 6. Mesurer les performances avec un essai court de PPO

Trois itérations permettent de mesurer les durées réelles avant de lancer un entraînement de plusieurs heures.

```bash
uv run python scripts/train_ppo.py --run runs/smoke --init runs/clone/latest.pt --workers 8 --iterations 3 --eval-every 3 --eval-games 64
```

Chaque itération affiche une ligne de ce type.

```
it     2   66012 dec   690 games  collect   5.1s  update   4.2s  ent 0.752  kl 0.0140  clip 0.14  ev 0.66  lag 0.8  turns 19  ...
```

- La somme de `collect` et `update` donne la durée d’une itération. Multipliez-la par 1 000 pour estimer la durée de 1 000 itérations.
- Avec CUDA et des processus de collecte, cherchez `update on cuda` et `workers' inference on cuda` au démarrage. Si la mise à jour utilise le CPU, vérifiez l’étape 3. Pour garder la mise à jour sur CUDA et faire l’inférence sur CPU, ajoutez `--no-gpu-inference`.
- Si `collect` dure beaucoup plus longtemps que `update`, augmentez un peu `--workers`. Si toute la machine ralentit, réduisez cette valeur.

Une fois l’essai terminé, supprimez-le avec `rm -r runs/smoke`.

## 7. Lancer l’entraînement complet

Dans tmux, lancez la commande suivante.

```bash
uv run python scripts/train_ppo.py --run runs/warm --init runs/clone/latest.pt --workers 8 --iterations 1000 2>&1 | tee -a runs/warm.log
```

- **Déroulement.** À chaque itération, les agents jouent environ 65 000 décisions (environ 600 parties), puis le réseau est mis à jour une fois. Il joue 75 % des parties contre lui-même, 20 % contre ses versions passées et 5 % contre `greedy:plan_depth=0`. Le programme enregistre un checkpoint toutes les 20 itérations et joue 400 parties d’évaluation contre `greedy:plan_depth=0` toutes les 50 itérations.
- **Ancrage.** Pendant les 200 premières itérations, la perte pénalise aussi les écarts par rapport au clone, de moins en moins fortement (voir `anchor` et `kl` en fin de ligne). Ensuite, seules les victoires et les défaites comptent.
- **Arrêt et reprise.** Arrêtez l’entraînement avec `Ctrl+C`. Pour repartir du dernier checkpoint (au plus 20 itérations perdues), reprenez la commande en remplaçant `--init runs/clone/latest.pt` par `--resume`. Pour aller plus loin, augmentez `--iterations` avec `--resume`.

La durée optimale reste une question ouverte. Voici une démarche possible.

- Lancez 1 000 itérations (65 millions de décisions, quelques heures), puis examinez les évaluations.
- Si le taux de victoire contre `greedy:plan_depth=0` augmente encore, poursuivez jusqu’à 3 000 itérations ou plus avec `--resume --iterations 3000`.
- On estime qu’il faudra de l’ordre de 10⁹ décisions (15 000 itérations, 1,5 à 3 jours) pour battre l’heuristique. Ce résultat n’est pas garanti.

## 8. Suivre l’entraînement

**TensorBoard** trace chaque métrique du journal à raison d’un point par itération et superpose les expériences de `runs/` sur les mêmes graphiques. Lancez-le sur Ubuntu dans une deuxième fenêtre tmux (`Ctrl+B` puis `C`, et pour changer de fenêtre, `Ctrl+B` puis son numéro).

```bash
uv run tensorboard --logdir runs
```

TensorBoard écoute uniquement en local. Depuis votre ordinateur, redirigez son port via SSH et ouvrez http://127.0.0.1:6006.

```bash
ssh -L 6006:127.0.0.1:6006 <user>@<ubuntu-machine>
```

Les graphiques sont répartis en groupes.

| Groupe | Contenu |
|---|---|
| `eval` | Taux de victoire contre chaque adversaire d’évaluation toutes les 50 itérations. C’est la courbe à suivre en priorité. |
| `ppo` | Mise à jour du réseau, avec `approx_kl`, `clip_fraction`, `explained_variance`, `entropy`, les pertes, `anchor_kl` et `anchor_weight` pendant l’ancrage, `skipped_steps` (voir « Dépannage ») et `learning_rate` (valeur constante de `--learning-rate`, y compris après une reprise) |
| `games` | Parties d’entraînement, taux de victoire par adversaire, durée en tours, proportions de parties nulles et de parties ayant atteint la limite de tours, retard de la politique |
| `speed` | Durées de collecte et de mise à jour en secondes, décisions par seconde |
| `clone` | Perte et accord à chaque époque sur les parties d’entraînement et de validation, ainsi que `learning_rate` en début d’époque (décroissance en cosinus jusqu’à 0) |

Dans « Filter tags », saisissez un motif comme `eval|kl|explained` pour regrouper certains graphiques. Lors d’une reprise, les courbes continuent depuis le checkpoint. Pour vos analyses, les mêmes données figurent dans `metrics.jsonl` et `evaluations.jsonl`.

**Journal.** Consultez-le dans tmux ou avec `tail -f runs/warm.log`. Les repères ci-dessous viennent de la section 8 du [tutoriel PPO](ppo.fr.html).

| Colonne | Bon signe | Point de vigilance |
|---|---|---|
| `kl` | 0,01 à 0,02 | Au-dessus de 0,05 pendant de nombreuses itérations |
| `clip` | 0,1 à 0,3 | Proche de 1 |
| `ev` (variance expliquée par la valeur) | 0,5 à 0,8, en hausse | Redescend vers 0 |
| `ent` (entropie) | Baisse lente | Chute vers 0 dès le début |
| `lag` | Moins de 1 | Au-dessus de 2, réduisez `--games-in-flight` |

**Évaluations.** Pour retrouver le taux de victoire, qui reste la mesure décisive, utilisez cette commande.

```bash
grep "eval vs" runs/warm.log
```

Tous les résultats figurent aussi dans `runs/warm/metrics.jsonl` (une ligne par itération) et `runs/warm/evaluations.jsonl`.

**GPU.** Vérifiez de temps en temps son état dans un autre terminal.

```bash
watch -n 10 nvidia-smi
```

La consommation mémoire devrait rester à peu près stable. Une hausse continue pendant la première heure signalerait une fuite à remonter.

**Face au greedy complet.** L’entraînement utilise la version plus faible pour l’évaluation, car la version complète est 5 fois plus lente. Testez ponctuellement un checkpoint contre la version complète (2 000 parties, environ 10 à 20 minutes).

```bash
OMP_NUM_THREADS=1 uv run python scripts/simulate.py --agents policy:checkpoint=runs/warm/latest.pt greedy --games 2000 --workers 8 --first-seed 3000000000000000
```

`OMP_NUM_THREADS=1` évite que les 8 processus se disputent les cœurs. La graine choisie sépare ces parties de celles de l’entraînement.

## 9. Jouer contre le modèle

**Sur la machine Ubuntu depuis un autre ordinateur.** Démarrez le serveur de jeu sur Ubuntu. Il écoute uniquement en local.

```bash
uv run python scripts/play.py --no-browser --agent policy:checkpoint=runs/warm/latest.pt
```

Sur votre ordinateur, redirigez son port via SSH et ouvrez http://127.0.0.1:8000. La même connexion SSH peut aussi rediriger le port de TensorBoard.

```bash
ssh -L 8000:127.0.0.1:8000 -L 6006:127.0.0.1:6006 <user>@<ubuntu-machine>
```

**Sur votre ordinateur.** Copiez un checkpoint pour jouer localement. Les fichiers `iteration_XXXXXX.pt` contiennent le réseau (quelques Mo) et, pour les sauvegardes récentes, le numéro d’itération. Le fichier `latest.pt` inclut aussi l’optimiseur et les versions précédentes.

```bash
scp <user>@<ubuntu-machine>:ptcg-rl/runs/warm/iteration_001000.pt .
```

```bash
uv run python scripts/play.py --agent policy:checkpoint=iteration_001000.pt
```

**Partager le modèle.** S’il joue bien ou de manière intéressante, publiez-le sur le Hub Hugging Face et ouvrez une pull request pour l’ajouter à la liste des modèles. Consultez le [guide de publication](publishing-models.fr.md).

## Dépannage

- **`torch.cuda.is_available()` renvoie `False`.** Vérifiez d’abord `nvidia-smi`. Si la version de CUDA est inférieure à 13 et qu’aucun pilote plus récent n’est proposé, installez dans l’environnement du projet une version de PyTorch adaptée à votre CUDA depuis le [site de PyTorch](https://pytorch.org/get-started/locally/), par exemple avec `uv pip install torch --index-url https://download.pytorch.org/whl/cu126`. Un prochain `uv sync` rétablira la version CUDA 13. Utilisez ensuite `uv run --no-sync`.
- **Mémoire insuffisante pendant le clonage.** Enregistrez moins de parties ou supprimez certains fichiers `shard_*.npz`. La commande `fit` utilise tous les lots présents dans le répertoire.
- **Mémoire CUDA insuffisante pendant PPO.** Réduisez `--minibatch` (4 096 par défaut), par exemple à 2 048.
- **Demi-précision.** Sur GPU, la mise à jour exécute le réseau en fp16 (environ 1,3 fois plus rapide sur Mac, davantage sur RTX). Si les gradients dépassent la plage du fp16, le pas est ignoré et le facteur d’échelle s’ajuste. Après les premières itérations, `ppo/skipped_steps` devrait être proche de 0. Si cette valeur reste élevée ou si les pertes deviennent NaN, ajoutez `--no-amp`.
- **La machine ne répond plus pendant l’entraînement.** Réduisez `--workers`.
- **Reproduction exacte.** Par défaut, les processus partagent un compteur de décisions par itération. Le nombre de parties jouées par chacun dépend donc du temps d’exécution (collecte 25 % plus rapide). Pour reproduire chaque décision avec la même valeur de `--seed`, ajoutez `--reproducible` et définissez `PYTHONHASHSEED=0` (Python randomise le hachage des chaînes pour chaque processus).
