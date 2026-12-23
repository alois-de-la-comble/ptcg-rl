# Décisions d’arbitrage appliquées par le moteur

[English](rulings.md) / **Français**

Les règles viennent de [PTCG Legends, Rules by Era (2007-2010)](https://www.ptcglegends.com/rules-by-era) et du [compendium de l’ère EX](https://compendium.pokegym.net/compendium-ex.html) (dernière mise à jour en février 2008). Nous avons tranché les points que le compendium ne couvre pas pour les besoins du projet le 28/11/2026.

## Règles générales

| Point | Règle appliquée | Source |
|---|---|---|
| Premier tour | Le premier joueur pioche et peut attaquer. Il ne peut jouer aucune carte Dresseur (Objet, Supporter, Stade). | Rules by Era 2007-2010 et compendium, *Starting the Game* (mai 2007) |
| Évolution | Un joueur ne peut faire évoluer aucun Pokémon lors de son premier tour, ni faire évoluer un Pokémon qu’il vient de mettre en jeu ce tour-ci. | Règle standard |
| Mulligan | L’adversaire peut piocher jusqu’à 1 carte par mulligan (au choix, de 0 à n) avant de placer ses Pokémon. | Rules by Era |
| Mise en place | Les Pokémon sont posés face cachée. Pendant la mise en place, `observe()` masque ceux de l’adversaire. | Règle standard |
| Listes de decks | Les listes sont publiques. Chaque joueur connaît le deck adverse et ses 60 cartes. La fonction `observe()` fournit son nom et la liste complète parmi les cartes non localisées. Les listes de tournoi de l’époque sont publiques. | Choix du projet |
| Faiblesse et Résistance | On applique les valeurs imprimées (×2, −30), sauf sur le Banc. | Rules by Era |
| Victoire simultanée | Le joueur qui remplit le plus de conditions de victoire l’emporte. À égalité, la partie est **nulle**. Le moteur ne simule pas la mort subite. | Compendium, *Win States* (mars 2005) |
| Limite de tours | Au bout de 200 tours, la partie est nulle. Cette précaution pour le RL n’intervient jamais en pratique, car un deck se vide avant. | Choix du moteur |
| Effets des attaques | Ils disparaissent quand le Pokémon évolue, bat en retraite ou rejoint le Banc à la suite d’un échange. | Règle standard |
| Paralysie | Elle disparaît lors des vérifications qui suivent le tour du propriétaire du Pokémon. | Règle standard |
| Poké-Powers activables | Chaque Pokémon peut activer son pouvoir une fois par tour pendant la phase principale, sauf en cas d’État spécial ou de blocage par Shield Beam. Après évolution, il peut utiliser son nouveau pouvoir dès ce tour, même si le stade précédent a utilisé le sien. Une retraite ou un échange ne permet pas de deuxième utilisation. | Rules by Era et compendium, *Poké-Powers* |
| Effets pendant le prochain tour adverse | Un effet sur un Pokémon qui dure « pendant le prochain tour de votre adversaire » (Agility, impossibilité de battre en retraite ou d’attaquer) ne s’applique que pendant ce tour. Il cesse plus tôt si le Pokémon évolue ou quitte le Poste Actif. | Règle standard |

## Cartes

| Carte | Règle appliquée | Source |
|---|---|---|
| Absol ex — Cursed Eyes | S’il y a moins de 3 marqueurs, on les déplace tous. On peut les placer sur n’importe quel autre Pokémon adverse. | Compendium (février 2007) |
| Espeon ex — Psyloop | Compte les cartes Dresseur adverses en jeu, donc le Stade et le Supporter de l’adversaire. Votre propre Stade ne compte pas. | Compendium (septembre 2005), par déduction pour les Supporters |
| Jolteon ex — Thunder Blast | On peut défausser toute carte attachée qui fournit actuellement de l’Énergie Électrique (Énergie de base, Multi Energy, Holon's Castform). À l’époque, une Rainbow Energy ou Multi Energy satisfait la consigne « discard a Fire Energy card ». Seule la mention « basic Fire Energy » l’exclut. La distinction entre « Energy card » et « Energy » apparaît plus tard. | Discussion WotC (2001) et entrées du compendium sur [Rainbow Energy](https://compendium.pokegym.net/category/6-energy/rainbow-energy/) et Multi Energy (décembre 2003) |
| Darkness Energy (EX Emerald) | Cette Énergie spéciale fournit de l’Énergie Obscurité. Chaque exemplaire attaché à un Pokémon Obscurité (ou dont le nom contient « Dark ») ajoute 10 dégâts au Pokémon Actif avant application de la Faiblesse et de la Résistance, uniquement si l’attaque inflige des dégâts. Ce bonus ne touche jamais le Banc. En sa présence, Multi Energy fournit de l’Énergie Incolore. Les données de la carte la classaient initialement comme Énergie de base. | Texte de la carte et compendium (septembre 2003, juin 2005) |
| Multi Energy | Fournit de l’Énergie Incolore si une autre Énergie spéciale est attachée, y compris une deuxième Multi Energy (elles se neutralisent). | Compendium (septembre 2003) |
| Mew ex — Versatile | Copie les attaques de tous les Pokémon en jeu, des deux côtés, Banc compris. Le Poké-Body du Pokémon d’origine (Rage Aura, Star Light) ne réduit pas le coût. Les effets qui nomment le Pokémon d’origine s’appliquent à Mew ex. Thunder Blast défausse une Énergie de Mew et Agility protège Mew. | Compendium (2006-2007) pour le Poké-Body, choix du projet pour le reste |
| Holon's Castform ou Voltorb comme Énergie | Compte comme l’attachement d’Énergie du tour. Une fois la carte revenue en main (Super Scoop Up), elle redevient un Pokémon. | Choix du projet |
| Super Scoop Up | L’Actif ne peut revenir en main que si un Pokémon du Banc peut le remplacer. Sans remplaçant, le coup serait techniquement légal mais ferait perdre la partie à coup sûr. Le moteur l’interdit. | Choix du projet |
| Windstorm | Ne se joue que s’il existe une carte à défausser (ici, un Stade). | Compendium (septembre 2006) |
| Giant Stump | Chaque joueur choisit ses propres Pokémon à défausser, en commençant par celui qui a joué le Stade. Une défausse ne vaut pas un KO et ne rapporte aucune Récompense. Avec 3 Pokémon sur le Banc, on ne peut plus y poser de Pokémon de Base. | Compendium (février 2006) |
| Holon Scientist | Ne se joue que si on pioche au moins 1 carte après la défausse. | Compendium (janvier 2007) |
| Jirachi ex — Shield Beam | Bloque aussi les Poké-Powers qui se déclenchent à la mise en jeu (Cursed Eyes, Evolutionary Thunder…). | Texte de la carte (« can't use any Poké-Powers ») |
| Holon's Castform | Ne porte pas le symbole δ et ne compte donc ni pour Delta Draw ni pour Holon Adventurer. | Image de la carte |
| Recherche dans le deck | On peut toujours « ne rien trouver », car le deck est une zone cachée. | Règle standard |
