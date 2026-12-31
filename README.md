# Mon modèle d'IA pour coder

Un petit GPT écrit à la main en PyTorch et entraîné de zéro sur du code.
Il complète du code : on lui donne un début, il écrit la suite.

## À quoi s'attendre

C'est un modèle d'apprentissage, pas un concurrent de Copilot ou de Claude.
Avec quelques heures de GPU, il produit du code à la syntaxe plausible et
reconnaît les motifs courants, mais il ne « comprend » pas une consigne et ne
sait pas discuter. Les vrais assistants ont des milliers de fois plus de
paramètres et de données.

## Démarrage rapide

**Windows** : double-cliquez sur `Lancer.bat`.

Au premier lancement, tout s'installe tout seul (10 à 20 minutes). Ensuite
le logiciel s'ouvre dans votre navigateur, avec deux onglets.

**Discussion** : un assistant qui comprend le français, écrit et corrige du
code, et réfléchit avant de répondre. Il utilise un modèle ouvert déjà
entraîné, à télécharger une fois depuis l'onglet :

| Modèle | Téléchargement | Pour quelle machine |
|---|---|---|
| Qwen3.6 35B à experts | 15,8 Go | carte graphique de 8 Go et 16 Go de mémoire vive |
| Qwen3.5 9B | 5,7 Go | carte graphique de 8 Go, plus rapide, moins capable |

Sous chaque programme Python écrit par l'assistant, un bouton « Lancer ce
code » l'exécute dans le dossier `espace/` (30 secondes au plus) et affiche le
résultat. En cas d'erreur, celle-ci est renvoyée à l'assistant, qui corrige.
Le programme tourne sur votre PC avec vos droits : lisez-le avant de le lancer.

Le premier message charge le modèle en mémoire, ce qui prend une à plusieurs
minutes. La discussion est conservée d'un lancement à l'autre.

**Modèle maison** : le petit modèle entraîné de zéro. Vous tapez un début de
code, il écrit la suite. Les boutons de gauche servent à l'entraîner, à savoir
de quoi il a besoin et à lui chercher plus de code sur Internet. C'est un
terrain d'apprentissage : il complète du code mais ne répond pas à des questions.

L'entraînement et la discussion se partagent la carte graphique : on ne peut
pas faire les deux en même temps.

Tout tourne sur votre machine. Gardez la fenêtre noire ouverte pendant
l'utilisation ; la fermer quitte le logiciel.

**Linux / Mac** : `./lancer.sh`

**Mises à jour** : automatiques. À chaque lancement, le logiciel installe la
dernière version s'il y en a une. Pendant l'utilisation, un bandeau « Nouvelle
version disponible » apparaît en haut : un clic l'installe et le logiciel
redémarre tout seul. Votre modèle entraîné et vos données ne sont pas touchés.

Le reste de ce guide décrit l'utilisation manuelle, pour ceux qui veulent
régler les détails.

## Installation manuelle


```bash
python -m venv .venv
```

```bash
source .venv/bin/activate
```

(sous Windows : `.venv\Scripts\activate`)

Avec une carte NVIDIA, installez d'abord PyTorch avec CUDA en suivant la
commande donnée sur https://pytorch.org/get-started/locally/, puis :

```bash
pip install -r requirements.txt
```

## Utilisation

**1. Rassembler du code.** Sans option, le script prend le code Python déjà
installé sur la machine (environ 50 millions de tokens). Ajoutez le vôtre avec
`--source`.

```bash
python prepare.py
```

**2. Entraîner.** Choisissez la taille selon la mémoire de votre GPU.

| `--taille`  | Paramètres | Mémoire GPU | Durée indicative (20 000 pas) |
|-------------|-----------:|-------------|-------------------------------|
| `minuscule` | 3 M        | aucune (CPU)| pour tester                   |
| `petit`     | 14 M       | 4 Go        | ~1 h                          |
| `moyen`     | 30 M       | 6-8 Go      | ~2-3 h                        |
| `grand`     | 92 M       | 12 Go et +  | ~10 h et plus                 |

Les durées dépendent beaucoup de la carte ; le script affiche le temps restant.

```bash
python train.py --taille moyen
```

Ctrl+C sauvegarde et s'arrête ; `python train.py --reprendre` continue.
En cas d'erreur « out of memory », baissez `--batch` (16, puis 8) ou la taille.
`--compile` accélère l'entraînement sous Linux.

**3. Faire compléter du code.**

```bash
python generate.py "def fibonacci(n):"
```

Sans argument, le script passe en mode interactif.

## Le faire progresser

Le modèle ne s'améliore pas tout seul : il progresse quand on lui donne plus
de code ou plus de temps d'entraînement. Trois outils pour ça.

**Savoir ce dont il a besoin.** Le diagnostic lit l'état du modèle et indique
la prochaine action utile : plus de code, plus de pas, un modèle plus grand.

```bash
python diagnostic.py
```

**Aller chercher du code sur Internet.** Télécharge des dépôts GitHub
populaires sous licence permissive dans `corpus/` (rien n'est exécuté).
`--sujet "web api"` cible un domaine, `--nombre 100` en prend davantage.

```bash
python chercher.py
```

**Continuer l'entraînement avec le nouveau code.** `--garder-tokenizer` est
indispensable : sans lui le vocabulaire change et le modèle est à refaire.

```bash
python prepare.py --garder-tokenizer
```

```bash
python train.py --reprendre --ajouter 10000
```

Changer de taille de modèle impose en revanche de repartir de zéro.

## Les fichiers

| Fichier         | Rôle                                                        |
|-----------------|-------------------------------------------------------------|
| `model.py`      | Le transformer : attention, MLP, génération avec cache      |
| `prepare.py`    | Collecte le code, entraîne le tokenizer BPE, encode          |
| `train.py`      | Boucle d'entraînement, checkpoints, reprise                 |
| `generate.py`   | Complétion de code                                          |
| `diagnostic.py` | Dit ce dont le modèle a besoin                              |
| `chercher.py`   | Télécharge du code open source depuis GitHub                |
| `Lancer.bat`, `lancer.sh` | Lancement en un clic                              |
| `interface.py`, `interface.html` | L'interface graphique, dans le navigateur  |
| `discussion.py` | Mode discussion : télécharge et lance un modèle ouvert      |
| `menu.py`       | Menu en mode texte pour le modèle maison (`python menu.py`) |
| `mise_a_jour.py` | Récupère la dernière version depuis GitHub                 |
