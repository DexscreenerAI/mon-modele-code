"""Prépare les données : collecte du code, entraîne le tokenizer, encode le tout.

Exemples :
    python prepare.py                         # corpus de départ : le code Python installé sur la machine
    python prepare.py --source ~/mes_projets  # votre propre code (plusieurs dossiers possibles)
    python prepare.py --source ~/a ~/b --ext .py .js
    python prepare.py --garder-tokenizer --source ~/a ~/nouveau   # ajouter du code à un modèle déjà entraîné

Le dossier corpus/ (rempli par chercher.py) est toujours inclus s'il existe.
"""
import argparse
import hashlib
import os
import random
import sys
import sysconfig
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

EOT = "<|fin|>"  # marque la fin d'un fichier
IGNORED_DIRS = {".git", "__pycache__", "node_modules", ".venv", "venv", ".tox", "build", "dist"}


def default_sources():
    """Sans --source : la bibliothèque standard Python et les paquets installés."""
    paths = {sysconfig.get_path("stdlib"), sysconfig.get_path("purelib")}
    return [p for p in paths if p and os.path.isdir(p)]


def collect(sources, exts, max_bytes):
    """Renvoie la liste des fichiers de code, sans doublons ni fichiers anormaux."""
    seen, files = set(), []
    for src in sources:
        for root, dirs, names in os.walk(os.path.expanduser(src)):
            dirs[:] = [d for d in dirs if d not in IGNORED_DIRS]
            for name in names:
                if not name.endswith(tuple(exts)):
                    continue
                path = os.path.join(root, name)
                try:
                    text = Path(path).read_text(encoding="utf-8")
                except (UnicodeDecodeError, OSError):
                    continue
                if not (50 < len(text) < max_bytes):
                    continue
                # Écarte les fichiers générés ou minifiés (lignes gigantesques).
                if max(map(len, text.splitlines())) > 1000:
                    continue
                digest = hashlib.sha1(text.encode()).digest()
                if digest in seen:
                    continue
                seen.add(digest)
                files.append(text)
    return files


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", nargs="*", help="dossiers contenant du code")
    ap.add_argument("--ext", nargs="*", default=[".py"], help="extensions à garder")
    ap.add_argument("--vocab-size", type=int, default=8192)
    ap.add_argument("--max-file-bytes", type=int, default=200_000)
    ap.add_argument("--out", default="data")
    ap.add_argument("--tokenizer-sample-mb", type=int, default=30,
                    help="quantité de code (Mo) utilisée pour apprendre le vocabulaire")
    ap.add_argument("--garder-tokenizer", action="store_true",
                    help="réutilise le tokenizer existant (obligatoire pour continuer d'entraîner un modèle)")
    args = ap.parse_args()

    sources = args.source or default_sources()
    if os.path.isdir("corpus") and "corpus" not in sources:
        sources.append("corpus")
    print("Sources :", *sources, sep="\n  ")
    files = collect(sources, args.ext, args.max_file_bytes)
    if len(files) < 20:
        sys.exit(f"Seulement {len(files)} fichiers trouvés : il en faut bien plus pour entraîner un modèle.")
    random.seed(0)
    random.shuffle(files)
    n_val = max(1, len(files) // 50)  # 2 % de fichiers entiers pour la validation
    val, train = files[:n_val], files[n_val:]
    chars = sum(map(len, files))
    print(f"{len(files)} fichiers, {chars / 1e6:.1f} Mo de code ({len(val)} fichiers en validation)")

    tok_path = os.path.join(args.out, "tokenizer.json")
    if args.garder_tokenizer:
        if not os.path.exists(tok_path):
            sys.exit(f"Aucun tokenizer à réutiliser dans {args.out}/")
        tok = Tokenizer.from_file(tok_path)
        print("Tokenizer existant réutilisé.")
    else:
        # Tokenizer BPE au niveau des octets : aucun caractère inconnu, espaces et
        # retours à la ligne conservés tels quels (indispensable pour l'indentation).
        tok = Tokenizer(models.BPE())
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tok.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(
            vocab_size=args.vocab_size,
            special_tokens=[EOT],
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            show_progress=False,
        )
        # Un échantillon suffit pour apprendre le vocabulaire, et économise la mémoire.
        echantillon, taille = [], 0
        for text in train:
            echantillon.append(text)
            taille += len(text)
            if taille > args.tokenizer_sample_mb * 1_000_000:
                break
        print(f"Entraînement du tokenizer sur {taille / 1e6:.0f} Mo de code…")
        tok.train_from_iterator(echantillon, trainer)
        del echantillon

    os.makedirs(args.out, exist_ok=True)
    tok.save(tok_path)
    eot = tok.token_to_id(EOT)
    for name, split in (("train", train), ("val", val)):
        # Encodage par petits paquets, écrits au fur et à mesure : la mémoire reste basse.
        total = 0
        with open(os.path.join(args.out, f"{name}.bin"), "wb") as f:
            for i in range(0, len(split), 100):
                ids = []
                for enc in tok.encode_batch(split[i:i + 100]):
                    ids.extend(enc.ids)
                    ids.append(eot)
                np.array(ids, dtype=np.uint16).tofile(f)
                total += len(ids)
                if name == "train" and i % 2000 == 0:
                    print(f"Encodage : {i}/{len(split)} fichiers")
        print(f"{name}: {total / 1e6:.2f} M tokens")
    print(f"Terminé. Vocabulaire : {tok.get_vocab_size()} tokens. Données dans {args.out}/")


if __name__ == "__main__":
    main()
