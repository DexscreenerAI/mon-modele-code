"""Analyse l'état du modèle et dit, en clair, ce dont il a besoin pour progresser.

    python diagnostic.py
"""
import argparse
import math
import os

import torch


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="checkpoints")
    args = ap.parse_args()

    besoins, ok = [], []

    # --- Matériel ---
    if torch.cuda.is_available():
        vram = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"GPU : {torch.cuda.get_device_name(0)} ({vram:.0f} Go)")
        conseil = "grand" if vram >= 12 else "moyen" if vram >= 6 else "petit"
    elif torch.backends.mps.is_available():
        print("GPU : Apple Silicon")
        vram, conseil = None, "moyen"
    else:
        print("GPU : aucun détecté")
        vram, conseil = None, "minuscule"
        besoins.append("Un GPU. Sans lui, seule la taille « minuscule » est entraînable. "
                       "Si vous avez une carte NVIDIA, installez PyTorch avec CUDA (voir README.md).")

    # --- Données ---
    train_bin = os.path.join(args.data, "train.bin")
    if not os.path.exists(train_bin):
        print("\nIl me faut d'abord des données : lancez  python prepare.py --source <vos dossiers de code>")
        return
    n_tokens = os.path.getsize(train_bin) // 2
    print(f"Données : {n_tokens / 1e6:.1f} M tokens")

    # --- Modèle ---
    ckpt_path = os.path.join(args.out, "dernier.pt")
    if not os.path.exists(ckpt_path):
        print(f"\nPas encore de modèle. Il me faut un entraînement : lancez  python train.py --taille {conseil}")
        return
    ckpt = torch.load(ckpt_path, map_location="cpu")
    cfg, hist = ckpt["config"], ckpt.get("history", [])
    n_params = sum(v.numel() for k, v in ckpt["model"].items() if k != "head.weight")
    print(f"Modèle : {n_params / 1e6:.1f} M paramètres, {ckpt['step']} pas effectués")
    if not hist:
        print("\nPas encore d'évaluation enregistrée : laissez l'entraînement tourner plus longtemps.")
        return
    train_loss, val_loss = hist[-1]["train"], hist[-1]["val"]
    best = ckpt["best_val"]
    print(f"Perte : entraînement {train_loss:.2f}, validation {val_loss:.2f} (meilleure : {best:.2f})")
    print(f"        -> le modèle hésite en moyenne entre ~{math.exp(best):.0f} tokens possibles à chaque étape")

    ratio = n_tokens / n_params  # tokens d'entraînement par paramètre
    ecart = val_loss - train_loss
    passes = ckpt["step"] * ckpt.get("tokens_par_pas", 0) / n_tokens

    # --- Ce dont le modèle a besoin ---
    if ecart > 0.3 or val_loss > best + 0.15:
        besoins.append(
            f"Plus de code. Il apprend ses données par cœur (écart validation/entraînement de {ecart:.2f}) "
            f"au lieu de généraliser. Visez au moins {max(10 * n_params, 2 * n_tokens) / 1e6:.0f} M tokens : "
            "python prepare.py --garder-tokenizer --source <anciens dossiers> <nouveaux dossiers>")
    elif ratio < 3:
        besoins.append(
            f"Plus de code. Il n'a que {ratio:.1f} tokens par paramètre ; il en faudrait 10 ou plus "
            f"(~{10 * n_params / 1e6:.0f} M tokens) pour exploiter cette taille de modèle.")
    else:
        ok.append("La quantité de données est suffisante pour cette taille de modèle.")

    en_progres = len(hist) >= 3 and hist[-3]["val"] - val_loss > 0.02
    if len(hist) < 3 or en_progres:
        if ecart <= 0.3:
            besoins.append("Plus d'entraînement. La perte de validation baisse encore : "
                           "python train.py --reprendre --ajouter 10000")
    else:
        ok.append("L'entraînement a convergé : ajouter des pas sur les mêmes données n'apportera presque rien.")
        tailles = ["minuscule", "petit", "moyen", "grand"]
        actuelle = next((t for t in tailles if _match(t, cfg)), None)
        if ecart < 0.1 and ratio >= 10 and actuelle in tailles[:-1]:
            suivante = tailles[tailles.index(actuelle) + 1]
            if tailles.index(suivante) <= tailles.index(conseil):
                besoins.append(
                    f"Un modèle plus grand. Il a tiré tout ce qu'il pouvait de ses données sans les mémoriser : "
                    f"sa capacité est le facteur limitant. Relancez : python train.py --taille {suivante}")
            else:
                besoins.append("Un GPU avec plus de mémoire pour passer à la taille supérieure : "
                               "le modèle actuel est au maximum de ce que votre matériel permet.")

    if passes and passes > 30 and ecart > 0.3:
        besoins.append(f"Arrêter de repasser sur les mêmes données (déjà ~{passes:.0f} passages).")

    print()
    if besoins:
        print("Ce dont le modèle a besoin, par ordre de priorité :")
        for i, b in enumerate(besoins, 1):
            print(f"  {i}. {b}")
    for o in ok:
        print(f"  ✓ {o}")
    if not besoins:
        print("Rien de plus à faire avec ces données et ce matériel : le modèle est au mieux de sa forme.")


def _match(taille, cfg):
    from model import PRESETS
    return all(cfg[k] == v for k, v in PRESETS[taille].items())


if __name__ == "__main__":
    main()
