"""Menu simple : tout se pilote avec des numéros, sans rien taper d'autre."""
import os
import subprocess
import sys

ICI = os.path.dirname(os.path.abspath(__file__))
os.chdir(ICI)


def run(script, *args):
    print()
    try:
        subprocess.run([sys.executable, script, *args])
    except KeyboardInterrupt:
        pass
    print()


def taille_conseillee():
    """Choisit la taille du modèle d'après la mémoire du GPU."""
    import torch
    if torch.cuda.is_available():
        vram = torch.cuda.get_device_properties(0).total_memory / 1e9
        return "grand" if vram >= 12 else "moyen" if vram >= 6 else "petit"
    if torch.backends.mps.is_available():
        return "moyen"
    return "minuscule"


def entrainer():
    if not os.path.exists("data/train.bin"):
        print("\nPremière fois : je rassemble d'abord du code pour apprendre…")
        run("prepare.py")
    if os.path.exists("checkpoints/dernier.pt"):
        run("train.py", "--reprendre", "--ajouter", "10000")
    else:
        taille = taille_conseillee()
        print(f"\nTaille choisie pour votre machine : {taille}")
        run("train.py", "--taille", taille)


def chercher():
    sujet = input("Un thème en anglais (ex. web, game, data) ou Entrée pour du code varié : ").strip()
    run("chercher.py", *(["--sujet", sujet] if sujet else []))
    garder = ["--garder-tokenizer"] if os.path.exists("data/tokenizer.json") else []
    run("prepare.py", *garder)
    print("Le nouveau code est prêt. Choisissez 1 pour entraîner le modèle dessus.")


def main():
    while True:
        a_un_modele = os.path.exists("checkpoints/meilleur.pt")
        print("=" * 46)
        print("  MON MODÈLE D'IA POUR CODER")
        print("=" * 46)
        print("  1. Entraîner le modèle" + (" (continuer)" if a_un_modele else " (première fois)"))
        print("  2. Lui faire écrire du code")
        print("  3. De quoi a-t-il besoin ?")
        print("  4. Chercher plus de code sur Internet")
        print("  5. Mettre à jour le logiciel")
        print("  6. Quitter")
        print("\n  Pendant un entraînement, Ctrl+C sauvegarde et revient ici.")
        try:
            choix = input("\nVotre choix (1-6) : ").strip()
        except (EOFError, KeyboardInterrupt):
            return
        if choix == "1":
            entrainer()
        elif choix == "2":
            if a_un_modele:
                run("generate.py")
            else:
                print("\nPas encore de modèle : choisissez d'abord 1.\n")
        elif choix == "3":
            run("diagnostic.py")
        elif choix == "4":
            chercher()
        elif choix == "5":
            print()
            if subprocess.run([sys.executable, "mise_a_jour.py"]).returncode == 2:
                input("\nAppuyez sur Entrée pour fermer, puis relancez le logiciel. ")
                return
            print()
        elif choix == "6":
            return


if __name__ == "__main__":
    main()
