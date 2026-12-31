"""Met le logiciel à jour depuis GitHub, sans toucher au modèle ni aux données.

    python mise_a_jour.py
"""
import io
import os
import subprocess
import sys
import urllib.error
import urllib.request
import zipfile

DEPOT = "DexscreenerAI/mon-modele-code"
URL = f"https://codeload.github.com/{DEPOT}/zip/refs/heads/main"
EXTENSIONS = (".py", ".bat", ".sh", ".md", ".txt", ".html")
ICI = os.path.dirname(os.path.abspath(__file__))


def main():
    print("Recherche de la dernière version…")
    try:
        req = urllib.request.Request(URL, headers={"User-Agent": "petit-gpt-code"})
        archive = urllib.request.urlopen(req, timeout=120).read()
    except urllib.error.URLError as e:
        print(f"Impossible de joindre GitHub ({e}). Vérifiez la connexion.")
        return 1

    changes, besoin_pip = [], False
    with zipfile.ZipFile(io.BytesIO(archive)) as z:
        for info in z.infolist():
            parts = info.filename.split("/")
            # Uniquement les fichiers du programme, à la racine : jamais data/, checkpoints/, corpus/.
            if info.is_dir() or len(parts) != 2 or not parts[1].endswith(EXTENSIONS):
                continue
            nom = os.path.basename(parts[1])
            chemin = os.path.join(ICI, nom)
            nouveau = z.read(info)
            ancien = open(chemin, "rb").read() if os.path.exists(chemin) else None
            if nouveau == ancien:
                continue
            with open(chemin + ".tmp", "wb") as f:
                f.write(nouveau)
            os.replace(chemin + ".tmp", chemin)
            changes.append(nom)
            besoin_pip |= nom == "requirements.txt"

    if not changes:
        print("Vous avez déjà la dernière version.")
        return 0
    print("Fichiers mis à jour : " + ", ".join(sorted(changes)))
    if besoin_pip:
        print("Installation des nouveaux composants…")
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", os.path.join(ICI, "requirements.txt")])
    print("Mise à jour terminée. Votre modèle et vos données sont intacts.")
    return 2  # 2 = des fichiers ont changé, le menu doit redémarrer


if __name__ == "__main__":
    sys.exit(main())
