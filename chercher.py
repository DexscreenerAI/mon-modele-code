"""Va chercher du code open source sur Internet (GitHub) pour nourrir le modèle.

Télécharge des dépôts populaires sous licence permissive et ne garde que les
fichiers de code, rangés dans corpus/. Rien de ce qui est téléchargé n'est exécuté.

Exemples :
    python chercher.py                       # 30 dépôts Python populaires
    python chercher.py --sujet "web api"     # dépôts Python sur un thème
    python chercher.py --nombre 100 --langage javascript --ext .js

Ensuite :
    python prepare.py --garder-tokenizer     # (sans --garder-tokenizer pour un tout premier modèle)
    python train.py --reprendre --ajouter 10000
"""
import argparse
import io
import json
import os
import tarfile
import time
import urllib.error
import urllib.parse
import urllib.request

LICENCES = ("mit", "apache-2.0", "bsd-3-clause", "bsd-2-clause", "unlicense", "isc")
UA = {"User-Agent": "petit-gpt-code", "Accept": "application/vnd.github+json"}


def get(url, timeout=60):
    return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout).read()


def search(langage, sujet, nombre):
    """Dépôts les plus étoilés pour ce langage, sous licence permissive."""
    repos, page = [], 1
    q = f"language:{langage} stars:>200 " + (sujet or "")
    while len(repos) < nombre and page <= 10:
        url = "https://api.github.com/search/repositories?" + urllib.parse.urlencode(
            {"q": q.strip(), "sort": "stars", "order": "desc", "per_page": 100, "page": page})
        items = json.loads(get(url)).get("items", [])
        if not items:
            break
        for it in items:
            lic = (it.get("license") or {}).get("key")
            if lic in LICENCES and not it.get("fork") and it.get("size", 0) < 300_000:  # < 300 Mo
                repos.append((it["full_name"], it["default_branch"], lic))
        page += 1
        time.sleep(2)  # reste sous la limite de l'API sans compte
    return repos[:nombre]


def download(full_name, branch, exts, dest, max_bytes):
    """Télécharge l'archive du dépôt et n'en extrait que les fichiers de code."""
    data = get(f"https://codeload.github.com/{full_name}/tar.gz/refs/heads/{urllib.parse.quote(branch)}", 300)
    n = 0
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tar:
        for m in tar:
            if not (m.isfile() and m.name.endswith(tuple(exts)) and 50 < m.size < max_bytes):
                continue
            # Nom de fichier reconstruit par nos soins : jamais le chemin fourni par l'archive.
            parts = [p for p in m.name.split("/")[1:] if p not in ("", ".", "..")]
            path = os.path.join(dest, "__".join(parts))
            with open(path, "wb") as f:
                f.write(tar.extractfile(m).read())
            n += 1
    return n


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--nombre", type=int, default=30, help="nombre de dépôts à télécharger")
    ap.add_argument("--langage", default="python")
    ap.add_argument("--sujet", default="", help="mots-clés pour cibler un domaine")
    ap.add_argument("--ext", nargs="*", default=[".py"])
    ap.add_argument("--out", default="corpus")
    ap.add_argument("--max-file-bytes", type=int, default=200_000)
    args = ap.parse_args()

    print(f"Recherche de dépôts {args.langage} sur GitHub…")
    try:
        repos = search(args.langage, args.sujet, args.nombre)
    except urllib.error.URLError as e:
        raise SystemExit(f"Impossible de joindre GitHub ({e}). Vérifiez la connexion, ou réessayez dans une minute.")
    if not repos:
        raise SystemExit("Aucun dépôt trouvé pour cette recherche.")

    total = 0
    for i, (name, branch, lic) in enumerate(repos, 1):
        dest = os.path.join(args.out, name.replace("/", "__"))
        if os.path.isdir(dest):
            print(f"[{i}/{len(repos)}] {name} : déjà présent")
            continue
        os.makedirs(dest)
        try:
            n = download(name, branch, args.ext, dest, args.max_file_bytes)
        except (urllib.error.URLError, tarfile.TarError, OSError) as e:
            os.rmdir(dest) if not os.listdir(dest) else None
            print(f"[{i}/{len(repos)}] {name} : échec ({e})")
            continue
        with open(os.path.join(dest, "SOURCE.txt"), "w") as f:
            f.write(f"https://github.com/{name}\nlicence : {lic}\n")
        total += n
        print(f"[{i}/{len(repos)}] {name} ({lic}) : {n} fichiers")
    print(f"\n{total} nouveaux fichiers dans {args.out}/.")
    print("Étape suivante : python prepare.py --garder-tokenizer   puis   python train.py --reprendre --ajouter 10000")


if __name__ == "__main__":
    main()
