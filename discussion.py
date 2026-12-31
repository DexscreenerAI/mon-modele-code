"""Mode discussion : fait tourner un modèle ouvert déjà entraîné, sur votre PC.

Le moteur est llama.cpp (téléchargé depuis GitHub) et les modèles viennent de
Hugging Face. Tout s'exécute en local ; rien de ce que vous écrivez ne sort du PC.
"""
import atexit
import http.client
import io
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import tarfile
import threading
import time
import urllib.error
import urllib.request
import zipfile

ICI = os.path.dirname(os.path.abspath(__file__))
DOSSIER_MOTEUR = os.path.join(ICI, "moteur")
DOSSIER_MODELES = os.path.join(ICI, "modeles")
FICHIER_DISCUSSION = os.path.join(ICI, "discussion.json")
FICHIER_ACTIF = os.path.join(DOSSIER_MODELES, "actif.txt")
FICHIER_PID = os.path.join(DOSSIER_MODELES, "moteur.pid")
UA = {"User-Agent": "petit-gpt-code"}
CONTEXTE = 8192            # taille de la mémoire de travail du modèle, en tokens
BUDGET_HISTORIQUE = 14000  # caractères d'historique renvoyés au modèle à chaque message

CONSIGNE = (
    "Tu es un assistant de programmation qui tourne sur l'ordinateur de l'utilisateur. "
    "Réponds en français, de façon claire et directe. Quand tu donnes du code, mets-le dans "
    "un bloc de code et explique brièvement ce qu'il fait. Si tu n'es pas sûr, dis-le. "
    "L'utilisateur peut lancer ton code Python d'un clic et te renvoyer le résultat : donne donc "
    "un programme complet dans un seul bloc ```python, qui fonctionne sans saisie au clavier et "
    "affiche ses résultats avec print. Quand on te renvoie une erreur, corrige et redonne le "
    "programme en entier."
)
DOSSIER_ESPACE = os.path.join(ICI, "espace")  # dossier de travail où s'exécute le code de l'assistant
DUREE_MAX = 30                                # secondes accordées à un programme

MODELES = {
    "experts35": {
        "nom": "Qwen3.6 35B à experts",
        "depot": "bartowski/Qwen_Qwen3.6-35B-A3B-GGUF",
        "fichier": "Qwen_Qwen3.6-35B-A3B-IQ3_XXS.gguf",
        "taille_go": 15.8,
        "description": "Le plus capable. 35 milliards de paramètres dont 3 actifs à chaque mot ; "
                       "réparti entre la carte graphique et la mémoire vive. Demande 16 Go de mémoire vive.",
    },
    "moyen9": {
        "nom": "Qwen3.5 9B",
        "depot": "unsloth/Qwen3.5-9B-GGUF",
        "fichier": "Qwen3.5-9B-Q4_K_M.gguf",
        "taille_go": 5.7,
        "description": "Plus léger et plus rapide, tient entièrement sur une carte de 8 Go. "
                       "Moins capable ; à choisir si le grand modèle est trop lent ou ne démarre pas.",
    },
}
if os.environ.get("MODELE_TEST") == "1":  # petit modèle pour vérifier le fonctionnement
    MODELES["test"] = {
        "nom": "Qwen3.5 0.8B (essai)", "depot": "unsloth/Qwen3.5-0.8B-GGUF",
        "fichier": "Qwen3.5-0.8B-Q4_K_M.gguf", "taille_go": 0.5, "description": "Modèle d'essai.",
    }

serveur = {"proc": None, "port": None, "modele": None, "journal": None}
verrou_serveur = threading.Lock()


class Arret(Exception):
    """L'utilisateur a demandé l'arrêt."""


# ---------------------------------------------------------------- fichiers

def chemin_modele(ident):
    return os.path.join(DOSSIER_MODELES, MODELES[ident]["fichier"])


def modele_installe(ident):
    return os.path.exists(chemin_modele(ident))


def chemin_moteur():
    """Chemin du programme llama-server, ou None s'il n'est pas installé."""
    force = os.environ.get("MODELE_MOTEUR")
    if force:
        return force if os.path.exists(force) else None
    nom = "llama-server.exe" if sys.platform == "win32" else "llama-server"
    for racine, _, fichiers in os.walk(DOSSIER_MOTEUR):
        if nom in fichiers:
            return os.path.join(racine, nom)
    return None


def modele_actif():
    """Le modèle choisi pour discuter : le dernier sélectionné, sinon le premier installé."""
    try:
        ident = open(FICHIER_ACTIF, encoding="utf-8").read().strip()
        if ident in MODELES and modele_installe(ident):
            return ident
    except OSError:
        pass
    return next((i for i in MODELES if modele_installe(i)), None)


def choisir(ident):
    if ident in MODELES and modele_installe(ident):
        with open(FICHIER_ACTIF, "w", encoding="utf-8") as f:
            f.write(ident)
        if serveur["modele"] != ident:
            arreter_serveur()


def etat():
    return {
        "modeles": [{"id": i, "nom": m["nom"], "taille_go": m["taille_go"],
                     "description": m["description"], "installe": modele_installe(i)}
                    for i, m in MODELES.items()],
        "actif": modele_actif(),
        "charge": serveur["modele"] if serveur["proc"] and serveur["proc"].poll() is None else None,
    }


# ----------------------------------------------------------- téléchargement

def telecharger(url, dest, progres, arret):
    """Télécharge url vers dest, en reprenant là où un essai précédent s'est arrêté."""
    partiel = dest + ".partiel"
    deja = os.path.getsize(partiel) if os.path.exists(partiel) else 0
    req = urllib.request.Request(url, headers=dict(UA, **({"Range": f"bytes={deja}-"} if deja else {})))
    try:
        rep = urllib.request.urlopen(req, timeout=60)
    except urllib.error.HTTPError as e:
        if e.code != 416:  # 416 = le fichier partiel est déjà complet
            raise
        os.replace(partiel, dest)
        return
    if rep.status != 206:
        deja = 0  # le serveur renvoie tout le fichier : on repart du début
    total = deja + int(rep.headers.get("Content-Length") or 0)
    debut, recu = time.time(), deja
    with rep, open(partiel, "ab" if deja else "wb") as f:
        while True:
            if arret():
                raise Arret()
            bloc = rep.read(1 << 20)
            if not bloc:
                break
            f.write(bloc)
            recu += len(bloc)
            vitesse = (recu - deja) / max(time.time() - debut, 1e-3)
            progres(recu, total, (total - recu) / vitesse if vitesse and total else None)
    if total and recu < total:
        raise OSError("Téléchargement interrompu. Relancez : il reprendra où il s'est arrêté.")
    os.replace(partiel, dest)


def a_nvidia():
    return shutil.which("nvidia-smi") is not None


def choisir_fichiers_moteur(noms):
    """Parmi les fichiers d'une version de llama.cpp, ceux qui conviennent à cette machine."""
    def premier(motif):
        return next((n for n in sorted(noms) if re.search(motif, n) and not n.startswith("cudart")), None)

    if sys.platform == "win32":
        if a_nvidia():
            # CUDA 12 : compatible avec le plus de pilotes, y compris les cartes récentes.
            principal = premier(r"-bin-win-cuda-12[.\d]*-x64\.zip$") or premier(r"-bin-win-cuda-[.\d]+-x64\.zip$")
            if not principal:
                return []  # version sans fichiers pour carte NVIDIA : on en cherchera une autre
            version = re.search(r"cuda-([.\d]+)-x64", principal)[1]
            runtime = next((n for n in noms if n == f"cudart-llama-bin-win-cuda-{version}-x64.zip"), None)
            return [principal, runtime] if runtime else []
        return [premier(r"-bin-win-cpu-x64\.zip$")]
    if sys.platform == "darwin":
        return [premier(r"-bin-macos-arm64\.tar\.gz$")]
    return [premier(r"-bin-ubuntu-x64\.tar\.gz$")]


def extraire(archive, dossier):
    """Extrait une archive en refusant tout chemin qui sortirait du dossier."""
    racine = os.path.realpath(dossier)

    def sur(nom):
        cible = os.path.realpath(os.path.join(dossier, nom))
        return cible == racine or cible.startswith(racine + os.sep)

    if archive.endswith(".zip"):
        with zipfile.ZipFile(archive) as z:
            for info in z.infolist():
                if sur(info.filename):
                    z.extract(info, dossier)
    else:
        with tarfile.open(archive) as t:
            membres = [m for m in t.getmembers() if sur(m.name) and (m.isfile() or m.isdir() or m.issym())]
            t.extractall(dossier, members=membres, filter="data")


def installer_moteur(dire, progres, arret):
    if chemin_moteur():
        return
    dire("Recherche de la dernière version du moteur llama.cpp…")
    # La toute dernière version est parfois encore en cours de publication, sans ses fichiers :
    # on parcourt les versions récentes et on prend la première qui est complète.
    req = urllib.request.Request("https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=15",
                                 headers=dict(UA, Accept="application/vnd.github+json"))
    version, fichiers, liens = None, [], {}
    for candidate in json.loads(urllib.request.urlopen(req, timeout=30).read()):
        liens = {a["name"]: a["browser_download_url"] for a in candidate.get("assets", [])}
        choix = choisir_fichiers_moteur(list(liens))
        if choix and all(choix):
            version, fichiers = candidate, choix
            break
    if not version:
        raise OSError("Aucune version récente du moteur ne correspond à cette machine. Réessayez dans une heure.")
    os.makedirs(DOSSIER_MOTEUR, exist_ok=True)
    for nom in fichiers:
        dire(f"Téléchargement du moteur : {nom}")
        archive = os.path.join(DOSSIER_MOTEUR, nom)
        telecharger(liens[nom], archive, progres, arret)
        extraire(archive, DOSSIER_MOTEUR)
        os.remove(archive)
    moteur = chemin_moteur()
    if not moteur:
        raise OSError("Le moteur a été téléchargé mais llama-server est introuvable.")
    if sys.platform == "win32":
        # Les bibliothèques de la carte graphique doivent être à côté du programme.
        for racine, _, noms in os.walk(DOSSIER_MOTEUR):
            for n in noms:
                if n.lower().endswith(".dll") and racine != os.path.dirname(moteur):
                    cible = os.path.join(os.path.dirname(moteur), n)
                    if not os.path.exists(cible):
                        shutil.move(os.path.join(racine, n), cible)
    else:
        os.chmod(moteur, 0o755)
    dire(f"Moteur installé (version {version.get('tag_name', '?')}).")


def installer(ident, dire, progres, arret):
    """Installe le moteur puis le modèle demandé. Renvoie 0 si tout est prêt."""
    m = MODELES[ident]
    try:
        libre = shutil.disk_usage(ICI).free / 1e9
        if not modele_installe(ident) and libre < m["taille_go"] + 3:
            dire(f"Pas assez de place sur le disque : {libre:.0f} Go libres, il en faut {m['taille_go'] + 3:.0f}.")
            return 1
        installer_moteur(dire, progres, arret)
        if not modele_installe(ident):
            os.makedirs(DOSSIER_MODELES, exist_ok=True)
            dire(f"Téléchargement du modèle {m['nom']} ({m['taille_go']} Go). Vous pouvez l'arrêter : il reprendra.")
            url = f"https://huggingface.co/{m['depot']}/resolve/main/{m['fichier']}"
            telecharger(url, chemin_modele(ident), progres, arret)
        choisir(ident)
        dire(f"{m['nom']} est prêt. Ouvrez l'onglet « Discussion ».")
        return 0
    except Arret:
        dire("Téléchargement mis en pause. Relancez l'installation pour le reprendre.")
        return 1
    except (urllib.error.URLError, OSError, KeyError, ValueError) as e:
        dire(f"Échec de l'installation : {e}")
        return 1


# ------------------------------------------------------------------ serveur

def arreter_serveur():
    with verrou_serveur:
        proc = serveur["proc"]
        if proc and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
        if serveur["journal"]:
            serveur["journal"].close()
        serveur.update(proc=None, port=None, modele=None, journal=None)
        if os.path.exists(FICHIER_PID):
            os.remove(FICHIER_PID)


def nettoyer_ancien_moteur():
    """Arrête un moteur resté en mémoire après une fermeture brutale du logiciel."""
    try:
        pid = int(open(FICHIER_PID).read())
    except (OSError, ValueError):
        return
    try:
        if sys.platform == "win32":
            # Le filtre sur le nom évite de toucher à un autre programme qui aurait repris ce numéro.
            subprocess.run(["taskkill", "/F", "/PID", str(pid), "/FI", "IMAGENAME eq llama-server.exe"],
                           capture_output=True)
        elif "llama-server" in open(f"/proc/{pid}/cmdline", "rb").read().decode(errors="replace"):
            os.kill(pid, signal.SIGTERM)
    except OSError:
        pass
    try:
        os.remove(FICHIER_PID)
    except OSError:
        pass


atexit.register(arreter_serveur)


def _port_libre():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _pret(port):
    try:
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=3)
        c.request("GET", "/health")
        return c.getresponse().status == 200
    except OSError:
        return False


def demarrer_serveur(ident, info=lambda _: None):
    """Charge le modèle en mémoire (une à plusieurs minutes la première fois). Renvoie le port."""
    with verrou_serveur:
        proc = serveur["proc"]
        if proc and proc.poll() is None and serveur["modele"] == ident:
            return serveur["port"]
    arreter_serveur()
    moteur = chemin_moteur()
    if not moteur or not modele_installe(ident):
        raise OSError("Le modèle n'est pas installé.")
    port = _port_libre()
    # Aucun réglage de répartition ici : llama.cpp mesure la mémoire libre et place lui-même
    # ce qui tient sur la carte graphique, le reste (dont les « experts ») en mémoire vive.
    cmd = [moteur, "-m", chemin_modele(ident), "--host", "127.0.0.1", "--port", str(port),
           "-c", str(CONTEXTE), "-np", "1", "--no-webui", "--jinja",
           "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0"]
    journal = open(os.path.join(DOSSIER_MODELES, "moteur.log"), "w", encoding="utf-8", errors="replace")
    proc = subprocess.Popen(cmd, stdout=journal, stderr=subprocess.STDOUT, cwd=os.path.dirname(moteur))
    with verrou_serveur:
        serveur.update(proc=proc, port=port, modele=ident, journal=journal)
    with open(FICHIER_PID, "w") as f:
        f.write(str(proc.pid))
    info("Chargement du modèle en mémoire…")
    debut = time.time()
    while time.time() - debut < 900:
        if proc.poll() is not None:
            arreter_serveur()
            fin = open(os.path.join(DOSSIER_MODELES, "moteur.log"), encoding="utf-8", errors="replace").read()[-600:]
            raise OSError("Le modèle n'a pas pu démarrer (mémoire insuffisante ?). Fin du journal du moteur :\n" + fin)
        if _pret(port):
            return port
        time.sleep(1)
    arreter_serveur()
    raise OSError("Le chargement du modèle a pris plus de 15 minutes ; abandon.")


# ---------------------------------------------------------------- exécution

def executer(code):
    """Lance un programme Python écrit par l'assistant, dans le dossier espace/, avec une limite de temps.

    Ce n'est pas un bac à sable : le programme tourne avec vos droits. C'est pourquoi
    l'interface ne le lance jamais sans un clic de l'utilisateur sur le code affiché.
    """
    os.makedirs(DOSSIER_ESPACE, exist_ok=True)
    chemin = os.path.join(DOSSIER_ESPACE, "essai.py")
    with open(chemin, "w", encoding="utf-8") as f:
        f.write(code)
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1")
    debut = time.time()
    try:
        r = subprocess.run([sys.executable, "essai.py"], cwd=DOSSIER_ESPACE, env=env,
                           stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           timeout=DUREE_MAX)
        sortie, retour, expire = r.stdout, r.returncode, False
    except subprocess.TimeoutExpired as e:
        sortie, retour, expire = e.stdout or b"", None, True
    sortie = sortie.decode("utf-8", errors="replace")
    if len(sortie) > 4000:  # on garde le début et la fin, là où se trouvent les erreurs
        sortie = sortie[:1500] + "\n[… sortie raccourcie …]\n" + sortie[-2500:]
    return {"sortie": sortie, "retour": retour, "expire": expire, "duree": round(time.time() - debut, 1)}


# --------------------------------------------------------------- discussion

def lire_discussion():
    try:
        return json.load(open(FICHIER_DISCUSSION, encoding="utf-8"))["messages"]
    except (OSError, ValueError, KeyError):
        return []


def ecrire_discussion(messages):
    with open(FICHIER_DISCUSSION + ".tmp", "w", encoding="utf-8") as f:
        json.dump({"messages": messages}, f, ensure_ascii=False)
    os.replace(FICHIER_DISCUSSION + ".tmp", FICHIER_DISCUSSION)


def _contexte(messages):
    """Les derniers messages qui tiennent dans la mémoire de travail du modèle."""
    garde, total = [], 0
    for m in reversed(messages):
        total += len(m["content"])
        if garde and total > BUDGET_HISTORIQUE:
            break
        garde.append({"role": m["role"], "content": m["content"]})
    return [{"role": "system", "content": CONSIGNE}] + garde[::-1]


def repondre(texte, reflexion=True):
    """Ajoute le message à la discussion et renvoie la réponse au fil de l'eau.

    Produit des couples (type, texte) : "info", "reflexion", "texte" ou "erreur".
    """
    ident = modele_actif()
    if not ident:
        yield "erreur", "Aucun modèle installé."
        return
    messages = lire_discussion() + [{"role": "user", "content": texte}]
    ecrire_discussion(messages)
    infos = []
    try:
        if serveur["modele"] != ident or not serveur["proc"] or serveur["proc"].poll() is not None:
            yield "info", "Chargement du modèle en mémoire (une à plusieurs minutes la première fois)…"
        port = demarrer_serveur(ident, infos.append)
    except OSError as e:
        yield "erreur", str(e)
        return
    corps = {"messages": _contexte(messages), "stream": True, "temperature": 0.7}
    if not reflexion:
        corps["chat_template_kwargs"] = {"enable_thinking": False}
    reponse = ""
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=600)
    try:
        conn.request("POST", "/v1/chat/completions", json.dumps(corps), {"Content-Type": "application/json"})
        rep = conn.getresponse()
        if rep.status != 200:
            yield "erreur", f"Le moteur a répondu une erreur ({rep.status}) : {rep.read(300).decode(errors='replace')}"
            return
        for ligne in rep:
            ligne = ligne.strip()
            if not ligne.startswith(b"data:"):
                continue
            donnee = ligne[5:].strip()
            if donnee == b"[DONE]":
                break
            try:
                choix = json.loads(donnee)["choices"]
            except (ValueError, KeyError):
                continue
            delta = choix[0].get("delta", {}) if choix else {}
            if delta.get("reasoning_content"):
                yield "reflexion", delta["reasoning_content"]
            if delta.get("content"):
                reponse += delta["content"]
                yield "texte", delta["content"]
    except (OSError, http.client.HTTPException) as e:
        yield "erreur", f"Connexion au moteur perdue : {e}"
    finally:
        conn.close()  # coupe aussi la génération si l'utilisateur a cliqué sur Arrêter
        if reponse.strip():
            ecrire_discussion(messages + [{"role": "assistant", "content": reponse}])
