"""Interface graphique : ouvre le logiciel dans le navigateur.

    python interface.py

Tout reste sur votre machine : le serveur n'écoute que sur 127.0.0.1.
"""
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
import webbrowser
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ICI = os.path.dirname(os.path.abspath(__file__))
os.chdir(ICI)
import discussion  # noqa: E402  (après le changement de dossier)
STOP = os.path.join("checkpoints", "STOP")
PROGRES = re.compile(r"pas\s+(\d+)/(\d+) \| perte ([\d.]+).*?reste ~(\d+) min")

journal = deque(maxlen=400)
tache = {"nom": None, "en_cours": False, "etape": "", "pas": 0, "total": 0, "perte": None, "reste": None}
processus = None
verrou = threading.Lock()
appareil = {"nom": "détection…", "taille": "minuscule", "gpu": False}
modele = {"mtime": None, "model": None, "tok": None, "device": None}
verrou_gen = threading.Lock()

# Mises à jour : vérifiées au démarrage puis régulièrement. Désactivées dans une
# copie de développement (dossier .git), pour ne pas écraser un travail en cours.
MAJ_ACTIVE = not os.path.isdir(".git")
MAJ_INTERVALLE = int(os.environ.get("MODELE_MAJ_INTERVALLE", 1800))
RELANCE_AUTO = os.environ.get("MODELE_LANCEUR") == "1"  # le lanceur redémarre le logiciel après une mise à jour
maj = {"disponible": False}
sortie = {"code": 0, "serveur": None}


def surveiller_maj():
    import mise_a_jour
    while True:
        time.sleep(MAJ_INTERVALLE)
        try:
            maj["disponible"] = mise_a_jour.main(appliquer=False, timeout=15, dire=lambda *_: None) == 2
        except Exception:
            pass


def installer_maj():
    """Installe la nouvelle version puis redémarre le logiciel."""
    import mise_a_jour
    with verrou:
        if tache["en_cours"]:
            return {"erreur": "Attendez la fin de la tâche en cours (ou arrêtez-la) avant de mettre à jour."}
        code = mise_a_jour.main(dire=journal.append)
    if code == 1:
        return {"erreur": "Impossible de joindre GitHub. Vérifiez la connexion."}
    maj["disponible"] = False
    if code == 2 and RELANCE_AUTO:
        sortie["code"] = 3  # 3 = le lanceur redémarre sans rouvrir d'onglet
        threading.Timer(0.5, sortie["serveur"].shutdown).start()
        return {"redemarrage": True}
    return {"redemarrage": False, "relancer": code == 2}


def detecter_appareil():
    import torch
    if torch.cuda.is_available():
        vram = torch.cuda.get_device_properties(0).total_memory / 1e9
        appareil.update(nom=f"{torch.cuda.get_device_name(0)} ({vram:.0f} Go)", gpu=True,
                        taille="grand" if vram >= 12 else "moyen" if vram >= 6 else "petit")
    elif torch.backends.mps.is_available():
        appareil.update(nom="GPU Apple Silicon", gpu=True, taille="moyen")
    else:
        appareil.update(nom="Processeur seul (pas de GPU)", gpu=False, taille="minuscule")


def executer(nom, etapes):
    """Lance une suite de commandes en arrière-plan et recopie leur sortie dans le journal."""
    global processus
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
    code = 0
    for etape, args in etapes:
        tache.update(etape=etape)
        journal.append(f"▶ {etape}")
        if callable(args):  # étape interne (téléchargement), pas un programme séparé
            code = args()
            if code != 0 or tache.get("arret"):
                break
            continue
        processus = subprocess.Popen(
            [sys.executable, *args], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace", env=env)
        for ligne in processus.stdout:
            ligne = ligne.rstrip()
            m = PROGRES.search(ligne)
            if m:
                tache.update(pas=int(m[1]), total=int(m[2]), perte=float(m[3]), reste=int(m[4]))
            if ligne:
                journal.append(ligne)
        code = processus.wait()
        if code not in (0, 2) or tache.get("arret"):
            break
    journal.append("■ Arrêté." if tache.get("arret") else "■ Terminé." if code in (0, 2) else "■ Échec (voir ci-dessus).")
    tache.update(en_cours=False, etape="", arret=False)
    processus = None


def lancer(action, sujet=""):
    with verrou:
        if tache["en_cours"]:
            return "Une tâche est déjà en cours."
        a_donnees = os.path.exists("data/train.bin")
        garder = ["--garder-tokenizer"] if os.path.exists("data/tokenizer.json") else []
        if action == "installer":
            if sujet not in discussion.MODELES:
                return "Modèle inconnu."

            def progres(recu, total, reste):
                tache.update(pas=int(recu / 1e6), total=int(total / 1e6), reste=None if reste is None else int(reste / 60))
            etapes = [("Téléchargement", lambda: discussion.installer(
                sujet, journal.append, progres, lambda: bool(tache.get("arret"))))]
        elif action == "entrainer":
            discussion.arreter_serveur()  # libère la carte graphique pour l'entraînement
            etapes = [] if a_donnees else [("Collecte du code", ["prepare.py"])]
            etapes.append(("Entraînement", ["train.py", "--continuer", "--taille", appareil["taille"]]))
        elif action == "chercher":
            sujet = re.sub(r"[^\w .+#-]", "", sujet)[:60]
            etapes = [("Recherche de code sur GitHub", ["chercher.py", *(["--sujet", sujet] if sujet else [])]),
                      ("Préparation du nouveau code", ["prepare.py", *garder])]
        elif action == "diagnostic":
            etapes = [("Diagnostic", ["diagnostic.py"])]
        else:
            return "Action inconnue."
        tache.update(nom=action, en_cours=True, pas=0, total=0, perte=None, reste=None, arret=False)
        threading.Thread(target=executer, args=(action, etapes), daemon=True).start()
    return None


def arreter():
    if not tache["en_cours"]:
        return
    tache["arret"] = True
    if processus is None:
        return  # étape interne : elle s'arrête d'elle-même en voyant le drapeau
    if tache["etape"] == "Entraînement":
        os.makedirs("checkpoints", exist_ok=True)
        open(STOP, "w").close()  # train.py sauvegarde puis s'arrête de lui-même
    else:
        processus.terminate()


def charger_modele():
    """Charge le meilleur modèle, et le recharge s'il a changé depuis."""
    import torch
    from generate import load
    chemin = "checkpoints/meilleur.pt"
    mtime = os.path.getmtime(chemin)
    # Pendant un entraînement, le GPU est occupé : on génère sur le processeur.
    device = "cpu" if tache["en_cours"] or not appareil["gpu"] else (
        "cuda" if torch.cuda.is_available() else "mps")
    if modele["mtime"] != mtime or modele["device"] != device:
        m, tok = load(chemin, "data", device)
        modele.update(mtime=mtime, model=m, tok=tok, device=device)
    return modele["model"], modele["tok"], device


class Serveur(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _json(self, obj, code=200):
        data = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _local(self):
        """Refuse les requêtes venant d'un autre site ouvert dans le navigateur."""
        hote = self.headers.get("Host", "")
        origine = self.headers.get("Origin")
        return hote.split(":")[0] in ("127.0.0.1", "localhost") and origine in (None, f"http://{hote}")

    def do_GET(self):
        if not self._local():
            return self.send_error(403)
        if self.path == "/":
            data = open("interface.html", "rb").read()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)
        elif self.path == "/api/discussion":
            self._json({"messages": discussion.lire_discussion()})
        elif self.path == "/api/etat":
            self._json({
                "appareil": appareil["nom"], "gpu": appareil["gpu"], "taille": appareil["taille"],
                "donnees": os.path.exists("data/train.bin"),
                "modele": os.path.exists("checkpoints/meilleur.pt"),
                "tache": {k: tache.get(k) for k in ("nom", "en_cours", "etape", "pas", "total", "perte", "reste")},
                "journal": list(journal), "maj": maj["disponible"],
                "discussion": discussion.etat(),
            })
        else:
            self.send_error(404)

    def do_POST(self):
        if not self._local() or "application/json" not in self.headers.get("Content-Type", ""):
            return self.send_error(403)
        n = int(self.headers.get("Content-Length", 0))
        if n > 1_000_000:
            return self.send_error(413)
        try:
            corps = json.loads(self.rfile.read(n) or b"{}")
        except ValueError:
            return self.send_error(400)
        if self.path == "/api/lancer":
            err = lancer(str(corps.get("action")), str(corps.get("sujet", "")))
            self._json({"erreur": err}, 409 if err else 200)
        elif self.path == "/api/arreter":
            arreter()
            self._json({})
        elif self.path == "/api/discussion/effacer":
            discussion.ecrire_discussion([])
            self._json({})
        elif self.path == "/api/discussion/choisir":
            discussion.choisir(str(corps.get("modele")))
            self._json({})
        elif self.path == "/api/executer":
            code = str(corps.get("code", ""))
            if not code.strip():
                return self._json({"erreur": "Code vide."}, 400)
            self._json(discussion.executer(code))
        elif self.path == "/api/discussion/envoyer":
            self.discuter(corps)
        elif self.path == "/api/maj":
            self._json(installer_maj())
        elif self.path == "/api/generer":
            self.generer(corps)
        else:
            self.send_error(404)

    def discuter(self, corps):
        texte = str(corps.get("texte", "")).strip()
        if not texte:
            return self._json({"erreur": "Message vide."}, 400)
        if tache["en_cours"] and tache["etape"] == "Entraînement":
            return self._json({"erreur": "L'entraînement utilise la carte graphique. "
                                         "Arrêtez-le ou attendez sa fin pour discuter."}, 409)
        if not verrou_gen.acquire(blocking=False):
            return self._json({"erreur": "Une réponse est déjà en cours."}, 409)
        try:
            # Une ligne JSON par morceau de réponse, envoyée au fil de l'eau.
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            flux = discussion.repondre(texte, bool(corps.get("reflexion", True)))
            try:
                for genre, morceau in flux:
                    self.wfile.write((json.dumps({"t": genre, "d": morceau}) + "\n").encode())
                    self.wfile.flush()
            finally:
                flux.close()  # sauvegarde ce qui a été écrit, même si l'utilisateur a arrêté
        except (BrokenPipeError, ConnectionError):
            pass
        finally:
            verrou_gen.release()

    def generer(self, corps):
        import torch
        if not os.path.exists("checkpoints/meilleur.pt"):
            return self._json({"erreur": "Pas encore de modèle : lancez d'abord un entraînement."}, 409)
        prompt = str(corps.get("prompt", ""))
        tokens = max(1, min(int(corps.get("tokens", 200)), 2000))
        temperature = max(0.0, min(float(corps.get("temperature", 0.7)), 2.0))
        if not verrou_gen.acquire(blocking=False):
            return self._json({"erreur": "Une génération est déjà en cours."}, 409)
        try:
            model, tok, device = charger_modele()
            fin = tok.token_to_id("<|fin|>")
            idx = torch.tensor([tok.encode(prompt).ids or [fin]], device=device)
            # Réponse envoyée au fil de l'eau : la connexion se ferme à la fin.
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            sortie, montre = [], ""
            for t in model.generate(idx, tokens, temperature, 50, stop_token=fin):
                sortie.append(t)
                texte = tok.decode(sortie)
                if texte.endswith("\ufffd"):
                    continue
                self.wfile.write(texte[len(montre):].encode())
                self.wfile.flush()
                montre = texte
        except (BrokenPipeError, ConnectionError):
            pass  # l'utilisateur a cliqué sur Arrêter
        finally:
            verrou_gen.release()


def main():
    # Une fermeture demandée par le système doit aussi arrêter le moteur de discussion.
    for nom in ("SIGTERM", "SIGBREAK"):
        if hasattr(signal, nom):
            signal.signal(getattr(signal, nom), lambda *_: sys.exit(0))
    discussion.nettoyer_ancien_moteur()
    if MAJ_ACTIVE:
        import mise_a_jour
        if mise_a_jour.main(timeout=15) == 2 and RELANCE_AUTO:
            sys.exit(4)  # 4 = le lanceur redémarre avec la nouvelle version
        threading.Thread(target=surveiller_maj, daemon=True).start()
    threading.Thread(target=detecter_appareil, daemon=True).start()
    for port in range(8765, 8785):
        try:
            serveur = ThreadingHTTPServer(("127.0.0.1", port), Serveur)
            break
        except OSError:
            continue
    else:
        sys.exit("Aucun port libre pour ouvrir l'interface.")
    sortie["serveur"] = serveur
    url = f"http://127.0.0.1:{port}"
    print(f"Interface ouverte dans votre navigateur : {url}")
    print("Gardez cette fenêtre ouverte. Fermez-la pour quitter le logiciel.")
    if "--sans-navigateur" not in sys.argv:
        webbrowser.open(url)
    try:
        serveur.serve_forever()
    except KeyboardInterrupt:
        arreter()
    serveur.server_close()
    sys.exit(sortie["code"])


if __name__ == "__main__":
    main()
