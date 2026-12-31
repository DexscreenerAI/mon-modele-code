"""Fait compléter du code par le modèle entraîné.

Exemples :
    python generate.py "def fibonacci(n):"
    python generate.py --fichier debut.py --tokens 300
    python generate.py                      # mode interactif
"""
import argparse
import os
import sys

import torch
from tokenizers import Tokenizer

from model import GPT, GPTConfig


def load(ckpt_path, data_dir, device):
    ckpt = torch.load(ckpt_path, map_location=device)
    model = GPT(GPTConfig(**ckpt["config"])).to(device).eval()
    model.load_state_dict(ckpt["model"])
    tok = Tokenizer.from_file(os.path.join(data_dir, "tokenizer.json"))
    return model, tok


def complete(model, tok, prompt, device, max_new_tokens, temperature, top_k):
    """Affiche la suite du code au fil de la génération."""
    ids = tok.encode(prompt).ids or [tok.token_to_id("<|fin|>")]
    idx = torch.tensor([ids], device=device)
    out, shown = [], ""
    for t in model.generate(idx, max_new_tokens, temperature, top_k, stop_token=tok.token_to_id("<|fin|>")):
        out.append(t)
        text = tok.decode(out)
        if text.endswith("\ufffd"):  # caractère multi-octets encore incomplet
            continue
        sys.stdout.write(text[len(shown):])
        sys.stdout.flush()
        shown = text
    print()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("prompt", nargs="?", help="début de code à compléter")
    ap.add_argument("--fichier", help="lire le début de code dans un fichier")
    ap.add_argument("--checkpoint", default="checkpoints/meilleur.pt")
    ap.add_argument("--data", default="data")
    ap.add_argument("--tokens", type=int, default=200, help="longueur maximale de la suite")
    ap.add_argument("--temperature", type=float, default=0.7, help="0 = déterministe, plus haut = plus varié")
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    device = args.device or (
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available()
        else "cpu"
    )
    model, tok = load(args.checkpoint, args.data, device)
    go = lambda p: complete(model, tok, p, device, args.tokens, args.temperature, args.top_k)

    if args.fichier:
        prompt = open(args.fichier, encoding="utf-8").read()
        sys.stdout.write(prompt)
        go(prompt)
    elif args.prompt:
        prompt = args.prompt.replace("\\n", "\n")
        sys.stdout.write(prompt)
        go(prompt)
    else:
        print("Mode interactif. Tapez un début de code, puis une ligne vide pour lancer. Ctrl+C pour quitter.")
        try:
            while True:
                lines = []
                while (line := input(">>> " if not lines else "... ")) != "":
                    lines.append(line)
                if lines:
                    prompt = "\n".join(lines) + "\n"
                    print("-" * 40)
                    sys.stdout.write(prompt)
                    go(prompt)
                    print("-" * 40)
        except (KeyboardInterrupt, EOFError):
            print()


if __name__ == "__main__":
    main()
