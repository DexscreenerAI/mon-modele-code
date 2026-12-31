"""Entraîne le modèle de zéro.

Exemples :
    python train.py                       # taille "moyen", 20 000 pas
    python train.py --taille petit        # GPU avec peu de mémoire
    python train.py --reprendre           # continue un entraînement interrompu
    python train.py --reprendre --ajouter 10000   # 10 000 pas de plus (après ajout de code, par ex.)
"""
import argparse
import math
import os
import time

import numpy as np
import torch
from tokenizers import Tokenizer

from model import GPT, GPTConfig, PRESETS


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--taille", choices=PRESETS, default="moyen")
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="checkpoints")
    ap.add_argument("--pas", type=int, default=20_000, help="nombre total de pas d'entraînement")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--accum", type=int, default=1, help="accumulation de gradient (simule un batch plus grand)")
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--eval-tous-les", type=int, default=500)
    ap.add_argument("--eval-batches", type=int, default=50)
    ap.add_argument("--reprendre", action="store_true")
    ap.add_argument("--ajouter", type=int, default=0, help="avec --reprendre : pas supplémentaires à effectuer")
    ap.add_argument("--continuer", action="store_true",
                    help="automatique : reprend un entraînement interrompu, ou ajoute 10 000 pas s'il est fini")
    ap.add_argument("--compile", action="store_true", help="torch.compile : plus rapide après un démarrage lent")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    device = args.device or (
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available()
        else "cpu"
    )
    print(f"Appareil : {device}" + (f" ({torch.cuda.get_device_name(0)})" if device == "cuda" else ""))
    if device == "cpu":
        print("Attention : pas de GPU détecté, l'entraînement sera très lent (utilisez --taille minuscule).")
    torch.manual_seed(0)
    torch.set_float32_matmul_precision("high")
    use_amp = device == "cuda"
    amp_dtype = torch.bfloat16 if use_amp and torch.cuda.is_bf16_supported() else torch.float16

    vocab_size = Tokenizer.from_file(os.path.join(args.data, "tokenizer.json")).get_vocab_size()
    train_data = np.memmap(os.path.join(args.data, "train.bin"), dtype=np.uint16, mode="r")
    val_data = np.memmap(os.path.join(args.data, "val.bin"), dtype=np.uint16, mode="r")

    ckpt_path = os.path.join(args.out, "dernier.pt")
    best_path = os.path.join(args.out, "meilleur.pt")
    os.makedirs(args.out, exist_ok=True)
    stop_path = os.path.join(args.out, "STOP")  # créer ce fichier arrête proprement l'entraînement
    if os.path.exists(stop_path):
        os.remove(stop_path)
    step, best_val, history, start = 0, float("inf"), [], 0
    if args.continuer and os.path.exists(ckpt_path):
        args.reprendre = True
    if args.ajouter and not args.reprendre:
        ap.error("--ajouter s'utilise avec --reprendre")

    if args.reprendre:
        ckpt = torch.load(ckpt_path, map_location=device)
        cfg = GPTConfig(**ckpt["config"])
        model = GPT(cfg).to(device)
        model.load_state_dict(ckpt["model"])
        step, best_val, history = ckpt["step"], ckpt["best_val"], ckpt.get("history", [])
        if ckpt["config"]["vocab_size"] != vocab_size:
            raise SystemExit("Le tokenizer a changé depuis l'entraînement : relancez prepare.py avec --garder-tokenizer.")
        if args.continuer and not args.ajouter and step >= ckpt.get("pas", args.pas):
            args.ajouter = 10_000
        if args.ajouter:
            # Nouvelle phase : on repart d'un taux d'apprentissage plus doux,
            # et la validation est remesurée (les données ont pu changer).
            start, args.pas, args.lr, best_val = step, step + args.ajouter, args.lr / 2, float("inf")
            args.warmup = min(args.warmup, 200)
        else:
            args.pas = ckpt.get("pas", args.pas)  # on vise le total prévu à l'origine
        if not args.ajouter and step >= args.pas:
            raise SystemExit(f"Les {args.pas} pas sont déjà faits. Pour continuer : --reprendre --ajouter 10000")
        print(f"Reprise au pas {step} (meilleure perte de validation : {best_val:.3f})")
    else:
        cfg = GPTConfig(vocab_size=vocab_size, dropout=args.dropout, **PRESETS[args.taille])
        model = GPT(cfg).to(device)
    print(f"Modèle : {model.num_params() / 1e6:.1f} M paramètres, contexte de {cfg.block_size} tokens")
    print(f"Données : {len(train_data) / 1e6:.1f} M tokens d'entraînement")

    # Pas de weight decay sur les biais ni les normalisations.
    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": 0.1}, {"params": no_decay, "weight_decay": 0.0}],
        lr=args.lr, betas=(0.9, 0.95), fused=(device == "cuda"),
    )
    if args.reprendre:
        opt.load_state_dict(ckpt["optimizer"])
    scaler = torch.amp.GradScaler(enabled=use_amp and amp_dtype == torch.float16)
    run_model = torch.compile(model) if args.compile else model

    def get_batch(data):
        ix = torch.randint(len(data) - cfg.block_size - 1, (args.batch,))
        x = torch.stack([torch.from_numpy(data[i:i + cfg.block_size].astype(np.int64)) for i in ix])
        y = torch.stack([torch.from_numpy(data[i + 1:i + 1 + cfg.block_size].astype(np.int64)) for i in ix])
        return x.to(device, non_blocking=True), y.to(device, non_blocking=True)

    def lr_at(s):  # montée linéaire puis décroissance en cosinus
        s -= start
        if s < args.warmup:
            return args.lr * (s + 1) / args.warmup
        t = (s - args.warmup) / max(1, args.pas - start - args.warmup)
        return args.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(t, 1.0))))

    @torch.no_grad()
    def evaluate():
        model.eval()
        losses = []
        for _ in range(args.eval_batches):
            x, y = get_batch(val_data)
            with torch.autocast(device_type=device, dtype=amp_dtype, enabled=use_amp):
                _, loss = run_model(x, y)
            losses.append(loss.item())
        model.train()
        return sum(losses) / len(losses)

    def save(path):
        torch.save({
            "model": model.state_dict(), "optimizer": opt.state_dict(),
            "config": cfg.to_dict(), "step": step, "best_val": best_val,
            "history": history, "pas": args.pas, "tokens_par_pas": args.batch * args.accum * cfg.block_size,
        }, path + ".tmp")
        os.replace(path + ".tmp", path)  # écriture atomique : pas de checkpoint corrompu

    model.train()
    t0, running = time.time(), None
    try:
        while step < args.pas:
            for g in opt.param_groups:
                g["lr"] = lr_at(step)
            for _ in range(args.accum):
                x, y = get_batch(train_data)
                with torch.autocast(device_type=device, dtype=amp_dtype, enabled=use_amp):
                    _, loss = run_model(x, y)
                scaler.scale(loss / args.accum).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            step += 1
            if os.path.exists(stop_path):
                os.remove(stop_path)
                raise KeyboardInterrupt

            running = loss.item() if running is None else 0.95 * running + 0.05 * loss.item()
            if step % 50 == 0:
                dt = (time.time() - t0) / 50
                t0 = time.time()
                reste = (args.pas - step) * dt / 60
                print(f"pas {step:6d}/{args.pas} | perte {running:.3f} | lr {lr_at(step):.1e} "
                      f"| {dt * 1000:.0f} ms/pas | reste ~{reste:.0f} min")
            if step % args.eval_tous_les == 0 or step == args.pas:
                val = evaluate()
                history.append({"step": step, "train": running, "val": val})
                marque = ""
                if val < best_val:
                    best_val = val
                    save(best_path)
                    marque = "  <- meilleur, sauvegardé"
                save(ckpt_path)
                print(f"--- validation au pas {step} : perte {val:.3f}{marque}")
                t0 = time.time()
    except KeyboardInterrupt:
        save(ckpt_path)
        print(f"\nInterrompu au pas {step}. Checkpoint sauvegardé : relancez pour continuer.")
        return
    print(f"Entraînement terminé. Meilleur modèle : {best_path}")
    print("Pour savoir quoi faire ensuite : python diagnostic.py")


if __name__ == "__main__":
    main()
