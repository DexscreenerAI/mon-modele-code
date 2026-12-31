"""Un petit GPT (transformer décodeur) écrit à la main.

Tout le modèle tient dans ce fichier : embeddings, attention causale,
MLP, et la boucle de génération.
"""
from dataclasses import dataclass, asdict

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GPTConfig:
    vocab_size: int = 8192
    block_size: int = 512   # longueur de contexte maximale (en tokens)
    n_layer: int = 8
    n_head: int = 8
    n_embd: int = 512
    dropout: float = 0.1

    def to_dict(self):
        return asdict(self)


# Tailles prêtes à l'emploi. VRAM indicative pour l'entraînement (batch 32, précision mixte).
PRESETS = {
    "minuscule": dict(n_layer=4, n_head=4, n_embd=192, block_size=256),   # ~3 M   — test CPU
    "petit":     dict(n_layer=6, n_head=6, n_embd=384, block_size=512),   # ~14 M  — GPU 4 Go
    "moyen":     dict(n_layer=8, n_head=8, n_embd=512, block_size=512),   # ~30 M  — GPU 6-8 Go
    "grand":     dict(n_layer=12, n_head=12, n_embd=768, block_size=1024),  # ~92 M — GPU 12 Go+
}


class CausalSelfAttention(nn.Module):
    """Attention multi-têtes : chaque token ne voit que les tokens précédents."""

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        assert cfg.n_embd % cfg.n_head == 0
        self.n_head = cfg.n_head
        self.dropout = cfg.dropout
        self.qkv = nn.Linear(cfg.n_embd, 3 * cfg.n_embd, bias=False)
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)
        self.resid_drop = nn.Dropout(cfg.dropout)

    def forward(self, x, past=None):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        # (B, T, C) -> (B, têtes, T, C/têtes)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        if past is not None:
            # Génération : on réutilise les clés/valeurs déjà calculées (cache KV)
            # au lieu de recalculer toute la séquence à chaque nouveau token.
            k = torch.cat([past[0], k], dim=2)
            v = torch.cat([past[1], v], dim=2)
        y = F.scaled_dot_product_attention(
            q, k, v, is_causal=past is None,
            dropout_p=self.dropout if self.training else 0.0,
        )
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_drop(self.proj(y)), (k, v)


class MLP(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.fc = nn.Linear(cfg.n_embd, 4 * cfg.n_embd, bias=False)
        self.proj = nn.Linear(4 * cfg.n_embd, cfg.n_embd, bias=False)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x):
        return self.drop(self.proj(F.gelu(self.fc(x))))


class Block(nn.Module):
    """Un étage du transformer : attention puis MLP, avec connexions résiduelles."""

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.n_embd)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg.n_embd)
        self.mlp = MLP(cfg)

    def forward(self, x, past=None):
        a, present = self.attn(self.ln1(x), past)
        x = x + a
        x = x + self.mlp(self.ln2(x))
        return x, present


class GPT(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.pos_emb = nn.Embedding(cfg.block_size, cfg.n_embd)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = nn.LayerNorm(cfg.n_embd)
        self.head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        # Partage des poids entre l'embedding d'entrée et la couche de sortie.
        self.head.weight = self.tok_emb.weight

        self.apply(self._init_weights)
        # Initialisation réduite des projections résiduelles (comme GPT-2).
        for name, p in self.named_parameters():
            if name.endswith("proj.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / (2 * cfg.n_layer) ** 0.5)

    @staticmethod
    def _init_weights(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
        if isinstance(m, nn.Linear) and m.bias is not None:
            nn.init.zeros_(m.bias)

    def num_params(self):
        return sum(p.numel() for p in self.parameters())

    def forward(self, idx, targets=None):
        B, T = idx.shape
        assert T <= self.cfg.block_size, "séquence plus longue que block_size"
        pos = torch.arange(T, device=idx.device)
        x = self.drop(self.tok_emb(idx) + self.pos_emb(pos))
        for block in self.blocks:
            x, _ = block(x)
        x = self.ln_f(x)
        if targets is None:
            return self.head(x[:, [-1], :]), None  # seul le dernier token sert à générer
        logits = self.head(x)
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    def _step(self, idx, past=None):
        """Un pas de génération : ne traite que les tokens nouveaux si `past` est fourni."""
        start = past[0][0].size(2) if past else 0
        pos = torch.arange(start, start + idx.size(1), device=idx.device)
        x = self.tok_emb(idx) + self.pos_emb(pos)
        presents = []
        for i, block in enumerate(self.blocks):
            x, present = block(x, past[i] if past else None)
            presents.append(present)
        return self.head(self.ln_f(x[:, [-1], :]))[:, -1, :], presents

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=0.7, top_k=50, stop_token=None):
        """Génère token par token. Renvoie un itérateur sur les nouveaux tokens."""
        past, new = None, idx
        for _ in range(max_new_tokens):
            if past is None or past[0][0].size(2) + new.size(1) > self.cfg.block_size:
                # Début, ou contexte plein : on repart de la seconde moitié du contexte.
                keep = self.cfg.block_size if past is None else self.cfg.block_size // 2
                idx = idx[:, -keep:]
                logits, past = self._step(idx)
            else:
                logits, past = self._step(new, past)
            if temperature <= 0:
                nxt = logits.argmax(dim=-1, keepdim=True)
            else:
                logits = logits / temperature
                if top_k:
                    kth = torch.topk(logits, min(top_k, logits.size(-1))).values[:, [-1]]
                    logits[logits < kth] = -float("inf")
                nxt = torch.multinomial(F.softmax(logits, dim=-1), num_samples=1)
            if stop_token is not None and nxt.item() == stop_token:
                return
            idx = torch.cat([idx, nxt], dim=1)
            new = nxt
            yield nxt.item()
