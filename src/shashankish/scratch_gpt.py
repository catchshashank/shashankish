"""
Track 2, first try: a small decoder-only transformer trained from scratch on
Shashank-ish texts, with no grammar given (only the texts). Next-token loss.
"""
import json
import math
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import corpus as C

SPECIAL = ["<pad>", "<unk>", "<doc>"]


class Vocab:
    def __init__(self, texts):
        cnt = {}
        for lines in texts:
            for ln in lines:
                for t in C.tokenize(ln):
                    cnt[t] = cnt.get(t, 0) + 1
        self.itos = SPECIAL + sorted(cnt, key=lambda t: (-cnt[t], t))
        self.stoi = {t: i for i, t in enumerate(self.itos)}

    def encode_text(self, lines):
        ids = [self.stoi["<doc>"]]
        for ln in lines:
            ids += [self.stoi.get(t, 1) for t in C.tokenize(ln)]
        return ids

    def encode_line(self, ln):
        return [self.stoi.get(t, 1) for t in C.tokenize(ln)]


class Block(nn.Module):
    def __init__(self, d, h, p):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.att = nn.MultiheadAttention(d, h, dropout=p, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d), nn.Dropout(p))

    def forward(self, x, mask):
        y = self.ln1(x)
        x = x + self.att(y, y, y, attn_mask=mask, need_weights=False)[0]
        return x + self.mlp(self.ln2(x))


class GPT(nn.Module):
    def __init__(self, V, ctx=512, d=128, h=4, n=4, p=0.1):
        super().__init__()
        self.ctx = ctx
        self.tok, self.pos = nn.Embedding(V, d), nn.Embedding(ctx, d)
        self.blocks = nn.ModuleList([Block(d, h, p) for _ in range(n)])
        self.ln, self.head = nn.LayerNorm(d), nn.Linear(d, V, bias=False)
        self.head.weight = self.tok.weight
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)
            if getattr(m, "bias", None) is not None:
                nn.init.zeros_(m.bias)

    def forward(self, idx):
        T = idx.shape[1]
        mask = torch.triu(torch.full((T, T), float("-inf"), device=idx.device), 1)
        x = self.tok(idx) + self.pos(torch.arange(T, device=idx.device))
        for b in self.blocks:
            x = b(x, mask)
        return self.head(self.ln(x))


def batches(stream, ctx, bs, rng):
    n = len(stream) - ctx - 1
    while True:
        ix = rng.integers(0, n, bs)
        x = np.stack([stream[i:i + ctx] for i in ix]); y = np.stack([stream[i + 1:i + ctx + 1] for i in ix])
        yield torch.from_numpy(x), torch.from_numpy(y)


def train(model, train_stream, val_stream, seconds, bs=32, lr=2e-3, seed=0, log_every=100):
    rng = np.random.default_rng(seed); torch.manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)
    gen = batches(train_stream, model.ctx, bs, rng)
    vgen = batches(val_stream, model.ctx, bs, np.random.default_rng(1))
    vbatch = [next(vgen) for _ in range(8)]
    t0, step, hist = time.time(), 0, []
    est_steps = None
    while time.time() - t0 < seconds:
        frac = (time.time() - t0) / seconds
        for g in opt.param_groups:
            g["lr"] = lr * min(1, step / 100) * 0.5 * (1 + math.cos(math.pi * frac))
        model.train()
        x, y = next(gen)
        loss = F.cross_entropy(model(x).reshape(-1, model.head.out_features), y.reshape(-1))
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        if step % log_every == 0:
            model.eval()
            with torch.no_grad():
                vl = np.mean([F.cross_entropy(model(a).reshape(-1, model.head.out_features), b.reshape(-1)).item() for a, b in vbatch])
            hist.append((step, round(time.time() - t0), loss.item(), vl))
        step += 1
    return hist


@torch.no_grad()
def generate_event(model, vocab, prompt_ids, max_new=160, max_lines=3):
    """Greedy continuation until a FOLLOW/UNFOLLOW sentence is complete (skipping up to
    `max_lines` STATUS/GRAPH lines the model may write first). Returns the event line or None."""
    model.eval()
    ids = list(prompt_ids)
    end = vocab.stoi["[/EVT]"]
    lines, cur = [], []
    for _ in range(max_new * max_lines):
        x = torch.tensor([ids[-model.ctx:]], dtype=torch.long)
        nxt = int(model(x)[0, -1].argmax())
        ids.append(nxt); cur.append(vocab.itos[nxt])
        if nxt == end:
            ln = C.detokenize(cur); cur = []
            if ln.startswith("[EVT] FOLLOW") or ln.startswith("[EVT] UNFOLLOW"):
                return ln, lines
            lines.append(ln)
            if len(lines) >= max_lines:
                return None, lines
        if len(cur) > max_new:
            return None, lines
    return None, lines
