"""
Train a small decoder-only transformer from scratch on Shashank-ish texts (grid M1 =
scratch), then score next-event predictions on the fixed test prompts.

  python scripts/train_scratch.py --data data --out runs/scratch10m --d 384 --layers 6 --heads 6 --minutes 40
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from shashankish import corpus as C, evaluation as E, scratch_gpt as M  # noqa: E402


def load(p):
    return [json.loads(l) for l in open(p)]


@torch.no_grad()
def generate(model, vocab, prompts, budget, max_new, bs, dev):
    model.eval()
    end = vocab.stoi["[/EVT]"]
    outs = []
    for i in range(0, len(prompts), bs):
        ids = []
        for _, pl, _ in prompts[i:i + bs]:
            x = []
            for ln in reversed(pl):
                e = vocab.encode_line(ln)
                if len(x) + len(e) > budget:
                    break
                x = e + x
            ids.append(x or vocab.encode_line(pl[-1])[-budget:])
        gen = [[] for _ in ids]
        done = [0] * len(ids)                       # FOLLOW/UNFOLLOW sentences finished
        for _ in range(max_new):
            L = max(len(a) + len(g) for a, g in zip(ids, gen))
            X = torch.zeros((len(ids), L), dtype=torch.long)
            last = []
            for b, (a, g) in enumerate(zip(ids, gen)):
                seq = (a + g)[-model.ctx:]
                X[b, :len(seq)] = torch.tensor(seq)
                last.append(len(seq) - 1)
            logits = model(X[:, :model.ctx].to(dev))
            nxt = logits[torch.arange(len(ids)), torch.tensor(last)].argmax(-1).tolist()
            for b, t in enumerate(nxt):
                if not done[b]:
                    gen[b].append(t)
                    if t == end:
                        txt = C.detokenize([vocab.itos[k] for k in gen[b]])
                        if E.first_event_line(txt):
                            done[b] = 1
            if all(done):
                break
        for g in gen:
            outs.append(E.first_event_line(C.detokenize([vocab.itos[k] for k in g])))
        print(f"generated {len(outs)}/{len(prompts)}", flush=True)
    return outs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="runs/scratch")
    ap.add_argument("--ctx", type=int, default=1024)
    ap.add_argument("--d", type=int, default=384)
    ap.add_argument("--heads", type=int, default=6)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--minutes", type=float, default=40)
    ap.add_argument("--prompt-budget", type=int, default=800)
    ap.add_argument("--max-new", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-prompts", type=int, default=0, help="0 = all (smoke tests use a few)")
    ap.add_argument("--no-eval", action="store_true", help="train and save only (round 2 scores with rank_eval.py)")
    ap.add_argument("--pair-facts", action="store_true", help="round 3: write [PAIR] facts into each FOLLOW/UNFOLLOW line")
    a = ap.parse_args()
    torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(a.out, exist_ok=True)
    tr, va, te = (load(os.path.join(a.data, f"{k}.jsonl")) for k in ("train", "val", "test"))
    if a.pair_facts:
        from shashankish import ranking as RK
        for r in tr + va:
            r["lines"] = RK.annotate(r["lines"])
    vocab = M.Vocab([r["lines"] for r in tr])
    enc_tr = [np.array(vocab.encode_text(r["lines"]), dtype=np.int64) for r in tr]
    enc_va = [np.array(vocab.encode_text(r["lines"]), dtype=np.int64) for r in va]
    print("vocab", len(vocab.itos), "train tokens", sum(len(e) for e in enc_tr), flush=True)

    def batch(encs, r):
        X = np.zeros((a.batch, a.ctx + 1), dtype=np.int64)
        for b in range(a.batch):
            e = encs[r.integers(len(encs))]
            if len(e) > a.ctx + 1:
                i = r.integers(0, len(e) - a.ctx - 1); w = e[i:i + a.ctx + 1]
            else:
                w = e
            X[b, :len(w)] = w
        X = torch.from_numpy(X).to(dev)
        return X[:, :-1], X[:, 1:]

    model = M.GPT(len(vocab.itos), ctx=a.ctx, d=a.d, h=a.heads, n=a.layers, p=0.1).to(dev)
    print("parameters", sum(p.numel() for p in model.parameters()), flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.05)
    vrng = np.random.default_rng(1); vb = [batch(enc_va, vrng) for _ in range(4)]
    lossf = lambda lo, y: F.cross_entropy(lo.reshape(-1, lo.shape[-1]), y.reshape(-1), ignore_index=0)
    secs = a.minutes * 60; t0 = time.time(); step = 0; hist = []
    best, best_state = float("inf"), None          # grid T6: keep the best-validation weights
    while time.time() - t0 < secs:
        frac = (time.time() - t0) / secs
        for g in opt.param_groups:
            g["lr"] = a.lr * min(1, step / 200) * 0.5 * (1 + math.cos(math.pi * frac))
        model.train(); x, y = batch(enc_tr, rng)
        with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
            loss = lossf(model(x), y)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        if step % 100 == 0:
            model.eval()
            with torch.no_grad(), torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
                vl = float(np.mean([lossf(model(p), q).item() for p, q in vb]))
            hist.append((step, round(time.time() - t0), loss.item(), vl)); print(hist[-1], flush=True)
            if vl < best:
                best = vl; best_state = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
        step += 1
    pd.DataFrame(hist, columns=["step", "seconds", "train_loss", "val_loss"]).to_csv(os.path.join(a.out, "training_curve.csv"), index=False)
    if best_state is not None:
        model.load_state_dict(best_state); print("restored best validation loss", round(best, 4), flush=True)
    torch.save({"model": model.state_dict(), "itos": vocab.itos, "args": vars(a)}, os.path.join(a.out, "model.pt"))
    json.dump(vars(a) | {"steps": step, "best_val_loss": best}, open(os.path.join(a.out, "run_config.json"), "w"), indent=1)
    if a.no_eval:
        return
    prompts = E.make_prompts(te)
    if a.max_prompts:
        prompts = prompts[:a.max_prompts]
    preds = generate(model, vocab, prompts, a.prompt_budget, a.max_new, 64, dev)
    nparam = sum(p.numel() for p in model.parameters())
    df = E.score_all(preds, prompts, f"scratch {nparam / 1e6:.0f}M {a.minutes:g} min")
    df.to_csv(os.path.join(a.out, "predictions.csv"), index=False)
    s = E.summarise(df); s.to_csv(os.path.join(a.out, "scores.csv"))
    json.dump(vars(a) | {"steps": step, "parameters": nparam, "final_val_loss": hist[-1][3] if hist else None},
              open(os.path.join(a.out, "run_config.json"), "w"), indent=1)
    print(s.T.to_string())


if __name__ == "__main__":
    main()
