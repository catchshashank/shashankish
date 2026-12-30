"""
Fine-tune an open pretrained causal LM on Shashank-ish texts (LoRA or full), then score
next-event predictions on the fixed test prompts.

  python scripts/train_hf.py --model Qwen/Qwen2.5-0.5B --lora-r 16 --minutes 40 \
      --data data --out runs/qwen05-lora

The text is fed as is: one sentence per line, the model's own tokenizer. No grammar is
given (grid axis G0). Training windows: pick a text uniformly, then a window that starts
at a sentence boundary, so large creators do not dominate (axis D4).
"""
import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from shashankish import evaluation as E  # noqa: E402


def load(p):
    return [json.loads(l) for l in open(p)]


def encode_texts(tok, texts):
    out = []
    for r in texts:
        ids, starts = [], []
        for t in tok([ln + "\n" for ln in r["lines"]], add_special_tokens=False)["input_ids"]:
            starts.append(len(ids))
            ids += t
        out.append((np.array(ids, dtype=np.int64), np.array(starts)))
    return out


def batch(enc, bs, L, rng, pad_id):
    X = np.full((bs, L), pad_id, dtype=np.int64)
    M = np.zeros((bs, L), dtype=np.int64)
    for b in range(bs):
        ids, starts = enc[rng.integers(len(enc))]
        ok = starts[starts <= max(0, len(ids) - L)]
        s = int(ok[rng.integers(len(ok))]) if len(ok) else 0
        w = ids[s:s + L]
        X[b, :len(w)] = w; M[b, :len(w)] = 1
    return torch.from_numpy(X), torch.from_numpy(M)


@torch.no_grad()
def generate(model, tok, prompts, budget, max_new, bs, device):
    tok.padding_side = "left"
    outs = []
    for i in range(0, len(prompts), bs):
        texts = []
        for _, pl, _ in prompts[i:i + bs]:
            keep = []
            n = 0
            for ln in reversed(pl):
                k = len(tok(ln + "\n", add_special_tokens=False)["input_ids"])
                if n + k > budget:
                    break
                keep.insert(0, ln); n += k
            texts.append("\n".join(keep) + "\n")
        enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
        g = model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.pad_token_id)
        for row in g[:, enc["input_ids"].shape[1]:]:
            outs.append(E.first_event_line(tok.decode(row, skip_special_tokens=True)))
        print(f"generated {len(outs)}/{len(prompts)}", flush=True)
    return outs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="runs/run")
    ap.add_argument("--lora-r", type=int, default=16, help="0 = full fine-tune")
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--minutes", type=float, default=40)
    ap.add_argument("--prompt-budget", type=int, default=1536)
    ap.add_argument("--max-new", type=int, default=192)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-prompts", type=int, default=0, help="0 = all (smoke tests use a few)")
    ap.add_argument("--no-eval", action="store_true", help="train and save only (round 2 scores with rank_eval.py)")
    ap.add_argument("--pair-facts", action="store_true", help="round 3: write [PAIR] facts into each FOLLOW/UNFOLLOW line")
    a = ap.parse_args()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed); random.seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(a.out, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(a.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.float32).to(dev)   # fp32 master weights, bf16 autocast
    model.gradient_checkpointing_enable()
    if a.lora_r > 0:
        from peft import LoraConfig, get_peft_model
        model.enable_input_require_grads()
        model = get_peft_model(model, LoraConfig(r=a.lora_r, lora_alpha=2 * a.lora_r, lora_dropout=0.05,
                                                 target_modules="all-linear", task_type="CAUSAL_LM"))
    lr = a.lr or (2e-4 if a.lora_r > 0 else 3e-5)
    params = [p for p in model.parameters() if p.requires_grad]
    print("trainable parameters", sum(p.numel() for p in params), flush=True)
    tr, va, te = (load(os.path.join(a.data, f"{k}.jsonl")) for k in ("train", "val", "test"))
    if a.pair_facts:
        from shashankish import ranking as RK
        for r in tr + va:
            r["lines"] = RK.annotate(r["lines"])
        print("pair facts added, e.g.", tr[0]["lines"][3][:160], flush=True)
    enc_tr, enc_va = encode_texts(tok, tr), encode_texts(tok, va)
    print("train tokens", sum(len(x[0]) for x in enc_tr), flush=True)
    vb = [batch(enc_va, a.batch, a.seq_len, np.random.default_rng(1), tok.pad_token_id) for _ in range(4)]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    secs = a.minutes * 60; t0 = time.time(); step = 0; hist = []
    best, best_state = float("inf"), None          # grid T6: keep the best-validation weights

    def loss_of(x, m):
        x, m = x.to(dev), m.to(dev)
        lab = x.masked_fill(m == 0, -100)
        with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
            return model(input_ids=x, attention_mask=m, labels=lab).loss

    while time.time() - t0 < secs:
        frac = (time.time() - t0) / secs
        for g in opt.param_groups:
            g["lr"] = lr * min(1, step / 50) * 0.5 * (1 + math.cos(math.pi * frac))
        model.train()
        x, m = batch(enc_tr, a.batch, a.seq_len, rng, tok.pad_token_id)
        loss = loss_of(x, m)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step()
        if step % 50 == 0:
            model.eval()
            with torch.no_grad():
                vl = float(np.mean([loss_of(*b).item() for b in vb]))
            hist.append((step, round(time.time() - t0), loss.item(), vl))
            print(hist[-1], flush=True)
            if vl < best:
                best = vl
                best_state = {n: p.detach().to("cpu", copy=True) for n, p in model.named_parameters() if p.requires_grad}
        step += 1
    pd.DataFrame(hist, columns=["step", "seconds", "train_loss", "val_loss"]).to_csv(os.path.join(a.out, "training_curve.csv"), index=False)
    if best_state is not None:
        with torch.no_grad():
            for n, p in model.named_parameters():
                if n in best_state:
                    p.copy_(best_state[n].to(p.device))
        print("restored best validation loss", round(best, 4), flush=True)
    model.eval()
    if a.lora_r > 0:
        model = model.merge_and_unload()
    model.gradient_checkpointing_disable(); model.config.use_cache = True
    if dev == "cuda":
        model = model.to(torch.bfloat16)
    model.save_pretrained(os.path.join(a.out, "model")); tok.save_pretrained(os.path.join(a.out, "model"))
    json.dump(vars(a) | {"steps": step, "best_val_loss": best}, open(os.path.join(a.out, "run_config.json"), "w"), indent=1)
    if a.no_eval:
        return
    prompts = E.make_prompts(te)
    if a.max_prompts:
        prompts = prompts[:a.max_prompts]
    preds = generate(model, tok, prompts, a.prompt_budget, a.max_new, 16, dev)
    name = f"{a.model.split('/')[-1]} {'LoRA r=%d' % a.lora_r if a.lora_r else 'full'} {a.minutes:g} min"
    df = E.score_all(preds, prompts, name)
    df.to_csv(os.path.join(a.out, "predictions.csv"), index=False)
    s = E.summarise(df)
    s.to_csv(os.path.join(a.out, "scores.csv"))
    json.dump(vars(a) | {"steps": step, "final_val_loss": hist[-1][3] if hist else None}, open(os.path.join(a.out, "run_config.json"), "w"), indent=1)
    print(s.T.to_string())


if __name__ == "__main__":
    main()
