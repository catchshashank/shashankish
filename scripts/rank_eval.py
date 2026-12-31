"""
Round-2 evaluation of one model (or the baselines) on the test creators.

  python scripts/rank_eval.py --kind hf --model runs/P1-lora/model --data data --out runs/P1-lora/eval2
  python scripts/rank_eval.py --kind scratch --model runs/P2-scratch/model.pt --data data --out ...
  python scripts/rank_eval.py --kind baselines --data data --out runs/baselines2

1. Ranking (grid E2): 3,000 questions drawn over all events of the test creators; the true
   move among up to 50 allowed moves; hits@1, hits@5, MRR.
2. Fixed generation (grid I4, T2-light): on the 579 fixed prompts, the model first chooses
   FOLLOW or UNFOLLOW (whichever it finds likelier after "[EVT] "), then writes the rest of
   the sentence greedily, stopping at the first "[/EVT]" (cap 320 tokens). Raw output saved.
"""
import argparse
import json
import os
import random
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from shashankish import corpus as C, evaluation as E, ranking as RK  # noqa: E402


def load(p):
    return [json.loads(l) for l in open(p)]


# ---------------------------------------------------------------------------
# model wrappers: score(prompt_lines, texts) -> list of log-probs; complete(prompt_lines, prefix) -> str
# ---------------------------------------------------------------------------
class HFModel:
    def __init__(self, path, budget):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.tok = AutoTokenizer.from_pretrained(path)
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        dt = torch.bfloat16 if self.dev == "cuda" else torch.float32
        self.m = AutoModelForCausalLM.from_pretrained(path, torch_dtype=dt).to(self.dev).eval()
        self.budget = budget

    def prompt_ids(self, lines):
        keep, n = [], 0
        for ln in reversed(lines):
            ids = self.tok(ln + "\n", add_special_tokens=False)["input_ids"]
            if n + len(ids) > self.budget:
                break
            keep = ids + keep; n += len(ids)
        if not keep:                                       # last sentence alone is longer than the budget: keep its tail
            keep = self.tok(lines[-1] + "\n", add_special_tokens=False)["input_ids"][-self.budget:]
        return keep

    def score(self, lines, texts):
        torch = self.torch
        p = self.prompt_ids(lines)
        cands = [self.tok(t, add_special_tokens=False)["input_ids"] for t in texts]
        L = max(len(c) for c in cands)
        T = len(p) + L
        X = torch.full((len(cands), T), self.tok.pad_token_id, dtype=torch.long)
        M = torch.zeros((len(cands), T), dtype=torch.long)
        for i, c in enumerate(cands):                      # left padding: candidate tokens end at T
            seq = p + c
            X[i, T - len(seq):] = torch.tensor(seq); M[i, T - len(seq):] = 1
        pos = (M.cumsum(1) - 1).clamp(min=0)
        with torch.no_grad():
            out = self.m(input_ids=X.to(self.dev), attention_mask=M.to(self.dev), position_ids=pos.to(self.dev),
                         logits_to_keep=L + 1)
            logp = torch.log_softmax(out.logits[:, :-1].float(), -1)
        res = []
        for i, c in enumerate(cands):
            tgt = torch.tensor(c, device=self.dev)
            lp = logp[i, L - len(c):, :].gather(1, tgt[:, None]).sum()
            res.append(float(lp))
        return res

    def complete(self, lines, prefix, max_new=320):
        torch = self.torch
        ids = self.prompt_ids(lines) + self.tok(prefix, add_special_tokens=False)["input_ids"]
        x = torch.tensor([ids], device=self.dev)
        with torch.no_grad():
            g = self.m.generate(input_ids=x, attention_mask=torch.ones_like(x), max_new_tokens=max_new,
                                do_sample=False, pad_token_id=self.tok.pad_token_id,
                                stop_strings=["[/EVT]"], tokenizer=self.tok)
        return prefix + self.tok.decode(g[0, len(ids):], skip_special_tokens=True)


class ScratchModel:
    def __init__(self, path, budget):
        import torch
        from shashankish import scratch_gpt as M
        self.torch = torch
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        ck = torch.load(path, map_location="cpu")
        a = ck["args"]
        self.itos = ck["itos"]; self.stoi = {t: i for i, t in enumerate(self.itos)}
        self.m = M.GPT(len(self.itos), ctx=a["ctx"], d=a["d"], h=a["heads"], n=a["layers"], p=0.0)
        self.m.load_state_dict(ck["model"]); self.m.to(self.dev).eval()
        self.budget = min(budget, a["ctx"] - 340)

    def enc(self, s):
        return [self.stoi.get(t, 1) for t in C.tokenize(s)]

    def prompt_ids(self, lines):
        keep = []
        for ln in reversed(lines):
            e = self.enc(ln)
            if len(keep) + len(e) > self.budget:
                break
            keep = e + keep
        return keep or self.enc(lines[-1])[-self.budget:]

    def score(self, lines, texts, skip=None):
        """skip[i] = (a, b): leave candidate i's tokens a..b-1 out of its score (still read as context)."""
        torch = self.torch
        p = self.prompt_ids(lines)
        cands = [self.enc(t) for t in texts]
        T = len(p) + max(len(c) for c in cands)
        X = torch.zeros((len(cands), T), dtype=torch.long)
        for i, c in enumerate(cands):
            X[i, :len(p) + len(c)] = torch.tensor(p + c)
        with torch.no_grad():
            logp = torch.log_softmax(self.m(X.to(self.dev)).float(), -1)
        res = []
        for i, c in enumerate(cands):
            pos = torch.arange(len(p) - 1, len(p) + len(c) - 1, device=self.dev)
            lp = logp[i, pos, torch.tensor(c, device=self.dev)]
            if skip:
                a, b = skip[i]
                lp = torch.cat([lp[:a], lp[b:]])
            res.append(float(lp.sum()))
        return res

    def complete(self, lines, prefix, max_new=320):
        torch = self.torch
        ids = self.prompt_ids(lines) + self.enc(prefix)
        out = []
        end = self.stoi["[/EVT]"]
        with torch.no_grad():
            for _ in range(max_new):
                x = torch.tensor([(ids + out)[-self.m.ctx:]], device=self.dev)
                t = int(self.m(x)[0, -1].argmax())
                out.append(t)
                if t == end:
                    break
        toks = C.tokenize(prefix) + [self.itos[t] for t in out]
        return C.detokenize(toks)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=["hf", "scratch", "baselines"], required=True)
    ap.add_argument("--model", default=None)
    ap.add_argument("--name", default=None)
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", required=True)
    ap.add_argument("--questions", type=int, default=3000)
    ap.add_argument("--k", type=int, default=50)
    ap.add_argument("--budget", type=int, default=768, help="prompt tokens (whole sentences)")
    ap.add_argument("--max-prompts", type=int, default=0)
    ap.add_argument("--pair-facts", action="store_true", help="round 3: model reads and writes [PAIR] facts")
    ap.add_argument("--fact-correction", action="store_true", help="with --pair-facts: score minus log share of moves with the same facts")
    ap.add_argument("--skip-dst-counts", action="store_true", help="with --pair-facts (scratch): leave the target's (in out) out of the score")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    tr, te = load(os.path.join(a.data, "train.jsonl")), load(os.path.join(a.data, "test.jsonl"))
    qs = RK.questions(te, a.questions)
    rng = random.Random(23)
    built = []
    for c, pl, tl in qs:
        r = RK.candidates(pl, tl, a.k, random.Random(zlib.crc32(f"{c}|{tl}".encode())))
        if r:
            built.append((c, pl, tl, *r))
    print("questions", len(qs), "usable", len(built), flush=True)
    t0 = time.time()
    rows = []
    if a.kind == "baselines":
        freq = RK.type_frequencies(tr)
        for name in ["random", "type frequency", "type frequency + theory"]:
            ranks = [RK.rank_of_true(RK.baseline_scores(name, pl, pick, freq), rng) for c, pl, tl, pick, texts, n in built]
            rows.append({"model": "baseline: " + name} | RK.metrics(ranks))
        pd.DataFrame(rows).to_csv(os.path.join(a.out, "ranking.csv"), index=False)
        print(pd.DataFrame(rows).to_string(index=False))
        return
    M = HFModel(a.model, a.budget) if a.kind == "hf" else ScratchModel(a.model, a.budget)
    name = a.name or a.model
    ranks, per = [], []
    for j, (c, pl, tl, pick, texts, n) in enumerate(built):
        if a.pair_facts:
            full = RK.candidates_with_facts(pl, pick, C.parse(tl)["day"])
            skip = None
            if a.skip_dst_counts:            # do not score the target's counts: unknown for a newcomer
                skip = []
                for f in full:
                    cut = f.index(" [PAIR]")
                    head = f[:f.rindex("(", 0, cut) + 1]
                    skip.append((len(M.enc(head)), len(M.enc(f[:cut]))))
            s = M.score(RK.annotate(pl), full, skip) if skip else M.score(RK.annotate(pl), full)
            if a.fact_correction:
                s = [x - q for x, q in zip(s, RK.fact_log_share(pl, pick))]
        else:
            s = M.score(pl, texts)
        r = RK.rank_of_true(s, rng); ranks.append(r)
        per.append(dict(creator=c, true=tl, candidates=len(texts), allowed=n, rank=r, best=" ".join(pick[int(np.argmax(s))])))
        if j % 500 == 0:
            print(f"ranked {j}/{len(built)} ({time.time() - t0:.0f}s)", flush=True)
    rk = {"model": name} | RK.metrics(ranks)
    pd.DataFrame(per).to_csv(os.path.join(a.out, "ranking_questions.csv"), index=False)
    pd.DataFrame([rk]).to_csv(os.path.join(a.out, "ranking.csv"), index=False)
    print(rk, flush=True)
    # fixed generation on the 579 prompts
    prompts = E.make_prompts(te)
    if a.max_prompts:
        prompts = prompts[:a.max_prompts]
    preds, raw = [], []
    for j, (c, pl, tl) in enumerate(prompts):
        heads = ["[EVT] FOLLOW day=", "[EVT] UNFOLLOW day="]
        ml = RK.annotate(pl) if a.pair_facts else pl
        sc = M.score(ml, heads)
        txt = M.complete(ml, heads[int(np.argmax(sc))])
        if a.pair_facts:
            txt = RK.strip_pairs(txt)
        raw.append(txt)
        preds.append(E.first_event_line(txt, max_context_lines=0))
        if j % 100 == 0:
            print(f"generated {j}/{len(prompts)}", flush=True)
    df = E.score_all(preds, prompts, name)
    df["raw"] = raw
    df.to_csv(os.path.join(a.out, "generation_predictions.csv"), index=False)
    s = E.summarise(df)
    s.to_csv(os.path.join(a.out, "generation.csv"))
    print(s.T.to_string())


if __name__ == "__main__":
    main()
