"""
Next-event evaluation shared by every model in the grid.

A prompt is a creator's text up to (not including) one FOLLOW/UNFOLLOW sentence of a
held-out creator; the model must write the next sentence(s). The first FOLLOW/UNFOLLOW
sentence it writes is scored against the true one with `corpus.score`; up to
`max_context_lines` STATUS/GRAPH lines written before it are allowed (they are how the
language says that time passed a 7- or 28-day mark).
"""
from __future__ import annotations

import random
import re

import numpy as np
import pandas as pd

from . import corpus as C

EVENT = ("[EVT] FOLLOW", "[EVT] UNFOLLOW")
METRICS = ["parsed", "valid", "action", "who", "whom", "pair", "new_ok", "changes", "exact"]


def make_prompts(test_texts, per_creator=2, seed=5):
    """The fixed test prompts: (creator, prompt_lines, true_line). Same seed -> same prompts."""
    rng = random.Random(seed)
    out = []
    for r in test_texts:
        ev = [i for i, l in enumerate(r["lines"]) if l.startswith(EVENT) and i > 1]
        for i in rng.sample(ev, min(per_creator, len(ev))):
            out.append((r["creator"], r["lines"][:i], r["lines"][i]))
    return out


def first_event_line(generated: str, max_context_lines=2):
    """The first FOLLOW/UNFOLLOW sentence in generated text, allowing a few STATUS/GRAPH lines."""
    sents = re.findall(r"\[EVT\].*?\[/EVT\]", generated.replace("\n", " "))
    for k, s in enumerate(sents):
        if s.startswith(EVENT):
            return s.strip()
        if k + 1 >= max_context_lines + 1:
            break
    return None


def score_all(preds, prompts, model_name):
    rows = []
    for (c, pl, tl), p in zip(prompts, preds):
        s = C.score(p, tl, pl)
        s.update(creator=c, model=model_name, true=tl, pred=p or "")
        rows.append(s)
    return pd.DataFrame(rows)


def summarise(df):
    g = df.groupby("model")
    out = g[METRICS].mean()
    out["median_day_error"] = g["day_err"].median()
    out["prompts"] = g.size()
    return out.round(3)


# ---------------------------------------------------------------------------
# baselines
# ---------------------------------------------------------------------------
def _last_day(pl):
    for l in reversed(pl):
        if l.startswith(EVENT + ("[EVT] SIGNUP",)):
            return int(re.search(r"day=(-?\d+)", l).group(1))
    return 0


def _sentence(kind, a, b, day, pl):
    nodes, edges, seen = C.state_from_lines(pl)
    nid = f"U{len(seen)}"
    a = nid if a == "NEW" else a
    b = nid if b == "NEW" else b
    if kind == "FOLLOW":
        nn = f"({nid} 0 0) " if nid in (a, b) else ""
        return f"[EVT] FOLLOW day={day} {a} (0 0) {b} (0 0) [+NODES] {nn}[/+NODES] [+EDGES] ({a} {b} {day}) [/+EDGES] [/EVT]"
    gone = []
    if "U0" in (a, b):
        x = b if a == "U0" else a
        rest = edges - {(a, b)}
        if (x, "U0") not in rest and ("U0", x) not in rest:
            gone = [x]
    cut = [(a, b)] + sorted(e for e in edges if gone and gone[0] in e and e != (a, b))
    return (f"[EVT] UNFOLLOW day={day} {a} (0 0) {b} (0 0) [-NODES] " + "".join(g + " " for g in gone)
            + "[/-NODES] [-EDGES] " + "".join(f"({x} {y}) " for x, y in cut) + "[/-EDGES] [/EVT]")


def train_statistics(train_texts):
    gaps, pat = [], {}
    for r in train_texts:
        seen, last = set(), None
        for l in r["lines"]:
            if l.startswith(EVENT):
                p = C.parse(l)
                role = lambda u: "creator" if u == "U0" else ("NEW" if u not in seen else "network")
                k = (p["kind"], role(p["src"]), role(p["dst"]))
                pat[k] = pat.get(k, 0) + 1
                if last is not None:
                    gaps.append(p["day"] - last)
                last = p["day"]
            seen |= set(re.findall(r"U\d+", l))
    return int(np.median(gaps)), pat


def baselines(prompts, train_texts, seed=11):
    mgap, pat = train_statistics(train_texts)
    pats, w = zip(*pat.items())
    w = np.array(w, float) / sum(w)
    pfollow = sum(v for k, v in pat.items() if k[0] == "FOLLOW") / sum(pat.values())
    rng = random.Random(seed)
    preds = {"baseline: creator follows a newcomer": [], "baseline: pattern frequency + random pair": [],
             "baseline: random allowed move": []}
    role = lambda u: "creator" if u == "U0" else ("NEW" if u == "OUT" else "network")
    for c, pl, tl in prompts:
        d = _last_day(pl) + mgap
        preds["baseline: creator follows a newcomer"].append(_sentence("FOLLOW", "U0", "NEW", d, pl))
        nodes, edges, seen = C.state_from_lines(pl)
        mv = sorted(C.valid_moves(nodes, edges))
        by = {}
        for m in mv:
            by.setdefault((m[0], role(m[1]), role(m[2])), []).append(m)
        ok = [(p, wi) for p, wi in zip(pats, w) if p in by]
        pp = rng.choices([p for p, _ in ok], weights=[wi for _, wi in ok])[0]
        k, a, b = rng.choice(by[pp])
        a, b = ("NEW" if a == "OUT" else a), ("NEW" if b == "OUT" else b)
        preds["baseline: pattern frequency + random pair"].append(_sentence(k, a, b, d, pl))
        kind = "FOLLOW" if rng.random() < pfollow else "UNFOLLOW"
        cand = [m for m in mv if m[0] == kind] or mv
        k, a, b = rng.choice(cand)
        a, b = ("NEW" if a == "OUT" else a), ("NEW" if b == "OUT" else b)
        preds["baseline: random allowed move"].append(_sentence(k, a, b, d, pl))
    return pd.concat([score_all(v, prompts, k) for k, v in preds.items()], ignore_index=True)
