"""
Ranking evaluation (grid E2): multiple choice instead of writing.

For a question (a creator's text up to one real FOLLOW/UNFOLLOW), list the moves the
first-degree rules allow, keep the true move plus up to k-1 others drawn at random, and
ask each model how likely each move is as the next line. Report where the true move
lands: hits@1, hits@5, mean reciprocal rank (MRR).

Every candidate is written the same way, so no candidate is favoured by its wording:

    [EVT] ACTION day=<true day> SRC (in out) DST (

with the true day (we score who and whom given when), the counts the text last wrote for
existing users, (0 0) for a newcomer, and a newcomer written as the next free number. The
model scores the tokens after the prompt; the score is their summed log-probability.
"""
from __future__ import annotations

import math
import random
import re

import numpy as np
import pandas as pd

from . import corpus as C

EVENT = ("[EVT] FOLLOW", "[EVT] UNFOLLOW")


def counts_from_lines(lines):
    """Last (followers, followings) the text wrote for each user."""
    at = {}
    for ln in lines:
        if ln.startswith("[EVT] SIGNUP"):
            at[re.search(r"(U\d+)", ln).group(1)] = (0, 0)
        elif ln.startswith(("[EVT] STATUS", "[EVT] GRAPH")):
            for u, i, o in re.findall(r"\((U\d+) (\d+) (\d+)\)", ln.split("[EDGES]")[0]):
                at[u] = (int(i), int(o))
        elif ln.startswith(EVENT):
            p = C.parse(ln)
            f = 1 if p["kind"] == "FOLLOW" else -1
            if p["kind"] == "FOLLOW":
                for u, i, o in p["nodes"]:
                    at[u] = (int(i), int(o))
            si, so = p["src_st"]; di, do = p["dst_st"]
            at[p["src"]] = (si, so + f)
            at[p["dst"]] = (di + f, do)
    return at


def questions(test_texts, n=3000, seed=17):
    """n questions drawn uniformly over the FOLLOW/UNFOLLOW events of the test creators
    (all but each creator's first event). Drawn by (creator, event number), so the same
    events are asked whether or not the texts contain GRAPH lines."""
    pos = {}
    for r in test_texts:
        pos[r["creator"]] = [i for i, l in enumerate(r["lines"]) if l.startswith(EVENT)][1:]
    allq = [(c, k) for c, ix in pos.items() for k in range(len(ix))]
    rng = random.Random(seed)
    pick = sorted(rng.sample(allq, min(n, len(allq))))
    by = {r["creator"]: r for r in test_texts}
    return [(c, by[c]["lines"][:pos[c][k]], by[c]["lines"][pos[c][k]]) for c, k in pick]


def moves(prompt_lines):
    """All allowed (action, src, dst) with concrete ids. Outside users: the next free
    number (a newcomer) and every former member (a return)."""
    nodes, edges, seen = C.state_from_lines(prompt_lines)
    new = f"U{len(seen)}"
    outside = [new] + sorted(seen - nodes, key=lambda x: int(x[1:]))
    out = []
    for k, a, b in sorted(C.valid_moves(nodes, edges)):
        if a == "OUT":
            out += [(k, x, b) for x in outside]
        elif b == "OUT":
            out += [(k, a, x) for x in outside]
        else:
            out.append((k, a, b))
    return out, seen, new


def candidates(prompt_lines, true_line, k=50, rng=None):
    rng = rng or random.Random(0)
    mv, seen, new = moves(prompt_lines)
    t = C.parse(true_line)
    norm = lambda u: u if u in seen else new          # any unseen id = the newcomer
    true = (t["kind"], norm(t["src"]), norm(t["dst"]))
    if true not in mv:
        return None
    others = [m for m in mv if m != true]
    pick = [true] + rng.sample(others, min(k - 1, len(others)))
    at = counts_from_lines(prompt_lines)
    cnt = lambda u: at.get(u, (0, 0)) if u in seen else (0, 0)
    texts = [f"[EVT] {a} day={t['day']} {s} ({cnt(s)[0]} {cnt(s)[1]}) {d} (" for a, s, d in pick]
    return pick, texts, len(mv)


# ---------------------------------------------------------------------------
# round 3: pair facts written into every FOLLOW/UNFOLLOW line (grid D11)
#   [EVT] FOLLOW day=d S (i o) D (i o) [PAIR] BACK YES COMMON 3 [/PAIR] [+NODES] ...
# back: D already follows S; common: users tied to both S and D (either direction).
# Both come from the network just before the event, so they hold no future information.
# ---------------------------------------------------------------------------
PAIR = re.compile(r" \[PAIR\] .*? \[/PAIR\]")


def pair_text(adj, edges, s, d):
    back = "YES" if (d, s) in edges else "NO"
    k = len((adj.get(s, set()) & adj.get(d, set())) - {s, d})
    return f"[PAIR] BACK {back} COMMON {k} [/PAIR]"


def annotate(lines):
    """Copy of a text with pair facts in each FOLLOW/UNFOLLOW line."""
    edges, adj, out = set(), {}, []
    for ln in lines:
        if ln.startswith("[EVT] SIGNUP"):
            edges, adj = set(), {}
        elif ln.startswith("[EVT] GRAPH"):
            edges = {tuple(x.split()) for x in re.findall(r"\((U\d+ U\d+) -?\d+\)", ln)}
            adj = {}
            for a, b in edges:
                adj.setdefault(a, set()).add(b); adj.setdefault(b, set()).add(a)
        elif ln.startswith(EVENT):
            p = C.parse(ln)
            i = ln.index(" [+NODES]") if p["kind"] == "FOLLOW" else ln.index(" [-NODES]")
            out.append(ln[:i] + " " + pair_text(adj, edges, p["src"], p["dst"]) + ln[i:])
            if p["kind"] == "FOLLOW":
                for a, b, _ in p["edges"]:
                    edges.add((a, b)); adj.setdefault(a, set()).add(b); adj.setdefault(b, set()).add(a)
            else:
                for a, b in p["edges"]:
                    edges.discard((a, b))
                    if (b, a) not in edges:          # still tied the other way: stay neighbours
                        adj.get(a, set()).discard(b); adj.get(b, set()).discard(a)
            continue
        out.append(ln)
    return out


def strip_pairs(text):
    return PAIR.sub("", text)


def candidates_with_facts(prompt_lines, pick, day):
    """Candidate texts for the pair-facts model: the sentence up to and including [/PAIR]."""
    nodes, edges, seen = C.state_from_lines(prompt_lines)
    adj = {}
    for a, b in edges:
        adj.setdefault(a, set()).add(b); adj.setdefault(b, set()).add(a)
    at = counts_from_lines(prompt_lines)
    cnt = lambda u: at.get(u, (0, 0)) if u in seen else (0, 0)
    return [f"[EVT] {a} day={day} {s} ({cnt(s)[0]} {cnt(s)[1]}) {d} ({cnt(d)[0]} {cnt(d)[1]}) {pair_text(adj, edges, s, d)}"
            for a, s, d in pick]


def fact_log_share(prompt_lines, pick):
    """log q(facts) for each picked move: the share of all allowed moves of the same type
    (action, roles) whose pair facts are the same. Used to turn log P(move, facts) into a
    Bayes-corrected score, log P(move, facts) - log q(facts)."""
    nodes, edges, seen = C.state_from_lines(prompt_lines)
    adj = {}
    for a, b in edges:
        adj.setdefault(a, set()).add(b); adj.setdefault(b, set()).add(a)
    mv, _, _ = moves(prompt_lines)
    key = lambda a, s, d: ((a, role(s, seen), role(d, seen)), pair_text(adj, edges, s, d))
    n_type, n_fact = {}, {}
    for m in mv:
        t, f = key(*m)
        n_type[t] = n_type.get(t, 0) + 1; n_fact[(t, f)] = n_fact.get((t, f), 0) + 1
    out = []
    for m in pick:
        t, f = key(*m)
        out.append(math.log(n_fact.get((t, f), 1) / n_type.get(t, 1)))
    return out


def metrics(ranks):
    r = np.asarray(ranks, float)
    return {"hits@1": float(np.mean(r <= 1)), "hits@5": float(np.mean(r <= 5)), "MRR": float(np.mean(1 / r)),
            "questions": int(len(r))}


def rank_of_true(scores, rng):
    """Rank of candidate 0 (the true move); ties broken at random."""
    s = np.asarray(scores, float)
    better = np.sum(s > s[0]); ties = np.sum(s == s[0]) - 1
    return int(better + 1 + rng.randint(0, ties)) if ties > 0 else int(better + 1)


# ---------------------------------------------------------------------------
# baselines that rank without a language model
# ---------------------------------------------------------------------------
def role(u, seen, c="U0"):
    return "creator" if u == c else ("network" if u in seen else "NEW")


def type_frequencies(train_texts):
    import re as _re
    pat = {}
    for r in train_texts:
        seen = set()
        for l in r["lines"]:
            if l.startswith(EVENT):
                p = C.parse(l)
                k = (p["kind"], role(p["src"], seen), role(p["dst"], seen))
                pat[k] = pat.get(k, 0) + 1
            seen |= set(_re.findall(r"U\d+", l))
    tot = sum(pat.values())
    return {k: v / tot for k, v in pat.items()}


def baseline_scores(name, prompt_lines, pick, freq):
    nodes, edges, seen = C.state_from_lines(prompt_lines)
    if name == "random":
        return [0.0] * len(pick)
    typ = [(a, role(s, seen), role(d, seen)) for a, s, d in pick]
    # how many candidates of each type exist among all allowed moves: spread a type's probability over them
    mv, _, _ = moves(prompt_lines)
    n_of = {}
    for a, s, d in mv:
        k = (a, role(s, seen), role(d, seen)); n_of[k] = n_of.get(k, 0) + 1
    base = [math.log(freq.get(k, 1e-6) / n_of.get(k, 1)) for k in typ]
    if name == "type frequency":
        return base
    if name == "type frequency + theory":
        # P(move) = P(type) * exp(score) / sum of exp(score) over the allowed moves of that type,
        # score = 3R + log(1+K) for follows (R: the target already follows the source;
        # K: users tied to both), its negative for unfollows
        adj = {}
        for a, b in edges:
            adj.setdefault(a, set()).add(b); adj.setdefault(b, set()).add(a)
        nb = lambda x: adj.get(x, set())

        def sc(a, s, d):
            v = 3 * ((d, s) in edges) + math.log1p(len((nb(s) & nb(d)) - {s, d}))
            return v if a == "FOLLOW" else -v
        norm = {}
        for a, s, d in mv:
            k = (a, role(s, seen), role(d, seen))
            norm.setdefault(k, []).append(sc(a, s, d))
        lse = {}
        for k, v in norm.items():
            m = max(v); lse[k] = m + math.log(sum(math.exp(x - m) for x in v))
        return [math.log(freq.get(k, 1e-6)) + sc(a, s, d) - lse[k] for (a, s, d), k in zip(pick, typ)]
    raise ValueError(name)
