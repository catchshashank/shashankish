"""
Track 1: from a follow log to a corpus of Shashank-ish texts (one creator = one text),
plus the tokenizer, a parser for generated sentences, and the next-event score.

A text is written with per-text user numbers (U0 = creator, then by first appearance)
and plain numbers (days from sign-up, follower counts), one sentence per line.
"""
from __future__ import annotations

import re
from collections import Counter

from . import language as L

# ---------------------------------------------------------------------------
# writing
# ---------------------------------------------------------------------------
def numbering(text):
    ids = {}
    for s in text:
        if s.kind == "SIGNUP":
            seq = [s.src]
        elif s.kind in ("STATUS", "GRAPH"):
            seq = [u for u, _, _ in s.nodes] + ([x for a, b, _ in s.edges for x in (a, b)] if s.kind == "GRAPH" else [])
        elif s.kind == "FOLLOW":
            seq = [s.src, s.dst] + [u for u, _, _ in s.nodes] + [x for a, b, _ in s.edges for x in (a, b)]
        else:
            seq = [s.src, s.dst] + list(s.nodes) + [x for a, b in s.edges for x in (a, b)]
        for u in seq:
            ids.setdefault(u, f"U{len(ids)}")
    return ids


def write_text(text):
    ids = numbering(text)
    return [s.text(lambda u: ids[u]) for s in text], ids


# ---------------------------------------------------------------------------
# tokens: tags, words, user ids and numbers each one token; brackets apart
# ---------------------------------------------------------------------------
TOK = re.compile(r"\[/?[+-]?[A-Z]+\]|[A-Z_]{2,}|day=|U\d+|-?\d+|\(|\)")


def tokenize(line):
    return TOK.findall(line)


def detokenize(toks):
    s = ""
    for i, t in enumerate(toks):
        prev = toks[i - 1] if i else None
        glue = i == 0 or prev in ("(", "day=") or t == ")"
        s += t if glue else " " + t
    return s


# ---------------------------------------------------------------------------
# parsing one sentence
# ---------------------------------------------------------------------------
EV = re.compile(r"^\[EVT\] (FOLLOW|UNFOLLOW) day=(-?\d+) (U\d+) \((\d+) (\d+)\) (U\d+) \((\d+) (\d+)\) (.*) \[/EVT\]$")


def parse(line):
    """FOLLOW/UNFOLLOW sentence -> dict, or None if it does not follow the grammar."""
    m = EV.match(line.strip())
    if not m:
        return None
    kind, day, s, si, so, d, di, do, rest = m.groups()
    r = dict(kind=kind, day=int(day), src=s, src_st=(int(si), int(so)), dst=d, dst_st=(int(di), int(do)))
    if kind == "FOLLOW":
        mm = re.fullmatch(r"\[\+NODES\] ((?:\(U\d+ \d+ \d+\) )*)\[/\+NODES\] \[\+EDGES\] ((?:\(U\d+ U\d+ -?\d+\) )*)\[/\+EDGES\]", rest)
        if not mm:
            return None
        r["nodes"] = [tuple(x.split()) for x in re.findall(r"\((U\d+ \d+ \d+)\)", mm.group(1))]
        r["edges"] = [tuple(x.split()) for x in re.findall(r"\((U\d+ U\d+ -?\d+)\)", mm.group(2))]
    else:
        mm = re.fullmatch(r"\[-NODES\] ((?:U\d+ )*)\[/-NODES\] \[-EDGES\] ((?:\(U\d+ U\d+\) )*)\[/-EDGES\]", rest)
        if not mm:
            return None
        r["nodes"] = mm.group(1).split()
        r["edges"] = [tuple(x.split()) for x in re.findall(r"\((U\d+ U\d+)\)", mm.group(2))]
    return r


# ---------------------------------------------------------------------------
# state of the network from the written lines (ids as strings)
# ---------------------------------------------------------------------------
def state_from_lines(lines):
    nodes, edges, seen = set(), set(), set()
    for ln in lines:
        if ln.startswith("[EVT] SIGNUP"):
            c = re.search(r"(U\d+)", ln).group(1); nodes = {c}; seen = {c}
        elif ln.startswith("[EVT] GRAPH"):
            nodes = set(re.findall(r"\((U\d+) \d+ \d+\)", ln))
            edges = {tuple(x.split()) for x in re.findall(r"\((U\d+ U\d+) -?\d+\)", ln)}
            seen |= nodes
        elif ln.startswith("[EVT] FOLLOW") or ln.startswith("[EVT] UNFOLLOW"):
            p = parse(ln)
            if p["kind"] == "FOLLOW":
                nodes |= {n[0] for n in p["nodes"]}; seen |= {n[0] for n in p["nodes"]}
                edges |= {(a, b) for a, b, _ in p["edges"]}
            else:
                nodes -= set(p["nodes"]); edges -= set(p["edges"])
    return nodes, edges, seen


def valid_moves(nodes, edges, c="U0"):
    """All (action, who, whom) the first-degree rules allow. OUT = a user outside the
    network now (a newcomer, or a former member coming back with its old number)."""
    net = sorted(nodes, key=lambda x: int(x[1:]))
    out = set()
    for a in net:
        for b in net:
            if a != b:
                out.add(("UNFOLLOW", a, b) if (a, b) in edges else ("FOLLOW", a, b))
    out.add(("FOLLOW", c, "OUT")); out.add(("FOLLOW", "OUT", c))
    return out


# ---------------------------------------------------------------------------
# the score of one predicted sentence against the true one
# ---------------------------------------------------------------------------
def score(pred_line, true_line, prompt_lines):
    t = parse(true_line)
    nodes, edges, seen = state_from_lines(prompt_lines)
    # who/whom are compared as: the same network user; or the same returning user;
    # or "a newcomer" (any number not seen before)
    role = lambda u: u if u in seen else "NEW"
    cat = lambda u: u if u in nodes else "OUT"
    r = dict(parsed=0, valid=0, action=0, who=0, whom=0, pair=0, new_ok=0, day_err=None, changes=0, exact=0)
    p = parse(pred_line) if pred_line else None
    if p is None:
        return r
    r["parsed"] = 1
    pw, pm, tw, tm = role(p["src"]), role(p["dst"]), role(t["src"]), role(t["dst"])
    r["valid"] = int((p["kind"], cat(p["src"]), cat(p["dst"])) in valid_moves(nodes, edges))
    r["action"] = int(p["kind"] == t["kind"])
    r["who"] = int(r["action"] and pw == tw)
    r["whom"] = int(r["action"] and pm == tm)
    r["pair"] = int(r["who"] and r["whom"])
    entering = lambda x: cat(x["src"]) == "OUT" or cat(x["dst"]) == "OUT"
    r["new_ok"] = int(entering(p) == entering(t))
    r["day_err"] = abs(p["day"] - t["day"])
    # graph changes consistent with the prompt's network, given the predicted move
    if r["valid"]:
        if p["kind"] == "FOLLOW":
            newc = [x for x in (p["src"], p["dst"]) if cat(x) == "OUT"]
            ok_nodes = [n[0] for n in p["nodes"]] == newc
            main = (p["src"], p["dst"])
            ok_edges = bool(p["edges"]) and tuple(p["edges"][0][:2]) == main and \
                all((a in newc) != (b in newc) and (a in nodes | set(newc)) and (b in nodes | set(newc)) for a, b, _ in p["edges"][1:])
            r["changes"] = int(ok_nodes and ok_edges)
        else:
            a, b = p["src"], p["dst"]
            c = "U0"
            gone = []
            if c in (a, b):
                x = b if a == c else a
                if not ((x, c) in edges - {(a, b)} or (c, x) in edges - {(a, b)}):
                    gone = [x]
            cut = {(a, b)} | {e for e in edges if gone and gone[0] in e}
            r["changes"] = int(p["nodes"] == gone and set(p["edges"]) == cut and tuple(p["edges"][0]) == (a, b))
    r["exact"] = int(pred_line.strip() == true_line.strip())
    return r
