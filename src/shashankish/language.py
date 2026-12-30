"""
Shashankish, first-degree version, v2 (after the meeting of 2026-12-23, sc-20).

One action word per event, no structural opcodes: every event says what it does to the
graph (nodes and edges added or deleted). A periodic GRAPH sentence lists the whole
network (a key frame, like in video), so the model can check itself and a text can
start on any snapshot day.

  [EVT] SIGNUP day=0 A (0 0) [/EVT]
  [EVT] FOLLOW day=d SRC (in out) DST (in out)
        [+NODES] (user in out) ... [/+NODES]          written even when empty
        [+EDGES] (follower followed day) ... [/+EDGES] the new tie + older ties revealed
  [/EVT]
  [EVT] UNFOLLOW day=d SRC (in out) DST (in out)
        [-NODES] user ... [/-NODES]                    written even when empty
        [-EDGES] (follower followed) ... [/-EDGES]     the cut tie + the leaver's ties
  [/EVT]
  [EVT] STATUS day=d [UPD] (user in out) ... [/UPD] [/EVT]
  [EVT] GRAPH day=d [NODES] (user in out) ... [/NODES] [EDGES] (a b day) ... [/EDGES] [/EVT]

Days count from the creator's sign-up; edge days can be negative (ties older than the
sign-up). (in out) = followers and followings on the whole platform just before the
event (start of the day for STATUS and GRAPH). Changes among second-degree users reach
the text only through these counts.

Timing of STATUS and GRAPH: marks every `status_every` days (7) and every `graph_every`
days (28, a multiple of 7). When an event (or the horizon) comes after one or more marks,
the text first writes, for the marks passed: a GRAPH for the latest 28-day mark if one
was passed, then a STATUS for the latest 7-day mark if it is later than that GRAPH. A
STATUS lists only the first-degree users whose counts changed since last written; a GRAPH
lists everyone. A quiet spell gives at most one GRAPH and one STATUS.

Users are numbered per text in the tokens (U0 = creator, then by first appearance;
GRAPH lists users in the order they first entered the network), so a text can start at
any GRAPH sentence and no user can be linked across creators.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .log import INF, Log, load_log, bucket, Event, FCASE, UCASE  # noqa: F401


@dataclass
class S:
    kind: str
    day: int
    src: object = None
    dst: object = None
    src_st: tuple = (0, 0)
    dst_st: tuple = (0, 0)
    nodes: list = field(default_factory=list)   # +NODES (user,in,out) | -NODES user | GRAPH/STATUS (user,in,out)
    edges: list = field(default_factory=list)   # +EDGES (a,b,day) | -EDGES (a,b) | GRAPH (a,b,day)

    def key(self):
        return (self.kind, self.day, self.src, self.dst, tuple(self.src_st), tuple(self.dst_st),
                tuple(map(lambda x: tuple(x) if isinstance(x, tuple) else x, self.nodes)),
                tuple(map(tuple, self.edges)))

    def text(self, nm=str):
        k = self.kind
        if k == "SIGNUP":
            return f"[EVT] SIGNUP day={self.day} {nm(self.src)} (0 0) [/EVT]"
        if k == "STATUS":
            return (f"[EVT] STATUS day={self.day} [UPD] " +
                    "".join(f"({nm(u)} {i} {o}) " for u, i, o in self.nodes) + "[/UPD] [/EVT]")
        if k == "GRAPH":
            return (f"[EVT] GRAPH day={self.day} [NODES] " + "".join(f"({nm(u)} {i} {o}) " for u, i, o in self.nodes)
                    + "[/NODES] [EDGES] " + "".join(f"({nm(a)} {nm(b)} {d}) " for a, b, d in self.edges)
                    + "[/EDGES] [/EVT]")
        head = (f"[EVT] {k} day={self.day} {nm(self.src)} ({self.src_st[0]} {self.src_st[1]}) "
                f"{nm(self.dst)} ({self.dst_st[0]} {self.dst_st[1]}) ")
        if k == "FOLLOW":
            return (head + "[+NODES] " + "".join(f"({nm(u)} {i} {o}) " for u, i, o in self.nodes) + "[/+NODES] "
                    "[+EDGES] " + "".join(f"({nm(a)} {nm(b)} {d}) " for a, b, d in self.edges) + "[/+EDGES] [/EVT]")
        return (head + "[-NODES] " + "".join(f"{nm(u)} " for u in self.nodes) + "[/-NODES] "
                "[-EDGES] " + "".join(f"({nm(a)} {nm(b)}) " for a, b in self.edges) + "[/-EDGES] [/EVT]")


def _marks(lm, lg, d, se, ge):
    """Marks passed since the last processed 7-day mark `lm` (and last GRAPH mark `lg`)."""
    b7 = (d // se) * se
    if b7 <= lm:
        return None, None, lm, lg
    g = (d // ge) * ge if ge and ge > 0 else 0          # graph_every <= 0: no GRAPH lines
    gmark = g if (g > lg and g > 0) else None
    smark = b7 if (gmark is None or b7 > gmark) else None
    return gmark, smark, b7, (gmark if gmark is not None else lg)


# ---------------------------------------------------------------------------
# fast replay
# ---------------------------------------------------------------------------
def replay(log: Log, c, signup, T, status_every=7, graph_every=28):
    smax = log.last_seq(T)
    ever = set()
    for s in log.by_user.get(c, ()):
        if s > smax:
            break
        ever.add(int(log.con[s]) if int(log.fan[s]) == c else int(log.fan[s]))
    nodes_T = ever | {c}
    rel = sorted({s for x in nodes_T for s in log.by_user.get(x, ())
                  if s <= smax and int(log.fan[s]) in nodes_T and int(log.con[s]) in nodes_T})
    sig = np.datetime64(signup)
    day_of = lambda s: int((log.t[s] - sig) // np.timedelta64(1, "D"))
    horizon_day = int((np.datetime64(T) - sig) // np.timedelta64(1, "D"))
    seq_at = lambda b: log.first_seq_at(pd.Timestamp(signup) + pd.Timedelta(days=b))

    fin, fout, since = defaultdict(set), defaultdict(set), {}
    L1 = set()
    order = {c: 0}
    written = {c: (0, 0)}
    text = [S("SIGNUP", 0, c, c)]
    events = []
    lm = lg = 0

    def flush(d):
        nonlocal lm, lg
        gmark, smark, lm, lg = _marks(lm, lg, d, status_every, graph_every)
        net = [c] + sorted(L1, key=order.get)
        if gmark is not None:
            sq = seq_at(gmark)
            nodes = [(u, *log.status(u, sq)) for u in net]
            for u, i, o in nodes:
                written[u] = (i, o)
            netset = set(net)
            edges = sorted(((a, b) for a in net for b in fout[a] if b in netset), key=lambda e: (order[e[0]], order[e[1]]))
            text.append(S("GRAPH", gmark, nodes=nodes, edges=[(a, b, day_of(since[(a, b)])) for a, b in edges]))
        if smark is not None:
            sq = seq_at(smark)
            upd = []
            for u in net[1:]:
                st = log.status(u, sq)
                if st != written.get(u):
                    upd.append((u, *st)); written[u] = st
            if upd:
                text.append(S("STATUS", smark, nodes=upd))

    for s in rel:
        u, v, f = int(log.fan[s]), int(log.con[s]), bool(log.fol[s])
        lev = lambda x: 0 if x == c else (1 if x in L1 else INF)
        lu, lv = lev(u), lev(v)
        before = {c} | L1
        R = int(u in fout[v])
        nb = lambda x: (fin[x] | fout[x]) & before
        K = len((nb(u) & nb(v)) - {u, v})
        d = day_of(s)
        visible = (u in before or c in (u, v)) and (v in before or c in (u, v)) if f else (u in before and v in before and v in fout[u])
        if visible:
            flush(d)
        # edges the leaver had inside the network, before the tie is cut (for -EDGES)
        if f:
            fout[u].add(v); fin[v].add(u); since[(u, v)] = s
        else:
            fout[u].discard(v); fin[v].discard(u); since.pop((u, v), None)
        if c in (u, v):
            x = v if u == c else u
            (L1.add if (x in fin[c] or x in fout[c]) else L1.discard)(x)
        after = {c} | L1
        if f:
            case = FCASE[(lu, lv)]
            rule = "reciprocity" if R else ("closure" if K >= 1 else "homophily")
        else:
            case = UCASE.get((lu, lv), "U7") if visible else "U7"
            if case in ("U1", "U2"):
                x = v if case == "U1" else u
                case += "a" if x in L1 else "b"
            rule = "reciprocity lost" if R else ("triadic opening" if K >= 1 else "decay")
        events.append(Event(s, d, u, v, f, case, visible, lu, lv, R, K, rule))
        if not visible:
            continue
        su, sv = log.status(u, s), log.status(v, s)
        if f:
            new = sorted(after - before)
            for x in new:
                order.setdefault(x, len(order))
            ties = set()
            for n in new:
                ties |= {(n, y) for y in fout[n] if y in after} | {(y, n) for y in fin[n] if y in after}
            ties.discard((u, v))
            sent = S("FOLLOW", d, u, v, su, sv, [(x, *log.status(x, s)) for x in new],
                     [(u, v, d)] + [(a, b, day_of(since[(a, b)])) for a, b in sorted(ties)])
            for x, i, o in sent.nodes:
                written[x] = (i, o)
        else:
            gone = sorted(before - after)
            cut = set()
            for x in gone:
                cut |= {(x, y) for y in fout[x] if y in before} | {(y, x) for y in fin[x] if y in before}
            sent = S("UNFOLLOW", d, u, v, su, sv, gone, [(u, v)] + sorted(cut - {(u, v)}))
            for x in gone:
                written.pop(x, None)
        text.append(sent)
        if u in after:
            written[u] = (su[0], su[1] + (1 if f else -1))
        if v in after:
            written[v] = (sv[0] + (1 if f else -1), sv[1])
    if horizon_day >= 0:
        flush(horizon_day)
    return text, events


# ---------------------------------------------------------------------------
# slow reference: the first-degree network recomputed from scratch after every event
# ---------------------------------------------------------------------------
def reference(log: Log, c, signup, T, status_every=7, graph_every=28):
    smax = log.last_seq(T)
    sig = np.datetime64(signup)
    day_of = lambda s: int((log.t[s] - sig) // np.timedelta64(1, "D"))
    horizon_day = int((np.datetime64(T) - sig) // np.timedelta64(1, "D"))
    seq_at = lambda b: log.first_seq_at(pd.Timestamp(signup) + pd.Timedelta(days=b))
    fo, fi, since = defaultdict(set), defaultdict(set), {}
    first_in = {c: (-1,)}                    # entry order: (seq,) of first entry

    def ego():
        nodes = {c} | fi[c] | fo[c]
        return nodes, {(a, b) for a in nodes for b in fo[a] if b in nodes}

    text = [S("SIGNUP", 0, c, c)]
    written = {c: (0, 0)}
    st = {"lm": 0, "lg": 0}
    cur_nodes, cur_edges = {c}, set()

    def flush(d, nodes, edges):
        gmark, smark, st["lm"], st["lg"] = _marks(st["lm"], st["lg"], d, status_every, graph_every)
        ordered = sorted(nodes, key=lambda x: first_in[x])
        rank = {x: i for i, x in enumerate(ordered)}
        if gmark is not None:
            sq = seq_at(gmark)
            ns = [(x, *log.status(x, sq)) for x in ordered]
            for x, i, o in ns:
                written[x] = (i, o)
            es = sorted(edges, key=lambda e: (rank[e[0]], rank[e[1]]))
            text.append(S("GRAPH", gmark, nodes=ns, edges=[(a, b, day_of(since[(a, b)])) for a, b in es]))
        if smark is not None:
            sq = seq_at(smark)
            upd = []
            for x in ordered[1:]:
                s_ = log.status(x, sq)
                if s_ != written.get(x):
                    upd.append((x, *s_)); written[x] = s_
            if upd:
                text.append(S("STATUS", smark, nodes=upd))

    for s in range(smax + 1):
        u, v, f = int(log.fan[s]), int(log.con[s]), bool(log.fol[s])
        n0, e0 = cur_nodes, cur_edges
        if f:
            fo[u].add(v); fi[v].add(u); since[(u, v)] = s
        else:
            fo[u].discard(v); fi[v].discard(u)
        if c in (u, v) or u in n0 or v in n0:
            n1, e1 = ego()
        else:
            n1, e1 = n0, e0
        cur_nodes, cur_edges = n1, e1
        if (u, v) not in e0 and (u, v) not in e1:
            continue
        d = day_of(s)
        flush(d, n0, e0)
        for x in n1 - n0:
            first_in.setdefault(x, (s,))
        su, sv = log.status(u, s), log.status(v, s)
        if f:
            new = sorted(n1 - n0)
            sent = S("FOLLOW", d, u, v, su, sv, [(x, *log.status(x, s)) for x in new],
                     [(u, v, d)] + [(a, b, day_of(since[(a, b)])) for a, b in sorted(e1 - e0 - {(u, v)})])
            for x, i, o in sent.nodes:
                written[x] = (i, o)
        else:
            gone = sorted(n0 - n1)
            sent = S("UNFOLLOW", d, u, v, su, sv, gone, [(u, v)] + sorted(e0 - e1 - {(u, v)}))
            for x in gone:
                written.pop(x, None)
        text.append(sent)
        if u in n1:
            written[u] = (su[0], su[1] + (1 if f else -1))
        if v in n1:
            written[v] = (sv[0] + (1 if f else -1), sv[1])
    if horizon_day >= 0:
        flush(horizon_day, cur_nodes, cur_edges)
    return text


def true_network(log: Log, c, smax):
    fo, fi = defaultdict(set), defaultdict(set)
    for s in range(smax + 1):
        u, v = int(log.fan[s]), int(log.con[s])
        (fo[u].add if log.fol[s] else fo[u].discard)(v)
        (fi[v].add if log.fol[s] else fi[v].discard)(u)
    nodes = {c} | fi[c] | fo[c]
    return nodes, {(a, b) for a in nodes for b in fo[a] if b in nodes}


# ---------------------------------------------------------------------------
# the state rebuilt from the text alone (from SIGNUP or from any GRAPH sentence)
# ---------------------------------------------------------------------------
class TextState:
    def __init__(self, first):
        self.c = first.nodes[0][0] if first.kind == "GRAPH" else first.src
        self.nodes, self.edges = {self.c}, {}
        self.out, self.inn = defaultdict(set), defaultdict(set)
        self.attrs = {self.c: (0, 0)}
        self.entered = {self.c: 0}
        self.last_tie, self.last_status = {}, {}
        self.seen = {self.c}
        self.cut = set()
        self.day = first.day
        if first.kind == "GRAPH":
            self.apply(first)

    def level(self, x):
        return 0 if x == self.c else (1 if x in self.nodes else INF)

    def L1(self):
        return [x for x in self.nodes if x != self.c]

    def follows(self, u, v):
        return v in self.out[u]

    def K(self, u, v):
        nu = (self.out[u] | self.inn[u]) & self.nodes
        nv = (self.out[v] | self.inn[v]) & self.nodes
        return len((nu & nv) - {u, v})

    def _add(self, a, b, d):
        self.edges[(a, b)] = d; self.out[a].add(b); self.inn[b].add(a)
        for x in (a, b):
            self.last_tie[x] = max(self.last_tie.get(x, d), d)

    def _del(self, a, b):
        self.edges.pop((a, b), None); self.out[a].discard(b); self.inn[b].discard(a)

    def apply(self, s):
        self.day = s.day
        if s.kind == "SIGNUP":
            return
        if s.kind in ("STATUS", "GRAPH"):
            if s.kind == "GRAPH":
                for a, b in list(self.edges):
                    self._del(a, b)
                self.nodes = {u for u, _, _ in s.nodes}
                for u in self.nodes:
                    self.seen.add(u); self.entered.setdefault(u, s.day)
                for a, b, d in s.edges:
                    self._add(a, b, d)
            for u, i, o in s.nodes:
                self.attrs[u] = (i, o); self.last_status[u] = s.day
            return
        f = s.kind == "FOLLOW"
        if f:
            for u, i, o in s.nodes:
                self.nodes.add(u); self.seen.add(u); self.attrs[u] = (i, o)
                self.entered[u] = s.day; self.last_status[u] = s.day
            for a, b, d in s.edges:
                self._add(a, b, d)
            self.cut.discard((s.src, s.dst))
        else:
            for a, b in s.edges:
                self._del(a, b)
            self.cut.add((s.src, s.dst))
            for u in s.nodes:
                self.nodes.discard(u)
        i, o = s.src_st; j, p = s.dst_st
        if s.src in self.nodes:
            self.attrs[s.src] = (i, o + (1 if f else -1)); self.last_status[s.src] = s.day
        if s.dst in self.nodes:
            self.attrs[s.dst] = (j + (1 if f else -1), p); self.last_status[s.dst] = s.day


def decode(text):
    st = TextState(text[0])
    for s in text[1:]:
        st.apply(s)
    return st


# ---------------------------------------------------------------------------
# tokens
# ---------------------------------------------------------------------------
def tokens(text):
    ids = {}
    uid = lambda u: ids.setdefault(u, f"U{len(ids)}")
    C = lambda x: "C" + bucket(x)
    out, last = [], text[0].day
    for s in text:
        out += ["[EVT]", s.kind, "D" + bucket(s.day - last)]
        last = s.day
        if s.kind == "SIGNUP":
            out += [uid(s.src), "[/EVT]"]; continue
        if s.kind == "STATUS":
            out.append("[UPD]")
            for u, i, o in s.nodes:
                out += [uid(u), C(i), C(o)]
            out += ["[/UPD]", "[/EVT]"]; continue
        if s.kind == "GRAPH":
            out.append("[NODES]")
            for u, i, o in s.nodes:
                out += [uid(u), C(i), C(o)]
            out += ["[/NODES]", "[EDGES]"]
            for a, b, d in s.edges:
                out += [uid(a), uid(b), "A" + bucket(s.day - d)]
            out += ["[/EDGES]", "[/EVT]"]; continue
        out += [uid(s.src), C(s.src_st[0]), C(s.src_st[1]), uid(s.dst), C(s.dst_st[0]), C(s.dst_st[1])]
        if s.kind == "FOLLOW":
            out.append("[+NODES]")
            for u, i, o in s.nodes:
                out += [uid(u), C(i), C(o)]
            out += ["[/+NODES]", "[+EDGES]"]
            for a, b, d in s.edges:
                out += [uid(a), uid(b), "A" + bucket(s.day - d)]
            out.append("[/+EDGES]")
        else:
            out += ["[-NODES]"] + [uid(u) for u in s.nodes] + ["[/-NODES]", "[-EDGES]"]
            for a, b in s.edges:
                out += [uid(a), uid(b)]
            out.append("[/-EDGES]")
        out.append("[/EVT]")
    return out


def from_snapshot(text, day):
    """The text started at the first GRAPH sentence on or after `day` (None if there is none)."""
    for i, s in enumerate(text):
        if s.kind == "GRAPH" and s.day >= day:
            return text[i:]
    return None
