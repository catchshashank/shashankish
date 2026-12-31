"""Bring an older code mirror's scripts up to round 3 (--pair-facts). No-op on the GitHub copy."""
import sys

EDITS = {
    "scripts/rank_eval.py": [
        ('    ap.add_argument("--max-prompts", type=int, default=0)\n    a = ap.parse_args()',
         '    ap.add_argument("--max-prompts", type=int, default=0)\n'
         '    ap.add_argument("--pair-facts", action="store_true", help="round 3: model reads and writes [PAIR] facts")\n'
         '    ap.add_argument("--fact-correction", action="store_true", help="with --pair-facts: score minus log share of moves with the same facts")\n'
         '    a = ap.parse_args()'),
        ('        s = M.score(pl, texts)\n',
         '        if a.pair_facts:\n'
         '            s = M.score(RK.annotate(pl), RK.candidates_with_facts(pl, pick, C.parse(tl)["day"]))\n'
         '            if a.fact_correction:\n'
         '                s = [x - q for x, q in zip(s, RK.fact_log_share(pl, pick))]\n'
         '        else:\n'
         '            s = M.score(pl, texts)\n'),
        ('        sc = M.score(pl, heads)\n        txt = M.complete(pl, heads[int(np.argmax(sc))])\n',
         '        ml = RK.annotate(pl) if a.pair_facts else pl\n'
         '        sc = M.score(ml, heads)\n'
         '        txt = M.complete(ml, heads[int(np.argmax(sc))])\n'
         '        if a.pair_facts:\n'
         '            txt = RK.strip_pairs(txt)\n'),
    ],
    "scripts/train_hf.py": [
        ('    a = ap.parse_args()\n    from transformers',
         '    ap.add_argument("--pair-facts", action="store_true", help="round 3: write [PAIR] facts into each FOLLOW/UNFOLLOW line")\n'
         '    a = ap.parse_args()\n    from transformers'),
        ('    enc_tr, enc_va = encode_texts(tok, tr), encode_texts(tok, va)\n',
         '    if a.pair_facts:\n'
         '        from shashankish import ranking as RK\n'
         '        for r in tr + va:\n'
         '            r["lines"] = RK.annotate(r["lines"])\n'
         '        print("pair facts added, e.g.", tr[0]["lines"][3][:160], flush=True)\n'
         '    enc_tr, enc_va = encode_texts(tok, tr), encode_texts(tok, va)\n'),
    ],
    "scripts/train_scratch.py": [
        ('    a = ap.parse_args()\n    torch.manual_seed',
         '    ap.add_argument("--pair-facts", action="store_true", help="round 3: write [PAIR] facts into each FOLLOW/UNFOLLOW line")\n'
         '    a = ap.parse_args()\n    torch.manual_seed'),
        ('    vocab = M.Vocab(',
         '    if a.pair_facts:\n'
         '        from shashankish import ranking as RK\n'
         '        for r in tr + va:\n'
         '            r["lines"] = RK.annotate(r["lines"])\n'
         '    vocab = M.Vocab('),
    ],
}

RANKING_R3 = r'''# ---------------------------------------------------------------------------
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


'''

r = open("src/shashankish/ranking.py").read()
if "def fact_log_share(" not in r:
    if r.count("def metrics(ranks):") != 1:
        sys.exit("ranking.py: anchor not found")
    open("src/shashankish/ranking.py", "w").write(r.replace("def metrics(ranks):", RANKING_R3 + "def metrics(ranks):"))
    print("src/shashankish/ranking.py patched")

for path, edits in EDITS.items():
    s = open(path).read()
    if "--fact-correction" in s or ("--pair-facts" in s and path != "scripts/rank_eval.py"):
        print(path, "already round 3"); continue
    for old, new in edits:
        if s.count(old) != 1:
            sys.exit(f"{path}: patch anchor not found once: {old[:60]!r}")
        s = s.replace(old, new)
    open(path, "w").write(s)
    print(path, "patched")
