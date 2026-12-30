"""Bring an older code mirror's scripts up to round 3 (--pair-facts). No-op on the GitHub copy."""
import sys

EDITS = {
    "scripts/rank_eval.py": [
        ('    ap.add_argument("--max-prompts", type=int, default=0)\n    a = ap.parse_args()',
         '    ap.add_argument("--max-prompts", type=int, default=0)\n'
         '    ap.add_argument("--pair-facts", action="store_true", help="round 3: model reads and writes [PAIR] facts")\n'
         '    a = ap.parse_args()'),
        ('        s = M.score(pl, texts)\n',
         '        if a.pair_facts:\n'
         '            s = M.score(RK.annotate(pl), RK.candidates_with_facts(pl, pick, C.parse(tl)["day"]))\n'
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

RANKING_R3 = '# ---------------------------------------------------------------------------\n# round 3: pair facts written into every FOLLOW/UNFOLLOW line (grid D11)\n#   [EVT] FOLLOW day=d S (i o) D (i o) [PAIR] BACK YES COMMON 3 [/PAIR] [+NODES] ...\n# back: D already follows S; common: users tied to both S and D (either direction).\n# Both come from the network just before the event, so they hold no future information.\n# ---------------------------------------------------------------------------\nPAIR = re.compile(r" \\[PAIR\\] .*? \\[/PAIR\\]")\n\n\ndef pair_text(adj, edges, s, d):\n    back = "YES" if (d, s) in edges else "NO"\n    k = len((adj.get(s, set()) & adj.get(d, set())) - {s, d})\n    return f"[PAIR] BACK {back} COMMON {k} [/PAIR]"\n\n\ndef annotate(lines):\n    """Copy of a text with pair facts in each FOLLOW/UNFOLLOW line."""\n    edges, adj, out = set(), {}, []\n    for ln in lines:\n        if ln.startswith("[EVT] SIGNUP"):\n            edges, adj = set(), {}\n        elif ln.startswith("[EVT] GRAPH"):\n            edges = {tuple(x.split()) for x in re.findall(r"\\((U\\d+ U\\d+) -?\\d+\\)", ln)}\n            adj = {}\n            for a, b in edges:\n                adj.setdefault(a, set()).add(b); adj.setdefault(b, set()).add(a)\n        elif ln.startswith(EVENT):\n            p = C.parse(ln)\n            i = ln.index(" [+NODES]") if p["kind"] == "FOLLOW" else ln.index(" [-NODES]")\n            out.append(ln[:i] + " " + pair_text(adj, edges, p["src"], p["dst"]) + ln[i:])\n            if p["kind"] == "FOLLOW":\n                for a, b, _ in p["edges"]:\n                    edges.add((a, b)); adj.setdefault(a, set()).add(b); adj.setdefault(b, set()).add(a)\n            else:\n                for a, b in p["edges"]:\n                    edges.discard((a, b))\n                    if (b, a) not in edges:          # still tied the other way: stay neighbours\n                        adj.get(a, set()).discard(b); adj.get(b, set()).discard(a)\n            continue\n        out.append(ln)\n    return out\n\n\ndef strip_pairs(text):\n    return PAIR.sub("", text)\n\n\ndef candidates_with_facts(prompt_lines, pick, day):\n    """Candidate texts for the pair-facts model: the sentence up to and including [/PAIR]."""\n    nodes, edges, seen = C.state_from_lines(prompt_lines)\n    adj = {}\n    for a, b in edges:\n        adj.setdefault(a, set()).add(b); adj.setdefault(b, set()).add(a)\n    at = counts_from_lines(prompt_lines)\n    cnt = lambda u: at.get(u, (0, 0)) if u in seen else (0, 0)\n    return [f"[EVT] {a} day={day} {s} ({cnt(s)[0]} {cnt(s)[1]}) {d} ({cnt(d)[0]} {cnt(d)[1]}) {pair_text(adj, edges, s, d)}"\n            for a, s, d in pick]\n\n\n'

r = open("src/shashankish/ranking.py").read()
if "def annotate(" not in r:
    if r.count("def metrics(ranks):") != 1:
        sys.exit("ranking.py: anchor not found")
    open("src/shashankish/ranking.py", "w").write(r.replace("def metrics(ranks):", RANKING_R3 + "def metrics(ranks):"))
    print("src/shashankish/ranking.py patched")

for path, edits in EDITS.items():
    s = open(path).read()
    if "--pair-facts" in s:
        print(path, "already round 3"); continue
    for old, new in edits:
        if s.count(old) != 1:
            sys.exit(f"{path}: patch anchor not found once: {old[:60]!r}")
        s = s.replace(old, new)
    open(path, "w").write(s)
    print(path, "patched")
