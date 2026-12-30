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
