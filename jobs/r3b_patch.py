"""Round 3b: --skip-dst-counts in rank_eval.py (run after r3_patch.py). No-op on the GitHub copy."""
import sys

p = "scripts/rank_eval.py"
s = open(p).read()
if "--skip-dst-counts" in s:
    print(p, "already 3b"); sys.exit(0)
E = [
    ('    def score(self, lines, texts):\n        torch = self.torch\n        p = self.prompt_ids(lines)\n        cands = [self.enc(t) for t in texts]',
     '    def score(self, lines, texts, skip=None):\n        torch = self.torch\n        p = self.prompt_ids(lines)\n        cands = [self.enc(t) for t in texts]'),
    ('            res.append(float(logp[i, pos, torch.tensor(c, device=self.dev)].sum()))',
     '            lp = logp[i, pos, torch.tensor(c, device=self.dev)]\n'
     '            if skip:\n'
     '                a, b = skip[i]\n'
     '                lp = torch.cat([lp[:a], lp[b:]])\n'
     '            res.append(float(lp.sum()))'),
    ('            s = M.score(RK.annotate(pl), RK.candidates_with_facts(pl, pick, C.parse(tl)["day"]))\n',
     '            full = RK.candidates_with_facts(pl, pick, C.parse(tl)["day"])\n'
     '            skip = None\n'
     '            if a.skip_dst_counts:\n'
     '                skip = []\n'
     '                for f in full:\n'
     '                    cut = f.index(" [PAIR]")\n'
     '                    head = f[:f.rindex("(", 0, cut) + 1]\n'
     '                    skip.append((len(M.enc(head)), len(M.enc(f[:cut]))))\n'
     '            s = M.score(RK.annotate(pl), full, skip) if skip else M.score(RK.annotate(pl), full)\n'),
    ('    a = ap.parse_args()\n    os.makedirs',
     '    ap.add_argument("--skip-dst-counts", action="store_true")\n    a = ap.parse_args()\n    os.makedirs'),
]
for old, new in E:
    if s.count(old) != 1:
        sys.exit(f"anchor not found once: {old[:60]!r}")
    s = s.replace(old, new)
open(p, "w").write(s)
print(p, "patched 3b")
