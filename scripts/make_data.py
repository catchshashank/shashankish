"""
Synthetic platforms -> Shashank-ish corpus (one creator = one text).

  python scripts/make_data.py --out data --platforms 10 --horizon-days 365

Platforms 1..P-2 are for training, P-1 for validation, P for testing, so no test creator
shares a platform (or any user) with a training creator. Every platform is seeded, so the
corpus is the same on every machine.
"""
import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from shashankish import corpus as C, language as L, log as LG, synth as S  # noqa: E402


def make_platform(args):
    seed, out, users, creators, days = args
    d = Path(out) / "platforms" / f"seed{seed:02d}"
    if not (d / "creator_ids.csv").exists():
        p = S.Platform(users, creators, days, creator_window=(370, 460), seed=seed)
        p.run(verbose=False)
        p.write(d)
    return str(d)


def texts_of(d, horizon_days, status_every, graph_every):
    a = LG.load_log(os.path.join(d, "affiliations.csv"))
    log = LG.Log(a)
    users = pd.read_csv(os.path.join(d, "user_ids.csv"), parse_dates=["created_at"]).set_index("user_id")
    out = []
    for c in pd.read_csv(os.path.join(d, "creator_ids.csv")).creator_id:
        signup = users.loc[c, "created_at"]
        text, _ = L.replay(log, c, signup, signup + pd.Timedelta(days=horizon_days),
                           status_every=status_every, graph_every=graph_every)
        lines, _ = C.write_text(text)
        out.append(dict(creator=int(c), lines=lines))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data")
    ap.add_argument("--platforms", type=int, default=10)
    ap.add_argument("--users", type=int, default=12000)
    ap.add_argument("--creators", type=int, default=300)
    ap.add_argument("--days", type=int, default=1100)
    ap.add_argument("--horizon-days", type=int, default=365)
    ap.add_argument("--status-every", type=int, default=7)
    ap.add_argument("--graph-every", type=int, default=28)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    a = ap.parse_args()
    P = a.platforms
    jobs = [(s, a.out, a.users, a.creators, a.days) for s in range(1, P + 1)]
    with ProcessPoolExecutor(max_workers=min(a.workers, P)) as ex:
        dirs = list(ex.map(make_platform, jobs))
    split = {s: ("train" if s <= P - 2 else ("val" if s == P - 1 else "test")) for s in range(1, P + 1)}
    os.makedirs(a.out, exist_ok=True)
    files = {k: open(os.path.join(a.out, f"{k}.jsonl"), "w") for k in ("train", "val", "test")}
    n = {k: 0 for k in files}
    for s, d in zip(range(1, P + 1), dirs):
        for r in texts_of(d, a.horizon_days, a.status_every, a.graph_every):
            r.update(platform=s, split=split[s])
            files[split[s]].write(json.dumps(r) + "\n")
            n[split[s]] += 1
    for f in files.values():
        f.close()
    json.dump(vars(a) | {"texts": n}, open(os.path.join(a.out, "corpus_config.json"), "w"), indent=1)
    print("texts", n)


if __name__ == "__main__":
    main()
