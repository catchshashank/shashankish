"""
A randomized SoundCloud-like platform with follows AND unfollows.

Purpose: a sample dataset with the same files and columns as the real data, plus
unfollows, so the oracle code can be built and tested on every case (F1-F15 and
the unfollow cases) before complete real data arrive. All numbers are invented.

How the platform works (one simulated day at a time)
-----------------------------------------------------
* Users join over time; the platform grows (more users join later). A block of
  focal creators joins in a three-month window, like the real sample.
* Every user has
    activity  how often they act (log-normal: a few very active users, many quiet ones),
              fading slowly with account age;
    taste     a point on a circle (a stand-in for genre); close points = similar taste;
    quality   how attractive their content is (creators vary more).
* On a day a user is active, they either follow (most of the time) or unfollow.

Who a user u follows. A small pool of candidates is drawn from four sources:
    followers of u whom u does not follow yet            -> reciprocity
    users followed by the users u follows                -> triadic closure
    users drawn in proportion to their followers         -> popularity
    users drawn at random                                -> discovery
and one is picked with probability proportional to
    exp( b_R*R + b_K*log(1+K) + b_D*log(1+in-degree) + b_H*similarity + b_Q*quality )
where R = 1 if v already follows u, and K = number of users tied to both u and v.

Whom a user u unfollows. Among the users u follows, with probability proportional to
    exp( -c_R*R - c_H*similarity - c_Q*quality + c_A*age of the tie in years )
so ties that are not returned, between dissimilar users, to weak content, and
old ties are the ones that get cut. A user can follow the same person again later.

Output (same layout as the real files, plus the action column)
---------------------------------------------------------------
  affiliations.csv    fan_id, contact_id, created_at (dd-mm-YYYY HH:MM), action (follow/unfollow)
  user_ids.csv        user_id, created_at, type ("creator" for focal creators)
  creator_ids.csv     creator_id, type
  results_follow.csv  creator_id, followers_6m, following_6m, ..., followers_24m, following_24m,
                      followers_total, following_total   (platform counts, unfollows included)
"""
from __future__ import annotations

import argparse
import math
import random
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

START = datetime(2008, 1, 1)


class Platform:
    def __init__(self, n_users, n_creators, days, creator_window, seed,
                 b=(2.0, 0.8, 0.5, 1.5, 0.6), c=(2.0, 1.0, 0.5, 0.8), p_unfollow=0.15):
        rng = np.random.default_rng(seed)
        self.r = random.Random(seed)
        self.days = days
        self.b, self.c, self.p_unf = b, c, p_unfollow
        # join days: the platform grows, so more users join later (density ~ day)
        join = np.sort((days * np.sqrt(rng.random(n_users))).astype(int))
        # focal creators: a block of users joining inside the creator window
        lo, hi = creator_window
        idx_window = np.where((join >= lo) & (join < hi))[0]
        creators = set(rng.choice(idx_window, size=min(n_creators, len(idx_window)), replace=False).tolist())
        self.ids = np.arange(1000, 1000 + n_users)                    # user ids
        self.join = {int(self.ids[i]): int(join[i]) for i in range(n_users)}
        self.creators = sorted(int(self.ids[i]) for i in creators)
        self.activity = {int(u): float(min(0.5, rng.lognormal(math.log(0.02), 1.0))) for u in self.ids}
        self.taste = {int(u): float(rng.uniform(0, 2 * math.pi)) for u in self.ids}
        self.quality = {int(u): float(rng.normal(0, 1.5 if int(u) in self.creators else 1.0)) for u in self.ids}
        for u in self.creators:                                       # creators post and are a bit more active
            self.activity[u] = min(0.5, self.activity[u] * 2)
        self.following = defaultdict(set)
        self.followers = defaultdict(set)
        self.since = {}
        self.in_pool = []          # one entry per follow made: drawing from it = drawing by in-degree
        self.log = []

    # -- helpers --------------------------------------------------------------
    def sim(self, u, v):
        return math.cos(self.taste[u] - self.taste[v])               # 1 = same taste, -1 = opposite

    def K(self, u, v):
        nu = self.following[u] | self.followers[u]
        nv = self.following[v] | self.followers[v]
        return len((nu & nv) - {u, v})

    # -- one follow -----------------------------------------------------------
    def pick_follow(self, u, joined, day):
        r = self.r
        pool = set()
        back = [x for x in self.followers[u] if x not in self.following[u]]
        pool.update(r.sample(back, min(15, len(back))))
        fol = list(self.following[u])
        for w in r.sample(fol, min(8, len(fol))):
            fw = list(self.following[w])
            pool.update(r.sample(fw, min(6, len(fw))))
        for _ in range(12):
            if self.in_pool:
                pool.add(self.in_pool[r.randrange(len(self.in_pool))])
        for _ in range(12):
            pool.add(joined[r.randrange(len(joined))])
        pool.discard(u)
        pool = [v for v in pool if v not in self.following[u] and self.join[v] <= day]
        if not pool:
            return None
        bR, bK, bD, bH, bQ = self.b
        w = [math.exp(bR * (u in self.following[v]) + bK * math.log1p(self.K(u, v))
                      + bD * math.log1p(len(self.followers[v])) + bH * self.sim(u, v) + bQ * self.quality[v])
             for v in pool]
        return r.choices(pool, weights=w)[0]

    # -- one unfollow -------------------------------------------------------------
    def pick_unfollow(self, u, day):
        fol = list(self.following[u])
        if not fol:
            return None
        cR, cH, cQ, cA = self.c
        w = [math.exp(-cR * (u in self.following[v]) - cH * self.sim(u, v) - cQ * self.quality[v]
                      + cA * (day - self.since[(u, v)]) / 365) for v in fol]
        return self.r.choices(fol, weights=w)[0]

    def record(self, u, v, day, action):
        t = START + timedelta(days=day, minutes=self.r.randrange(24 * 60))
        self.log.append((u, v, t, action))
        if action == "follow":
            self.following[u].add(v); self.followers[v].add(u)
            self.since[(u, v)] = day; self.in_pool.append(v)
        else:
            self.following[u].discard(v); self.followers[v].discard(u)
            self.since.pop((u, v), None)

    def run(self, verbose=True):
        by_join = sorted(self.join, key=self.join.get)
        k = 0
        joined = []
        for day in range(self.days):
            while k < len(by_join) and self.join[by_join[k]] <= day:
                joined.append(by_join[k]); k += 1
            if len(joined) < 2:
                continue
            todays = []
            for u in joined:
                age = day - self.join[u]
                if self.r.random() < self.activity[u] * math.exp(-age / 900):
                    todays.append(u)
            self.r.shuffle(todays)
            for u in todays:
                if self.following[u] and self.r.random() < self.p_unf:
                    v = self.pick_unfollow(u, day)
                    if v is not None:
                        self.record(u, v, day, "unfollow")
                else:
                    v = self.pick_follow(u, joined, day)
                    if v is not None:
                        self.record(u, v, day, "follow")
            if verbose and day % 100 == 0:
                print(f"day {day}: users {len(joined)}, events {len(self.log)}", flush=True)
        # same-minute order: sort by time, keep the simulated order otherwise
        self.log.sort(key=lambda e: e[2])

    # -- files -------------------------------------------------------------------
    def write(self, out: Path):
        out.mkdir(parents=True, exist_ok=True)
        a = pd.DataFrame(self.log, columns=["fan_id", "contact_id", "t", "action"])
        a["created_at"] = a.t.dt.strftime("%d-%m-%Y %H:%M")
        a[["fan_id", "contact_id", "created_at", "action"]].to_csv(out / "affiliations.csv", index=False)
        cset = set(self.creators)
        users = pd.DataFrame({"user_id": list(self.join),
                              "created_at": [(START + timedelta(days=d)).strftime("%Y-%m-%d %H:%M:%S")
                                             for d in self.join.values()],
                              "type": ["creator" if u in cset else "" for u in self.join]})
        users.to_csv(out / "user_ids.csv", index=False)
        pd.DataFrame({"creator_id": self.creators, "type": "creator"}).to_csv(out / "creator_ids.csv", index=False)
        # platform counts at 6/12/18/24 months after each creator's sign-up
        sign = {u: START + timedelta(days=self.join[u]) for u in self.creators}
        a = a.sort_values("t", kind="stable")
        delta = np.where(a.action == "follow", 1, -1)
        rows = []
        fan, con, tt = a.fan_id.to_numpy(), a.contact_id.to_numpy(), a.t.to_numpy()
        for c in self.creators:
            r = {"creator_id": c}
            m_in, m_out = con == c, fan == c
            for mth in (6, 12, 18, 24):
                T = np.datetime64(sign[c] + timedelta(days=round(30.44 * mth)))
                r[f"followers_{mth}m"] = int(delta[m_in & (tt <= T)].sum())
                r[f"following_{mth}m"] = int(delta[m_out & (tt <= T)].sum())
            r["followers_total"] = int(delta[m_in].sum()); r["following_total"] = int(delta[m_out].sum())
            rows.append(r)
        pd.DataFrame(rows).to_csv(out / "results_follow.csv", index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--users", type=int, default=12000)
    ap.add_argument("--creators", type=int, default=300)
    ap.add_argument("--days", type=int, default=1100)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default="synthetic")
    a = ap.parse_args()
    p = Platform(a.users, a.creators, a.days, creator_window=(370, 460), seed=a.seed)
    p.run()
    p.write(Path(a.out))
    print("events", len(p.log), "unfollows", sum(e[3] == "unfollow" for e in p.log))


if __name__ == "__main__":
    main()
