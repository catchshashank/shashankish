"""Follow-log primitives shared by the language: loading, fast degree lookups, buckets."""
from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import pandas as pd

INF = 99
FOLLOW_KINDS = {"EGO_FOLLOWS", "FOLLOW_EGO", "FOLLOW_NETWORK"}
UNFOLLOW_KINDS = {"EGO_UNFOLLOWS", "UNFOLLOW_EGO", "UNFOLLOW_NETWORK"}
FCASE = {(0, 1): "F1", (0, INF): "F3", (1, 0): "F4", (INF, 0): "F6", (1, 1): "F7",
         (1, INF): "F12", (INF, 1): "F11", (INF, INF): "F15"}
UCASE = {(0, 1): "U1", (1, 0): "U2", (1, 1): "U3"}


# ---------------------------------------------------------------------------
# the global log
# ---------------------------------------------------------------------------
def load_log(path) -> pd.DataFrame:
    a = pd.read_csv(path)
    a["t"] = pd.to_datetime(a["created_at"], format="%d-%m-%Y %H:%M")
    if "action" not in a:
        a["action"] = "follow"
        a = a.drop_duplicates(["fan_id", "contact_id"], keep="first")
    a = a[a.fan_id != a.contact_id]
    return a.sort_values("t", kind="stable").reset_index(drop=True)[["fan_id", "contact_id", "t", "action"]]


class Log:
    def __init__(self, a: pd.DataFrame):
        self.fan = a.fan_id.to_numpy(np.int64)
        self.con = a.contact_id.to_numpy(np.int64)
        self.t = a.t.to_numpy()
        self.fol = (a.action.to_numpy() == "follow")
        self.n = len(a)
        self.by_user = defaultdict(list)
        ev_in, ev_out = defaultdict(list), defaultdict(list)
        state = set()
        for s in range(self.n):
            u, v, f = int(self.fan[s]), int(self.con[s]), bool(self.fol[s])
            if f == ((u, v) in state):
                raise ValueError(f"inconsistent log at row {s}")
            (state.add if f else state.discard)((u, v))
            self.by_user[u].append(s); self.by_user[v].append(s)
            ev_in[v].append((s, 1 if f else -1)); ev_out[u].append((s, 1 if f else -1))
        self.cum = {}
        for name, d in (("in", ev_in), ("out", ev_out)):
            self.cum[name] = {k: (np.array([s for s, _ in l]), np.cumsum([x for _, x in l])) for k, l in d.items()}

    def last_seq(self, T) -> int:
        return int(np.searchsorted(self.t, np.datetime64(T), side="right")) - 1

    def first_seq_at(self, T) -> int:
        """First seq with time >= T."""
        return int(np.searchsorted(self.t, np.datetime64(T), side="left"))

    def _count(self, name, u, seq):
        if u not in self.cum[name]:
            return 0
        s, c = self.cum[name][u]
        i = int(np.searchsorted(s, seq))
        return int(c[i - 1]) if i else 0

    def status(self, u, seq):
        """(followers, followings) of u just before event `seq`."""
        return self._count("in", u, seq), self._count("out", u, seq)


@dataclass
class Event:
    seq: int
    day: int
    src: int
    dst: int
    follow: bool
    case: str
    visible: bool
    lsrc: int
    ldst: int
    R: int
    K: int
    rule: str


def bucket(x):
    """0, 1, 2-3, 4-7, 8-15, ... -> 0, 1, 2, 3, 4, ...; negatives get a minus sign."""
    if x == 0:
        return "0"
    s = "-" if x < 0 else ""
    return s + str(int(math.floor(math.log2(abs(x)))) + 1)
