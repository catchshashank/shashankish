"""
Oracle view for the v2 language: one action word (FOLLOW / UNFOLLOW), then who, then whom.
Case labels (F1..F5, U1..U3) are kept only to describe events in the analysis; the
language itself has no structural codes.

  F1  creator follows a first-degree user        U1  creator unfollows a first-degree user
  F2  creator follows an outside user (enters)   U2  a first-degree user unfollows the creator
  F3  a first-degree user follows the creator    U3  between two first-degree users
  F4  an outside user follows the creator (enters)
  F5  between two first-degree users
"""
import math

from . import language as L

CASES = ["F1", "F2", "F3", "F4", "F5", "U1", "U2", "U3"]
lg = lambda x: math.log1p(max(x, 0))


def case_of(s, st):
    lu, lv = st.level(s.src), st.level(s.dst)
    if s.kind == "FOLLOW":
        return {(0, 1): "F1", (0, L.INF): "F2", (1, 0): "F3", (L.INF, 0): "F4", (1, 1): "F5"}[(lu, lv)]
    return {(0, 1): "U1", (1, 0): "U2", (1, 1): "U3"}[(lu, lv)]


def valid_who(st, action):
    """Who can act now. NEW = an outside user (only for FOLLOW: following the creator)."""
    net = [st.c] + sorted(st.L1(), key=str)
    if action == "FOLLOW":
        who = [x for x in net if any(y != x and not st.follows(x, y) for y in net)] + ["NEW"]
        if st.c not in who:
            who.insert(0, st.c)                      # the creator can always follow someone outside
        return who
    return [x for x in net if any(y in st.nodes for y in st.out[x])]


def valid_whom(st, action, who):
    net = [st.c] + sorted(st.L1(), key=str)
    if who == "NEW":
        return [st.c]
    if action == "FOLLOW":
        out = [y for y in net if y != who and not st.follows(who, y)]
        return out + (["NEW"] if who == st.c else [])
    return [y for y in net if y in st.out[who]]


def pair_feat(st, actor, cand):
    return [float(st.follows(cand, actor)), lg(st.K(actor, cand)),
            float((actor, cand) in st.cut or (cand, actor) in st.cut)]
