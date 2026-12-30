"""Checks that the language is exact: fast replay = slow reference, decoding = truth,
every GRAPH line = the decoded state, and restarting from any GRAPH line = truth."""
import random
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from shashankish import corpus as C, language as L, log as LG  # noqa: E402


def random_log(rng, tmp):
    n_users, n_ev = rng.randint(4, 9), rng.randint(5, 80)
    state, rows, t = set(), [], pd.Timestamp("2020-01-01")
    for _ in range(n_ev):
        t += pd.Timedelta(hours=rng.randint(1, 200))
        u, v = rng.sample(range(n_users), 2)
        act = "unfollow" if (u, v) in state else "follow"
        (state.discard if act == "unfollow" else state.add)((u, v))
        rows.append((u, v, t.strftime("%d-%m-%Y %H:%M"), act))
    p = tmp / "log.csv"
    pd.DataFrame(rows, columns=["fan_id", "contact_id", "created_at", "action"]).to_csv(p, index=False)
    return LG.Log(LG.load_log(p)), t


def test_replay_matches_reference_and_truth(tmp_path):
    rng = random.Random(7)
    for _ in range(200):
        log, t = random_log(rng, tmp_path)
        signup = pd.Timestamp("2020-01-01") + pd.Timedelta(days=rng.randint(0, 40))
        T = t + pd.Timedelta(days=rng.randint(0, 60))
        text, _ = L.replay(log, 0, signup, T)
        assert [s.key() for s in text] == [s.key() for s in L.reference(log, 0, signup, T)]
        nodes, edges = L.true_network(log, 0, log.last_seq(T))
        st = L.decode(text)
        assert st.nodes == nodes and set(st.edges) == edges
        for i, s in enumerate(text):
            if s.kind == "GRAPH":
                pre = L.decode(text[:i])
                assert pre.nodes == {u for u, _, _ in s.nodes}
                assert set(pre.edges) == {(a, b) for a, b, _ in s.edges}
                st2 = L.decode(text[i:])
                assert st2.nodes == nodes and set(st2.edges) == edges


def test_written_lines_parse_and_roundtrip(tmp_path):
    rng = random.Random(3)
    for _ in range(50):
        log, t = random_log(rng, tmp_path)
        text, _ = L.replay(log, 0, pd.Timestamp("2020-01-01"), t)
        lines, _ = C.write_text(text)
        for ln in lines:
            assert C.detokenize(C.tokenize(ln)) == ln
            if ln.startswith(("[EVT] FOLLOW", "[EVT] UNFOLLOW")):
                assert C.parse(ln) is not None
        # the true next sentence always scores perfectly
        for i, ln in enumerate(lines):
            if i > 1 and ln.startswith(("[EVT] FOLLOW", "[EVT] UNFOLLOW")):
                s = C.score(ln, ln, lines[:i])
                assert s["exact"] == 1 and s["valid"] == 1 and s["changes"] == 1, (ln, s)
