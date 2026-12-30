"""
Slides for Shashank-ish, first-degree version, v2 (after the meeting of 2026-12-23).
Every sentence, choice set and graph on the case slides is computed by fd_lang2 /
fd_oracle2 from a small toy log; nothing is typed by hand.
Output: fd_deck2.tex
"""
import math
import sys

import pandas as pd

sys.path.insert(0, "/home/claude/fd")
import fd_lang as L1
import fd_lang2 as L
import fd_oracle2 as FO
import render_fd_deck as R1          # toy platform, graph drawing, styles
from render_fd_deck import ID, NM, SIGNUP, BASE, EV_DAY, df_of, tex, name, panel, STYLE

NUMS = {"short": r"Trade-off on the synthetic platform (300 creators, one year): with a GRAPH every 28 days a full year takes 581 tokens at the median (GRAPH lines are about half; 262 without them). But the text from the latest snapshot is short: the last month, from the day-336 GRAPH, is 132 tokens at the median and 1,170 at the 99th percentile. So: keep the full history and write GRAPH rarely, or cut the history at a snapshot."}


def local_ids(text):
    ids = {}
    for t in L.tokens(text):
        pass
    for s in text:
        seq = []
        if s.kind == "SIGNUP":
            seq = [s.src]
        elif s.kind in ("STATUS", "GRAPH"):
            seq = [u for u, _, _ in s.nodes] + ([x for a, b, _ in s.edges for x in (a, b)] if s.kind == "GRAPH" else [])
        elif s.kind == "FOLLOW":
            seq = [s.src, s.dst] + [u for u, _, _ in s.nodes] + [x for a, b, _ in s.edges for x in (a, b)]
        else:
            seq = [s.src, s.dst] + list(s.nodes) + [x for a, b in s.edges for x in (a, b)]
        for u in seq:
            ids.setdefault(u, f"U{len(ids)}")
    return ids


def last_tokens(text):
    return " ".join(L.tokens(text)[len(L.tokens(text[:-1])):])


def global_edges(log, seq):
    fo = set()
    for s in range(seq + 1):
        e = (int(log.fan[s]), int(log.con[s]))
        (fo.add if log.fol[s] else fo.discard)(e)
    return fo


def analyse(rows_before, ev):
    lb = L1.Log(df_of(rows_before)); la = L1.Log(df_of(rows_before + [ev]))
    T = SIGNUP + pd.Timedelta(days=ev[2], hours=13)
    tb, _ = L.replay(lb, ID["A"], SIGNUP, SIGNUP + pd.Timedelta(days=ev[2], hours=11))
    ta, evs = L.replay(la, ID["A"], SIGNUP, T)
    # drop a closing STATUS/GRAPH the horizon may add; keep the ones written before the event
    pre = [s for s in tb]
    written = any(s.kind in ("FOLLOW", "UNFOLLOW") and s.day == ev[2] for s in ta)
    nb, eb = L.true_network(lb, ID["A"], lb.n - 1)
    na, ea = L.true_network(la, ID["A"], la.n - 1)
    res = dict(written=written, nb=nb, eb=eb, na=na, ea=ea, gb=global_edges(lb, lb.n - 1),
               ga=global_edges(la, la.n - 1), ids=local_ids(ta))
    if not written:
        return res
    i = max(k for k, s in enumerate(ta) if s.kind in ("FOLLOW", "UNFOLLOW"))
    s = ta[i]
    prefix = ta[:i]
    st = L.decode(prefix)
    action = s.kind
    who = FO.valid_who(st, action)
    src = s.src if s.src in st.nodes else "NEW"
    whom = FO.valid_whom(st, action, src)
    dst = s.dst if s.dst in st.nodes else "NEW"
    pf = {v: FO.pair_feat(st, s.src, v) for v in whom if v != "NEW"}
    last_evt = max([x.day for x in prefix if x.kind in ("FOLLOW", "UNFOLLOW", "SIGNUP")])
    res.update(sentence=s, text=ta[:i + 1], prefix=prefix, case=FO.case_of(s, st), who=who, whom=whom,
               src=src, dst=dst, pf=pf, gap=s.day - last_evt, last_evt=last_evt, rule=evs[-1].rule)
    return res


def ufmt(users, true, ids, extra=None):
    out = []
    for u in users:
        s = r"\texttt{NEW}" if u == "NEW" else f"{name(u)}\\,{{\\tiny({ids.get(u, '?')})}}"
        if extra and u != "NEW":
            s += extra(u)
        out.append(r"\textbf{\underline{" + s + "}}" if u == true else s)
    return ", ".join(out)


def right(a):
    if not a["written"]:
        return (r"\textbf{Sentence written:} none. One end (the follower) is outside A's network,"
                r" so A's text says nothing; Y's follower count changes only for Y. The tie is \emph{remembered}:"
                r" if Y enters later, it appears in that sentence's \texttt{[+EDGES]} with its true date. The only trace now"
                r" is C's follower count in the next \texttt{STATUS} line.\par\medskip"
                r"\textbf{Oracle:} nothing to predict for this event.")
    s, ids = a["sentence"], a["ids"]
    last = a["prefix"][-1]
    sees = (f"the text up to day {last.day}" + (f" (last line: the {last.kind} of day {last.day})" if last.kind in ("STATUS", "GRAPH") else "")
            + f", {len(a['prefix'])} sentences")
    act = ", ".join(r"\textbf{\underline{" + k + "}}" if k == s.kind else k for k in ("FOLLOW", "UNFOLLOW"))
    if len(a["who"]) == 1:
        who = "only " + ufmt(a["who"], None, ids)
    else:
        who = f"1 of {len(a['who'])}: " + ufmt(a["who"], a["src"], ids)
    if len(a["whom"]) == 1:
        whom = "only " + ufmt(a["whom"], None, ids)
    else:
        rk = lambda v: r"{\tiny[R%d K%d]}" % (int(a["pf"][v][0]), round(math.expm1(a["pf"][v][1])))
        whom = f"1 of {len(a['whom'])}: " + ufmt(a["whom"], a["dst"], ids, rk)
    if s.kind == "FOLLOW":
        ch = []
        if s.nodes:
            u, i, o = s.nodes[0]
            ch.append(f"+node {name(u)} as {ids[u]} with ({i} {o})")
        ch.append("+edges " + ", ".join(rf"{name(x)}$\to${name(y)} (day {d})" for x, y, d in s.edges))
        changes = "; ".join(ch)
    else:
        ch = []
        if s.nodes:
            ch.append("$-$node " + ", ".join(f"{name(u)} ({ids[u]})" for u in s.nodes))
        ch.append("$-$edges " + ", ".join(rf"{name(x)}$\to${name(y)}" for x, y in s.edges))
        changes = "; ".join(ch)
    return (r"\textbf{Correct answer} (the sentence written):\par"
            r"{\ttfamily\tiny\raggedright " + tex(s.text(name)) + r"\par}"
            r"{\ttfamily\tiny\raggedright\color{black!55} tokens: " + tex(last_tokens(a["text"])) + r"\par}\medskip"
            r"\textbf{Oracle sees:} " + sees + r".\par\smallskip"
            r"\textbf{Oracle must produce:}\par\scriptsize"
            r"\begin{enumerate}\setlength{\itemsep}{0.1em}"
            r"\item \textbf{When:} " + f"{a['gap']} days after the last follow or unfollow" +
            r"\item \textbf{Action:} " + act +
            r"\item \textbf{Who:} " + who +
            r"\item \textbf{Whom:} " + whom +
            r"\item \textbf{Graph changes:} " + changes +
            r"\end{enumerate}")


def slide(cid, title, ev, formation, rows=BASE):
    a = analyse(rows, ev)
    u, v = ID[ev[0]], ID[ev[1]]
    follow = len(ev) == 3
    show = set(a["nb"]) | set(a["na"]) | {u, v}
    allb = {e for e in a["gb"] if e[0] in show and e[1] in show}
    alla = {e for e in a["ga"] if e[0] in show and e[1] in show}
    new = set(a["na"]) - set(a["nb"]); gone = set(a["nb"]) - set(a["na"])
    revealed = (a["ea"] - a["eb"]) - {(u, v)}
    ids_b = {k: x for k, x in a["ids"].items() if k in a["nb"]}
    before = panel(a["nb"], a["eb"], allb, show, ids_b)
    after = panel(a["na"], a["ea"], alla | ({(u, v)} if not follow else set()), show, a["ids"], new=new, gone=gone,
                  add={(u, v)} if (follow and a["written"]) else set(), removed={(u, v)} if not follow else set(),
                  revealed=revealed)
    act = "follows" if follow else "unfollows"
    tag = "" if cid == "--" else rf"\hfill{{\normalsize\mdseries ({cid})}}"
    return rf"""
\begin{{frame}}{{{title}{tag}}}
  \begin{{columns}}[T]
    \begin{{column}}{{0.6\textwidth}}
      \centering
      \begin{{tabular}}{{@{{}}c@{{\hspace{{0.05cm}}}}c@{{\hspace{{0.05cm}}}}c@{{}}}}
        {{\footnotesize Before (day {ev[2]})}} & & {{\footnotesize After: \textbf{{{ev[0]} {act} {ev[1]}}}}}\\[0.3ex]
        {before} & \raisebox{{2.0cm}}{{$\Rightarrow$}} & {after}
      \end{{tabular}}\par\smallskip
      \raggedright\scriptsize \textbf{{Formation:}} {formation}
    \end{{column}}
    \begin{{column}}{{0.39\textwidth}}
      \small {right(a)}
    \end{{column}}
  \end{{columns}}
\end{{frame}}
"""


def status_and_graph_slides():
    rows = BASE + [("Y", "B", 15), ("Z", "B", 16), ("Y", "C", 17), ("A", "G", 23), ("C", "J", 31)]
    lg = L1.Log(df_of(rows))
    text, _ = L.replay(lg, ID["A"], SIGNUP, SIGNUP + pd.Timedelta(days=31, hours=13))
    seq = [s for s in text if s.day >= 7][:-0 or None]
    lines = "\\\\[0.3em]\n".join(r"\texttt{\tiny " + tex(s.text(name)) + "}" for s in text if s.day >= 7)
    g = [s for s in text if s.kind == "GRAPH"][0]
    gi = text.index(g)
    toks = " ".join(L.tokens(text[gi:gi + 1]))
    return rf"""
\begin{{frame}}{{Status and graph lines on the toy platform (days 7--31)}}
  \small
  Between events, first-degree users gain followers through ties A cannot see (Y and Z, outside, follow B on days 15--16; Y follows C on day 17). A follows G on day 23; C follows J on day 31.\par\medskip
  {lines}\par\medskip
  \begin{{itemize}}\setlength{{\itemsep}}{{0.3em}}
    \item \texttt{{STATUS}} (every 7 days): only first-degree users whose (followers, followings) changed since last written, values at the start of that day. A quiet spell gives one line, not one per week.
    \item \texttt{{GRAPH}} (every 28 days, here day 28): every node with its counts, in the order they entered, and every edge with its date: edges from A first, then among first-degree users.
    \item Neither is predicted: both are context.
  \end{{itemize}}
\end{{frame}}

\begin{{frame}}{{Why a periodic GRAPH sentence (Danny's ``key frame'')}}
  \small
  \begin{{itemize}}\setlength{{\itemsep}}{{0.5em}}
    \item \textbf{{Parity check.}} The model rebuilds the graph from the deltas; every 28 days it is shown the full graph and can test itself. In training, the loss is on prediction, not on rebuilding structure.
    \item \textbf{{Anchor.}} Like a video stream that sends only changes and, from time to time, a whole frame: the model can rely on the latest \texttt{{GRAPH}} instead of the whole history.
    \item \textbf{{Start anywhere.}} A text can begin at any \texttt{{GRAPH}} sentence (say day 224 after sign-up): the snapshot gives the exact network, and users are renumbered from U0 in the order they entered. Decoding from any snapshot gives exactly the true network (checked, below).
    \item \textbf{{Shorter texts.}} {NUMS.get('short', '')}
  \end{{itemize}}\medskip
  {{\scriptsize Token form of the day-28 line above: \texttt{{\tiny {tex(toks)}}}}}
\end{{frame}}
"""


HEAD = r"""%% Shashank-ish, first-degree version, v2 (render_fd_deck2.py)
\documentclass[10pt,aspectratio=169]{beamer}
\usepackage[T1]{fontenc}
\usepackage{amsmath,amssymb}
\usepackage{txfonts}
\usepackage{tikz,booktabs,array,graphicx}
\usetikzlibrary{arrows.meta}
\usefonttheme{serif}
\setbeamertemplate{navigation symbols}{}
\setbeamercolor{normal text}{fg=black,bg=white}
\setbeamercolor{frametitle}{fg=black,bg=white}
\setbeamercolor{structure}{fg=black}
\setbeamerfont{frametitle}{size=\large,series=\bfseries}
\setbeamertemplate{itemize item}{\textbullet}
\setbeamertemplate{footline}{\hfill{\scriptsize\insertframenumber\,/\,\inserttotalframenumber}\hspace{0.6cm}\vspace{0.3cm}}
""" + STYLE + r"""
\begin{document}
"""

TITLE = r"""
\begin{frame}
  \vfill
  {\Large\bfseries Shashank-ish, first-degree version}\par\medskip
  {\normalsize The creator, the users tied to the creator, and the ties among them}\par
  \vfill
\end{frame}
"""

DECISION = r"""
\begin{frame}{The decision: implement up to the first degree}
  \small
  \begin{itemize}\setlength{\itemsep}{0.45em}
    \item \textbf{Network} = creator A (level 0) + every user who follows A or whom A follows (level 1) + all ties among them. Everyone else is outside.
    \item \textbf{Only follows count}, in both directions. Other interactions with A (plays, likes, comments, messages) do not make a user first degree. Users who follow A are kept: they are needed for the baseline.
    \item \textbf{The language stays general.} The grammar is defined for any depth; we \emph{implement} depth 1 for a computational reason, not a conceptual one, and say so in the appendix.
    \item \textbf{What the first degree buys:} a follow brings in at most one user; an unfollow removes at most one.
    \item \textbf{Closure is still visible, after the fact:} when creator A follows user E, E's older ties to A's users are revealed with their dates. The nearby-influencer policy shows up as a user who already follows A's contacts entering A's first degree; with the statuses we can also ask whether creators close triangles with high- or low-status users.
    \item \textbf{Second degree} comes back only as an ablation (first vs first + second), possibly restricted to active users.
  \end{itemize}
\end{frame}
"""

CHANGES = r"""
\begin{frame}{What changed in the language}
  \scriptsize
  \renewcommand{\arraystretch}{1.2}
  \begin{tabular}{@{}p{0.36\textwidth}p{0.58\textwidth}@{}}
    \toprule
    \textbf{Change} & \textbf{Why} \\ \midrule
    Levels 0 and 1 only & Text length \\
    Status = (followers, followings); \texttt{unf} dropped & Unfollows made are not visible on SoundCloud, so they cannot support a recommendation \\
    Status measured just before the event ($t-1$) & The oracle must not see the event's own effect \\
    \textbf{New:} one action word, \texttt{FOLLOW} or \texttt{UNFOLLOW}, + source and target & No code per structure (the old \texttt{EGO\_FOLLOWS}, \dots, and F1--F15). Who is the creator and who is new is read from the ids; this generalises to any depth \\
    \textbf{New:} each event lists its graph changes: \texttt{[+NODES]} \texttt{[+EDGES]} or \texttt{[-NODES]} \texttt{[-EDGES]} & The model is told how the graph changes instead of having to learn the structural consequences; training is about prediction \\
    Creator's id written; empty node blocks kept & Consistency check; ``nobody entered / left'' is information \\
    \texttt{STATUS} line every 7 days & Weekly, roughly how often users log in; refreshes first-degree users whose counts changed through ties outside \\
    \textbf{New:} \texttt{GRAPH} line every 28 days & Full network: parity check, anchor, and a text can start on any snapshot day \\
    Users numbered per text (U0 = A, U1, \dots) by first appearance & Texts independent; the numbering itself tells the order of entry; a returning user keeps its number \\
    \bottomrule
  \end{tabular}
\end{frame}
"""

GRAMMAR = r"""
\begin{frame}{Grammar handbook (appendix draft)}
  \scriptsize
  \textbf{Event:}\quad \texttt{[EVT] FOLLOW day=d SRC (in out) DST (in out) [+NODES] \dots{} [/+NODES] [+EDGES] \dots{} [/+EDGES] [/EVT]}\\
  \phantom{\textbf{Event:}}\quad \texttt{[EVT] UNFOLLOW day=d SRC (in out) DST (in out) [-NODES] \dots{} [/-NODES] [-EDGES] \dots{} [/-EDGES] [/EVT]}\par\smallskip
  \begin{enumerate}\setlength{\itemsep}{0.12em}
    \item Every sentence opens with \texttt{[EVT]} and closes with \texttt{[/EVT]}; a text is the creator's sentences in time order.
    \item The first sentence is \texttt{SIGNUP day=0 A (0 0)}. Days count from the creator's sign-up; tie dates can be negative.
    \item The second word is one of \texttt{FOLLOW}, \texttt{UNFOLLOW}, \texttt{STATUS}, \texttt{GRAPH}. Nothing else names the structure.
    \item Word order is fixed: action, day, source with (followers followings), target with (followers followings). The creator's id is always written.
    \item (followers followings) are counts on the whole platform just before the event. Changes among second-degree users reach the text only through these counts.
    \item \texttt{FOLLOW}: \texttt{[+NODES]} lists who enters, with counts (at most one user; written even when empty); \texttt{[+EDGES]} lists the new tie and every older tie between the newcomer and the network, as (follower followed day-made).
    \item \texttt{UNFOLLOW}: \texttt{[-NODES]} lists who leaves (at most one; written even when empty); \texttt{[-EDGES]} lists the cut tie and every tie of the leaver, as (follower followed).
    \item \texttt{STATUS day=d [UPD] (user followers followings) \dots{} [/UPD]}: every 7 days, the first-degree users whose counts changed since last written, values at the start of day d.
    \item \texttt{GRAPH day=d [NODES] (user followers followings) \dots{} [/NODES] [EDGES] (follower followed day-made) \dots{} [/EDGES]}: every 28 days, the whole network; users in order of entry, edges from the creator first.
    \item After a quiet spell, one \texttt{GRAPH} (latest 28-day mark passed, if any) and one \texttt{STATUS} (latest 7-day mark, if later) are written before the next event.
    \item A tie between two users not both in the network is never written; it is remembered and revealed by rule 6.
    \item In tokens, users are \texttt{U0} (creator), \texttt{U1}, \dots{} by first appearance in that text; a returning user keeps its number; counts and day gaps are log$_2$ buckets. A text may start with a \texttt{GRAPH} sentence instead of \texttt{SIGNUP}.
  \end{enumerate}
\end{frame}
"""

LEGEND = r"""
\begin{frame}{Legend and how to read the case slides}
  \begin{columns}[T]
  \begin{column}{0.45\textwidth}
  \centering
  \begin{tikzpicture}[scale=0.9]
    \node[me] at (0,3.0) {A}; \node[anchor=west,font=\scriptsize] at (0.5,3.0) {the creator (U0)};
    \node[fc] at (0,2.3) {B}; \node[anchor=west,font=\scriptsize] at (0.5,2.3) {first degree; tiny label = its number in the text};
    \node[oc] at (0,1.6) {X}; \node[anchor=west,font=\scriptsize] at (0.5,1.6) {outside, not in A's text};
    \node[fc,newn] at (0,0.9) {}; \node[anchor=west,font=\scriptsize] at (0.5,0.9) {user who just entered};
    \node[gonen] at (0,0.2) {}; \node[anchor=west,font=\scriptsize] at (0.5,0.2) {user who just left};
    \draw[olde] (-0.3,-0.6) -- (0.4,-0.6); \node[anchor=west,font=\scriptsize] at (0.5,-0.6) {follow already in the text};
    \draw[newe] (-0.3,-1.2) -- (0.4,-1.2); \node[anchor=west,font=\scriptsize] at (0.5,-1.2) {follow added or revealed};
    \draw[reme] (-0.3,-1.8) -- (0.4,-1.8); \node[anchor=west,font=\scriptsize] at (0.5,-1.8) {follow removed};
    \draw[hide] (-0.3,-2.4) -- (0.4,-2.4); \node[anchor=west,font=\scriptsize] at (0.5,-2.4) {follow A's text does not contain};
  \end{tikzpicture}
  \end{column}
  \begin{column}{0.53\textwidth}
  \small
  \begin{itemize}\setlength{\itemsep}{0.35em}
    \item Arrows point from follower to followed; two curved arrows = mutual.
    \item \textbf{Correct answer:} the sentence written for the event (with letters, then as tokens with per-text numbers).
    \item \textbf{Oracle sees} only the text before it, including any \texttt{STATUS} or \texttt{GRAPH} line written since the last event.
    \item \textbf{Oracle must produce:} when; the action; who and whom among the users who can (true one underlined); the graph changes.
    \item A newcomer is \texttt{NEW} + its (followers, followings), never a name; it then gets the next free number.
    \item R = the candidate already follows the actor; K = users in the network tied to both.
    \item The labels F1--F5, U1--U3 in the corner only name the situation for us; they are not in the language.
  \end{itemize}
  \end{column}
  \end{columns}
\end{frame}
"""

BASEDESC = R1.BASEDESC

CASES = [
    ("F1", "A follows a first-degree user", ("A", "G", EV_DAY), "reciprocity (G already follows A, R = 1)."),
    ("F2", "A follows an outside user: closure after the fact", ("A", "E", EV_DAY),
     "closure: E already follows C, which A follows (K = 1). E's tie E$\\to$C (day 9) is revealed with its date; D$\\to$E stays outside."),
    ("F3", "A first-degree user follows A", ("C", "A", EV_DAY), "reciprocity (A already follows C) and closure through B (K = 1)."),
    ("F4", "An outside user follows A", ("X", "A", EV_DAY), "closure: X already follows B; X$\\to$B (day 10) is revealed."),
    ("F5", "Two first-degree users", ("B", "G", EV_DAY), "closure through A (both tied to A, K = 1)."),
    ("U1", "A unfollows a user who still follows A", ("A", "B", EV_DAY, "unfollow"),
     "reciprocity lost (B follows A, R = 1; C is tied to both, K = 1); B stays."),
    ("U1", "A unfollows a user who does not follow A", ("A", "H", EV_DAY, "unfollow"),
     "decay (no follow-back, no common contact); H leaves the network."),
    ("U2", "A first-degree user unfollows A, A still follows them", ("B", "A", EV_DAY, "unfollow"),
     "reciprocity lost (A follows B, R = 1; K = 1 through C); B stays."),
    ("U2", "A first-degree user unfollows A and leaves", ("G", "A", EV_DAY, "unfollow"),
     "decay (no follow-back, no common contact); G leaves the network with its edges."),
    ("U3", "Between two first-degree users", ("C", "B", EV_DAY, "unfollow"), "triadic opening (both tied to A, K = 1)."),
    ("--", "Not written: an outside user follows a first-degree user", ("Y", "C", EV_DAY), "the tie is remembered for when Y enters."),
]

NEXT = r"""
\begin{frame}{Next}
  \small
  \begin{enumerate}\setlength{\itemsep}{0.5em}
    \item Optional flag per id (0 = already in the network, 1 = new): redundant with \texttt{[+NODES]}; test with and without.
    \item Check context length on the real log: tokens per creator-year with the full history vs starting at the latest \texttt{GRAPH}; compare with current training limits.
    \item Recompute the data requirements on the real log (cases now F1--F5, U1--U3; unfollows pooled).
    \item Content actions next (uploads, playlist adds, reposts), not the second degree.
    \item Evaluation: predicted text $\to$ graph; graph-similarity measures; how much a right event on the wrong day costs.
    \item Appendix: the grammar for any depth; first degree as a computational choice.
  \end{enumerate}
\end{frame}
"""

if __name__ == "__main__":
    body = [HEAD, TITLE, DECISION, CHANGES, GRAMMAR, LEGEND, BASEDESC]
    for c in CASES:
        body.append(slide(*c))
    body += [status_and_graph_slides(), NEXT, r"\end{document}"]
    open("/home/claude/fd/fd_deck2.tex", "w").write("".join(body))
    print("written", len(CASES), "case slides")
