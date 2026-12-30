"""
Slides for the first-degree version of Shashankish (meeting with Andreas).
Every sentence, choice set and graph on the case slides is computed by fd_lang /
fd_oracle from a small toy log; nothing is typed by hand.
Output: fd_deck.tex
"""
import math
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "/home/claude/fd")
import fd_lang as L
import fd_oracle as FO

NAMES = "ABCDEGHJXYZ"
ID = {n: i + 1 for i, n in enumerate(NAMES)}           # letters -> ints for the encoder
NM = {v: k for k, v in ID.items()}
SIGNUP = pd.Timestamp("2024-01-01")

# --- the toy platform ----------------------------------------------------------
BASE = [("B", "A", 1), ("A", "B", 2), ("A", "C", 3), ("C", "B", 4), ("G", "A", 5), ("A", "H", 6),
        ("J", "A", 7), ("D", "E", 8), ("E", "C", 9), ("X", "B", 10)]
EV_DAY = 14

ANGLE = {"B": 90, "C": 40, "G": 205, "H": 315, "J": 150, "E": 357, "X": 118, "D": 340, "Y": 255}
R1, RO = 2.0, 3.7


def df_of(rows):
    """rows: (src, dst, day[, 'unfollow'])"""
    out = []
    for r in rows:
        act = r[3] if len(r) > 3 else "follow"
        out.append((ID[r[0]], ID[r[1]], SIGNUP + pd.Timedelta(days=r[2], hours=12), act))
    d = pd.DataFrame(out, columns=["fan_id", "contact_id", "t", "action"])
    return d.sort_values("t", kind="stable").reset_index(drop=True)


def tex(s):
    return (str(s).replace("\\", r"\textbackslash{}").replace("_", r"\_").replace("&", r"\&")
            .replace("#", r"\#").replace("%", r"\%").replace("[", "{[}").replace("]", "{]}"))


def name(u):
    return NM.get(u, str(u))


def sent_letters(s):
    """A sentence with letters for users (for reading)."""
    if s.kind == "STATUS":
        return (f"[EVT] STATUS day={s.day} [UPD] " + " ".join(f"({name(u)} {i} {o})" for u, i, o in s.upd)
                + " [/UPD] [/EVT]")
    t = (f"[EVT] {s.kind} day={s.day} {name(s.src)} ({s.src_st[0]} {s.src_st[1]}) "
         f"{name(s.dst)} ({s.dst_st[0]} {s.dst_st[1]})")
    if s.kind == "SIGNUP":
        return t + " [/EVT]"
    t += " [NEW] " + "".join(f"({name(u)} {i} {o}) " for u, i, o in s.new) + "[/NEW]"
    if s.ties:
        t += " [TIES] " + " ".join(f"({name(a)} {name(b)} {d})" for a, b, d in s.ties) + " [/TIES]"
    if s.gone:
        t += " [GONE] " + " ".join(name(u) for u in s.gone) + " [/GONE]"
    return t + " [/EVT]"


def local_ids(text):
    ids = {}
    for s in text:
        for u in ([s.src, s.dst] if s.kind != "STATUS" else []) + [x[0] for x in s.new] + \
                 [x for a, b, _ in s.ties for x in (a, b)] + [x[0] for x in s.upd]:
            if u is not None and u not in ids:
                ids[u] = f"U{len(ids)}"
    return ids


def last_tokens(text):
    """Tokens of the last sentence, with per-text user numbers."""
    all_t = L.tokens(text)
    head = L.tokens(text[:-1])
    return " ".join(all_t[len(head):])


# --- graph --------------------------------------------------------------------
def pos(u, inside):
    if NM[u] == "A":
        return 0.0, 0.0
    a = math.radians(ANGLE[NM[u]])
    r = R1 if inside else RO
    return r * math.cos(a), r * math.sin(a)


def global_edges(log, seq):
    fo = set()
    for s in range(seq + 1):
        e = (int(log.fan[s]), int(log.con[s]))
        (fo.add if log.fol[s] else fo.discard)(e)
    return fo


def panel(nodes, vis_edges, all_edges, show, ids, new=(), gone=(), add=(), removed=(), revealed=()):
    out = [r"\begin{tikzpicture}[scale=0.5]",
           rf"\draw[black!18,dashed] (0,0) circle ({R1});",
           rf"\draw[black!10] (0,0) circle ({RO});",
           rf"\node[font=\tiny,text=black!45,fill=white,inner sep=0.5pt] at (-{R1},0) {{1st}};",
           rf"\node[font=\tiny,text=black!40,fill=white,inner sep=0.5pt,rotate=90] at (-{RO},0) {{outside}};"]
    P = {}
    c = ID["A"]
    for u in sorted(show):
        inside = (u in nodes) or (u in gone)
        x, y = pos(u, inside); P[u] = (x, y)
        if u in gone:
            style = "gonen"
        elif u == c:
            style = "me"
        elif u in nodes:
            style = "fc" + (",newn" if u in new else "")
        else:
            style = "oc"
        out.append(rf"\node[{style}] (n{u}) at ({x:.2f},{y:.2f}) {{{name(u)}}};")
        if u in ids and (u in nodes or u in gone):
            lab = ids[u]
            col = "newc" if u in new else "black!55"
            dy = -0.55 if y <= 0.01 else 0.55
            out.append(rf"\node[font=\tiny,text={col}] at ({x:.2f},{y + dy:.2f}) {{{lab}}};")
    edges = []
    for (u, v) in sorted(set(all_edges) | set(removed)):
        if u not in P or v not in P:
            continue
        if (u, v) in removed:
            st = "reme"
        elif (u, v) in add or (u, v) in revealed:
            st = "newe"
        elif (u, v) in vis_edges:
            st = "olde"
        else:
            st = "hide"
        edges.append((u, v, st))
    pairs = {(u, v) for u, v, _ in edges}

    def blocked(u, v):
        (x1, y1), (x2, y2) = P[u], P[v]
        dx, dy = x2 - x1, y2 - y1
        l2 = dx * dx + dy * dy or 1e-9
        for w, (x, y) in P.items():
            if w in (u, v):
                continue
            t = max(0, min(1, ((x - x1) * dx + (y - y1) * dy) / l2))
            if math.hypot(x1 + t * dx - x, y1 + t * dy - y) < 0.7:
                return True
        return False
    for u, v, st in edges:
        bend = "[bend left=22]" if (v, u) in pairs else ("[bend left=35]" if blocked(u, v) else "")
        out.append(rf"\draw[{st}] (n{u}) to{bend} (n{v});")
    out.append(r"\end{tikzpicture}")
    return "\n".join(out)


# --- one case -----------------------------------------------------------------
def analyse(rows_before, ev):
    lb = L.Log(df_of(rows_before)); la = L.Log(df_of(rows_before + [ev]))
    T = SIGNUP + pd.Timedelta(days=ev[2], hours=13)
    Tb = SIGNUP + pd.Timedelta(days=ev[2], hours=11)
    tb, _ = L.replay(lb, ID["A"], SIGNUP, Tb, status_every=10**6)
    ta, evs = L.replay(la, ID["A"], SIGNUP, T, status_every=10**6)
    written = len(ta) > len(tb)
    nb, eb = L.true_network(lb, ID["A"], lb.n - 1)
    na, ea = L.true_network(la, ID["A"], la.n - 1)
    gb = global_edges(lb, lb.n - 1); ga = global_edges(la, la.n - 1)
    res = dict(written=written, nb=nb, eb=eb, na=na, ea=ea, gb=gb, ga=ga, ids=local_ids(ta))
    if not written:
        return res
    s = ta[-1]
    st = L.decode(tb)
    case = FO.case_of(s, st)
    feas = sorted(FO.feasible(st), key=FO.CASES.index)
    sc = FO.valid_src(st, case)
    src = s.src if s.src in st.seen else "NEW"
    dc = FO.valid_dst(st, case, s.src if src != "NEW" else None)
    pf = {v: FO.pair_feat(st, s.src, v) for v in dc if v != "NEW"}
    last = max([x.day for x in tb], default=0)
    res.update(sentence=s, text=ta, prefix_len=len(tb) - 1, case=case, feas=feas, sc=sc, dc=dc, pf=pf,
               gap=s.day - last, last_day=last, src=src, dst=s.dst if s.dst in st.seen else "NEW",
               ev=[e for e in evs if e.visible][-1])
    return res


def users_fmt(users, true, ids, extra=None):
    out = []
    for u in users:
        s = "NEW" if u == "NEW" else f"{name(u)}\\,{{\\tiny({ids.get(u, '?')})}}"
        if extra and u != "NEW":
            s += extra(u)
        out.append(r"\textbf{\underline{" + s + "}}" if u == true else s)
    return ", ".join(out) if out else "--"


def right(a):
    if not a["written"]:
        return (r"\textbf{Sentence written:} none. One end (the follower) is outside A's network,"
                r" so A's text says nothing. The tie is \emph{remembered}: if the outside user enters later,"
                r" it is written in that sentence's \texttt{[TIES]} block with its true date.\par\medskip"
                r"\textbf{Oracle:} nothing to predict for this event.")
    s, ids = a["sentence"], a["ids"]
    feas = ", ".join(r"\textbf{\underline{" + c + "}}" if c == a["case"] else c for c in a["feas"])
    if len(a["sc"]) == 1:
        who = ("a newcomer: \\texttt{NEW} + its (followers, followings)" if a["sc"] == ["NEW"]
               else "fixed: " + users_fmt(a["sc"], None, ids))
    else:
        who = f"choose 1 of {len(a['sc'])}: " + users_fmt(a["sc"], a["src"], ids)
    if len(a["dc"]) == 1:
        whom = ("a newcomer: \\texttt{NEW} + its (followers, followings)" if a["dc"] == ["NEW"]
                else "fixed: " + users_fmt(a["dc"], None, ids))
    else:
        rk = lambda v: r"{\tiny[R%d K%d]}" % (int(a["pf"][v][0]), round(math.expm1(a["pf"][v][1])))
        whom = f"choose 1 of {len(a['dc'])}: " + users_fmt(a["dc"], s.dst, ids, rk)
    comes = []
    if s.new:
        u, i, o = s.new[0]
        comes.append(f"enters: {name(u)} as new user {ids[u]}, profile ({i} {o})")
    if s.ties:
        comes.append("older ties revealed: " + ", ".join(rf"{name(x)}$\to${name(y)} (day {d})" for x, y, d in s.ties))
    if s.gone:
        comes.append("leaves: " + ", ".join(f"{name(u)} ({ids[u]})" for u in s.gone))
    return (r"\textbf{Correct answer} (the sentence written):\par"
            r"{\ttfamily\tiny\raggedright " + tex(sent_letters(s)) + r"\par}"
            r"{\ttfamily\tiny\raggedright\color{black!55} tokens: " + tex(last_tokens(a["text"])) + r"\par}\medskip"
            r"\textbf{Oracle sees:} the text up to day " + str(a["last_day"]) + f" ({a['prefix_len']} sentences)."
            r"\par\smallskip\textbf{Oracle must produce:}\par\scriptsize"
            r"\begin{enumerate}\setlength{\itemsep}{0.1em}"
            r"\item \textbf{When:} " + f"{a['gap']} days after the last event" +
            r"\item \textbf{Case}, among those possible now: " + feas +
            r"\item \textbf{Who:} " + who +
            r"\item \textbf{Whom:} " + whom +
            r"\item \textbf{What comes with it:} " + ("; ".join(comes) if comes else "nothing else changes") +
            r"\end{enumerate}")


def slide(cid, title, ev, formation, rows=BASE):
    a = analyse(rows, ev)
    u, v = ID[ev[0]], ID[ev[1]]
    follow = len(ev) == 3
    show = set(a["nb"]) | set(a["na"]) | {u, v}
    vis_b = a["eb"]; vis_a = a["ea"]
    allb = {e for e in a["gb"] if e[0] in show and e[1] in show}
    alla = {e for e in a["ga"] if e[0] in show and e[1] in show}
    new = set(a["na"]) - set(a["nb"]); gone = set(a["nb"]) - set(a["na"])
    revealed = (vis_a - vis_b) - {(u, v)}
    ids_b = {k: x for k, x in a["ids"].items() if k in a["nb"]}
    before = panel(a["nb"], vis_b, allb, show, ids_b)
    after = panel(a["na"], vis_a, alla | ({(u, v)} if not follow else set()), show, a["ids"], new=new, gone=gone,
                  add={(u, v)} if (follow and a["written"]) else set(), removed={(u, v)} if not follow else set(), revealed=revealed)
    act = "follows" if follow else "unfollows"
    return rf"""
\begin{{frame}}{{{cid}\quad {title}}}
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


# --- status slide -------------------------------------------------------------
def status_slide():
    rows = BASE + [("Y", "B", 15), ("Z", "B", 16), ("Y", "C", 17), ("A", "G", 23)]
    lg = L.Log(df_of(rows))
    text, _ = L.replay(lg, ID["A"], SIGNUP, SIGNUP + pd.Timedelta(days=23, hours=13), status_every=7)
    lines = [tex(sent_letters(s)) for s in text]
    tail = text[-3:]
    shown = "\\\\\n".join(r"\texttt{\tiny " + tex(sent_letters(s)) + "}" for s in tail)
    return rf"""
\begin{{frame}}{{Status update: refreshing first-degree users}}
  \small
  \begin{{itemize}}\setlength{{\itemsep}}{{0.4em}}
    \item Between events, first-degree users gain and lose followers through ties A cannot see (Y and Z, outside, follow B on days 15--16; Y follows C on day 17).
    \item Every 7 days the text writes one \texttt{{STATUS}} line listing \emph{{only}} the first-degree users whose (followers, followings) changed since last written, with their values at the start of that day. Nothing to predict: it is context.
    \item The last three sentences of A's text: the event on day 7, then (no event until day 23) one status line for the latest 7-day mark, day 21, with B and C, then A follows G. A quiet spell gives one status line, not one per week:
  \end{{itemize}}
  \vspace{{0.3em}}
  \begin{{minipage}}{{0.95\textwidth}}\raggedright {shown}\end{{minipage}}
  \vspace{{0.6em}}
  \begin{{itemize}}
    \item On the synthetic platform: weekly lines add $\approx$\,55\% tokens (median 262 vs 180 per creator-year) and cut stale profiles at events from 62\% to 15\%. Daily: 3\% stale for a few \% more tokens (Figure c, last slide but one).
  \end{{itemize}}
\end{{frame}}
"""


STYLE = r"""
\definecolor{newc}{HTML}{1F5FA8}
\definecolor{remc}{HTML}{C0392B}
\tikzset{
  base/.style={circle,draw=black,thick,minimum size=0.42cm,inner sep=0pt,font=\scriptsize},
  me/.style={base,fill=black,text=white},
  fc/.style={base,fill=black!22},
  oc/.style={base,draw=black!35,text=black!45,dashed},
  newn/.style={draw=newc,line width=1.6pt},
  gonen/.style={base,draw=remc!70,dotted,thick,text=remc!70},
  arr/.style={-{Stealth[length=2.4mm,width=1.9mm]},shorten >=0.6pt,shorten <=0.6pt},
  olde/.style={arr,black!60,line width=0.8pt},
  newe/.style={arr,newc,line width=1.6pt},
  reme/.style={arr,remc,line width=1.2pt,dash pattern=on 2.5pt off 1.5pt},
  hide/.style={arr,black!25,line width=0.6pt,dotted}}
"""

HEAD = r"""%% Shashankish, first-degree version (render_fd_deck.py)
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
  {\Large\bfseries Shashankish, first-degree version}\par\medskip
  {\normalsize The creator, the users tied to the creator, and the ties among them}\par\bigskip
  {\small Shawn \quad\textbullet\quad for the meeting with Andreas and Danny, Monday}\par
  \vfill
\end{frame}
"""

DECISION = r"""
\begin{frame}{The decision: implement up to the first degree}
  \small
  \begin{itemize}\setlength{\itemsep}{0.5em}
    \item \textbf{Network} = creator A (level 0) + every user who follows A or whom A follows (level 1) + all ties among them. Everyone else is outside.
    \item \textbf{Why:} with the second degree a text runs to thousands of tokens (median 1,100 per creator-year on the synthetic platform, top 1\% 25,000); first degree: median 262, top 1\% 2,300 \emph{including} weekly status lines. Real creators have more followers, so the gap grows.
    \item \textbf{The language stays general.} The grammar is defined for any depth; we \emph{implement} depth 1 for a computational reason, and say so in the appendix.
    \item \textbf{What the first degree buys:} a follow brings in at most one user; an unfollow removes at most one; revealed ties $\le 2\times$ network size (all checked on 4,780 events).
    \item \textbf{Closure is still visible, after the fact:} when A follows E, E's older ties to A's users are revealed with their dates. ``Targeting a nearby influencer'' = a user who already follows A's contacts entering A's first degree (slide F3).
    \item \textbf{Second degree} comes back only as an ablation (first vs first + second), possibly restricted to active users.
  \end{itemize}
\end{frame}
"""

CHANGES = r"""
\begin{frame}{What changed in the language (from the meeting with Danny)}
  \small
  \renewcommand{\arraystretch}{1.25}
  \begin{tabular}{@{}p{0.33\textwidth}p{0.6\textwidth}@{}}
    \toprule
    \textbf{Change} & \textbf{Why} \\ \midrule
    Levels 0 and 1 only & Text length (previous slide) \\
    Status = (followers, followings); \texttt{unf} dropped & Unfollows made are not visible on SoundCloud, so they cannot support a recommendation \\
    Status measured just before the event ($t-1$) & The oracle must not see the event's own effect \\
    Creator's id kept in ego events & Redundant, kept as a consistency (parity) check \\
    Empty \texttt{[NEW] [/NEW]} kept & ``Nobody entered'' is information \\
    \texttt{STATUS} line every 7 days & Refreshes first-degree users whose degrees changed through ties outside \\
    Users numbered per text (U0 = A, U1, \dots) & Texts are independent; no user can be linked across creators \\
    \bottomrule
  \end{tabular}
\end{frame}
"""

GRAMMAR = r"""
\begin{frame}{Grammar handbook (appendix draft)}
  \scriptsize
  \textbf{Sentence:}\quad \texttt{[EVT] KIND day=d SRC (in out) DST (in out) [NEW] \dots{} [/NEW] [TIES] \dots{} [/TIES] [GONE] \dots{} [/GONE] [/EVT]}\par\smallskip
  \begin{enumerate}\setlength{\itemsep}{0.25em}
    \item Every sentence opens with \texttt{[EVT]} and closes with \texttt{[/EVT]}; a text is the creator's sentences in time order.
    \item The first sentence is \texttt{SIGNUP day=0 A (0 0) A (0 0)}. Days count from the creator's sign-up.
    \item \texttt{KIND} is one of: \texttt{EGO\_FOLLOWS}, \texttt{FOLLOW\_EGO}, \texttt{FOLLOW\_NETWORK}, \texttt{EGO\_UNFOLLOWS}, \texttt{UNFOLLOW\_EGO}, \texttt{UNFOLLOW\_NETWORK}, \texttt{STATUS}.
    \item Word order is fixed: kind, day, who with (followers followings), whom with (followers followings). The creator's id is always written.
    \item (followers followings) are counts on the whole platform just before the event.
    \item \texttt{[NEW]} lists who enters with this event, with their counts (at most one user); it is written even when empty.
    \item \texttt{[TIES]} lists older ties between the newcomer and the network as (follower followed day-made); present only when non-empty.
    \item \texttt{[GONE]} lists who leaves (at most one user); present only when non-empty.
    \item \texttt{STATUS day=d [UPD] (user followers followings) \dots{} [/UPD]}: every 7 days, the first-degree users whose counts changed since last written.
    \item A tie between two users not both in the network is never written; it is remembered and revealed by rule 7.
    \item In tokens, users are \texttt{U0} (creator), \texttt{U1}, \dots{} by first appearance in that text; a returning user keeps its number; counts and day gaps are log$_2$ buckets.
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
  \begin{itemize}\setlength{\itemsep}{0.4em}
    \item Arrows point from follower to followed; two curved arrows = mutual.
    \item \textbf{Correct answer:} the sentence written for the event (with letters, then as tokens with per-text numbers).
    \item \textbf{Oracle sees} only the text before it.
    \item \textbf{Oracle must produce} when, the case (among those possible; true one underlined), who and whom (among the valid users; true one underlined), and what comes with it.
    \item A newcomer is predicted as \texttt{NEW} + its (followers, followings), never by name; it then gets the next free number.
    \item R = the candidate already follows the actor; K = users in the network tied to both.
  \end{itemize}
  \end{column}
  \end{columns}
\end{frame}
"""

BASEDESC = r"""
\begin{frame}{The toy platform used on every case slide}
  \small
  Creator A signs up on day 0. Before each case event (day 14) the log holds:\par\medskip
  \begin{tabular}{@{}ll@{}}
    \toprule
    day & follow \\ \midrule
    1--2 & B follows A; A follows B (mutual) \\
    3, 4 & A follows C; C follows B \\
    5, 6, 7 & G follows A; A follows H; J follows A \\
    8 & D follows E \quad (both outside: not written) \\
    9 & E follows C \quad (outside $\to$ first degree: not written, remembered) \\
    10 & X follows B \quad (outside $\to$ first degree: not written, remembered) \\ \bottomrule
  \end{tabular}\par\medskip
  So A's network on day 14: B, C, G, H, J; ties C$\to$B. Text numbers: A=U0, B=U1, C=U2, G=U3, H=U4, J=U5.
  Each case slide adds one event on day 14. All sentences and choice sets are computed by the encoder and oracle code.
\end{frame}
"""


def results_frame():
    return r"""
\begin{frame}{What it costs: data and text length (synthetic platform, 300 creators, one year)}
  \centering
  \includegraphics[width=0.95\textwidth]{fd_summary.png}\par\smallskip
  \raggedright\scriptsize
  \textbf{a} Creator-years for 1,250 events (1,000 train + 250 test) per case. Unfollows are rarest: U3 needs 2,400 creator-years alone, all unfollows pooled into one model 680.
  \textbf{b} Tokens per creator-year, same creators: first degree (with weekly status) vs first + second degree.
  \textbf{c} Status line every 1, 7, 30, 90 days or never: tokens vs share of first-degree profiles that are stale when an event happens.
  Rates are synthetic: the real ones must be measured on the SoundCloud log.
\end{frame}
"""


CHECKS = r"""
\begin{frame}{Checks passed (synthetic platform and 500 random histories)}
  \small
  \begin{itemize}\setlength{\itemsep}{0.45em}
    \item Fast replay = slow reference that recomputes the first-degree network from scratch after every event: 500 random histories with heavy churn and 60 synthetic creators, identical texts (statuses included).
    \item Rebuild: decoding each text gives exactly the true first-degree network at the horizon (300 creators).
    \item Every written event's case is among the feasible ones and the true who/whom is in the valid set: 4,780 events, 0 problems.
    \item At most one newcomer and one leaver per event; revealed ties $\le 1.33\times$ the network size (bound: 2).
    \item Learning curves (conditional logit, 9 features from the text alone): F4 who, F7 who/whom and F1 whom reach 95\% of their full-data gain with 200--400 events; the unfollow cases have too few synthetic events to tell (74--158 for training).
  \end{itemize}
\end{frame}
"""

OPEN = r"""
\begin{frame}{To agree on Monday}
  \small
  \begin{enumerate}\setlength{\itemsep}{0.5em}
    \item First degree as the implemented language; second degree as an ablation only. (Andreas)
    \item Status every 7 days for first-degree users, values at the start of the day. Daily is cheap too. (Danny)
    \item Pool the three unfollow cases (U1--U3) into one model with a case feature: 680 instead of 2,400 creator-years.
    \item Context length: a creator-year is $\sim$260 tokens at the median and $\sim$2,300 at the 99th percentile on synthetic data; check the real distribution and current training limits before choosing the model. (Shawn)
    \item Next part: content actions (reposts, playlist adds, uploads), not the second degree.
    \item Evaluation: predicted text $\to$ graph; graph-similarity measures; how much a right event on the wrong day costs.
  \end{enumerate}
\end{frame}
"""

CASES = [
    ("F1", "A follows a first-degree user", ("A", "G", EV_DAY), "reciprocity (G already follows A, R = 1)."),
    ("F3", "A follows an outside user: closure after the fact", ("A", "E", EV_DAY),
     "closure: E already follows C, which A follows (K = 1). E's tie E$\\to$C (day 9) is revealed with its date; D$\\to$E stays outside."),
    ("F4", "A first-degree user follows A", ("C", "A", EV_DAY), "reciprocity (A already follows C) and closure through B (K = 1)."),
    ("F6", "An outside user follows A", ("X", "A", EV_DAY), "closure: X already follows B; X$\\to$B (day 10) is revealed."),
    ("F7", "Two first-degree users", ("B", "G", EV_DAY), "closure through A (both tied to A, K = 1)."),
    ("U1a", "A unfollows a user who still follows A", ("A", "B", EV_DAY, "unfollow"), "reciprocity lost (B follows A, R = 1; C is tied to both, K = 1); B stays."),
    ("U1b", "A unfollows a user who does not follow A", ("A", "H", EV_DAY, "unfollow"), "decay (no follow-back, no common contact); H leaves the network."),
    ("U2a", "A first-degree user unfollows A, A still follows them", ("B", "A", EV_DAY, "unfollow"), "reciprocity lost (A follows B, R = 1; K = 1 through C); B stays."),
    ("U2b", "A first-degree user unfollows A and leaves", ("G", "A", EV_DAY, "unfollow"), "decay (no follow-back, no common contact); G leaves the network."),
    ("U3", "Between two first-degree users", ("C", "B", EV_DAY, "unfollow"), "triadic opening (both tied to A, K = 1)."),
    ("--", "Not written: outside user follows a first-degree user", ("Y", "C", EV_DAY), "the tie is remembered for when Y enters."),
]

if __name__ == "__main__":
    body = [HEAD, TITLE, DECISION, CHANGES, GRAMMAR, LEGEND, BASEDESC]
    for c in CASES:
        body.append(slide(*c))
    body += [status_slide(), results_frame(), CHECKS, OPEN, r"\end{document}"]
    open("/home/claude/fd/fd_deck.tex", "w").write("".join(body))
    print("written", len(CASES), "case slides")
