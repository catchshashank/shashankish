# Round 3: pair facts in the text (grid D11) — in progress, 31 Dec 2026

**Why.** In round 2 no model beat a two-line rule that reads follow-back and common contacts from the
full network (MRR 0.366). At question time the ego network has a median of 331 edges (90th percentile
2,270), about 1k–7k tokens, so the model's 768-token window cannot hold it and snapshots got cut off.

**What.** Every FOLLOW/UNFOLLOW line now carries the rule's inputs, computed from the network just
before the event:

    [EVT] FOLLOW day=35 U0 (0 1) U2 (237 23) [PAIR] BACK NO COMMON 0 [/PAIR] [+NODES] ...

Ranking candidates are written the same way, up to `[/PAIR]`, and scored by summed log-probability.

**Results so far (same 3,000 questions)**

| Model | hits@1 | hits@5 | MRR |
|---|---|---|---|
| Baseline: type frequency + reciprocity/common contacts | 0.271 | 0.435 | 0.366 |
| Scratch 13M, no facts (round 2) | 0.238 | 0.358 | 0.318 |
| Scratch 13M, pair facts | 0.136 | 0.351 | 0.251 |
| Qwen2.5-0.5B LoRA, no facts (round 2) | 0.265 | 0.398 | 0.347 |
| Qwen2.5-0.5B LoRA, pair facts | pending (job 6b357d658ed4b5948f9e6e8c) | | |

**Reading (scratch).** Worse, not better. Likely cause is the scoring, not the facts: summing
log P(move, facts) rewards candidates whose facts are *common* ("BACK NO COMMON 0" — most allowed moves
look like this) instead of facts that are *unusually likely for a chosen move*. The principled score is
log P(move, facts) − log q(facts), with q the share of allowed moves that have those facts (a Bayes
correction). That needs the facts part of each candidate's score kept separately; a re-score of the
saved models is enough (no retraining).
