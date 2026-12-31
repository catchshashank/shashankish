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
| Qwen2.5-0.5B LoRA, pair facts (first scoring, with the bug below) | 0.113 | 0.337 | 0.232 |
| **Scratch 13M, pair facts, target counts left out of the score** | **0.281** | **0.405** | **0.360** |
| Scratch 13M, pair facts, target counts left out, Bayes fact correction | 0.261 | 0.401 | 0.346 |

**Reading.** The first scoring was wrong: candidates included the target's `(in out)` counts, which
for a newcomer the text never shows (we wrote `(0 0)`, the true lines carry platform counts), so every
newcomer move was penalised. With those tokens left out of the score (`--skip-dst-counts`), the scratch
model with pair facts reaches MRR 0.360 (round 2 without facts: 0.318), level with the rule (0.366) and
ahead of it on hits@1 (0.281 vs 0.271). The Bayes fact correction is not needed (0.346).

**Open.** The Qwen pair-facts model was not uploaded (the Hugging Face token expired before the job
ended), so it must be retrained and scored with `--skip-dst-counts` (needs that option for HF models).
