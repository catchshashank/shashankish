# Training–evaluation grid

This is the record of every choice in the pipeline: what we chose, what else we could
have chosen, and why. Each axis has an ID that runs, configs and results refer to (for
example `D6=28`). A run is one cell of the grid, and its `run_config.json` records the
value of every axis. **Default** is the value used unless a run says otherwise.
**Pilot** marks the cells of the first paid round.

Literature links point to the paper's arXiv DOI, or to its publisher DOI where it has
one. "(not read in full)" means only the abstract and the arXiv or publisher listing
were checked. That is enough to cite the paper as the reason an axis exists, but not to
quote its numbers: open the paper before reusing a number from it.

---

## Task in one sentence

Given a creator's history written in Shashank-ish (first-degree network, one sentence
per event, plus `STATUS` and `GRAPH` lines), **continue the text**: the next sentence
must say when, follow or unfollow, who, whom (an existing user or `NEW`), and how the
graph changes.

The task is text continuation, as Danny framed it (sc-21), not translation. Prior work
puts language models on event sequences next to dedicated event models; the closest is
LAMP ([Shi et al. 2023](https://doi.org/10.48550/arXiv.2305.16646) (not read in full)),
where an LLM reasons over event histories to rank candidate next events.

---

## D. Data and language

| ID | Axis | Options | Default | Why / literature |
|---|---|---|---|---|
| D1 | Network boundary | 1st degree; 1st + 2nd (ablation); 1st + active 2nd | **1st degree** | Text length: the median creator-year grows from ~260 to ~1,100 tokens with the 2nd degree (synthetic platform). LLM performance on dynamic-graph tasks falls as graph size and density grow ([Zhang et al. 2024, LLM4DyG](https://doi.org/10.1145/3637528.3671709) (not read in full)). |
| D2 | Surface form | canonical Shashank-ish; templated English rendering of the same events | **canonical** | How a graph is written as text changes LLM accuracy a great deal ([Fatemi et al. 2023](https://doi.org/10.48550/arXiv.2310.04560) (not read in full); [Zhao et al. 2023, GraphText](https://doi.org/10.48550/arXiv.2310.01089) (not read in full); [Ye et al. 2024](https://doi.org/10.18653/v1/2024.findings-eacl.132) (not read in full)). The English rendering is the ablation; it must decode back to the same graph (invertibility test). |
| D3 | Numbers | plain integers; log₂ buckets; digits separated | **plain integers** | Number tokenisation changes arithmetic accuracy in LLMs ([Singh & Strouse 2024](https://doi.org/10.48550/arXiv.2402.14903) (not read in full)). Qwen2.5 splits numbers into single digits; the from-scratch model uses whole-number tokens. Buckets are the earlier encoder's choice. |
| D4 | Training windows | one text drawn uniformly, then a window from a sentence start; windows drawn per token | **per text** | The top 1% of texts are ~35× longer than the median (mostly `GRAPH` lines of big creators); drawing per token would train mostly on them. |
| D5 | `STATUS` every | 1, **7**, 30 days; never | **7** | Agreed with Danny (users log in about weekly). Synthetic cost and benefit: share of first-degree users with stale counts at an event, 62% → 15% at 7 days. |
| D6 | `GRAPH` every | **28**, 91 days; never | **28** | Danny's key frame: a check for the model, an anchor, a start point. Costs about half the tokens of a full-history text (synthetic median 581 vs 262). |
| D7 | Prompt start | full history (left-truncated at sentence boundaries); latest `GRAPH` | **full, truncated** | With D6, a text can start at any snapshot: the last month from the day-336 snapshot is a median 132 tokens. |
| D8 | Horizon | 365, 730 days after sign-up | **365** | |
| D9 | Split | by platform; by creator within a platform; by time | **by platform** (8 / 1 / 1) | No test creator shares users with training. Realistic splits change method rankings on temporal graphs ([Poursafaei et al. 2022](https://doi.org/10.48550/arXiv.2207.10128) (not read in full); [Huang et al. 2023, TGB](https://doi.org/10.48550/arXiv.2307.01026) (not read in full)). On real data, add a time split (train on earlier sign-up cohorts). |
| D10 | Data size | 2.4k, 10k, 40k creators (synthetic); real sample | **2.4k** (pilot) | Compute-optimal training scales data with model size, roughly 20 tokens per parameter ([Hoffmann et al. 2022](https://doi.org/10.48550/arXiv.2203.15556) (not read in full)). The 22.8M training tokens suit a model of about 1M parameters trained from scratch, or fine-tuning a pretrained model. |
| D11 | Network facts in the text | none; pair facts per event (`[PAIR] BACK YES/NO COMMON k [/PAIR]`), as codes or as words; a neighbourhood block before the question | **pair facts, codes** (round 3) | Round 2: no model beat a two-line rule that reads follow-back and common contacts from the full network. The ego network has a median of 331 edges at question time (90th percentile 2,270), about 1k–7k tokens to write out, so it does not fit the model's window and snapshots get cut off. Pair facts give the model the rule's inputs for each move, computed from the network before the event. How a graph is written as text changes what LLMs get right ([Fatemi et al. 2023](https://doi.org/10.48550/arXiv.2310.04560) (not read in full)). |

## M. Model

| ID | Axis | Options | Default | Why / literature |
|---|---|---|---|---|
| M1 | Family | from-scratch decoder; pretrained open LLM, fine-tuned | **both** (pilot) | Small GPT-style models trained from scratch learn deep synthetic context-free grammars and generate valid continuations ([Allen-Zhu & Li 2023](https://doi.org/10.48550/arXiv.2305.13673) (not read in full)). Pretrained models bring general sequence skills and digit handling. |
| M2 | Pretrained base | Qwen2.5-0.5B, Qwen2.5-1.5B, SmolLM2-360M, Llama-3.2-1B | **Qwen2.5-0.5B** (pilot) | Open weights, a GGUF conversion route for Ollama, 32k context. |
| M3 | Adaptation | LoRA; QLoRA; full fine-tune | **LoRA r=16, all linear layers** | LoRA trains a low-rank update instead of all weights ([Hu et al. 2021](https://doi.org/10.48550/arXiv.2106.09685) (not read in full)); QLoRA adds a 4-bit frozen base for larger models ([Dettmers et al. 2023](https://doi.org/10.48550/arXiv.2305.14314) (not read in full)). Full fine-tuning is the ablation for ≤0.5B. |
| M4 | From-scratch size | 1M, 10M, 30M parameters | **~10M** (pilot, GPU) | The 1.4M CPU model reached validation loss 2.2 in 488 steps and wrote no well-formed sentence. |
| M5 | Positions (scratch) | learned absolute; rotary | **learned** (pilot), **rotary** next | Allen-Zhu & Li report relative/rotary positions working better than absolute ones on CFGs (not read in full). |
| M6 | Context | 384 (CPU), 1024, 2048, 4096 | **1024 train / 1536 prompt** | Set by D6 and D7: one month from a snapshot fits easily. |

## T. Training objective

| ID | Axis | Options | Default | Why / literature |
|---|---|---|---|---|
| T1 | Loss on | all tokens; event sentences only (`STATUS`/`GRAPH` as context) | **all tokens** | Danny: training should be about predicting events, not rebuilding structure. Masking the loss to event lines is the direct test. |
| T2 | Grammar | none (G0); handbook prepended to every text (G1); grammar-constrained decoding at inference (G2) | **G0** | Danny's first try: texts only. G2 guarantees well-formed output with any model ([Willard & Louf 2023](https://doi.org/10.48550/arXiv.2307.09702) (not read in full); [Geng et al. 2023](https://doi.org/10.18653/v1/2023.emnlp-main.674) (not read in full)); input-dependent grammars can also restrict ids to users who exist. |
| T3 | Feedback | none; score-weighted fine-tuning / RL on the E1 score | **none** | Danny: try without feedback first; reward from the evaluation score later. |
| T4 | Budget | minutes of GPU per run | **40 min** (pilot) | Kept within the $25 pilot. |
| T5 | Seeds | 1, 3 | **1** (pilot), **3** for reported results | |
| T6 | Checkpoint | last; best validation loss | **best validation** (from round 2) | The pilot's from-scratch and full fine-tune runs passed their best validation loss early (see `docs/pilot`). |

## E. Evaluation

| ID | Axis | Options | Default | Why / literature |
|---|---|---|---|---|
| E1 | Next-event score | well-formed; allowed move; action; who; whom; who and whom; newcomer or not; graph changes consistent; day error | **all**, on 579 fixed prompts (2 per test creator, seed 5) | The fields Danny listed (sc-21). Graph changes are checked against the network the prompt describes. |
| E2 | Ranking (likelihood) | MRR / hits@k of the true move among all allowed moves, scored by the model's log-probability | **planned** | TGB scores dynamic link prediction by ranking against many negatives, and easy negatives inflate results (Huang et al. 2023; Poursafaei et al. 2022). This also separates "knows the move" from "writes the format". |
| E3 | Baselines | creator follows a newcomer; pattern frequency + random pair; random allowed move; **EdgeBank-style** memory (repeat a past tie); conditional logit on R, K (theory); TGN / JODIE | first three **done**; others planned | EdgeBank, a pure memorisation baseline, is surprisingly strong (Poursafaei et al. 2022). TGN and JODIE are the standard learned temporal-graph models ([Rossi et al. 2020](https://doi.org/10.48550/arXiv.2006.10637) (not read in full); [Kumar et al. 2019](https://doi.org/10.1145/3292500.3330895) (not read in full)). |
| E4 | Rollout realism | generate N months, decode to graphs, compare with true graphs: degree, reciprocity, triangles, unfollow rate, inter-event times | **planned** | Generated graphs are compared by maximum mean discrepancy of graph statistics in GraphRNN ([You et al. 2018](https://doi.org/10.48550/arXiv.1802.08773) (not read in full)); temporal interaction-graph generators are judged by structural and temporal statistics ([Gupta et al. 2022, TIGGER](https://doi.org/10.48550/arXiv.2203.03564) (not read in full)). |
| E5 | Error weighting | exact; day within ±1/±3/±7; counts within the same log₂ bucket | **report all bands** | Danny: the right event a day early is a small error; a count of 14 instead of 12 is the same order of magnitude. |
| E6 | Uncertainty | bootstrap over creators (95% CI); seeds | **bootstrap** | Prompts are clustered by creator. |

## I. Inference and deployment

| ID | Axis | Options | Default |
|---|---|---|---|
| I1 | Decoding | greedy; sampling (k samples, for E4 and calibration) | **greedy** for E1 |
| I2 | Serving | Hugging Face `transformers`; **Ollama** (GGUF, text-completion template, stop at `[/EVT]`) | both. Ollama only serves models; training happens on rented GPUs. |
| I4 | Generation budget | 192 new tokens; 512; stop at first event line | **512 / stop at event** (from round 2) | In the pilot, 23–26% of pretrained-model outputs had no complete event within 192 tokens. |
| I3 | Compute | Hugging Face Jobs: `a10g-small` $1.00/h, `a10g-large` $1.50/h, `a100-large` $2.50/h (billed per minute) | **a10g-large** (pilot) |

---

## Pilot (first paid round, ≤ $25) — done 30 Dec 2026, about $7; results in `docs/pilot/README.md`

| Cell | Model | Key values | GPU, time | Est. cost |
|---|---|---|---|---|
| P0 | baselines | E3 (first three) | CPU | $0 |
| P1 | Qwen2.5-0.5B, LoRA r=16 | defaults | a10g-large, ~60 min incl. data + eval | ~$1.5 |
| P2 | from-scratch ~10M | defaults, M4=10M | a10g-large, ~60 min | ~$1.5 |
| P3 | Qwen2.5-0.5B, full fine-tune | M3=full | a10g-large, ~60 min | ~$1.5 |

After the pilot: E2 (ranking), T1 (loss on events only), T2=G2 (constrained decoding),
D2 (English rendering), D6/D7 (snapshot start), then the 1.5B model and 3 seeds.

## What each run records

`run_config.json` (every axis and value, plus data config), `training_curve.csv`,
`predictions.csv` (prompt id, true and predicted sentence, every E1 field), and
`scores.csv`. Corpus: `corpus_config.json` (seeds, D-axis values, text counts).
