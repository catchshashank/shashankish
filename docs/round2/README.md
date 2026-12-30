# Round 2 results (30 Dec 2026)

Synthetic data only (10 platforms: seeds 1–8 train, 9 val, 10 test; 300 test creators).
Raw outputs: private HF repo `catchshashank/shashankish-pilot`, folder `round2/<cell>/`.

## What changed from the pilot

- **Ranking evaluation (grid E2).** 3,000 questions drawn over all events of the test creators.
  The true next move is mixed with up to 49 other moves the first-degree rules allow; the model
  scores each; we report where the true move lands (hits@1, hits@5, MRR).
- **Fixed generation (grid I4).** The model first picks FOLLOW or UNFOLLOW, then writes the rest of
  that one sentence and stops at `[/EVT]`. Raw output saved.
- **Best checkpoint (grid T6).** The weights with the lowest validation loss are kept.
- **No GRAPH snapshots** for the two new models (`--graph-every 0`). The pilot models were trained
  with snapshots, so they are scored on texts with snapshots. The 3,000 ranking questions are the
  same events either way.

## Ranking (3,000 questions, up to 50 candidates each)

| Model | Snapshots | hits@1 | hits@5 | MRR |
|---|---|---|---|---|
| Baseline: random | – | 0.029 | 0.141 | 0.111 |
| Baseline: event-type frequency | – | 0.263 | 0.378 | 0.339 |
| **Baseline: type frequency + reciprocity/common contacts** | – | **0.271** | **0.435** | **0.366** |
| Pilot scratch 13M | yes | 0.246 | 0.391 | 0.333 |
| Pilot Qwen2.5-0.5B LoRA | yes | 0.256 | 0.387 | 0.338 |
| Pilot Qwen2.5-0.5B full fine-tune | yes | 0.262 | 0.407 | 0.349 |
| Scratch 13M, best checkpoint | no | 0.238 | 0.358 | 0.318 |
| Qwen2.5-0.5B LoRA, best checkpoint | no | 0.265 | 0.398 | 0.347 |

Rough precision: with 3,000 questions an MRR is good to about ±0.015 (95%). Baselines are identical
with and without snapshots (they read only the network state).

## Fixed generation (first FOLLOW/UNFOLLOW sentence)

| Model | Snapshots | prompts | parsed | valid | action | who | whom | pair | median day error |
|---|---|---|---|---|---|---|---|---|---|
| Pilot scratch 13M | yes | 579 | 0.991 | 0.943 | 0.812 | 0.506 | 0.470 | 0.468 | 2 |
| Pilot Qwen LoRA | yes | 579 | 0.995 | 0.889 | 0.831 | 0.506 | 0.472 | 0.470 | 2 |
| Pilot Qwen full | yes | 579 | 0.993 | 0.914 | 0.796 | 0.484 | 0.442 | 0.439 | 2 |
| Scratch 13M, best ckpt | no | 554 | 0.870 | 0.863 | 0.686 | 0.433 | 0.410 | 0.408 | 2 |
| Qwen LoRA, best ckpt | no | 554 | 0.998 | 0.912 | 0.791 | 0.466 | 0.444 | 0.440 | 2 |

The fixed prompts are built from the texts, so removing snapshots changes the prompt set (554 vs
579): compare generation numbers only within a row group. Pilot reference (old, free generation):
parsed 0.74–0.95, pair 0.37–0.45; the "creator follows a newcomer" rule scored pair 0.497.

## Reading

1. **Fixing the output format worked.** Pre-filling the action and stopping at the first `[/EVT]`
   lifted well-formed output from 74–95% to 99%+ for every model except the no-snapshot scratch model.
2. **No model beats the network rule yet.** The best models (Qwen full, Qwen LoRA without snapshots)
   reach MRR ≈ 0.35, between plain type frequency (0.34) and type frequency + reciprocity/common
   contacts (0.37). The models have learnt "what kind of event usually happens"; they have not
   learnt *who* follows *whom* better than a two-line rule.
3. **Snapshots barely matter.** Qwen LoRA: 0.338 with, 0.347 without (within noise). Scratch: 0.333
   with, 0.318 without.
4. **Bigger and pretrained helps a little.** Qwen ≥ scratch in every comparison, by ≤ 0.03 MRR.
5. **The scratch model overfits** (validation loss rises from about step 2,000; best 1.07). The Qwen
   LoRA validation loss was still creeping down at 40 min (0.390).

## Artifacts

- Ollama: `round2/R2L/R2L/ollama/model.gguf` (q8_0, 531 MB) + `Modelfile`.
- Per-question ranks: `ranking_questions.csv`; raw generations: `generation_predictions.csv`.

## Suggested next steps

- Give the models the information the rule uses: per-candidate features or a short
  "who follows whom" neighbourhood block, then re-test against 0.37.
- More training texts (more synthetic platforms) for the scratch model; it is data-limited.
- Seeds × Qwen 1.5B only after the model clears the rule baseline.
