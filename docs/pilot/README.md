# Pilot round (30 Dec 2026)

**Setup.** Synthetic corpus: 3,000 creators on 10 platforms (8 train, 1 validation, 1 test) and one year per creator (`scripts/make_data.py`, seeds 1–10). Each run trained for 40 minutes on Hugging Face Jobs (`jobs/pilot.sh`). Every run was scored on the same 579 test prompts (2 per test creator, seed 5). Outputs, models and GGUF files are in the private HF repo `catchshashank/shashankish-pilot`, under `runs/P1`, `runs/P2` and `runs/P3`.

![pilot scores](pilot_scores.png)

Panel b labels: R1 = the "creator follows a newcomer" rule; R2 = pattern frequency plus a random pair; R3 = a random allowed move; S = trained from scratch (13M); L = Qwen2.5-0.5B with LoRA; F = Qwen2.5-0.5B, full fine-tune.

The per-model numbers are in `pilot_scores.csv`.

| | GPU | Steps | Final validation loss | Well-formed | Who and whom | Median day error |
|---|---|---|---|---|---|---|
| Rule: creator follows a newcomer | – | – | – | 100% | 49.7% | 11 |
| From scratch, 13M | A10G | 13,440 | 1.19 (lowest ≈0.91 near step 1,300) | 94.5% | 45.1% | 3 |
| Qwen2.5-0.5B LoRA r=16 | A10G | 1,674 | 0.352 | 73.6% | 39.4% | 3 |
| Qwen2.5-0.5B full | A100 | 5,890 | 0.476 (lowest ≈0.368 near step 2,000) | 76.9% | 36.8% | 2 |

Validation losses are per token and not comparable across tokenisers (scratch: one token per word or number; Qwen: BPE).

## What we learn

1. **The pipeline works end to end on rented GPUs.** That covers data, training, scoring, GGUF export for Ollama, and upload.
2. **No model beats the simplest rule on who and whom yet.** Half of the test prompts are "creator follows a newcomer", which the rule gets right by construction. The models do beat every rule on timing: median day error 2–3 days against 11.
3. **The pretrained models often write nothing parseable within 192 new tokens.** In the failures we inspected, the output is empty. The likely cause is that the model first writes a long `GRAPH`/`STATUS` line and runs out of budget. On the prompts where Qwen-LoRA does write a well-formed sentence, it gets who and whom right 53.5% of the time (39.4 / 73.6), which is above the rule's 49.7%.
4. **Overfitting.** The from-scratch model and the full fine-tune passed their best validation loss early. Keeping the best checkpoint (axis T6) should help both.
5. **The models copy round profile numbers.** Newcomer counts such as `(100 10)` show that the counts are not learned yet.

## Next round (grid cells)

- I4: raise the generation budget to 512 tokens, or stop at the first event line. Report "well-formed" separately from "right given well-formed".
- T6: keep the best-validation checkpoint (evaluate every 200 steps).
- E2: ranking by likelihood over all allowed moves (MRR, hits@k), which removes format failures from the comparison.
- T2 = G2: grammar-constrained decoding.
- T1: loss on event lines only.
- D7: prompt from the latest `GRAPH`.
- Then 3 seeds and Qwen2.5-1.5B.

Cost of the pilot: about $7 on Hugging Face Jobs (billed per minute: A10G-large $1.50/h, A100 $2.50/h, plus two CPU smoke tests at about $0.03/h).
