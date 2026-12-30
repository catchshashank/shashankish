# shashankish

A text language for how a SoundCloud creator's follow network grows, plus the pipeline
to train and evaluate language models on it. One creator's history is one text; a model
reads the text so far and writes the next event (follow or unfollow, who, whom, the
graph changes, and when).

Part of Shawn's PhD project at HEC Paris, with Danny and Andreas. The code uses
**synthetic data only**; no real SoundCloud data is committed.

## Layout

| Path | What |
|---|---|
| `src/shashankish/log.py` | Load a follow log; fast follower/following counts at any moment |
| `src/shashankish/language.py` | The language: writer (`replay`), slow reference, decoder, tokens |
| `src/shashankish/corpus.py` | Text writing with per-text ids, tokenizer, sentence parser, next-event score |
| `src/shashankish/evaluation.py` | Fixed test prompts, scoring, baselines |
| `src/shashankish/synth.py` | Synthetic SoundCloud-like platform with follows and unfollows |
| `src/shashankish/scratch_gpt.py` | Small decoder-only transformer trained from scratch |
| `src/shashankish/oracle.py` | Valid who/whom sets and pair features (theory baseline) |
| `scripts/make_data.py` | Synthetic platforms → corpus (`train/val/test.jsonl`), split by platform |
| `scripts/baselines.py` | Baselines on the fixed prompts |
| `scripts/train_scratch.py` | Train and score a from-scratch model |
| `scripts/train_hf.py` | Fine-tune an open model (LoRA or full) and score it |
| `scripts/export_ollama.py` | Fine-tuned model → GGUF + Ollama Modelfile |
| `jobs/pilot.sh` | One pilot cell end to end on a GPU box (Hugging Face Jobs) |
| `docs/GRID.md` | **Training–evaluation grid**: every choice, its options, default and literature |
| `docs/LANGUAGE.md` | Grammar handbook |
| `decks/` | Slides for meetings |

## Quick start (CPU)

```sh
pip install -r requirements.txt
python -m pytest -q tests
python scripts/make_data.py --out data --platforms 10      # ~5 min with 2 cores
python scripts/baselines.py --data data --out runs/P0-baselines
```

## GPU runs (Hugging Face Jobs)

```sh
pip install -r requirements-gpu.txt
CELL=P1 OUT_REPO=<you>/shashankish-pilot sh jobs/pilot.sh   # P1 LoRA, P2 scratch, P3 full fine-tune
```

## Serving with Ollama

Ollama does not train models; it serves the fine-tuned model:

```sh
python scripts/export_ollama.py --model runs/P1-qwen05-lora/model --out runs/P1-qwen05-lora/ollama
ollama create shashankish -f runs/P1-qwen05-lora/ollama/Modelfile
ollama run shashankish "$(cat prompt.txt)"
```

The prompt is a creator's text up to now, one sentence per line, ending with a newline.
