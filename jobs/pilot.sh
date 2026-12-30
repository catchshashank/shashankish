#!/bin/sh
# One pilot cell on a Hugging Face Jobs GPU (or any Linux GPU box).
#   CELL=P1|P2|P3  OUT_REPO=<user>/<model-repo>  sh jobs/pilot.sh
# SMOKE=1 runs a tiny version of every step (small corpus, 1-minute training, 4 prompts).
# The code is read from $CODE (default: the folder this script sits in, one level up).
set -eu
CODE=${CODE:-$(cd "$(dirname "$0")/.." && pwd)}
WORK=${WORK:-/tmp/work}
mkdir -p "$WORK" && cp -r "$CODE"/. "$WORK"/ && cd "$WORK"
pip install -q "transformers>=4.45,<5" "peft>=0.13,<0.18" "accelerate<1.11" pandas numpy huggingface_hub pytest
python -m pytest -q tests
if [ "${SMOKE:-0}" = 1 ]; then
  DATA="--platforms 3 --users 2500 --creators 40 --days 700"
  MIN=1; BASE=HuggingFaceTB/SmolLM2-135M; EXTRA="--max-prompts 4"
  SCR="--d 64 --heads 2 --layers 2 --ctx 256 --batch 8 --prompt-budget 150 --max-new 60"
  HFX="--seq-len 256 --batch 2 --prompt-budget 300 --max-new 64"
else
  DATA="--platforms 10"; MIN=${MINUTES:-40}; BASE=${BASE:-Qwen/Qwen2.5-0.5B}; EXTRA=""; SCR=""; HFX=""
fi
python scripts/make_data.py --out data $DATA
python scripts/baselines.py --data data --out runs/P0-baselines
case "$CELL" in
  P1) python scripts/train_hf.py --model "$BASE" --lora-r 16 --minutes "$MIN" --data data --out runs/P1-lora $HFX $EXTRA ;;
  P2) python scripts/train_scratch.py --data data --out runs/P2-scratch --minutes "$MIN" $SCR $EXTRA ;;
  P3) python scripts/train_hf.py --model "$BASE" --lora-r 0 --minutes "$MIN" --data data --out runs/P3-full $HFX $EXTRA ;;
esac
if [ "$CELL" = P1 ] || [ "$CELL" = P3 ]; then
  command -v git >/dev/null || (apt-get update -qq && apt-get install -y -qq git >/dev/null)
  pip install -q gguf sentencepiece protobuf
  R=$(ls -d runs/"$CELL"-*); python scripts/export_ollama.py --model "$R/model" --out "$R/ollama" --quant q8_0 || echo "GGUF export failed"
fi
python scripts/collect_results.py runs
if [ -n "${OUT_REPO:-}" ]; then
  python - <<PY
import os
from huggingface_hub import HfApi
api = HfApi(token=os.environ["HF_TOKEN"])
api.create_repo("$OUT_REPO", repo_type="model", private=True, exist_ok=True)
api.upload_folder(folder_path="runs", repo_id="$OUT_REPO", repo_type="model", path_in_repo="runs/$CELL${SMOKE:+-smoke}",
                  commit_message="pilot cell $CELL", ignore_patterns=["llama.cpp/*"])
print("uploaded to", "$OUT_REPO")
PY
fi
