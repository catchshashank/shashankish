#!/bin/sh
# One pilot cell on a Hugging Face Jobs GPU (or any Linux GPU box).
#   CELL=P1|P2|P3  OUT_REPO=<user>/<model-repo>  sh jobs/pilot.sh
# The code is read from $CODE (default: the folder this script sits in, one level up).
set -eu
CODE=${CODE:-$(cd "$(dirname "$0")/.." && pwd)}
WORK=${WORK:-/tmp/work}
mkdir -p "$WORK" && cp -r "$CODE"/. "$WORK"/ && cd "$WORK"
pip install -q "transformers>=4.45" "peft>=0.13" accelerate pandas numpy huggingface_hub
python scripts/make_data.py --out data --platforms 10
python scripts/baselines.py --data data --out runs/P0-baselines
case "$CELL" in
  P1) python scripts/train_hf.py --model Qwen/Qwen2.5-0.5B --lora-r 16 --minutes "${MINUTES:-40}" --data data --out runs/P1-qwen05-lora ;;
  P2) python scripts/train_scratch.py --data data --out runs/P2-scratch10m --minutes "${MINUTES:-40}" ;;
  P3) python scripts/train_hf.py --model Qwen/Qwen2.5-0.5B --lora-r 0 --minutes "${MINUTES:-40}" --data data --out runs/P3-qwen05-full ;;
esac
if [ "$CELL" = P1 ] || [ "$CELL" = P3 ]; then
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
api.upload_folder(folder_path="runs", repo_id="$OUT_REPO", repo_type="model", path_in_repo="runs",
                  commit_message="pilot cell $CELL", ignore_patterns=["*/model/*.safetensors"] if os.environ.get("SKIP_WEIGHTS") else None)
print("uploaded to", "$OUT_REPO")
PY
fi
