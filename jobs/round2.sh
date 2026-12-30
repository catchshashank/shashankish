#!/bin/sh
# Round 2 on a Hugging Face Jobs GPU.
#   CELL=E1   re-score the pilot models (texts with GRAPH lines, as they were trained) with the
#             ranking evaluation and fixed generation; needs the pilot repo mounted at /pilot
#   CELL=R2S  from-scratch 13M, texts without GRAPH lines, best checkpoint, round-2 evaluation
#   CELL=R2L  Qwen2.5-0.5B LoRA r=16, texts without GRAPH lines, best checkpoint, round-2 evaluation + GGUF
# Baselines are scored on the same questions in every cell.
set -eu
CODE=${CODE:-$(cd "$(dirname "$0")/.." && pwd)}
WORK=${WORK:-/tmp/work}
mkdir -p "$WORK" && cp -r "$CODE"/. "$WORK"/ && cd "$WORK"
# no-op on the GitHub copy; brings an older code mirror's language.py up to the graph_every <= 0 rule
sed -i 's|^    g = (d // ge) \* ge$|    g = (d // ge) * ge if ge and ge > 0 else 0|' src/shashankish/language.py
grep -q "if ge and ge > 0" src/shashankish/language.py
pip install -q "transformers>=4.45,<5" "peft>=0.13,<0.18" "accelerate<1.11" pandas numpy huggingface_hub pytest
python -m pytest -q tests
upload() {
  [ -n "${OUT_REPO:-}" ] || return 0
  python - <<PY
import os
from huggingface_hub import HfApi
api = HfApi(token=os.environ["HF_TOKEN"])
api.create_repo("$OUT_REPO", repo_type="model", private=True, exist_ok=True)
api.upload_folder(folder_path="runs", repo_id="$OUT_REPO", repo_type="model", path_in_repo="round2/$CELL",
                  commit_message="round 2 cell $CELL", ignore_patterns=["llama.cpp/*"])
print("uploaded to", "$OUT_REPO")
PY
}
trap 'mkdir -p runs; upload' EXIT     # upload whatever exists, even if a step fails
trap 'exit 143' TERM INT              # a cancel or timeout still runs the upload
MIN=${MINUTES:-40}
case "$CELL" in
  E1|E1L|E1F|E1S)   # E1 = all three pilot models in one job; E1L, E1F, E1S = one each
    python scripts/make_data.py --out data --platforms 10 --graph-every 28
    python scripts/rank_eval.py --kind baselines --data data --out runs/baselines
    case "$CELL" in E1|E1L)
      python scripts/rank_eval.py --kind hf --model /pilot/runs/P1/P1-lora/model --name "pilot Qwen2.5-0.5B LoRA" --data data --out runs/P1-lora;;   R3L|R3S)   # round 3: pair facts ([PAIR] BACK YES/NO COMMON k) in every FOLLOW/UNFOLLOW line, no GRAPH
    python scripts/make_data.py --out data --platforms 10 --graph-every 0
    python scripts/rank_eval.py --kind baselines --data data --out runs/baselines
    if [ "$CELL" = R3L ]; then
      python scripts/rank_eval.py --kind hf --model Qwen/Qwen2.5-0.5B --name smoke --data data --out runs/smoke --questions 20 --max-prompts 2 --pair-facts
      python scripts/train_hf.py --model Qwen/Qwen2.5-0.5B --lora-r 16 --minutes "$MIN" --data data --out runs/R3L --no-eval --pair-facts
      python scripts/rank_eval.py --kind hf --model runs/R3L/model --name "Qwen2.5-0.5B LoRA, pair facts" --data data --out runs/R3L --pair-facts
    else
      python scripts/train_scratch.py --data data --out runs/R3S --minutes "$MIN" --no-eval --pair-facts
      python scripts/rank_eval.py --kind scratch --model runs/R3S/model.pt --name "scratch 13M, pair facts" --data data --out runs/R3S --pair-facts
    fi
    ;;
esac
    case "$CELL" in E1|E1F)
      python scripts/rank_eval.py --kind hf --model /pilot/runs/P3/P3-full/model --name "pilot Qwen2.5-0.5B full" --data data --out runs/P3-full;;   R3L|R3S)   # round 3: pair facts ([PAIR] BACK YES/NO COMMON k) in every FOLLOW/UNFOLLOW line, no GRAPH
    python scripts/make_data.py --out data --platforms 10 --graph-every 0
    python scripts/rank_eval.py --kind baselines --data data --out runs/baselines
    if [ "$CELL" = R3L ]; then
      python scripts/rank_eval.py --kind hf --model Qwen/Qwen2.5-0.5B --name smoke --data data --out runs/smoke --questions 20 --max-prompts 2 --pair-facts
      python scripts/train_hf.py --model Qwen/Qwen2.5-0.5B --lora-r 16 --minutes "$MIN" --data data --out runs/R3L --no-eval --pair-facts
      python scripts/rank_eval.py --kind hf --model runs/R3L/model --name "Qwen2.5-0.5B LoRA, pair facts" --data data --out runs/R3L --pair-facts
    else
      python scripts/train_scratch.py --data data --out runs/R3S --minutes "$MIN" --no-eval --pair-facts
      python scripts/rank_eval.py --kind scratch --model runs/R3S/model.pt --name "scratch 13M, pair facts" --data data --out runs/R3S --pair-facts
    fi
    ;;
esac
    case "$CELL" in E1|E1S)
      python scripts/rank_eval.py --kind scratch --model /pilot/runs/P2/P2-scratch/model.pt --name "pilot scratch 13M" --data data --out runs/P2-scratch;;   R3L|R3S)   # round 3: pair facts ([PAIR] BACK YES/NO COMMON k) in every FOLLOW/UNFOLLOW line, no GRAPH
    python scripts/make_data.py --out data --platforms 10 --graph-every 0
    python scripts/rank_eval.py --kind baselines --data data --out runs/baselines
    if [ "$CELL" = R3L ]; then
      python scripts/rank_eval.py --kind hf --model Qwen/Qwen2.5-0.5B --name smoke --data data --out runs/smoke --questions 20 --max-prompts 2 --pair-facts
      python scripts/train_hf.py --model Qwen/Qwen2.5-0.5B --lora-r 16 --minutes "$MIN" --data data --out runs/R3L --no-eval --pair-facts
      python scripts/rank_eval.py --kind hf --model runs/R3L/model --name "Qwen2.5-0.5B LoRA, pair facts" --data data --out runs/R3L --pair-facts
    else
      python scripts/train_scratch.py --data data --out runs/R3S --minutes "$MIN" --no-eval --pair-facts
      python scripts/rank_eval.py --kind scratch --model runs/R3S/model.pt --name "scratch 13M, pair facts" --data data --out runs/R3S --pair-facts
    fi
    ;;
esac
    ;;
  R2S)
    python scripts/make_data.py --out data --platforms 10 --graph-every 0
    python scripts/rank_eval.py --kind baselines --data data --out runs/baselines
    python scripts/train_scratch.py --data data --out runs/R2S --minutes "$MIN" --no-eval
    python scripts/rank_eval.py --kind scratch --model runs/R2S/model.pt --name "scratch 13M, no GRAPH, best ckpt" --data data --out runs/R2S
    ;;
  R2L)
    python scripts/make_data.py --out data --platforms 10 --graph-every 0
    python scripts/rank_eval.py --kind baselines --data data --out runs/baselines
    python scripts/train_hf.py --model Qwen/Qwen2.5-0.5B --lora-r 16 --minutes "$MIN" --data data --out runs/R2L --no-eval
    python scripts/rank_eval.py --kind hf --model runs/R2L/model --name "Qwen2.5-0.5B LoRA, no GRAPH, best ckpt" --data data --out runs/R2L
    command -v git >/dev/null || (apt-get update -qq && apt-get install -y -qq git >/dev/null)
    pip install -q gguf sentencepiece protobuf
    python scripts/export_ollama.py --model runs/R2L/model --out runs/R2L/ollama --quant q8_0 || echo "GGUF export failed"
    ;;
  R3L|R3S)   # round 3: pair facts ([PAIR] BACK YES/NO COMMON k) in every FOLLOW/UNFOLLOW line, no GRAPH
    python scripts/make_data.py --out data --platforms 10 --graph-every 0
    python scripts/rank_eval.py --kind baselines --data data --out runs/baselines
    if [ "$CELL" = R3L ]; then
      python scripts/rank_eval.py --kind hf --model Qwen/Qwen2.5-0.5B --name smoke --data data --out runs/smoke --questions 20 --max-prompts 2 --pair-facts
      python scripts/train_hf.py --model Qwen/Qwen2.5-0.5B --lora-r 16 --minutes "$MIN" --data data --out runs/R3L --no-eval --pair-facts
      python scripts/rank_eval.py --kind hf --model runs/R3L/model --name "Qwen2.5-0.5B LoRA, pair facts" --data data --out runs/R3L --pair-facts
    else
      python scripts/train_scratch.py --data data --out runs/R3S --minutes "$MIN" --no-eval --pair-facts
      python scripts/rank_eval.py --kind scratch --model runs/R3S/model.pt --name "scratch 13M, pair facts" --data data --out runs/R3S --pair-facts
    fi
    ;;
esac
