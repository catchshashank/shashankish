"""Score the simple baselines (grid E3) on the fixed test prompts.

  python scripts/baselines.py --data data --out runs/baselines
"""
import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from shashankish import evaluation as E  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="runs/baselines")
    a = ap.parse_args()
    load = lambda k: [json.loads(l) for l in open(os.path.join(a.data, f"{k}.jsonl"))]
    tr, te = load("train"), load("test")
    prompts = E.make_prompts(te)
    df = E.baselines(prompts, tr)
    os.makedirs(a.out, exist_ok=True)
    df.to_csv(os.path.join(a.out, "predictions.csv"), index=False)
    s = E.summarise(df); s.to_csv(os.path.join(a.out, "scores.csv"))
    print(s.T.to_string())


if __name__ == "__main__":
    main()
