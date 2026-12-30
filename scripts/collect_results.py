"""Gather every run's scores.csv under runs/ into one table (grid results)."""
import glob
import os
import sys

import pandas as pd

root = sys.argv[1] if len(sys.argv) > 1 else "runs"
rows = []
for f in sorted(glob.glob(os.path.join(root, "*", "scores.csv"))):
    d = pd.read_csv(f); d["run"] = os.path.basename(os.path.dirname(f)); rows.append(d)
out = pd.concat(rows, ignore_index=True)
out.to_csv(os.path.join(root, "all_scores.csv"), index=False)
print(out.to_string(index=False))
