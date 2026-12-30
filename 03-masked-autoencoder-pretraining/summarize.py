"""Make the results tables used in the README from results/eval/*.json."""
import glob, json, os, sys

import pandas as pd

res = sys.argv[1] if len(sys.argv) > 1 else "results"
rows = [json.load(open(f)) for f in glob.glob(os.path.join(res, "eval", "*.json"))]
if not rows:
    sys.exit("no eval results yet")
df = pd.DataFrame(rows).sort_values(["dataset", "label_fraction", "mode", "init"])
cols = ["dataset", "mode", "init", "label_fraction", "patch", "mask_ratio", "test_acc", "minutes"]
df[cols].to_csv(os.path.join(res, "all_results.csv"), index=False)
print(df[cols].to_markdown(index=False, floatfmt=".4f"))
