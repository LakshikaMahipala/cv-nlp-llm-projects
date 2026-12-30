"""One table for the README from results/*/summary.json."""
import glob, json, os, sys

import pandas as pd

res = sys.argv[1] if len(sys.argv) > 1 else "results"
rows = []
for f in sorted(glob.glob(os.path.join(res, "*", "summary.json"))):
    s = json.load(open(f))
    t = s["test_at_tuned_threshold"]
    rows.append({"method": s["method"], "params (M)": s["params_m"], "trainable (M)": s["trainable_params_m"],
                 "accuracy": t["accuracy"], "toxic P": t["toxic_precision"], "toxic R": t["toxic_recall"],
                 "toxic F1": t["toxic_f1"], "macro F1": t["macro_f1"], "PR-AUC": t["pr_auc"],
                 "acc @0.5": s["test_at_0.5"]["accuracy"], "F1 @0.5": s["test_at_0.5"]["toxic_f1"],
                 "latency ms (bs32)": s["latency_ms_bs32"], "train min": s["train_minutes"]})
df = pd.DataFrame(rows)
df.to_csv(os.path.join(res, "comparison.csv"), index=False)
print(df.to_markdown(index=False, floatfmt=".2f"))
