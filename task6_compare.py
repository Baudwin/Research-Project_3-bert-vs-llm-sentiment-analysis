"""
Task 6: Compare fine-tuned BERT with prompted GPT-4o mini on the TweetEval sentiment test set.

Inputs (prediction files produced by Tasks 4 and 5):
    task4_bert_test_predictions.csv             BERT, seeds 42/43/44 (with class probabilities)
    task5_llm_test_predictions.csv              GPT-4o mini zero-shot and few-shot (example set 1, seed 42)
    task5_llm_test_predictions_seed7.csv        GPT-4o mini few-shot (example set 2, seed 7)
    task5_llm_test_predictions_seed2026.csv     GPT-4o mini few-shot (example set 3, seed 2026)

Outputs (in OUT_DIR):
    task6_comparison_results.txt   all tables of Chapter 4 as plain text
    task6_run_metrics.csv          metrics of every run

Usage in Colab:
    !python task6_compare.py --data_dir /content/drive/MyDrive/RP3/results
"""
import argparse
import os

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

CLASSES = ["negative", "neutral", "positive"]
N_BOOT = 2000          # paired bootstrap resamples
BOOT_SEED = 42         # seed of the bootstrap resampling

parser = argparse.ArgumentParser()
parser.add_argument("--data_dir", default=".")
parser.add_argument("--out_dir", default=None)
args = parser.parse_args()
DATA = args.data_dir
OUT = args.out_dir or DATA
os.makedirs(OUT, exist_ok=True)

# ---------------------------------------------------------------- 1. load predictions
bert = pd.read_csv(os.path.join(DATA, "task4_bert_test_predictions.csv"))
llm1 = pd.read_csv(os.path.join(DATA, "task5_llm_test_predictions.csv"))
llm2 = pd.read_csv(os.path.join(DATA, "task5_llm_test_predictions_seed7.csv"))
llm3 = pd.read_csv(os.path.join(DATA, "task5_llm_test_predictions_seed2026.csv"))

n = len(bert)
for df in (llm1, llm2, llm3):            # all files must list the same tweets in the same order
    assert len(df) == n and (df["label_name"].values == bert["label_name"].values).all()

y = bert["label_name"].to_numpy()
RUNS = {
    "BERT seed 42": bert["pred_seed42"].to_numpy(),
    "BERT seed 43": bert["pred_seed43"].to_numpy(),
    "BERT seed 44": bert["pred_seed44"].to_numpy(),
    "Zero-shot": llm1["llm_zero"].to_numpy(),
    "Few-shot set 1": llm1["llm_few"].to_numpy(),
    "Few-shot set 2": llm2["llm_few"].to_numpy(),
    "Few-shot set 3": llm3["llm_few"].to_numpy(),
}
GROUPS = {
    "BERT": ["BERT seed 42", "BERT seed 43", "BERT seed 44"],
    "Zero-shot": ["Zero-shot"],
    "Few-shot": ["Few-shot set 1", "Few-shot set 2", "Few-shot set 3"],
}
# answers that could not be parsed ("invalid") count as wrong for every class

def macro_recall(t, p):
    return recall_score(t, p, labels=CLASSES, average="macro", zero_division=0)

def macro_f1(t, p):
    return f1_score(t, p, labels=CLASSES, average="macro", zero_division=0)

lines = []
def out(s=""):
    print(s)
    lines.append(s)

# ---------------------------------------------------------------- 2. metrics per run
rows = []
for name, p in RUNS.items():
    rows.append({"run": name,
                 "macro_recall": macro_recall(y, p),
                 "macro_f1": macro_f1(y, p),
                 "accuracy": accuracy_score(y, p),
                 "invalid": int((~pd.Series(p).isin(CLASSES)).sum())})
runs_df = pd.DataFrame(rows).set_index("run")
runs_df.to_csv(os.path.join(OUT, "task6_run_metrics.csv"))
out("== Metrics per run")
out(runs_df.round(3).to_string())

out("\n== Table 4.1: mean ± standard deviation per approach")
for g, members in GROUPS.items():
    sub = runs_df.loc[members]
    cells = []
    for m in ("macro_recall", "macro_f1", "accuracy"):
        cells.append(f"{sub[m].mean():.3f}" + (f" ± {sub[m].std(ddof=1):.3f}" if len(sub) > 1 else ""))
    out(f"{g:10s} runs={len(sub)}  macro-recall {cells[0]}  macro-F1 {cells[1]}  accuracy {cells[2]}")

# ---------------------------------------------------------------- 3. paired bootstrap
# The same resampled tweets are used for every run, so the differences are paired.
rng = np.random.default_rng(BOOT_SEED)
idx = rng.integers(0, n, size=(N_BOOT, n))
# Fast version of the same metrics: count true/predicted class pairs in every resample at once.
code = {c: k for k, c in enumerate(CLASSES)}
y_code = np.array([code[v] for v in y])

def boot_metrics(p):
    p_code = np.array([code.get(v, 3) for v in p])          # 3 = invalid answer (always wrong)
    cell = y_code * 4 + p_code                               # true class x predicted class
    cm = np.stack([np.bincount(cell[i], minlength=12) for i in idx]).reshape(N_BOOT, 3, 4)
    tp = cm[:, [0, 1, 2], [0, 1, 2]]
    support = cm.sum(axis=2)                                 # true tweets per class
    predicted = cm[:, :, :3].sum(axis=1)                     # predictions per class
    rec = np.divide(tp, support, out=np.zeros_like(tp, float), where=support > 0)
    pre = np.divide(tp, predicted, out=np.zeros_like(tp, float), where=predicted > 0)
    f1 = np.divide(2 * pre * rec, pre + rec, out=np.zeros_like(rec), where=(pre + rec) > 0)
    return rec.mean(axis=1), f1.mean(axis=1)

boot = {m: {} for m in ("macro_recall", "macro_f1")}
for name, p in RUNS.items():
    boot["macro_recall"][name], boot["macro_f1"][name] = boot_metrics(p)

def group_boot(metric, g):            # mean over the runs of an approach, per resample
    return np.mean([boot[metric][r] for r in GROUPS[g]], axis=0)

def point(metric, g):
    return runs_df.loc[GROUPS[g], metric].mean()

out(f"\n== Table 4.2: differences with 95% paired bootstrap CI ({N_BOOT} resamples)")
for a, c in [("Zero-shot", "BERT"), ("Few-shot", "BERT"), ("Zero-shot", "Few-shot")]:
    cells = []
    for m in ("macro_recall", "macro_f1"):
        diff = group_boot(m, a) - group_boot(m, c)
        lo, hi = np.percentile(diff, [2.5, 97.5])
        cells.append(f"{point(m, a) - point(m, c):+.3f} [{lo:+.3f}, {hi:+.3f}]")
    out(f"{a} minus {c}:  macro-recall {cells[0]}   macro-F1 {cells[1]}")

# ---------------------------------------------------------------- 4. McNemar's exact test
out("\n== Table 4.3: McNemar's exact test against BERT seed 42")
right_bert = RUNS["BERT seed 42"] == y
for name in ["Zero-shot", "Few-shot set 1", "Few-shot set 2", "Few-shot set 3"]:
    right_llm = RUNS[name] == y
    only_llm = int((right_llm & ~right_bert).sum())
    only_bert = int((~right_llm & right_bert).sum())
    pval = binomtest(only_llm, only_llm + only_bert, 0.5).pvalue
    out(f"{name:15s} only LLM correct {only_llm:5d}   only BERT correct {only_bert:5d}   p = {pval:.4g}")

# ---------------------------------------------------------------- 5. per-class recall and precision
out("\n== Table 4.4: per-class recall and precision (mean over the runs of each approach)")
for g, members in GROUPS.items():
    rec = np.mean([recall_score(y, RUNS[r], labels=CLASSES, average=None, zero_division=0) for r in members], axis=0)
    pre = np.mean([precision_score(y, RUNS[r], labels=CLASSES, average=None, zero_division=0) for r in members], axis=0)
    out(f"{g:10s} recall " + " ".join(f"{c}={v:.3f}" for c, v in zip(CLASSES, rec))
        + "   precision " + " ".join(f"{c}={v:.3f}" for c, v in zip(CLASSES, pre)))

# ---------------------------------------------------------------- 6. predicted class counts (Figure 4.1)
out("\n== Predicted class counts (Figure 4.1)")
out("True      " + " ".join(f"{c}={int((y == c).sum())}" for c in CLASSES))
for g, members in GROUPS.items():
    counts = np.mean([[int((RUNS[r] == c).sum()) for c in CLASSES] for r in members], axis=0)
    out(f"{g:10s}" + " ".join(f"{c}={v:.0f}" for c, v in zip(CLASSES, counts)))

# ---------------------------------------------------------------- 7. error analysis (Section 4.6)
out("\n== Table 4.6: how BERT seed 42 and zero-shot divide the errors")
right_zero = RUNS["Zero-shot"] == y
for label, mask in [("Both correct", right_bert & right_zero),
                    ("Only the LLM correct", ~right_bert & right_zero),
                    ("Only BERT correct", right_bert & ~right_zero),
                    ("Both wrong", ~right_bert & ~right_zero)]:
    out(f"{label:22s} {int(mask.sum()):6d}  {mask.mean():.1%}")

all_preds = np.stack(list(RUNS.values()))
all_wrong = (all_preds != y).all(axis=0)
same_wrong = all_wrong & (all_preds == all_preds[0]).all(axis=0)
out(f"\nWrong in all 7 runs:                          {int(all_wrong.sum())}")
out(f"All 7 runs agree on the same wrong label:     {int(same_wrong.sum())} ({same_wrong.mean():.1%})")

b = np.stack([RUNS[r] for r in GROUPS["BERT"]])
seeds_disagree = ~(b == b[0]).all(axis=0)
out(f"BERT seeds disagree on:                       {int(seeds_disagree.sum())} tweets; "
    f"seed-42 accuracy there {right_bert[seeds_disagree].mean():.2f} vs {right_bert[~seeds_disagree].mean():.2f} elsewhere")

out("\n== Table 4.7: accuracy of BERT seed 42 by its confidence")
conf = bert[[f"p_{c}_seed42" for c in CLASSES]].max(axis=1).to_numpy()
edges = [0.0, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]          # each bin includes its upper edge
names = ["0.33-0.50", "0.50-0.60", "0.60-0.70", "0.70-0.80", "0.80-0.90", "0.90-1.00"]
for lo, hi, nm in zip(edges[:-1], edges[1:], names):
    m = (conf > lo) & (conf <= hi)
    out(f"{nm}  tweets {int(m.sum()):5d}  accuracy {right_bert[m].mean():.3f}")

with open(os.path.join(OUT, "task6_comparison_results.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
print(f"\nSaved results to {OUT}")
