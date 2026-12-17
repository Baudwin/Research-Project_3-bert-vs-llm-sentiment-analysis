"""
Task 4 - FULL BERT FINE-TUNING (final results for the report)

Step A - small settings search (validation set only, the test set is not touched):
    bert-base-uncased, batch 32, max length 128, up to 4 epochs,
    learning rate 2e-5, 3e-5 or 5e-5 (the range recommended in the BERT paper).
    Validation macro-recall is recorded after every epoch, so one run per learning rate
    also tells us the best number of epochs.
Step B - final runs: the best learning rate and epoch count, trained 3 times with
    seeds 42, 43 and 44, each evaluated once on the test set. The report gives mean +/- std.

Selection metric: validation macro-averaged recall (the official SemEval-2017 Task 4A metric).

Colab: Runtime -> Change runtime type -> T4 GPU. Needs data/clean_*.csv from task3_preprocess.py.
    !pip install -q transformers accelerate scikit-learn
    !python task4_bert_full.py
Takes about 45-60 minutes on a T4. Finished runs are stored in reports/task4_runs.json and
skipped when the script is run again. Colab wipes its files when it disconnects, so run the
script from a Google Drive folder if you want that to survive a disconnect.

Outputs (folder reports/):
    task4_search.csv                 - validation scores for every learning rate and epoch
    task4_runs.json                  - raw results of every run (lets the script resume)
    task4_bert_results.txt           - final numbers for the report (mean +/- std over 3 seeds)
    task4_bert_confusion_seed42.png  - confusion matrix, seed 42 (one per seed)
    task4_bert_test_predictions.csv  - every test tweet with the prediction and probabilities of each seed
"""

import inspect
import json
import os
import shutil
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             ConfusionMatrixDisplay, f1_score, precision_recall_fscore_support, recall_score)
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          DataCollatorWithPadding, Trainer, TrainingArguments, TrainerCallback, set_seed)

MODEL = "bert-base-uncased"
BATCH, MAX_LEN, MAX_EPOCHS = 32, 128, 4
SEARCH_LRS = [2e-5, 3e-5, 5e-5]
SEARCH_SEED = 42
FINAL_SEEDS = [42, 43, 44]
LABELS = ["negative", "neutral", "positive"]
RUNS_FILE = "reports/task4_runs.json"

os.makedirs("reports", exist_ok=True)
GPU = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none"
print("GPU:", GPU if GPU != "none" else "NONE - switch Colab to a T4 GPU")

tok = AutoTokenizer.from_pretrained(MODEL)


class TweetDataset(torch.utils.data.Dataset):
    def __init__(self, df):
        self.enc = tok(df["text"].tolist(), truncation=True, max_length=MAX_LEN)
        self.labels = df["label"].tolist()

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        item = {k: v[i] for k, v in self.enc.items()}
        item["labels"] = self.labels[i]
        return item


splits = {s: pd.read_csv(f"data/clean_{s}.csv", keep_default_na=False) for s in ["train", "validation", "test"]}
data = {s: TweetDataset(df) for s, df in splits.items()}


def compute_metrics(eval_pred):
    logits, y = eval_pred
    p = logits.argmax(-1)
    return {"accuracy": accuracy_score(y, p),
            "macro_f1": f1_score(y, p, average="macro"),
            "macro_recall": recall_score(y, p, average="macro")}


def load_runs():
    if os.path.exists(RUNS_FILE):
        with open(RUNS_FILE) as f:
            return json.load(f)
    return {}


def save_runs(runs):
    with open(RUNS_FILE, "w") as f:
        json.dump(runs, f, indent=1)


class EpochLog(TrainerCallback):
    """Keeps the validation scores of every epoch."""
    def __init__(self):
        self.rows = []

    def on_evaluate(self, args, state, control, metrics=None, **kw):
        if metrics and "eval_macro_recall" in metrics:
            self.rows.append({"epoch": round(state.epoch), "val_macro_recall": metrics["eval_macro_recall"],
                              "val_macro_f1": metrics["eval_macro_f1"], "val_accuracy": metrics["eval_accuracy"]})


EVAL_KEY = ("eval_strategy" if "eval_strategy" in inspect.signature(TrainingArguments.__init__).parameters
            else "evaluation_strategy")


def make_trainer(lr, epochs, seed, evaluate_each_epoch, callbacks=()):
    set_seed(seed)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL, num_labels=3, id2label=dict(enumerate(LABELS)), label2id={l: i for i, l in enumerate(LABELS)})
    # Warm-up over the first 10% of steps, written as a step count (newer transformers dropped warmup_ratio)
    total_steps = int(np.ceil(len(data["train"]) / BATCH)) * epochs
    args = TrainingArguments(
        **{EVAL_KEY: "epoch" if evaluate_each_epoch else "no"},
        output_dir="bert_full_out", learning_rate=lr, per_device_train_batch_size=BATCH,
        per_device_eval_batch_size=128, num_train_epochs=epochs, weight_decay=0.01,
        warmup_steps=int(0.1 * total_steps), save_strategy="no", fp16=torch.cuda.is_available(),
        seed=seed, data_seed=seed, report_to="none", logging_steps=200)
    return Trainer(model=model, args=args, train_dataset=data["train"], eval_dataset=data["validation"],
                   data_collator=DataCollatorWithPadding(tok), compute_metrics=compute_metrics,
                   callbacks=list(callbacks))


runs = load_runs()

# ---------------- Step A: settings search on the validation set ----------------
for lr in SEARCH_LRS:
    key = f"search_lr{lr}"
    if key in runs:
        print(f"[skip] {key} already done")
        continue
    print(f"\n=== Search: learning rate {lr}, up to {MAX_EPOCHS} epochs, seed {SEARCH_SEED} ===")
    log = EpochLog()
    trainer = make_trainer(lr, MAX_EPOCHS, SEARCH_SEED, evaluate_each_epoch=True, callbacks=[log])
    t0 = time.time()
    trainer.train()
    runs[key] = {"lr": lr, "seed": SEARCH_SEED, "train_minutes": (time.time() - t0) / 60, "epochs": log.rows}
    save_runs(runs)
    del trainer
    torch.cuda.empty_cache()

search = pd.DataFrame([dict(lr=runs[f"search_lr{lr}"]["lr"], **row)
                       for lr in SEARCH_LRS for row in runs[f"search_lr{lr}"]["epochs"]])
search.to_csv("reports/task4_search.csv", index=False)
best = search.sort_values(["val_macro_recall", "val_macro_f1"], ascending=False).iloc[0]
BEST_LR, BEST_EPOCHS = float(best["lr"]), int(best["epoch"])
print("\nSearch results (validation):\n", search.round(4).to_string(index=False))
print(f"\nChosen: learning rate {BEST_LR}, {BEST_EPOCHS} epochs (validation macro-recall {best['val_macro_recall']:.4f})")

# ---------------- Step B: final runs, 3 seeds, evaluated on the test set ----------------
pred_table = splits["test"][["text", "label", "label_name"]].copy()
y = splits["test"]["label"].to_numpy()

for seed in FINAL_SEEDS:
    key = f"final_seed{seed}"
    if key in runs and runs[key].get("lr") == BEST_LR and runs[key].get("epochs") == BEST_EPOCHS:
        print(f"[skip] {key} already done")
        continue
    print(f"\n=== Final run: seed {seed}, learning rate {BEST_LR}, {BEST_EPOCHS} epochs ===")
    trainer = make_trainer(BEST_LR, BEST_EPOCHS, seed, evaluate_each_epoch=False)
    t0 = time.time()
    trainer.train()
    train_minutes = (time.time() - t0) / 60
    val = trainer.evaluate(data["validation"])
    t0 = time.time()
    out = trainer.predict(data["test"])
    test_seconds = time.time() - t0
    probs = torch.softmax(torch.tensor(out.predictions, dtype=torch.float32), dim=-1).numpy()
    runs[key] = {"lr": BEST_LR, "epochs": BEST_EPOCHS, "seed": seed, "train_minutes": train_minutes,
                 "val_macro_recall": val["eval_macro_recall"], "val_macro_f1": val["eval_macro_f1"],
                 "test_seconds": test_seconds, "pred": probs.argmax(-1).tolist(),
                 "probs": np.round(probs, 4).tolist()}
    save_runs(runs)
    del trainer
    torch.cuda.empty_cache()

# ---------------- Results ----------------
rows, per_class = [], []
for seed in FINAL_SEEDS:
    r = runs[f"final_seed{seed}"]
    p = np.array(r["pred"])
    rows.append({"seed": seed, "accuracy": accuracy_score(y, p), "macro_f1": f1_score(y, p, average="macro"),
                 "macro_recall": recall_score(y, p, average="macro"), "val_macro_recall": r["val_macro_recall"],
                 "train_minutes": r["train_minutes"], "ms_per_tweet": 1000 * r["test_seconds"] / len(y)})
    prec, rec, f1, _ = precision_recall_fscore_support(y, p, labels=[0, 1, 2], zero_division=0)
    per_class.append(np.stack([prec, rec, f1]))
    pred_table[f"pred_seed{seed}"] = [LABELS[i] for i in p]
    for i, lab in enumerate(LABELS):
        pred_table[f"p_{lab}_seed{seed}"] = np.array(r["probs"])[:, i]

    cm = confusion_matrix(y, p)
    ConfusionMatrixDisplay(cm, display_labels=LABELS).plot(cmap="Blues", values_format="d")
    plt.title(f"Fine-tuned BERT, seed {seed} - test set")
    plt.tight_layout()
    plt.savefig(f"reports/task4_bert_confusion_seed{seed}.png", dpi=200)
    plt.close()

res = pd.DataFrame(rows)
pc = np.stack(per_class)                     # seeds x [precision, recall, f1] x classes
pred_table.to_csv("reports/task4_bert_test_predictions.csv", index=False)


def ms(col):
    return f"{res[col].mean():.3f} +/- {res[col].std(ddof=1):.3f}"


lines = [
    "TASK 4 - FINE-TUNED BERT: FINAL RESULTS",
    f"Model {MODEL} | batch {BATCH} | max length {MAX_LEN} | weight decay 0.01 | warm-up 10% | GPU {GPU}",
    "",
    "Settings search (validation set, seed 42; best value per learning rate):",
]
for lr in SEARCH_LRS:
    s = search[search.lr == lr].sort_values("val_macro_recall", ascending=False).iloc[0]
    lines.append(f"  lr {lr:<7}: best macro-recall {s.val_macro_recall:.4f} at epoch {int(s.epoch)}")
lines += [
    f"Chosen: learning rate {BEST_LR}, {BEST_EPOCHS} epochs",
    "",
    f"TEST SET, {len(FINAL_SEEDS)} seeds ({', '.join(map(str, FINAL_SEEDS))}), mean +/- standard deviation:",
    f"  Macro-recall (official metric): {ms('macro_recall')}",
    f"  Macro-F1:                       {ms('macro_f1')}",
    f"  Accuracy:                       {ms('accuracy')}",
    f"  Training time per run:          {res.train_minutes.mean():.1f} min",
    f"  Inference time:                 {res.ms_per_tweet.mean():.2f} ms per tweet (batch 128, {GPU})",
    "",
    "Per seed:",
    res.round(4).to_string(index=False),
    "",
    "Per-class results on the test set, mean over seeds:",
    f"  {'class':<9} {'precision':>9} {'recall':>7} {'F1':>6}",
]
for i, lab in enumerate(LABELS):
    m = pc[:, :, i].mean(0)
    lines.append(f"  {lab:<9} {m[0]:>9.3f} {m[1]:>7.3f} {m[2]:>6.3f}")
lines += [
    "",
    f"Detailed report, seed {FINAL_SEEDS[0]}:",
    classification_report(y, np.array(runs[f'final_seed{FINAL_SEEDS[0]}']['pred']), target_names=LABELS, digits=3),
    "True class counts (test): " + json.dumps({LABELS[i]: int((y == i).sum()) for i in range(3)}),
]
report = "\n".join(lines)
print("\n" + report)
with open("reports/task4_bert_results.txt", "w") as f:
    f.write(report)

shutil.rmtree("bert_full_out", ignore_errors=True)
print("\nDone. Download the reports/ folder (or send me task4_bert_results.txt and task4_search.csv).")
