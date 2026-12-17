"""
Task 4 - FIRST BERT RUN (preliminary result for the progress presentation)

One run of bert-base-uncased with standard settings from the BERT paper:
learning rate 2e-5, batch size 32, 2 epochs, max length 128, seed 42.
The full Task 4 (3 seeds, small setting search) comes later.

Colab: Runtime -> Change runtime type -> T4 GPU. Needs data/clean_*.csv from task3_preprocess.py.
    !pip install -q transformers accelerate scikit-learn
    !python task4_bert_quick.py

Outputs:
    reports/bert_quick_results.txt     - metrics to copy onto the slide
    reports/bert_quick_confusion.png   - confusion matrix (test set)
    reports/bert_quick_test_predictions.csv
"""

import json
import os
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             ConfusionMatrixDisplay, f1_score, recall_score)
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          DataCollatorWithPadding, Trainer, TrainingArguments, set_seed)

MODEL = "bert-base-uncased"
SEED, LR, BATCH, EPOCHS, MAX_LEN = 42, 2e-5, 32, 2, 128
LABELS = ["negative", "neutral", "positive"]

set_seed(SEED)
os.makedirs("reports", exist_ok=True)
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NONE - switch Colab to a T4 GPU")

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


def metrics(eval_pred):
    logits, y = eval_pred
    p = logits.argmax(-1)
    return {"accuracy": accuracy_score(y, p),
            "macro_f1": f1_score(y, p, average="macro"),
            "macro_recall": recall_score(y, p, average="macro")}


model = AutoModelForSequenceClassification.from_pretrained(
    MODEL, num_labels=3, id2label=dict(enumerate(LABELS)), label2id={l: i for i, l in enumerate(LABELS)})

# Warm-up over the first 10% of training steps (written as a step count: newer transformers versions dropped warmup_ratio)
total_steps = int(np.ceil(len(data["train"]) / BATCH)) * EPOCHS
warmup_steps = int(0.1 * total_steps)

common = dict(output_dir="bert_quick_out", learning_rate=LR, per_device_train_batch_size=BATCH,
              per_device_eval_batch_size=128, num_train_epochs=EPOCHS, weight_decay=0.01, warmup_steps=warmup_steps,
              save_strategy="epoch", load_best_model_at_end=True, metric_for_best_model="macro_f1",
              save_total_limit=1, fp16=torch.cuda.is_available(), seed=SEED, report_to="none", logging_steps=200)
import inspect
eval_key = "eval_strategy" if "eval_strategy" in inspect.signature(TrainingArguments.__init__).parameters else "evaluation_strategy"
args = TrainingArguments(**{eval_key: "epoch"}, **common)

trainer = Trainer(model=model, args=args, train_dataset=data["train"], eval_dataset=data["validation"],
                  data_collator=DataCollatorWithPadding(tok), compute_metrics=metrics)

t0 = time.time()
trainer.train()
train_minutes = (time.time() - t0) / 60

val = trainer.evaluate(data["validation"])

t0 = time.time()
out = trainer.predict(data["test"])
test_seconds = time.time() - t0

y = out.label_ids
p = out.predictions.argmax(-1)
n_test = len(y)

lines = [
    f"Model: {MODEL} | lr {LR} | batch {BATCH} | epochs {EPOCHS} | max_len {MAX_LEN} | seed {SEED}",
    f"GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'}",
    f"Training time: {train_minutes:.1f} min",
    "",
    f"VALIDATION  macro-F1 {val['eval_macro_f1']:.3f} | macro-recall {val['eval_macro_recall']:.3f} | accuracy {val['eval_accuracy']:.3f}",
    f"TEST        macro-F1 {f1_score(y, p, average='macro'):.3f} | macro-recall {recall_score(y, p, average='macro'):.3f} | accuracy {accuracy_score(y, p):.3f}",
    f"Test inference: {test_seconds:.1f} s for {n_test} tweets = {1000 * test_seconds / n_test:.2f} ms per tweet",
    "",
    "Per-class results (test):",
    classification_report(y, p, target_names=LABELS, digits=3),
    "Predicted class counts (test): " + json.dumps({LABELS[i]: int((p == i).sum()) for i in range(3)}),
    "True class counts (test):      " + json.dumps({LABELS[i]: int((y == i).sum()) for i in range(3)}),
]
report = "\n".join(lines)
print(report)
with open("reports/bert_quick_results.txt", "w") as f:
    f.write(report)

cm = confusion_matrix(y, p)
ConfusionMatrixDisplay(cm, display_labels=LABELS).plot(cmap="Blues", values_format="d")
plt.title("BERT (first run) - test set")
plt.tight_layout()
plt.savefig("reports/bert_quick_confusion.png", dpi=200)

pred = splits["test"][["text", "label", "label_name"]].copy()
pred["pred"] = [LABELS[i] for i in p]
pred.to_csv("reports/bert_quick_test_predictions.csv", index=False)
print("\nSaved reports/bert_quick_results.txt, reports/bert_quick_confusion.png, reports/bert_quick_test_predictions.csv")
