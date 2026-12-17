"""
Task 2 - Dataset selection and documentation
TweetEval sentiment subset (SemEval-2017 Task 4, Subtask A)

Run in Google Colab or locally:
    pip install datasets pandas matplotlib
    python task2_dataset.py

Outputs (in ./data and ./reports):
    data/tweeteval_sentiment_{train,validation,test}.csv  - frozen local copy of the splits
    reports/dataset_summary.txt                           - sizes, class counts, text-length stats
    reports/class_distribution.png                        - bar chart of labels per split
    reports/sample_tweets.csv                             - 20 random tweets per class (train) to read by hand
Copy the numbers from dataset_summary.txt into your dataset section.
"""

import datetime
import os
import re

import matplotlib.pyplot as plt
import pandas as pd
from datasets import load_dataset

DATASET_ID = "cardiffnlp/tweet_eval"
CONFIG = "sentiment"
SPLITS = ["train", "validation", "test"]
SEED = 42

os.makedirs("data", exist_ok=True)
os.makedirs("reports", exist_ok=True)

# 1. Load the official splits
ds = load_dataset(DATASET_ID, CONFIG)
label_names = ds["train"].features["label"].names  # ['negative', 'neutral', 'positive']

# Record which exact version was downloaded, for reproducibility
try:
    revision = ds["train"].info.version
except Exception:
    revision = "unknown"
download_date = datetime.date.today().isoformat()

frames = {}
for split in SPLITS:
    df = ds[split].to_pandas()
    df["label_name"] = df["label"].map(dict(enumerate(label_names)))
    df.to_csv(f"data/tweeteval_sentiment_{split}.csv", index=False)
    frames[split] = df

# 2. Summary statistics
lines = []
lines.append(f"Dataset: {DATASET_ID} / {CONFIG}")
lines.append(f"Downloaded: {download_date}   Version info: {revision}")
lines.append(f"Labels: {dict(enumerate(label_names))}")
lines.append("")

url_re = re.compile(r"http\S+")
for split, df in frames.items():
    n = len(df)
    lines.append(f"== {split}: {n} tweets")
    counts = df["label_name"].value_counts().reindex(label_names)
    for name, c in counts.items():
        lines.append(f"   {name:<9} {c:>6}  ({c / n:.1%})")
    words = df["text"].str.split().str.len()
    lines.append(f"   words per tweet: mean {words.mean():.1f}, median {words.median():.0f}, max {words.max()}")
    lines.append(f"   tweets containing '@user': {df['text'].str.contains('@user').mean():.1%}")
    lines.append(f"   tweets containing a URL: {df['text'].str.contains(url_re).mean():.1%}")
    lines.append(f"   tweets containing '#': {df['text'].str.contains('#').mean():.1%}")
    lines.append(f"   empty or whitespace-only: {(df['text'].str.strip() == '').sum()}")
    lines.append(f"   exact duplicate texts within split: {df['text'].duplicated().sum()}")
    lines.append("")

# Overlap between splits (possible leakage)
train_set = set(frames["train"]["text"])
for split in ["validation", "test"]:
    overlap = frames[split]["text"].isin(train_set).sum()
    lines.append(f"{split} tweets whose exact text also appears in train: {overlap}")

summary = "\n".join(lines)
with open("reports/dataset_summary.txt", "w") as f:
    f.write(summary)
print(summary)

# 3. Class distribution chart
dist = pd.DataFrame(
    {split: frames[split]["label_name"].value_counts(normalize=True).reindex(label_names) for split in SPLITS}
)
ax = (dist * 100).T.plot(kind="bar", figsize=(7, 4), rot=0)
ax.set_ylabel("Share of tweets (%)")
ax.set_title("TweetEval sentiment: class distribution per split")
ax.legend(title="Label")
plt.tight_layout()
plt.savefig("reports/class_distribution.png", dpi=200)

# 4. Random sample to read by hand (feeds preprocessing decisions in Task 3)
sample = (
    frames["train"]
    .groupby("label_name", group_keys=False)
    .apply(lambda g: g.sample(n=min(20, len(g)), random_state=SEED))
)
sample[["label_name", "text"]].to_csv("reports/sample_tweets.csv", index=False)
print("\nSaved data/, reports/dataset_summary.txt, reports/class_distribution.png, reports/sample_tweets.csv")
