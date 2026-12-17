"""
Task 5 - ZERO-SHOT AND FEW-SHOT LLM EVALUATION (OpenAI GPT-4o mini)

Classifies the same cleaned test tweets as BERT, in two ways:
    zero-shot : a fixed instruction, no examples
    few-shot  : the same instruction plus 9 labelled examples from the TRAINING set
                (3 per class, drawn with a fixed seed, in a fixed order)
Settings: temperature 0, seed 42, max 5 output tokens. The exact model version the API
reports is recorded. Answers are turned into labels with one fixed rule (see parse_label).

Colab (no GPU needed). Needs data/clean_train.csv and data/clean_test.csv (run task2 and task3 first).
1) Put your OpenAI key in Colab's Secrets panel (key icon on the left) under the name
   OPENAI_API_KEY and switch on "Notebook access". Never paste the key into code or the report.
2) Trial on 100 test tweets (costs about 1 cent):
       !pip install -q openai scikit-learn
       !python task5_llm.py --limit 100
3) Check reports/task5_llm_results.txt (cost estimate, invalid answers), then the full run:
       !python task5_llm.py
   Extra few-shot runs with other example sets (only few-shot, separate files):
       !python task5_llm.py --shot-seed 7
       !python task5_llm.py --shot-seed 2026
   The full run makes about 24,600 requests and takes roughly 30-60 minutes.

Every answer is saved as soon as it arrives (reports/task5_raw_<mode>.csv). Run the script from
a Google Drive folder: if Colab disconnects, running it again skips the tweets already done,
so you never pay twice. A request that keeps failing is left out and retried on the next run.

Outputs (folder reports/):
    task5_prompts.txt                 - the exact prompts and the few-shot examples
    task5_raw_zero.csv / _few.csv     - every API answer: raw text, label, tokens, time
    task5_llm_results.txt             - metrics, per-class results, time and cost
    task5_llm_confusion_zero.png / _few.png
    task5_llm_test_predictions.csv    - one row per test tweet with both predictions
"""

import argparse
import csv
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             ConfusionMatrixDisplay, f1_score, recall_score)

MODEL = "gpt-4o-mini"
PRICE_IN, PRICE_OUT = 0.15, 0.60        # USD per 1M tokens, OpenAI standard rate (check before the report)
TEMPERATURE, API_SEED, MAX_TOKENS = 0, 42, 5
SHOTS_PER_CLASS = 3
WORKERS = 8
LABELS = ["negative", "neutral", "positive"]

SYSTEM = ("You are a sentiment classifier for tweets. Decide whether the tweet expresses negative, "
          "neutral or positive sentiment overall. Answer with exactly one word: negative, neutral or positive.")


def user_msg(text):
    return f"Tweet: {text}\nSentiment:"


def parse_label(raw):
    """Fixed rule: the label words found in the answer (lower case). Exactly one distinct label -> that label;
    none or several -> 'invalid' (counted as a wrong prediction)."""
    found = set(re.findall(r"\b(negative|neutral|positive)\b", (raw or "").lower()))
    return found.pop() if len(found) == 1 else "invalid"


# ---------------- data and prompts ----------------
ap = argparse.ArgumentParser()
ap.add_argument("--limit", type=int, default=None, help="only this many test tweets (a fixed random sample)")
ap.add_argument("--shot-seed", type=int, default=42, help="other value: run ONLY few-shot, with another example set")
ap.add_argument("--dry-run", action="store_true", help="no API calls: random answers, to test the script")
opt = ap.parse_args()
SHOT_SEED = opt.shot_seed
TAG = "" if SHOT_SEED == 42 else f"_seed{SHOT_SEED}"   # file-name suffix for extra example sets
MODES = ["zero", "few"] if SHOT_SEED == 42 else ["few"]

os.makedirs("reports", exist_ok=True)
train = pd.read_csv("data/clean_train.csv", keep_default_na=False)
test = pd.read_csv("data/clean_test.csv", keep_default_na=False).reset_index().rename(columns={"index": "id"})
if opt.limit:
    test = test.sample(n=opt.limit, random_state=0).sort_values("id")

# Few-shot examples: 3 per class from the training set, 5-30 words long, fixed seed; order interleaved by class
pool = train[train["text"].str.split().str.len().between(5, 30)]
shots = [pool[pool.label_name == lab].sample(n=SHOTS_PER_CLASS, random_state=SHOT_SEED) for lab in LABELS]
shots = pd.concat([pd.concat([s.iloc[[i]] for s in shots]) for i in range(SHOTS_PER_CLASS)])
FEW_PREFIX = []
for _, r in shots.iterrows():
    FEW_PREFIX += [{"role": "user", "content": user_msg(r["text"])}, {"role": "assistant", "content": r["label_name"]}]


def messages(mode, text):
    return [{"role": "system", "content": SYSTEM}] + (FEW_PREFIX if mode == "few" else []) + \
           [{"role": "user", "content": user_msg(text)}]


with open(f"reports/task5_prompts{TAG}.txt", "w") as f:
    f.write(f"Model: {MODEL} | temperature {TEMPERATURE} | seed {API_SEED} | max_tokens {MAX_TOKENS} | example seed {SHOT_SEED}\n\n")
    f.write("SYSTEM MESSAGE:\n" + SYSTEM + "\n\nUSER MESSAGE TEMPLATE:\n" + user_msg("{tweet}") + "\n\n")
    f.write(f"FEW-SHOT EXAMPLES ({len(shots)}, from the training set, given as user/assistant turns in this order):\n")
    for _, r in shots.iterrows():
        f.write(f"  [{r['label_name']}] {r['text']}\n")
    f.write("\nLABEL RULE: lower-case the answer; if exactly one of negative/neutral/positive appears, that is the "
            "label; otherwise the answer is 'invalid' and counts as wrong.\n")

# ---------------- API ----------------
if opt.dry_run:
    rng = np.random.default_rng(0)
else:
    from openai import OpenAI
    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        try:
            from google.colab import userdata
            key = userdata.get("OPENAI_API_KEY")
        except Exception:
            pass
    if not key:
        raise SystemExit("No API key: add OPENAI_API_KEY in Colab's Secrets panel and allow notebook access.")
    client = OpenAI(api_key=key, max_retries=0)


def call(mode, text):
    """One request with retries on rate limits and temporary errors. Returns a result dict."""
    if opt.dry_run:
        return {"raw": str(rng.choice(LABELS + ["Neutral.", "I think positive"])), "in_tok": 60, "out_tok": 1,
                "seconds": 0.0, "model_version": "dry-run", "fingerprint": ""}
    for attempt in range(8):
        try:
            t0 = time.time()
            r = client.chat.completions.create(model=MODEL, messages=messages(mode, text), temperature=TEMPERATURE,
                                               seed=API_SEED, max_tokens=MAX_TOKENS)
            return {"raw": r.choices[0].message.content, "in_tok": r.usage.prompt_tokens,
                    "out_tok": r.usage.completion_tokens, "seconds": time.time() - t0,
                    "model_version": r.model, "fingerprint": r.system_fingerprint or ""}
        except Exception as e:
            name = type(e).__name__
            if name in ("AuthenticationError", "PermissionDeniedError", "NotFoundError", "BadRequestError"):
                raise SystemExit(f"API error that retrying will not fix: {name}: {e}")
            if "insufficient_quota" in str(e):
                raise SystemExit("Your OpenAI credit has run out (insufficient_quota). Add credit and run again.")
            time.sleep(min(60, 2 ** attempt))
    return None


FIELDS = ["id", "raw", "pred", "in_tok", "out_tok", "seconds", "model_version", "fingerprint"]


def run(mode):
    path = f"reports/task5_raw_{mode}{TAG}.csv"
    done = set(pd.read_csv(path)["id"]) if os.path.exists(path) else set()
    todo = test[~test["id"].isin(done)]
    print(f"\n=== {mode}-shot: {len(done & set(test['id']))} already done, {len(todo)} to go ===")
    lock = threading.Lock()
    new_file = not os.path.exists(path)
    f = open(path, "a", newline="")
    w = csv.DictWriter(f, fieldnames=FIELDS)
    if new_file:
        w.writeheader()
    failed, t_start = 0, time.time()
    with ThreadPoolExecutor(WORKERS) as ex:
        futs = {ex.submit(call, mode, row.text): row.id for row in todo.itertuples()}
        for i, fut in enumerate(as_completed(futs), 1):
            res = fut.result()
            if res is None:
                failed += 1
                continue
            with lock:
                w.writerow({"id": futs[fut], "pred": parse_label(res["raw"]), **res})
                if i % 200 == 0:
                    f.flush()
                    rate = i / (time.time() - t_start)
                    print(f"  {i}/{len(todo)} done, about {(len(todo) - i) / rate / 60:.0f} min left")
    f.close()
    if failed:
        print(f"  {failed} requests failed after retries; run the script again to fill them in.")
    return failed


failures = sum(run(m) for m in MODES)

# ---------------- results ----------------
y_all = test.set_index("id")["label"]
out = test[["id", "text", "label", "label_name"]].copy()
lines = [f"TASK 5 - LLM ({MODEL}): {'TRIAL ON ' + str(len(test)) + ' TWEETS' if opt.limit else 'FULL TEST SET'}",
         f"temperature {TEMPERATURE} | seed {API_SEED} | few-shot: {len(shots)} training examples "
         f"({SHOTS_PER_CLASS} per class, example seed {SHOT_SEED})", ""]
total_cost = 0.0
for mode in MODES:
    raw = pd.read_csv(f"reports/task5_raw_{mode}{TAG}.csv", keep_default_na=False)
    raw = raw[raw["id"].isin(test["id"])].drop_duplicates("id").set_index("id")
    ids = [i for i in test["id"] if i in raw.index]
    y = y_all.loc[ids].to_numpy()
    p = raw.loc[ids, "pred"].map({l: i for i, l in enumerate(LABELS)}).fillna(-1).astype(int).to_numpy()
    out[f"llm_{mode}"] = out["id"].map(raw["pred"])
    out[f"llm_{mode}_raw"] = out["id"].map(raw["raw"])
    cost = (raw.loc[ids, "in_tok"].sum() * PRICE_IN + raw.loc[ids, "out_tok"].sum() * PRICE_OUT) / 1e6
    total_cost += cost
    secs = raw.loc[ids, "seconds"].astype(float)
    versions = ", ".join(sorted(set(raw.loc[ids, "model_version"])))
    lines += [
        f"{mode.upper()}-SHOT  ({len(ids)} of {len(test)} tweets answered; model version: {versions})",
        f"  Macro-recall {recall_score(y, p, labels=[0, 1, 2], average='macro'):.3f} | "
        f"macro-F1 {f1_score(y, p, labels=[0, 1, 2], average='macro'):.3f} | accuracy {accuracy_score(y, p):.3f}",
        f"  Invalid answers: {(p == -1).sum()} (counted as wrong)",
        f"  Tokens: {raw.loc[ids, 'in_tok'].sum():,} in, {raw.loc[ids, 'out_tok'].sum():,} out | "
        f"cost ${cost:.4f} (= ${1000 * cost / max(len(ids), 1):.4f} per 1,000 tweets)",
        f"  Time per request: mean {secs.mean():.3f} s, median {secs.median():.3f} s (one request at a time each)",
        classification_report(y, p, labels=[0, 1, 2], target_names=LABELS, digits=3, zero_division=0),
    ]
    cm = confusion_matrix(y, p, labels=[0, 1, 2])
    ConfusionMatrixDisplay(cm, display_labels=LABELS).plot(cmap="Blues", values_format="d")
    plt.title(f"{MODEL}, {mode}-shot - test set")
    plt.tight_layout()
    plt.savefig(f"reports/task5_llm_confusion_{mode}{TAG}.png", dpi=200)
    plt.close()

lines.append(f"TOTAL COST so far for these tweets: ${total_cost:.4f}")
if opt.limit:
    lines.append(f"Estimated cost for all 12,284 test tweets: ${total_cost * 12284 / len(test):.2f}")
if failures:
    lines.append(f"WARNING: {failures} requests failed; run the script again to fill them in.")
lines.append(f"Prices used: ${PRICE_IN} in / ${PRICE_OUT} out per 1M tokens - check them on OpenAI's pricing page.")
report = "\n".join(lines)
print("\n" + report)
with open(f"reports/task5_llm_results{TAG}.txt", "w") as f:
    f.write(report)
if not opt.limit:
    out.to_csv(f"reports/task5_llm_test_predictions{TAG}.csv", index=False)
print(f"\nSaved results in reports/. Send me task5_llm_results{TAG}.txt, task5_prompts{TAG}.txt "
      f"and task5_llm_test_predictions{TAG}.csv.")
