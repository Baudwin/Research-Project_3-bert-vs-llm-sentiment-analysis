"""
Task 3 - Shared preprocessing for all approaches (BERT, zero-shot LLM, few-shot LLM)

Principle: minimal cleaning. Transformers and LLMs work best on natural text, so we only
repair encoding damage and normalise a few tokens. We do NOT remove stop words, punctuation,
hashtags, emoticons or slang, do NOT stem, and do NOT change any label.

Run after task2_dataset.py (needs data/tweeteval_sentiment_*.csv):
    pip install pandas transformers
    python task3_preprocess.py

Outputs:
    data/clean_{train,validation,test}.csv   - columns: text_raw, text, label, label_name
    reports/preprocessing_report.txt         - how often each rule fired + token lengths
"""

import html
import re

import pandas as pd

SPLITS = ["train", "validation", "test"]

# Literal escape sequences left in the text, e.g. "Sept," or "I’m"
UNICODE_ESCAPE = re.compile(r"\\u([0-9a-fA-F]{4})")
URL = re.compile(r"https?://\S+|www\.\S+")
MULTI_QUOTES = re.compile(r'"{2,}')
SMART_QUOTES = {"‘": "'", "’": "'", "“": '"', "”": '"'}
WHITESPACE = re.compile(r"\s+")


def preprocess(text: str, counts: dict | None = None) -> str:
    """Apply the shared preprocessing rules to one tweet. Optionally count which rules changed it."""

    def apply(name, func, value):
        new = func(value)
        if counts is not None and new != value:
            counts[name] = counts.get(name, 0) + 1
        return new

    t = text
    # 1. Decode literal \uXXXX escapes (e.g. , -> ",", ’ -> "'")
    t = apply("unicode_escapes", lambda s: UNICODE_ESCAPE.sub(lambda m: chr(int(m.group(1), 16)), s), t)
    # 2. Decode HTML entities (e.g. &amp; -> &, &lt; -> <)
    t = apply("html_entities", html.unescape, t)
    # 2b. Remove backslash-escaping from quotes (\" -> ")
    t = apply("escaped_quotes", lambda s: s.replace('\\"', '"'), t)
    # 3. Normalise curly quotes to straight quotes
    t = apply("smart_quotes", lambda s: "".join(SMART_QUOTES.get(c, c) for c in s), t)
    # 4. Collapse runs of quote marks left over from CSV export ("""" -> ")
    t = apply("repeated_quotes", lambda s: MULTI_QUOTES.sub('"', s), t)
    # 5. Remove a stray quote mark at the very start or end when it is unbalanced
    def strip_stray(s):
        s = s.strip()
        if s.count('"') % 2 == 1:
            if s.startswith('"'):
                s = s[1:]
            elif s.endswith('"'):
                s = s[:-1]
        return s
    t = apply("stray_edge_quote", strip_stray, t)
    # 6. Replace URLs with a placeholder, the same convention TweetEval uses for user names
    t = apply("urls", lambda s: URL.sub("http", s), t)
    # 7. Normalise whitespace
    t = apply("whitespace", lambda s: WHITESPACE.sub(" ", s).strip(), t)
    return t


def main():
    lines = ["Shared preprocessing report", ""]
    for split in SPLITS:
        df = pd.read_csv(f"data/tweeteval_sentiment_{split}.csv", keep_default_na=False)
        counts = {}
        df["text_raw"] = df["text"]
        df["text"] = [preprocess(t, counts) for t in df["text_raw"]]
        changed = (df["text"] != df["text_raw"]).sum()
        df[["text_raw", "text", "label", "label_name"]].to_csv(f"data/clean_{split}.csv", index=False)

        lines.append(f"== {split}: {len(df)} tweets, {changed} changed ({changed / len(df):.1%})")
        for rule, c in sorted(counts.items(), key=lambda x: -x[1]):
            lines.append(f"   {rule:<18} {c:>6}")
        lines.append(f"   empty after cleaning: {(df['text'] == '').sum()}")
        lines.append("")

    # Token lengths for BERT, to choose max_length
    try:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained("bert-base-uncased")
        for split in SPLITS:
            df = pd.read_csv(f"data/clean_{split}.csv", keep_default_na=False)
            n_tok = df["text"].map(lambda s: len(tok(s)["input_ids"]))
            lines.append(
                f"BERT tokens ({split}): mean {n_tok.mean():.1f}, 95th pct {n_tok.quantile(0.95):.0f}, "
                f"max {n_tok.max()}, over 128: {(n_tok > 128).sum()}"
            )
    except Exception as e:  # tokenizer not installed or no internet
        lines.append(f"(Token length check skipped: {e})")

    # A few before/after examples for the report
    df = pd.read_csv("data/clean_train.csv", keep_default_na=False)
    examples = df[df["text"] != df["text_raw"]].head(8)
    lines.append("\nExamples (train):")
    for _, r in examples.iterrows():
        lines.append(f"  BEFORE: {r['text_raw']}")
        lines.append(f"  AFTER:  {r['text']}\n")

    report = "\n".join(lines)
    with open("reports/preprocessing_report.txt", "w") as f:
        f.write(report)
    print(report)


if __name__ == "__main__":
    main()
