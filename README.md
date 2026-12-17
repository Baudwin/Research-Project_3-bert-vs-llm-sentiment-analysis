# Fine-tuned BERT vs. prompted LLM for tweet sentiment classification

Code for Research Project 3, Master's programme in Applied Informatics, Vytautas Magnus University
(author: Baudwin Abang Titah, supervisor: Prof. Leonidas Sakalauskas).

The project compares **bert-base-uncased fine-tuned on the training data** with **GPT-4o mini used through prompts**
(zero-shot and few-shot) on the three-class sentiment task (negative / neutral / positive) of the
**TweetEval** benchmark, which comes from SemEval-2017 Task 4A.

## Data

The data is not stored here. `task2_dataset.py` downloads it from the Hugging Face Hub
(`cardiffnlp/tweet_eval`, config `sentiment`, licence CC BY 3.0):
45,615 training, 2,000 validation and 12,284 test tweets.

## Scripts (run in this order, in Google Colab)

| Script | What it does | Runtime |
|---|---|---|
| `task2_dataset.py` | Downloads TweetEval sentiment, saves the splits, class distribution and sample tweets | CPU |
| `task3_preprocess.py` | Minimal preprocessing shared by all approaches: repairs encoding damage (unicode escapes, HTML entities, quote marks), replaces URLs with a placeholder, normalises whitespace | CPU |
| `task4_bert_quick.py` | First trial run of BERT (one seed, 2 epochs), used for the progress presentation only | T4 GPU |
| `task4_bert_full.py` | Final BERT experiment: learning-rate search on the validation set, then 3 runs (seeds 42, 43, 44) on the test set | T4 GPU |
| `task5_llm.py` | GPT-4o mini, zero-shot and few-shot (9 training examples; example sets chosen with seeds 42, 7 and 2026) | CPU + OpenAI API |
| `task6_compare.py` | Compares all runs: macro-recall, macro-F1, accuracy, paired bootstrap confidence intervals, McNemar's test, per-class results, error analysis | CPU |

Install the packages with `pip install -r requirements.txt` (most are already in Colab).

`task5_llm.py` needs an OpenAI API key. It reads it from the environment variable `OPENAI_API_KEY`;
in Colab, store it in **Secrets** and never put it in the code.

## Main results (test set, macro-averaged recall)

| Approach | Macro-recall | Macro-F1 | Accuracy |
|---|---|---|---|
| BERT (mean of 3 seeds) | 0.703 ± 0.002 | 0.694 ± 0.003 | 0.696 ± 0.003 |
| GPT-4o mini zero-shot | 0.720 | 0.709 | 0.710 |
| GPT-4o mini few-shot (mean of 3 example sets) | 0.708 ± 0.007 | 0.704 ± 0.013 | 0.708 ± 0.016 |

Zero-shot minus BERT: +0.017 macro-recall, 95% CI [+0.008, +0.026].

## Use of generative AI

The scripts were generated with the AI assistant, and modified by the Author to suit his needs.
The author(Baudwin Abang Titah) ran all scripts in Google Colab and checked their output.
