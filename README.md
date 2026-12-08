# SMS Spam Classifier

Detects spam SMS messages using classic NLP (TF-IDF + Linear SVM) and compares it with a fine-tuned DistilBERT transformer.
Built step by step: exploration and experiments in notebooks, final code in an installable Python package with a training pipeline and CLI.

## Results (held-out test set, 776 messages, used once)

| Model | Precision | Recall | F1 | False alarms | Missed spam | Size |
|---|---|---|---|---|---|---|
| **Linear SVM** (TF-IDF + hand features, tuned) | 0.989 | 0.949 | **0.969** | 1 | 5 | 784 KB |
| DistilBERT (fine-tuned, 3 epochs, GPU) | 0.989 | 0.939 | 0.963 | 1 | 6 | 257 MB |

**Production choice: Linear SVM.** It matches DistilBERT within one message, while being ~330× smaller, CPU-only,
fully reproducible and explainable through its feature weights.

## Dataset
[UCI SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) (CC BY 4.0) — 5,574 English SMS messages labelled ham/spam.

- 403 exact duplicates removed **before** splitting (to avoid train/test leakage) → 5,171 messages
- 87.4% ham / 12.6% spam → accuracy is misleading (always predicting "ham" scores 87.4%), so models are judged on spam precision, recall and F1
- Stratified 70 / 15 / 15 split (3,619 / 776 / 776), fixed seed

![Class balance](reports/figures/01_class_balance.png)

## Approach

| Step | Notebook | Key decisions |
|---|---|---|
| Data & EDA | `01_data-and-eda` | `QUOTE_NONE` parsing (default CSV quoting merges rows), deduplication, stratified split |
| Text cleaning | `02_text-preprocessing` | Decode HTML entities; replace URLs, emails, money, phone numbers and numbers with tokens (`phonetoken` appears in 76% of spam, 0% of ham); map dataset placeholders like `<#>` to the same tokens |
| Features | `03_feature-extraction` | Word TF-IDF (1–2 grams, cleaned text) + character n-gram TF-IDF (3–5, raw text) + 7 scaled hand features (digits, length, URLs, currency, `!`, `...`, uppercase ratio) |
| Classic models | `04_classic-models` | Naive Bayes vs Logistic Regression vs Linear SVM; SVM best (CV F1 0.956 ± 0.007) |
| Tuning | `05_evaluation-and-tuning` | Grid search on `C` and class weights; decision threshold −0.2 chosen on validation |
| Transformer | `06_transformer-distilbert` | Fine-tuned `distilbert-base-uncased` on an RTX 4050 (~70 s, 1.8 GB VRAM); final test comparison |

Stopwords were deliberately **kept**: the strongest ham signals are personal words like *my, me, ok, so*.

## Project structure

```
├── config/params.yaml          # paths, seed, split ratios, model settings
├── notebooks/                  # 01–06: exploration and experiments
├── src/sms_spam/               # installable package
│   ├── config.py               # loads params.yaml, project paths
│   ├── cli.py                  # train / predict commands
│   ├── data/                   # download, load, deduplicate, split
│   ├── features/               # clean_text, feature pipeline
│   ├── models/                 # classic model builder, prediction
│   └── pipelines/              # end-to-end training pipeline
├── data/                       # raw / interim / processed (git-ignored)
├── models/                     # saved models (git-ignored)
└── reports/figures/
```

## Setup

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[notebooks,dev]"
```

For notebook 06 (DistilBERT, NVIDIA GPU), first install the CUDA build of PyTorch, then the NLP extras:

```powershell
pip install torch --index-url https://download.pytorch.org/whl/cu130
pip install -e ".[nlp-gpu]"
```

## Usage

Train the classic model from scratch (downloads the data, splits, trains, evaluates on test, saves model + metadata):

```powershell
python -m sms_spam.cli train
```

Classify messages:

```powershell
python -m sms_spam.cli predict --text "WINNER!! You have won a £1000 prize. Call 09061701444 now" "Are we still meeting at 6?"
```

```
spam  +1.315  WINNER!! You have won a £1000 prize. Call 09061701444 now
ham   -1.426  Are we still meeting at 6?
```

The score is the SVM decision value; messages above the threshold (−0.2, in `params.yaml`) are spam.

## Known limitations
- **Dataset shift:** the data is from ~2011 and contains no legitimate automated messages (delivery updates, bank alerts, OTPs).
  The model learned "URL → spam", so a genuine message like *"Your order has shipped, track at www…"* is flagged as spam.
  Test scores can't reveal this because the test set comes from the same data; fixing it needs more modern training data.
- **Missed spam** tends to have no phone numbers or money amounts and reads like normal chat.
- English only; the DistilBERT model is trained in the notebook but not exposed in the CLI.