# Evaluation scripts

## Files

- **`eval_ensemble_corpus.py`** — runs the ensemble against a corpus
  (smoke battery built-in OR your own labeled JSONL). Streaming CSV +
  per-(lang, detector) AUROC computation.
- **`analyze_per_domain_auroc.py`** — post-process a CSV from above
  and print per-(lang, genre) AUROC. Used for stratified analysis.
- **`v2_merge_corpus.py`** — combine multiple expansion JSONL files
  into a single deduplicated, shuffled corpus suitable for streaming
  eval.

## Setup

```bash
# Install
pip install -r ../requirements.txt

# Configure ml-services-hwai endpoint
export ML_SERVICES_URL=http://your-ml-host:3300
export ML_SERVICES_API_KEY=cqa_your_key
```

## Smoke run

```bash
python eval_ensemble_corpus.py
# reads built-in 44-text hand-curated CORPUS, prints results
```

## Full run on your own labeled corpus

```bash
python eval_ensemble_corpus.py \\
  --from-cal-test corpus/your_labeled.jsonl \\
  --parallel 4
# JSONL format: {"label": 0|1, "lang": "en"|"ru", "source": "<genre>",
#                 "text": "..."}
```

Output:

- `/tmp/eval_ensemble_<UTC>.csv` — per-sample scores (streaming;
  partial-tolerant if eval times out)
- `/tmp/eval_ensemble_<UTC>.json` — per-(lang, detector) AUROC + Brier

## Per-genre stratified analysis

```bash
python analyze_per_domain_auroc.py /tmp/eval_ensemble_<UTC>.csv
```

Reports per-(lang, genre) AUROC for each detector + ensemble. Flags
slots with class imbalance and per-genre calibration gaps.
