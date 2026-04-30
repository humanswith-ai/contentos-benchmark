# Calibration corpus

Corpus is hosted on Hugging Face Datasets:

**https://huggingface.co/datasets/Humanswith-ai/contentos-preprint**

The HF dataset contains:

- `paper.pdf` / `paper.html` / `paper.md` — full preprint
- `figures/` — 4 figures × 2 formats (PNG + SVG)
- `REPRODUCIBILITY.md` — methodology summary
- v2.5 corpus (803 records, 18 cells, MIT-licensed where original
  source allows)

To download corpus into this repo for local evaluation:

```bash
pip install huggingface_hub
python -c "
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id='Humanswith-ai/contentos-preprint',
    repo_type='dataset',
    local_dir='./corpus/hf',
    allow_patterns=['*.jsonl', 'paper.md', 'REPRODUCIBILITY.md'],
)
"
```

## Corpus composition (v2.5, 2026-04-30)

| Cell | n_h | n_a |
|---|---|---|
| en/academic | 15 | 26 |
| en/business | 15 | 29 |
| en/casual | 0 | 30 |
| en/creative | 14 | 30 |
| en/explainer | 18 | 30 |
| en/formal | 15 | 30 |
| en/legal | 15 | 30 |
| en/promo | 12 | 25 |
| en/technical | 15 | 30 |
| ru/academic | 15 | 35 |
| ru/business | 21 | 35 |
| ru/casual | 0 | 34 |
| ru/creative | 15 | 35 |
| ru/explainer | 9 | 35 |
| ru/formal | 15 | 35 |
| ru/legal | 14 | 35 |
| ru/promo | 17 | 29 |
| ru/technical | 10 | 35 |
| **TOTAL** | **235** | **568** |

15/18 cells balanced (n_h ≥ 10). Casual cells (en/casual, ru/casual)
remain weak; Wikipedia and humanswith.ai sources don't have
conversational register. Future v3.0 will add Reddit + pikabu pre-2022
captures via the Wayback Machine.

## Data licenses

Underlying source datasets retain their original licenses:

- HC3 (en, ru) — CC-BY-NC-4.0
- AINL-Eval-2025 — CC-BY-SA-4.0
- ai-text-detection-pile — CC-BY-4.0
- Wikipedia — CC-BY-SA-4.0
- humanswith.ai — © Humanswith.ai, used under fair use for research

Aggregation methodology is MIT-licensed (see top-level `LICENSE`).
