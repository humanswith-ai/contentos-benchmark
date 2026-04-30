# Changelog

## [1.1.0] — 2026-05-01

### Added
- **17-fixture AEO regression corpus** (was 6) covering EN+RU edge cases:
  habr-style code blocks, vc.ru-style case studies, dzen-friendly
  listicles, RU FAQ, ТАСС-style press releases, RU AI-flavored slop,
  EN press release, EN lead magnet checklist. Each fixture pinned
  to actual scorer output with ±8 tolerance. See
  `tests/test_aeo_regression_corpus.py`.
- **HTML/markdown parity test** for `_score_structured_elements` —
  ensures scorer detects both markdown lists/tables AND raw HTML
  `<ol>/<ul>/<li>/<table>` markers (max of either count). Prevents
  regression where stripped-HTML inputs falsely scored 0.
- **6th engine profile** in `aeo_per_engine`: **Yandex Дзен** with
  RU-tuned weights (named_entities=20 highest, citation_markers=4
  lowest, anti_slop=12). Validates RU content scoring distinctly
  from Google AI Overview's RU mode.
- **Per-engine A/B discrimination harness** (`scripts/per_engine_ab_harness.py`):
  19 synthetic profiles tested → all 6 engines distinguishable
  (0 collapsed pairs at <1pt tolerance), 8/8 axis-dominance tests
  pass. Confirms weights produce real differentiation.
- **50-claim factcheck golden corpus** (`data/factcheck_l5_golden.jsonl`):
  25 TRUE + 25 FALSE balanced across 11 categories with source URLs
  for human verification. KG-lite baseline: 42% resolution at $0,
  TRUE precision 1.000, accuracy on decided 100%.
- **KG-lite L0.5 factcheck shortcut layer** (`content_os/kg_lite.py`):
  23 curated entities × 64 facts (AI labs, SaaS staples, Russian
  B2B, key people, regulations). Cheap dict-lookup pre-filter for
  factcheck pipeline.
- **Calibration v2.0 corpus harvest scripts**:
  - `scripts/harvest_wikipedia_human.py` (RU+EN featured + random)
  - `scripts/harvest_arxiv_academic.py` (cs.CL/cs.LG/cs.AI abstracts)
  - `scripts/harvest_news_rss.py` (RBC/Vedomosti/Kommersant + AP/BBC/Reuters)
  - All comply with publisher-canonical URL discipline (no fabricated URLs).
- **Drift detector** (`scripts/brief_quality_drift_check.py`): monthly
  cron-driven brief quality regression alarm. Compares per-type
  median against pinned baseline, alerts on >0.5pt drop OR <7
  absolute median.

### Fixed
- KG-lite word-boundary regression: fact value 'GPT' substring-matched
  'ChatGPT' in claim, returned false-TRUE. Added `\b` lookarounds +
  min length 4 in fact-value matching. Eliminates false-positive
  KG-VERIFIED on phrase-overlap.
- `_score_structured_elements` HTML detection: scorer was markdown-only,
  causing extraction-loss artifacts (curl + tag-strip → 0 even on
  list-rich source). Now detects max(markdown, HTML) for `<ol>/<ul>/
  <li>/<table>`.

### Methodology refinements
- **Per-engine validation on 5 published HWAI articles** documented
  ranking change after methodology fix:
  iter 8 (HTML stripped → struct=0): ChatGPT > AIO > Gemini > Perplexity > Copilot
  iter 10 (proper markdown via trafilatura): AIO > Gemini > ChatGPT > Perplexity > Copilot
  Confirms structured_elements weight contributes ~7pt mean across all engines.
- **Auto-apply gating thresholds** for factcheck rewrite suggestions
  (deferred for production, methodology documented in
  `notes/contentos_factcheck_l5_golden_baseline_2026-05-01.md` of the
  upstream private workspace).

### Regression invariants held
- All v1.0.2 baseline numbers preserved:
  - EN OOD AUROC: **0.864** unchanged
  - RU OOD AUROC: **0.846** unchanged
  - EN Adversarial AUROC: **0.998** unchanged
- 23 unit + integration tests pass (`pytest tests/`)
  - 17 AEO regression fixtures
  - 6 HTML/markdown parity tests

### Removed
- Nothing. v1.1 is fully additive over v1.0.2.

## [1.0.2] — 2026-04-29

Initial public release. See `README.md` for headline metrics and
reproduction steps.
