#!/usr/bin/env python3
"""v2.0 corpus — Stage C: merge all expansion files + original CORPUS,
dedup by text hash, validate per-cell distribution, export.

Output:
  corpus/v2_combined_full.jsonl       — full v2 corpus (training + test)
  corpus/v2_train_split.jsonl         — 80% training (random per cell)
  corpus/v2_test_split.jsonl          — 20% held-out test
"""
from __future__ import annotations
import glob, hashlib, json, random, sys
from collections import Counter, defaultdict
from pathlib import Path

random.seed(42)
CORPUS_DIR = Path(__file__).resolve().parents[1] / "corpus"
SCRIPTS_DIR = Path(__file__).resolve().parent


def load_original_corpus() -> list[dict]:
    """Pull the 44-text hardcoded CORPUS from eval_ensemble_corpus.py."""
    sys.path.insert(0, str(SCRIPTS_DIR))
    try:
        from eval_ensemble_corpus import CORPUS  # type: ignore
    except Exception:
        # On Mac (no detectors) the import may fail mid-module; parse manually
        return []
    out = []
    for label, lang, expected, genre, text in CORPUS:
        out.append({
            "lang": lang, "expected": expected, "genre": genre,
            "text": text, "source": f"original_corpus_44:{label}",
            "label": label,
        })
    return out


def load_expansion_files() -> list[dict]:
    """All v2_*.jsonl + smoke_expansion_*.jsonl (excludes merged outputs)."""
    out = []
    patterns = [
        CORPUS_DIR / "v2_ai_samples_*.jsonl",
        CORPUS_DIR / "v2_human_samples_*.jsonl",
        CORPUS_DIR / "v25_*.jsonl",
        CORPUS_DIR / "smoke_expansion_ai_*.jsonl",
        CORPUS_DIR / "smoke_expansion_human_*.jsonl",
        CORPUS_DIR / "smoke_expansion_human_humanswith_promo_*.jsonl",
        CORPUS_DIR / "smoke_expansion_weak_slots_*.jsonl",
        CORPUS_DIR / "smoke_expansion_ru_creative_extra_*.jsonl",
        CORPUS_DIR / "smoke_expansion_ru_explainer_ai_*.jsonl",
    ]
    for p in patterns:
        for fpath in glob.glob(str(p)):
            for ln in open(fpath):
                ln = ln.strip()
                if not ln:
                    continue
                try:
                    rec = json.loads(ln)
                    if all(k in rec for k in ("lang", "genre", "text")):
                        if "expected" not in rec:
                            rec["expected"] = "ai" if rec.get("label") == 1 else "human"
                        out.append(rec)
                except Exception:
                    continue
    return out


def main() -> int:
    orig = load_original_corpus()
    exp = load_expansion_files()
    print(f"original 44-text corpus: {len(orig)} records")
    print(f"expansion files:         {len(exp)} records")

    all_recs = orig + exp
    # dedup by text hash (collapse whitespace)
    seen = set()
    unique = []
    for r in all_recs:
        h = hashlib.md5(
            (r["text"][:500].strip()).encode("utf-8", errors="ignore")
        ).hexdigest()
        if h in seen:
            continue
        seen.add(h)
        # length filter
        if len(r["text"]) < 200 or len(r["text"]) > 4000:
            continue
        unique.append(r)
    print(f"after dedup + length filter: {len(unique)} records")

    # Per-cell distribution
    cell = Counter((r["lang"], r["genre"], r["expected"]) for r in unique)
    print()
    print(f"{'lang':4s} {'genre':12s} {'human':>6s} {'ai':>6s} {'gap_h':>6s} {'gap_a':>6s}")
    print("-" * 50)
    cells = set((l, g) for l, g, _ in cell.keys())
    for lang, genre in sorted(cells):
        nh = cell.get((lang, genre, "human"), 0)
        na = cell.get((lang, genre, "ai"), 0)
        gh = max(0, 25 - nh); ga = max(0, 25 - na)
        flag = "✅" if (nh >= 10 and na >= 10) else "⚠️"
        print(f"{flag} {lang:2s}  {genre:12s} {nh:>6d} {na:>6d} {gh:>6d} {ga:>6d}")
    print()

    # 2026-04-29 rule: globally shuffle BEFORE writing, so any timeout-cut
    # streaming-eval has balanced classes. See
    # .claude/rules/shuffle-eval-corpus-before-streaming.md
    random.shuffle(unique)

    # write combined
    full_path = CORPUS_DIR / "v2_combined_full.jsonl"
    with full_path.open("w") as fh:
        for r in unique:
            # normalize keys for downstream
            out = {
                "lang": r["lang"],
                "expected": r["expected"],
                "genre": r["genre"],
                "text": r["text"],
                "source": r.get("source", "unknown"),
                "label": 1 if r["expected"] == "ai" else 0,
            }
            fh.write(json.dumps(out, ensure_ascii=False) + "\n")
    print(f"  → {full_path}  ({full_path.stat().st_size:,} bytes)")

    # split train/test 80/20 per cell
    by_cell = defaultdict(list)
    for r in unique:
        by_cell[(r["lang"], r["genre"], r["expected"])].append(r)
    train, test = [], []
    for cell_key, cell_recs in by_cell.items():
        random.shuffle(cell_recs)
        cut = max(1, int(len(cell_recs) * 0.8))
        train.extend(cell_recs[:cut])
        test.extend(cell_recs[cut:])

    train_path = CORPUS_DIR / "v2_train_split.jsonl"
    test_path = CORPUS_DIR / "v2_test_split.jsonl"
    for path, recs in [(train_path, train), (test_path, test)]:
        with path.open("w") as fh:
            for r in recs:
                out = {
                    "lang": r["lang"], "expected": r["expected"],
                    "genre": r["genre"], "text": r["text"],
                    "source": r.get("source", "unknown"),
                    "label": 1 if r["expected"] == "ai" else 0,
                }
                fh.write(json.dumps(out, ensure_ascii=False) + "\n")
    print(f"  → {train_path}  ({len(train)} records)")
    print(f"  → {test_path}   ({len(test)} records)")

    return 0


if __name__ == "__main__":
    sys.exit(main())
