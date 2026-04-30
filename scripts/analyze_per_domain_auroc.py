#!/usr/bin/env python3
"""Per-domain AUROC probe — split smoke battery by genre and compute AUROC per slice.

Identifies where the ensemble is weak relative to other genres. Justifies
per-domain calibration if AUROC gap > 0.05 between best and worst genre.

Usage:
    python3 scripts/analyze_per_domain_auroc.py services/ml-services-hwai/eval_v17_final_2026-04-22.csv

Or any CSV from eval_ensemble_corpus.py with columns:
    label, lang, expected, genre, ensemble_score,
    ai_detect_score, radar_score, binoculars_score, desklib_score
"""
from __future__ import annotations
import csv, sys
from collections import defaultdict
from pathlib import Path


def auroc(scores_pos: list[float], scores_neg: list[float]) -> float | None:
    """Mann-Whitney U / |P| / |N|. AUROC = P(pos > neg)."""
    if not scores_pos or not scores_neg:
        return None
    wins = ties = 0
    for sp in scores_pos:
        for sn in scores_neg:
            if sp > sn: wins += 1
            elif sp == sn: ties += 1
    return (wins + 0.5 * ties) / (len(scores_pos) * len(scores_neg))


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__); return 2
    path = Path(sys.argv[1])
    rows = list(csv.DictReader(path.open()))
    print(f"\nLoaded {len(rows)} rows from {path.name}\n")

    # Bucket by (lang, genre)
    detectors = ["ensemble_score", "ai_detect_score", "radar_score",
                 "binoculars_score", "desklib_score"]
    buckets = defaultdict(lambda: {"pos": defaultdict(list), "neg": defaultdict(list)})
    for r in rows:
        lang, genre = r["lang"], r.get("genre", "?")
        truth = r["expected"]
        for d in detectors:
            try:
                s = float(r[d])
            except (ValueError, KeyError):
                continue
            key = "pos" if truth == "ai" else "neg"
            buckets[(lang, genre)][key][d].append(s)

    # Per-(lang, genre, detector) AUROC
    print(f"{'lang':4s} {'genre':12s} {'n_h':4s} {'n_a':4s} | "
          + " ".join(f"{d.replace('_score',''):>10s}" for d in detectors))
    print("-" * 100)

    per_genre_ensemble = {}
    for (lang, genre), bb in sorted(buckets.items()):
        n_human = len(bb["neg"]["ensemble_score"])
        n_ai    = len(bb["pos"]["ensemble_score"])
        if n_human == 0 and n_ai == 0:
            continue
        auroc_per_d = []
        for d in detectors:
            a = auroc(bb["pos"][d], bb["neg"][d])
            auroc_per_d.append(f"{a:.3f}" if a is not None else "  n/a")
        print(f"{lang:4s} {genre:12s} {n_human:4d} {n_ai:4d} | " + " ".join(f"{v:>10s}" for v in auroc_per_d))
        if (n_human > 0 and n_ai > 0):
            per_genre_ensemble[(lang, genre)] = auroc(
                bb["pos"]["ensemble_score"], bb["neg"]["ensemble_score"])

    # Aggregate per-lang
    print()
    for lang in ["en", "ru"]:
        all_pos, all_neg = [], []
        for (l, _), bb in buckets.items():
            if l != lang: continue
            all_pos.extend(bb["pos"]["ensemble_score"])
            all_neg.extend(bb["neg"]["ensemble_score"])
        a = auroc(all_pos, all_neg)
        print(f"  {lang.upper()} overall ensemble AUROC: {a:.3f}  (n_h={len(all_neg)}, n_a={len(all_pos)})")

    # Gap analysis (only genres with both human + AI present)
    valid = {k: v for k, v in per_genre_ensemble.items() if v is not None}
    print("\n=== gap analysis ===")
    if not valid:
        print("  (no genres with both classes present — need richer corpus)")
    else:
        best = max(valid.items(), key=lambda x: x[1])
        worst = min(valid.items(), key=lambda x: x[1])
        gap = best[1] - worst[1]
        print(f"  best:  {best[0][0]:2s} {best[0][1]:12s}  AUROC={best[1]:.3f}")
        print(f"  worst: {worst[0][0]:2s} {worst[0][1]:12s}  AUROC={worst[1]:.3f}")
        print(f"  gap = {gap:.3f}")
        print()
        if gap > 0.05:
            print(f"  ⚠️  per-domain calibration JUSTIFIED (gap > 0.05).")
        else:
            print(f"  ✅ no per-domain calibration needed (gap ≤ 0.05).")

    # Genres with only one class — flag for next corpus expansion
    asymmetric = []
    for (lang, genre), bb in buckets.items():
        n_h = len(bb["neg"]["ensemble_score"])
        n_a = len(bb["pos"]["ensemble_score"])
        if (n_h == 0) != (n_a == 0):
            asymmetric.append((lang, genre, n_h, n_a))
    if asymmetric:
        print("\n=== corpus gaps (only one class present) ===")
        for lang, genre, n_h, n_a in sorted(asymmetric):
            missing = "AI" if n_a == 0 else "human"
            print(f"  {lang:2s} {genre:12s}  has only {'human' if n_a==0 else 'AI'} (n_h={n_h}, n_a={n_a}) → need {missing} samples")

    return 0


if __name__ == "__main__":
    sys.exit(main())
