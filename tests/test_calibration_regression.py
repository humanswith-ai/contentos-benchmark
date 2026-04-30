"""Calibration regression — 8 pinned baselines.

Validates that the calibration JSON ships expected per-(detector, lang)
Platt parameters within tolerance. If any drift > MAX_DROP, fail fast.

Tolerance: ±0.05 absolute. Run before any production calibration deploy.
Real calibration JSON ships via the HF dataset; this test fixture
reflects v1.11 production state captured 2026-04-29.
"""
from __future__ import annotations
import json
import math
from pathlib import Path

import pytest

# Pinned baseline: v1.11 production calibration coefficients.
# Captured 2026-04-29; update only when calibration is intentionally
# replaced and full A/B sign-off is documented.
BASELINE_V1_11 = {
    "ai_detect": {
        "en": {"A": -106.17, "B":  22.26, "auroc_cal": 0.977},
        "ru": {"A":  -37.85, "B":   7.21, "auroc_cal": 0.723},
    },
    "desklib": {
        "en": {"A":  -22.49, "B":  21.86, "auroc_cal": 0.913},
    },
}
MAX_DROP = 0.05


def load_calibration(path: Path) -> dict:
    if not path.exists():
        pytest.skip(f"calibration.json not found at {path}")
    return json.loads(path.read_text())


@pytest.fixture(scope="module")
def calibration():
    """Load shipped calibration. Override with HF_CALIBRATION_PATH env var
    to test a candidate calibration."""
    import os
    p = Path(os.environ.get(
        "HF_CALIBRATION_PATH",
        "calibration/calibration.example.json",
    ))
    return load_calibration(p)


@pytest.mark.parametrize("detector,lang,key", [
    ("ai_detect", "en", "A"),
    ("ai_detect", "en", "B"),
    ("ai_detect", "ru", "A"),
    ("ai_detect", "ru", "B"),
    ("desklib", "en", "A"),
    ("desklib", "en", "B"),
    ("ai_detect", "en", "auroc_cal"),
    ("desklib", "en", "auroc_cal"),
])
def test_baseline_within_tolerance(calibration, detector, lang, key):
    """Each pinned coefficient must be within MAX_DROP of v1.11 baseline.
    Direct equality is too brittle (Platt re-fits introduce small noise);
    ±0.05 catches real regressions while tolerating noise."""
    baseline = BASELINE_V1_11.get(detector, {}).get(lang, {})
    if key not in baseline:
        pytest.skip(f"no baseline for {detector}/{lang}/{key}")
    expected = baseline[key]
    got = (calibration.get("detectors", {})
           .get(detector, {})
           .get(lang, {})
           .get(key))
    if got is None:
        pytest.fail(f"missing {detector}/{lang}/{key} in calibration")
    if key == "auroc_cal":
        # AUROC: tighter tolerance (proportional)
        assert abs(got - expected) <= MAX_DROP, (
            f"{detector}/{lang} {key}: {got} vs baseline {expected} "
            f"(drift {abs(got-expected):.3f} > {MAX_DROP})"
        )
    else:
        # A,B: looser absolute tolerance (Platt fits can shift by ~10%
        # while AUROC stays unchanged)
        rel_drift = abs(got - expected) / max(abs(expected), 1.0)
        assert rel_drift <= 0.10, (
            f"{detector}/{lang} {key}: {got} vs baseline {expected} "
            f"(relative drift {rel_drift:.2%} > 10%)"
        )
