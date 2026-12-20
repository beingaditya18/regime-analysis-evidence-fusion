#!/usr/bin/env python3
"""Unit tests for Task 1c Box-Inclusion Lemma and Task 2 Derived Bayes-Posterior lambda."""

from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
import pytest

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from run_task1c_diagnostics import verify_box_inclusion_lemma
from run_task2_derived_lambda import derived_lambda_bayes


def test_box_inclusion_lemma_zero_violations():
    rows = verify_box_inclusion_lemma()
    assert len(rows) == 8
    for r in rows:
        assert r["violations_100k"] == 0
        assert r["max_r_in_B1"] <= r["tau"] + 1e-12
        assert r["max_r_in_B0"] <= r["tau"] + 1e-12


def test_derived_lambda_bayes_identities():
    # Exact Bayes posterior values
    pi, eps = 0.35, 0.05
    res = derived_lambda_bayes(np.array([0.0, 1.0]), pi, eps)
    exp_0 = (pi * eps) / (pi * eps + (1.0 - pi) * (1.0 - eps))
    exp_1 = (pi * (1.0 - eps)) / (pi * (1.0 - eps) + (1.0 - pi) * eps)
    assert res[0] == pytest.approx(exp_0, abs=1e-12)
    assert res[1] == pytest.approx(exp_1, abs=1e-12)
    # Bounded in [0, 1] identically (zero clipping saturation for any H >= 2)
    assert np.all((res >= 0.0) & (res <= 1.0))
    # Degenerate noiseless limit eps=0 recovers indicator {0, 1}
    res_clean = derived_lambda_bayes(np.array([0.0, 1.0]), 0.35, 0.0)
    assert res_clean[0] == pytest.approx(0.0, abs=1e-12)
    assert res_clean[1] == pytest.approx(1.0, abs=1e-12)
    # Uninformative detector limit eps -> 0.5 recovers prior pi
    res_uninf = derived_lambda_bayes(np.array([0.0, 1.0]), 0.35, 0.499999)
    assert res_uninf[0] == pytest.approx(0.35, abs=1e-4)
    assert res_uninf[1] == pytest.approx(0.35, abs=1e-4)
