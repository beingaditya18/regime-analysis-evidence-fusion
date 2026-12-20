#!/usr/bin/env python3
"""Unit tests for Task 2b (bit-exact reconciliation, exact data-dependent Bayes posterior,
hull coverage monotonicity) and Task 3 (exact non-identifiability iso-contour density identity).
"""

import json
import math
from pathlib import Path
import sys
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from run_task1b_diagnostics import cluster_variances
from run_task2b_complete import data_dependent_lambda_binary
from run_task3_nonidentifiability import alpha_opp, exact_predictive_density


def test_task2b_bit_exact_reconciliation():
    t2b = json.loads((REPO_ROOT / "results/task2b_complete.json").read_text())
    for cname, v in t2b["item0_and_1_canonical_k4_reconciled"].items():
        assert v["bit_exact_max_diff"] < 1e-12, f"{cname} mismatch: {v['bit_exact_max_diff']}"


def test_data_dependent_lambda_bounds_and_symmetry():
    cv = cluster_variances(0.80)
    z_e = np.array([1.5, -1.5, 0.0, 2.0])
    z_i = np.array([1.5, 1.5, 0.0, -2.0])
    s_hat = np.array([0.0, 1.0, 1.0, 0.0])
    lam = data_dependent_lambda_binary(z_e, z_i, s_hat, cv["v_e"], cv["v_i"], 0.80, 0.40, 0.10, 0.80, 0.0)
    assert np.all((lam >= 0.0) & (lam <= 1.0))
    # Opposite signs with S_hat=1 must yield strictly higher posterior than same signs with S_hat=0
    assert lam[1] > lam[0]
    # Sign-flip symmetry: (-z_e, -z_i) must produce identical lambda_data
    lam_neg = data_dependent_lambda_binary(-z_e, -z_i, s_hat, cv["v_e"], cv["v_i"], 0.80, 0.40, 0.10, 0.80, 0.0)
    assert np.allclose(lam, lam_neg, atol=1e-14)


def test_hull_coverage_monotonic_in_p_ind():
    t2b = json.loads((REPO_ROOT / "results/task2b_complete.json").read_text())
    rows = t2b["item2_hull_coverage_vs_p_ind_flip"]
    marg_covs = [r["hull_cov_marginal_all"] for r in rows]
    assert marg_covs[0] > 0.9999
    assert all(marg_covs[i] > marg_covs[i + 1] for i in range(len(marg_covs) - 1))


def test_task3_exact_iso_contour_density_identity():
    cv = cluster_variances(0.80)
    g_e, g_i = np.meshgrid(np.linspace(-2.5, 2.5, 41), np.linspace(-2.5, 2.5, 41))
    p_echo = 0.80
    for a0 in (0.16, 0.24, 0.32):
        pi_A, pind_A = a0 / p_echo, 0.0
        pi_B, pind_B = a0 / 0.50, 0.50
        assert abs(alpha_opp(pi_A, p_echo, pind_A) - alpha_opp(pi_B, p_echo, pind_B)) < 1e-15
        dA = exact_predictive_density(g_e, g_i, cv["v_e"], cv["v_i"], 0.80, pi_A, p_echo, pind_A)
        dB = exact_predictive_density(g_e, g_i, cv["v_e"], cv["v_i"], 0.80, pi_B, p_echo, pind_B)
        assert float(np.max(np.abs(dA - dB))) < 1e-15
