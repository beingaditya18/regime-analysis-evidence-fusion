#!/usr/bin/env python3
"""Unit tests for Task 1: Hedging-vs.-Gating Phase Boundary (Proposition 1A & Theorem 1B)."""

from __future__ import annotations

import math
import sys
from pathlib import Path
import numpy as np
import pytest

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from run_task1_phase_boundary import (
    cluster_variances,
    compute_eps_star,
    gauss_hermite_2d_expectations,
    mc_verify_theorem1,
    sigmoid,
)


def test_log_odds_additivity_and_pointwise_risk_dominance():
    """Verify exact log-odds additivity logit(p_A) = logit(p_e) + logit(p_i) and Proposition 1A."""
    rng = np.random.default_rng(42)
    cv = cluster_variances(0.80)
    z_e = rng.normal(0.0, 1.5, size=5000)
    z_i = rng.normal(0.0, 1.5, size=5000)
    z_pool = cv["w_e"] * z_e + cv["w_i"] * z_i
    mu = 0.80
    logit_A = 2.0 * mu * z_pool / cv["v_pool"]
    logit_e = 2.0 * mu * z_e / cv["v_e"]
    logit_i = 2.0 * mu * z_i / cv["v_i"]
    # Exact log-odds additivity (explaining why p_A can exceed max(p_e, p_i) when clusters agree)
    assert np.allclose(logit_A, logit_e + logit_i, atol=1e-12)
    p_A = sigmoid(logit_A)
    p_e = sigmoid(logit_e)
    p_i = sigmoid(logit_i)
    p_min = np.minimum(p_e, p_i)
    p_max = np.maximum(p_e, p_i)

    for c_fp in (1.0, 4.0):
        RB0 = np.maximum(p_A, p_max)
        RB1 = np.maximum(c_fp * (1.0 - p_A), c_fp * (1.0 - p_min))
        assert np.all(RB0 <= 1.0 + 1e-12)
        assert np.all(RB1 <= c_fp + 1e-12)
        # Proposition 1A: when gamma <= w_g, r_CMCH <= r_gate pointwise
        for gamma, w_g in [(0.5, 0.5), (0.4, 0.8), (1.0, 1.0)]:
            RC = np.minimum((1.0 - gamma) * p_A + gamma * RB0, (1.0 - gamma) * c_fp * (1.0 - p_A) + gamma * RB1)
            RG = np.minimum((1.0 - w_g) * p_A + w_g * 1.0, (1.0 - w_g) * c_fp * (1.0 - p_A) + w_g * c_fp)
            assert np.all(RC <= RG + 1e-12)


def test_eps_star_algebraic_limits():
    """Verify exact closed-form Theorem 1B boundary limits and monotonicity in pi."""
    S, D = 0.08, 0.02
    assert compute_eps_star(0.0, S, D) == pytest.approx(0.0)
    assert compute_eps_star(1.0, S, D) == pytest.approx(1.0)
    # Exact zero-crossing check: (1-pi)*eps*S - pi*(1-eps)*D == 0
    for pi in (0.10, 0.25, 0.40, 0.60):
        es = compute_eps_star(pi, S, D)
        assert abs((1.0 - pi) * es * S - pi * (1.0 - es) * D) < 1e-12
    # Strict monotonicity in pi when S > 0, D > 0
    vals = [compute_eps_star(pi, S, D) for pi in (0.10, 0.25, 0.40, 0.60)]
    assert all(vals[i] < vals[i + 1] for i in range(len(vals) - 1))
    # Degenerate dominance cases
    assert compute_eps_star(0.30, 0.05, -0.01) == 0.0
    assert compute_eps_star(0.30, -0.01, 0.05) == 1.0


def test_gauss_hermite_matches_monte_carlo():
    """Verify 64-point Gauss-Hermite expectations match 200k-sample MC within 0.006."""
    c_fp, rho, pi, eps, tau, gamma, w_g = 4.0, 0.80, 0.40, 0.20, 0.50, 0.90, 1.0
    gh = gauss_hermite_2d_expectations(c_fp, rho, tau, gamma=gamma, w_g=w_g, n_gh=64)
    th_r_gate = (1.0 - pi) * (1.0 - eps) * gh["clean"]["r_A"] + pi * eps * gh["conf"]["r_A"] \
                + (1.0 - pi) * eps * gh["clean"]["r_G"] + pi * (1.0 - eps) * gh["conf"]["r_G"]
    th_r_cmch = (1.0 - pi) * (1.0 - eps) * gh["clean"]["r_A"] + pi * eps * gh["conf"]["r_A"] \
                + (1.0 - pi) * eps * gh["clean"]["r_C"] + pi * (1.0 - eps) * gh["conf"]["r_C"]
    th_delta_sel = (1.0 - pi) * eps * gh["S_clean"] - pi * (1.0 - eps) * gh["D_conf"]

    mc = mc_verify_theorem1(c_fp, rho, pi, eps, tau, gamma=gamma, w_g=w_g, n_mc=200_000, seed=991)
    assert abs(th_r_gate - mc["mc_E_r_gate"]) < 0.003
    assert abs(th_r_cmch - mc["mc_E_r_cmch"]) < 0.003
    assert abs(th_delta_sel - mc["mc_delta_sel"]) < 0.006
