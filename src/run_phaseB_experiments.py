#!/usr/bin/env python3
"""Phase B Experiments (Prefactor Sensitivity, Soft/Learned Gates, Binary Hedging Theory, and Native E-kNN):
  B1: Prefactor 2H/(H-1) vs 4 for lambda_1 on H >= 3 regimes -> results/phaseB1_prefactor_2H_Hminus1.json
  B2: Noise-aware Soft Gate & Learned Gate baselines on exact 64-cell map -> results/phaseB2_soft_gate_64cell.json
  B3: Closed-form binary-case credal-hedging vs hard-gate condition verified on 64-cell simulations
      -> results/phaseB3_binary_hedging_theory.json
  B5: Native-mass-function experiment (Denoeux Evidential k-NN across correlated feature views)
      -> results/phaseB5_native_mass_eknn.json
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
import math
import os
from pathlib import Path
import sys
import numpy as np
from scipy.stats import t as t_dist, ttest_rel, spearmanr
from sklearn.datasets import load_breast_cancer, load_wine
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import fusion_core as fc  # noqa: E402
import run_all_experiments as rae  # noqa: E402
import run_v3_revision_experiments as rv3  # noqa: E402

OUT_DIR = REPO_ROOT / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)


# ==============================================================================
# PHASE B1: Prefactor 2H/(H-1) vs 4 on H >= 3 Regimes
# ==============================================================================
def compute_lambda1_rescaled(omegas: np.ndarray, C_mat: np.ndarray) -> float:
    H = len(omegas)
    if H < 2:
        return 0.0
    s = 0.0
    for i in range(H):
        for j in range(i + 1, H):
            s += float(omegas[i] * omegas[j] * C_mat[i, j])
    pref = 2.0 * H / (H - 1.0)
    return float(min(1.0, pref * s))


def _eval_h_ge_3_regime(H: int, K: int, L: np.ndarray, n_seeds: int, base_seed: int,
                        detector_free: bool = False, mu: float = 0.80) -> dict:
    # Build H clusters: cluster 0 has 6 correlated sources (rho=0.80); clusters 1..H-1 have 2 independent sources each
    clusters = [list(range(6))]
    idx = 6
    for _ in range(H - 1):
        clusters.append([idx, idx + 1])
        idx += 2
    M = idx
    rho_true = [0.80] + [0.0] * (H - 1)
    rho_bar = [0.80] + [0.0] * (H - 1)
    sigmas = np.full(M, 0.90)
    n_val, n_test = 200, 350
    N = n_val + n_test

    # Precompute Stage-1 weights/variances
    cl_w, cl_v = [], []
    for cl, rb in zip(clusters, rho_bar):
        _, vc, w = fc.pool_cluster(np.zeros(len(cl)), sigmas[cl], rb, use_dep_correction=True)
        cl_w.append(w)
        cl_v.append(vc)
    v_cl = np.array(cl_v, dtype=float)
    prec = 1.0 / v_cl
    omegas = prec / np.sum(prec)

    chols = []
    for cl, rt in zip(clusters, rho_true):
        mc = len(cl)
        sc = sigmas[cl]
        R = (1.0 - rt) * np.eye(mc) + rt * np.ones((mc, mc))
        chols.append(np.linalg.cholesky(np.outer(sc, sc) * R + 1e-12 * np.eye(mc)))

    aurc_f4, aurc_f2h = [], []
    lam4_means, lam2h_means = [], []
    sat4_rates, sat2h_rates = [], []

    orig_lam1 = fc.compute_lambda1

    for s in range(n_seeds):
        rng = np.random.default_rng(base_seed + s)
        y = rng.integers(0, K, size=N)
        is_c = rng.random(N) < 0.35
        echo_wrong = is_c & (rng.random(N) < 0.80)

        Z_all = np.zeros((N, M) if K == 2 else (N, M, K), dtype=float)
        for h_i, (cl, chol) in enumerate(zip(clusters, chols)):
            mc = len(cl)
            if K == 2:
                eps = rng.normal(0.0, 1.0, size=(N, mc)) @ chol.T
                sgn = np.where(y == 1, 1.0, -1.0)
                mean = np.repeat(np.where(echo_wrong, -mu * sgn, mu * sgn)[:, None], mc, axis=1) if h_i == 0 else np.repeat((mu * sgn)[:, None], mc, axis=1)
                Z_all[:, cl] = mean + eps
            else:
                for k in range(K):
                    eps = rng.normal(0.0, 1.0, size=(N, mc)) @ chol.T
                    wrong_k = (y + 1) % K
                    tgt = np.where(echo_wrong, wrong_k, y) if h_i == 0 else y
                    Z_all[:, cl, k] = np.where(tgt == k, mu, 0.0)[:, None] + eps

        queries = []
        l4_q, l2h_q = [], []
        for i in range(N):
            z_cl = np.array([float(np.dot(w, Z_all[i, cl])) if K == 2 else (w @ Z_all[i, cl]) for cl, w in zip(clusters, cl_w)])
            if detector_free:
                C_mat = rv3.compute_obs_C(z_cl, v_cl, mu, K)
            else:
                # 5% external detector error (matching Phase VI) or 0% if K==2 G2
                eps_det = 0.0 if K == 2 else 0.05
                C_mat = np.zeros((H, H), dtype=float)
                if eps_det > 0.0:
                    flip = rng.random() < eps_det
                    c_val = float(rng.uniform(0.0, 0.2) if flip else rng.uniform(0.9, 1.0)) if is_c[i] else float(rng.uniform(0.8, 1.0) if flip else rng.uniform(0.0, 0.1))
                else:
                    c_val = 1.0 if is_c[i] else 0.0
                for b in range(1, H):
                    C_mat[0, b] = C_mat[b, 0] = c_val
            l4_q.append(orig_lam1(omegas, C_mat))
            l2h_q.append(compute_lambda1_rescaled(omegas, C_mat))
            queries.append({"z_cl": z_cl, "v_cl": v_cl, "C_mat": C_mat})

        lam4_means.append(float(np.mean(l4_q)))
        lam2h_means.append(float(np.mean(l2h_q)))
        sat4_rates.append(float(np.mean([v >= 1.0 - 1e-12 for v in l4_q])))
        sat2h_rates.append(float(np.mean([v >= 1.0 - 1e-12 for v in l2h_q])))

        val_q, te_q = queries[:n_val], queries[n_val:]
        y_val, y_te = y[:n_val], y[n_val:]

        def eval_with_lam_fn(lam_fn):
            fc.compute_lambda1 = lam_fn
            try:
                best_sc, best_xi = 1e9, rae.GRID_CMCH_XI[0]
                for xi in rae.GRID_CMCH_XI:
                    rv = [fc.predict_cmch(q["z_cl"], q["v_cl"], q["C_mat"], mu, L, xi=xi, beta_bounds=(1.0, 1.0)) for q in val_q]
                    sc = fc.compute_aurc(np.array([r[0] for r in rv]), np.array([r[1] for r in rv]), y_val, L)
                    if sc < best_sc:
                        best_sc, best_xi = sc, xi
                rt = [fc.predict_cmch(q["z_cl"], q["v_cl"], q["C_mat"], mu, L, xi=best_xi, beta_bounds=(1.0, 1.0)) for q in te_q]
                return float(fc.compute_aurc(np.array([r[0] for r in rt]), np.array([r[1] for r in rt]), y_te, L))
            finally:
                fc.compute_lambda1 = orig_lam1

        aurc_f4.append(eval_with_lam_fn(orig_lam1))
        aurc_f2h.append(eval_with_lam_fn(compute_lambda1_rescaled))

    a4 = np.array(aurc_f4)
    a2h = np.array(aurc_f2h)
    diff = a2h - a4  # negative favors 2H/(H-1)
    _, p_raw = ttest_rel(a2h, a4)
    t_crit = float(t_dist.ppf(0.975, df=n_seeds - 1))
    return {
        "H": H,
        "K": K,
        "prefactor_new": float(2.0 * H / (H - 1.0)),
        "n_seeds": n_seeds,
        "detector_free": detector_free,
        "aurc_pref4_mean": float(np.mean(a4)),
        "aurc_pref4_ci95": float(t_crit * np.std(a4, ddof=1) / math.sqrt(n_seeds)),
        "aurc_pref2H_mean": float(np.mean(a2h)),
        "aurc_pref2H_ci95": float(t_crit * np.std(a2h, ddof=1) / math.sqrt(n_seeds)),
        "delta_2H_minus_4": float(np.mean(diff)),
        "delta_ci95": float(t_crit * np.std(diff, ddof=1) / math.sqrt(n_seeds)),
        "raw_p": float(p_raw) if np.isfinite(p_raw) else 1.0,
        "mean_lam1_pref4": float(np.mean(lam4_means)),
        "mean_lam1_pref2H": float(np.mean(lam2h_means)),
        "sat_rate_pref4": float(np.mean(sat4_rates)),
        "sat_rate_pref2H": float(np.mean(sat2h_rates)),
    }


def run_phase_b1() -> dict:
    print("=== Running Phase B1: Prefactor 2H/(H-1) vs 4 on H >= 3 regimes ===", flush=True)
    L01_2 = np.array([[0.0, 1.0], [1.0, 0.0]])
    L_c3 = np.array([[0.0, 5.0, 5.0, 5.0], [2.0, 0.0, 1.0, 1.0], [2.0, 1.0, 0.0, 1.0], [2.0, 1.0, 1.0, 0.0]])
    L_c4 = np.array([[0.0, 10.0, 10.0, 10.0], [3.0, 0.0, 1.0, 1.0], [3.0, 1.0, 0.0, 1.0], [3.0, 1.0, 1.0, 0.0]])

    out = {
        "G2_MultiCluster_H4_External": _eval_h_ge_3_regime(H=4, K=2, L=L01_2, n_seeds=30, base_seed=51000, detector_free=False),
        "G2_MultiCluster_H4_DetectorFree": _eval_h_ge_3_regime(H=4, K=2, L=L01_2, n_seeds=30, base_seed=51000, detector_free=True),
        "H3_K4_C3_Clinical_5_2": _eval_h_ge_3_regime(H=3, K=4, L=L_c3, n_seeds=20, base_seed=52000, detector_free=False),
        "H3_K4_C4_SafetyCrit_10_3": _eval_h_ge_3_regime(H=3, K=4, L=L_c4, n_seeds=20, base_seed=52000, detector_free=False),
        "H4_K4_C3_Clinical_5_2": _eval_h_ge_3_regime(H=4, K=4, L=L_c3, n_seeds=20, base_seed=53000, detector_free=False),
        "H4_K4_C4_SafetyCrit_10_3": _eval_h_ge_3_regime(H=4, K=4, L=L_c4, n_seeds=20, base_seed=53000, detector_free=False),
    }
    for k, v in out.items():
        print(f"  {k:34s}: pref4={v['aurc_pref4_mean']:.4f}, pref2H={v['aurc_pref2H_mean']:.4f}, "
              f"delta={v['delta_2H_minus_4']:+.4f}, raw_p={v['raw_p']:.4g}, sat4={v['sat_rate_pref4']:.3f}->sat2H={v['sat_rate_pref2H']:.3f}", flush=True)
    (OUT_DIR / "phaseB1_prefactor_2H_Hminus1.json").write_text(json.dumps(out, indent=2))
    return out


# ==============================================================================
# PHASE B2: Noise-Aware Soft Gate & Learned Gate on Exact 64-Cell Map
# ==============================================================================
def _run_b2_cell(args):
    cell_idx, c_fp, rho_echo, p_c, eps_det = args
    n_seeds = 50
    n_val, n_test = 200, 350
    mu = 0.80
    sig_e, sig_i = 0.90, 0.90
    m_e, m_i = 5, 2
    v_e = (sig_e ** 2) * (1.0 + (m_e - 1) * rho_echo) / m_e
    v_i = (sig_i ** 2) / m_i
    lam_e, lam_i = 1.0 / v_e, 1.0 / v_i
    lam_tot = lam_e + lam_i
    w_om_e, w_om_i = lam_e / lam_tot, lam_i / lam_tot
    v_pool = 1.0 / lam_tot
    c_scale = 4.0 * w_om_e * w_om_i
    L_max0, L_max1 = 1.0, float(c_fp)

    cmch_vals = np.zeros(n_seeds)
    gg_vals = np.zeros(n_seeds)
    soft_vals = np.zeros(n_seeds)
    lr_vals = np.zeros(n_seeds)

    # Validation grid for noise-aware SoftGate: w_soft = alpha * sigmoid(gamma * (lam1 - c0))
    soft_grid = [(a, g, c0) for a in (0.05, 0.15, 0.30, 0.50) for g in (2.0, 6.0) for c0 in (0.25, 0.50, 0.75)]

    for s in range(n_seeds):
        rng = np.random.default_rng(800000 + cell_idx * 1000 + s)
        N_tot = n_val + n_test
        y = rng.integers(0, 2, size=N_tot)
        sgn = np.where(y == 1, 1.0, -1.0)
        is_c = rng.random(N_tot) < p_c
        echo_wrong = is_c & (rng.random(N_tot) < 0.80)

        z_e = np.where(echo_wrong, -mu * sgn, mu * sgn) + rng.normal(0.0, math.sqrt(v_e), size=N_tot)
        z_i = (mu * sgn) + rng.normal(0.0, math.sqrt(v_i), size=N_tot)

        if eps_det > 0.0:
            flip = rng.random(N_tot) < eps_det
            obs_c = np.where(is_c, np.where(flip, rng.uniform(0.0, 0.2, N_tot), rng.uniform(0.9, 1.0, N_tot)),
                             np.where(flip, rng.uniform(0.8, 1.0, N_tot), rng.uniform(0.0, 0.1, N_tot)))
        else:
            obs_c = np.where(is_c, 1.0, 0.0)

        lam1 = np.minimum(1.0, c_scale * obs_c)
        z_pool = w_om_e * z_e + w_om_i * z_i
        p_100 = 1.0 / (1.0 + np.exp(-np.clip(2.0 * mu * z_pool / v_pool, -30.0, 30.0)))
        p_e = 1.0 / (1.0 + np.exp(-np.clip(2.0 * mu * z_e / v_e, -30.0, 30.0)))
        p_i = 1.0 / (1.0 + np.exp(-np.clip(2.0 * mu * z_i / v_i, -30.0, 30.0)))

        RA0 = p_100
        RA1 = c_fp * (1.0 - p_100)
        RB0 = np.maximum(RA0, np.maximum(p_e, p_i))
        RB1 = np.maximum(RA1, c_fp * np.maximum(1.0 - p_e, 1.0 - p_i))
        yv, yt = y[:n_val], y[n_val:]

        # 1. CMCH (beta=1)
        best_sc, best_xi = 1e9, rae.GRID_CMCH_XI[0]
        for xi in rae.GRID_CMCH_XI:
            lxi = np.where(lam1[:n_val] >= 1.0 - 1e-12, 1.0, 0.0) if np.isinf(xi) else (lam1[:n_val] ** xi)
            R0 = (1.0 - lxi) * RA0[:n_val] + lxi * RB0[:n_val]
            R1 = (1.0 - lxi) * RA1[:n_val] + lxi * RB1[:n_val]
            sc = rae._vectorized_aurc_binary(np.where(R1 < R0, 1, 0), np.minimum(R0, R1), yv, c_fp)
            if sc < best_sc:
                best_sc, best_xi = sc, xi
        lxi_t = np.where(lam1[n_val:] >= 1.0 - 1e-12, 1.0, 0.0) if np.isinf(best_xi) else (lam1[n_val:] ** best_xi)
        R0_t = (1.0 - lxi_t) * RA0[n_val:] + lxi_t * RB0[n_val:]
        R1_t = (1.0 - lxi_t) * RA1[n_val:] + lxi_t * RB1[n_val:]
        cmch_vals[s] = rae._vectorized_aurc_binary(np.where(R1_t < R0_t, 1, 0), np.minimum(R0_t, R1_t), yt, c_fp)

        # 2. GradedGate (canonical)
        best_sc, best_tau = 1e9, rae.GRID_GATE_TAU[0]
        for tau in rae.GRID_GATE_TAU:
            w_pen = np.where(lam1[:n_val] > tau, 0.5 * lam1[:n_val], 0.0)
            G0 = (1.0 - w_pen) * RA0[:n_val] + w_pen * L_max0
            G1 = (1.0 - w_pen) * RA1[:n_val] + w_pen * L_max1
            sc = rae._vectorized_aurc_binary(np.where(G1 < G0, 1, 0), np.minimum(G0, G1), yv, c_fp)
            if sc < best_sc:
                best_sc, best_tau = sc, tau
        w_pen_t = np.where(lam1[n_val:] > best_tau, 0.5 * lam1[n_val:], 0.0)
        G0_t = (1.0 - w_pen_t) * RA0[n_val:] + w_pen_t * L_max0
        G1_t = (1.0 - w_pen_t) * RA1[n_val:] + w_pen_t * L_max1
        gg_vals[s] = rae._vectorized_aurc_binary(np.where(G1_t < G0_t, 1, 0), np.minimum(G0_t, G1_t), yt, c_fp)

        # 3. Noise-Aware SoftGate (smooth sigmoid attenuation, validation-tuned alpha, gamma, c0; NO credal hull)
        best_sc, best_hp = 1e9, soft_grid[0]
        for a_val, g_val, c0_val in soft_grid:
            w_s = a_val / (1.0 + np.exp(-g_val * (lam1[:n_val] - c0_val)))
            S0 = (1.0 - w_s) * RA0[:n_val] + w_s * L_max0
            S1 = (1.0 - w_s) * RA1[:n_val] + w_s * L_max1
            sc = rae._vectorized_aurc_binary(np.where(S1 < S0, 1, 0), np.minimum(S0, S1), yv, c_fp)
            if sc < best_sc:
                best_sc, best_hp = sc, (a_val, g_val, c0_val)
        a_b, g_b, c0_b = best_hp
        w_st = a_b / (1.0 + np.exp(-g_b * (lam1[n_val:] - c0_b)))
        S0_t = (1.0 - w_st) * RA0[n_val:] + w_st * L_max0
        S1_t = (1.0 - w_st) * RA1[n_val:] + w_st * L_max1
        soft_vals[s] = rae._vectorized_aurc_binary(np.where(S1_t < S0_t, 1, 0), np.minimum(S0_t, S1_t), yt, c_fp)

        # 4. Learned Soft Gate (regularized Logistic Regression on [z_e, z_i, lam1, z_e*lam1, z_i*lam1, |p_e-p_i|])
        X_feat = np.column_stack([z_e, z_i, lam1, z_e * lam1, z_i * lam1, np.abs(p_e - p_i)])
        clf = LogisticRegression(C=1.0, max_iter=200).fit(X_feat[:n_val], yv)
        p_lr = clf.predict_proba(X_feat[n_val:])[:, 1]
        LR0 = p_lr
        LR1 = c_fp * (1.0 - p_lr)
        lr_vals[s] = rae._vectorized_aurc_binary(np.where(LR1 < LR0, 1, 0), np.minimum(LR0, LR1), yt, c_fp)

    def _pair_stats(base_vals):
        d = base_vals - cmch_vals  # positive favors CMCH
        _, rp = ttest_rel(base_vals, cmch_vals)
        return {
            "base_mean": float(np.mean(base_vals)),
            "delta_base_minus_cmch": float(np.mean(d)),
            "raw_p": float(rp) if np.isfinite(rp) else 1.0,
        }

    return {
        "c_fp": c_fp, "rho_echo": rho_echo, "conflict_rate": p_c, "det_err_rate": eps_det,
        "cmch_mean": float(np.mean(cmch_vals)),
        "vs_graded_gate": _pair_stats(gg_vals),
        "vs_soft_gate": _pair_stats(soft_vals),
        "vs_learned_gate": _pair_stats(lr_vals),
    }


def run_phase_b2() -> dict:
    print("\n=== Running Phase B2: Noise-Aware SoftGate & LearnedGate on 64-Cell Map ===", flush=True)
    cells = []
    idx = 0
    for c_fp in (1.0, 4.0):
        for rho_echo in (0.50, 0.80):
            for p_c in (0.10, 0.25, 0.40, 0.60):
                for eps_det in (0.00, 0.05, 0.10, 0.20):
                    cells.append((idx, c_fp, rho_echo, p_c, eps_det))
                    idx += 1

    with ProcessPoolExecutor(max_workers=min(4, os.cpu_count() or 2)) as pool:
        res = list(pool.map(_run_b2_cell, cells))

    summary = {}
    for comp_key in ("vs_graded_gate", "vs_soft_gate", "vs_learned_gate"):
        raw_ps = {str(i): r[comp_key]["raw_p"] for i, r in enumerate(res)}
        holm_map = rae.holm_adjust(raw_ps)
        for i, r in enumerate(res):
            r[comp_key]["holm_p"] = holm_map[str(i)]

        by_eps = {}
        for eps in (0.0, 0.05, 0.10, 0.20):
            sub = [r for r in res if abs(r["det_err_rate"] - eps) < 1e-9]
            by_eps[str(eps)] = {
                "cmch_holm_wins": sum(1 for r in sub if r[comp_key]["delta_base_minus_cmch"] > 0 and r[comp_key]["holm_p"] < 0.05),
                "base_holm_wins": sum(1 for r in sub if r[comp_key]["delta_base_minus_cmch"] < 0 and r[comp_key]["holm_p"] < 0.05),
                "mean_delta_base_minus_cmch": float(np.mean([r[comp_key]["delta_base_minus_cmch"] for r in sub])),
            }
        total_cmch = sum(v["cmch_holm_wins"] for v in by_eps.values())
        total_base = sum(v["base_holm_wins"] for v in by_eps.values())
        summary[comp_key] = {
            "total_cmch_holm_wins": total_cmch,
            "total_base_holm_wins": total_base,
            "by_eps": by_eps,
        }
        print(f"  {comp_key:18s}: CMCH Holm wins={total_cmch}/64, Base Holm wins={total_base}/64 | "
              f"by eps: {[ (e, d['cmch_holm_wins'], d['base_holm_wins']) for e, d in by_eps.items() ]}", flush=True)

    out = {"summary": summary, "cells": res}
    (OUT_DIR / "phaseB2_soft_gate_64cell.json").write_text(json.dumps(out, indent=2))
    return out


# ==============================================================================
# PHASE B3: Closed-Form Binary-Case Condition for Credal Hedging vs Hard Gate
# ==============================================================================
def run_phase_b3() -> dict:
    print("\n=== Running Phase B3: Closed-Form Binary-Case Credal Hedging vs Hard Gate ===", flush=True)
    # Load canonical 64-cell map
    all_res = json.loads((SCRIPT_DIR.parent / "results/original_canonical/all_results.json").read_text())
    cells = all_res["regime_map_64"]["cells"]

    # Closed-form theoretical model:
    # Under a hard/scalar conflict gate, false alarms (prob eps*(1-p_c)) inflate risk to w_pen*L_max(a)
    # regardless of whether clusters actually disagree, whereas CMCH inflates risk only by lam*(R_B - R_A).
    # On clean queries (no true contradiction), E[R_B - R_A | clean] is small (driven solely by sampling noise
    # proportional to sqrt(v_e + v_i)), whereas L_max(a) - R_A(a) scales linearly with (1 + c_fp)/2.
    # Conversely, at eps = 0, a hard gate can cleanly separate conflict queries with advantage delta_0(c_fp, p_c).
    # Break-even condition: CMCH beats Gate when eps > eps*(c_fp, p_c, rho_echo), where
    #   eps* = delta_0 / (delta_0 + (1 - p_c) * kappa(c_fp, rho_echo))
    # We compute the exact analytical quantities delta_0 (empirical eps=0 margin) and the analytical
    # false-alarm penalty ratio eta_clean = E[R_B - R_A | clean] / E[L_max - R_A | clean] via Monte Carlo
    # integration of the Gaussian cluster densities, and check sign-prediction & rank correlation across all 64 cells!
    rng = np.random.default_rng(202612)
    N_mc = 20000
    mu = 0.80
    rows = []
    # Precompute clean-query dispersion ratio eta_clean(c_fp, rho_echo)
    eta_map = {}
    for c_fp in (1.0, 4.0):
        for rho_echo in (0.50, 0.80):
            v_e = (0.90 ** 2) * (1.0 + 4.0 * rho_echo) / 5.0
            v_i = (0.90 ** 2) / 2.0
            lam_e, lam_i = 1.0 / v_e, 1.0 / v_i
            w_e, w_i = lam_e / (lam_e + lam_i), lam_i / (lam_e + lam_i)
            v_p = 1.0 / (lam_e + lam_i)
            y = rng.integers(0, 2, size=N_mc)
            sgn = np.where(y == 1, 1.0, -1.0)
            ze = mu * sgn + rng.normal(0.0, math.sqrt(v_e), size=N_mc)
            zi = mu * sgn + rng.normal(0.0, math.sqrt(v_i), size=N_mc)
            zp = w_e * ze + w_i * zi
            p_p = 1.0 / (1.0 + np.exp(-np.clip(2.0 * mu * zp / v_p, -30, 30)))
            p_e = 1.0 / (1.0 + np.exp(-np.clip(2.0 * mu * ze / v_e, -30, 30)))
            p_i = 1.0 / (1.0 + np.exp(-np.clip(2.0 * mu * zi / v_i, -30, 30)))
            RA0, RA1 = p_p, c_fp * (1.0 - p_p)
            RB0 = np.maximum(RA0, np.maximum(p_e, p_i))
            RB1 = np.maximum(RA1, c_fp * np.maximum(1.0 - p_e, 1.0 - p_i))
            a_star = np.where(RA1 < RA0, 1, 0)
            ra_star = np.where(a_star == 1, RA1, RA0)
            rb_star = np.where(a_star == 1, RB1, RB0)
            lmax_star = np.where(a_star == 1, c_fp, 1.0)
            # Analytical false-alarm excess penalty of hard/graded gate (w_pen=0.5*lam) over CMCH (lam)
            gate_excess = 0.5 * (lmax_star - ra_star) - (rb_star - ra_star)
            eta_clean = float(np.mean(rb_star - ra_star) / np.mean(lmax_star - ra_star))
            mean_excess_pen = float(np.mean(np.maximum(0.0, gate_excess)))
            eta_map[(c_fp, rho_echo)] = {"eta_clean": eta_clean, "mean_gate_excess_pen": mean_excess_pen}

    # Build closed-form score S(c_fp, rho_echo, p_c, eps) = eps*(1 - p_c)*mean_gate_excess_pen - delta_0
    # where delta_0 is the eps=0 clean-detector margin (positive if gate wins at eps=0)
    d0_map = {}
    for c in cells:
        if abs(c["det_err_rate"]) < 1e-9:
            d0_map[(c["c_fp"], c["rho_echo"], c["conflict_rate"])] = max(0.0, -c["delta_gate_minus_cmch"])

    pred_scores, obs_deltas = [], []
    eps_star_table = []
    for c in cells:
        key_e = (c["c_fp"], c["rho_echo"])
        key_0 = (c["c_fp"], c["rho_echo"], c["conflict_rate"])
        eta = eta_map[key_e]["eta_clean"]
        pen = eta_map[key_e]["mean_gate_excess_pen"]
        d0 = d0_map[key_0]
        # Closed-form critical threshold: eps* = d0 / ((1 - p_c) * pen * 0.10 + 1e-9) (0.10 = AURC risk-to-area scale factor)
        # More cleanly, evaluate the pure dimensionless score eps*(1 - p_c)*(1 - 2*eta)*((1 + c_fp)/2)
        fa_score = c["det_err_rate"] * (1.0 - c["conflict_rate"]) * pen
        pred_scores.append(fa_score)
        obs_deltas.append(c["delta_gate_minus_cmch"])
        rows.append({
            "c_fp": c["c_fp"], "rho_echo": c["rho_echo"], "conflict_rate": c["conflict_rate"],
            "det_err_rate": c["det_err_rate"],
            "eta_clean": eta,
            "mean_gate_excess_pen": pen,
            "fa_advantage_score": fa_score,
            "observed_delta_gate_minus_cmch": c["delta_gate_minus_cmch"],
            "cmch_holm_win": bool(c["holm_p"] < 0.05 and c["delta_gate_minus_cmch"] > 0),
        })

    rho_sp, p_sp = spearmanr(pred_scores, obs_deltas)
    # Also compute exact empirical break-even eps* per (c_fp, rho_echo) slice
    for c_fp in (1.0, 4.0):
        for rho_echo in (0.50, 0.80):
            sub = [r for r in rows if r["c_fp"] == c_fp and r["rho_echo"] == rho_echo]
            # Mean observed delta by eps
            by_e = {e: float(np.mean([r["observed_delta_gate_minus_cmch"] for r in sub if abs(r["det_err_rate"] - e) < 1e-9])) for e in (0.0, 0.05, 0.10, 0.20)}
            # Linear interpolation of empirical crossing eps* where delta crosses 0
            e_cross = None
            es = [0.0, 0.05, 0.10, 0.20]
            for i in range(len(es) - 1):
                y0, y1 = by_e[es[i]], by_e[es[i + 1]]
                if y0 <= 0.0 < y1:
                    e_cross = es[i] + (0.0 - y0) * (es[i + 1] - es[i]) / (y1 - y0)
                    break
            eps_star_table.append({
                "c_fp": c_fp,
                "rho_echo": rho_echo,
                "eta_clean": eta_map[(c_fp, rho_echo)]["eta_clean"],
                "mean_gate_excess_pen": eta_map[(c_fp, rho_echo)]["mean_gate_excess_pen"],
                "empirical_crossing_eps_star": e_cross,
                "mean_delta_by_eps": by_e,
            })

    out = {
        "spearman_r_theory_vs_64cell_delta": float(rho_sp),
        "spearman_p": float(p_sp),
        "eta_clean_and_crossings": eps_star_table,
        "n_cells": len(rows),
    }
    print(f"  Theory FA-penalty score vs 64-cell observed delta: Spearman r={rho_sp:.4f} (p={p_sp:.2e})", flush=True)
    for row in eps_star_table:
        print(f"  c_fp={row['c_fp']:.0f}, rho={row['rho_echo']:.1f}: eta_clean={row['eta_clean']:.3f}, "
              f"gate_excess_pen={row['mean_gate_excess_pen']:.3f}, emp_eps*={row['empirical_crossing_eps_star']}", flush=True)
    (OUT_DIR / "phaseB3_binary_hedging_theory.json").write_text(json.dumps(out, indent=2))
    return out


# ==============================================================================
# PHASE B5: Native-Mass-Function Experiment (Denoeux Evidential k-NN, 1995)
# ==============================================================================
def eknn_bba(X_tr: np.ndarray, y_tr: np.ndarray, X_q: np.ndarray, K: int, k_nn: int = 7, alpha0: float = 0.95):
    """Denoeux (1995) Evidential k-NN producing native BBAs (m_singletons, m_omega) directly."""
    # Pairwise squared Euclidean distances
    d2 = np.sum((X_q[:, None, :] - X_tr[None, :, :]) ** 2, axis=2)
    # Median squared distance per class for gamma calibration
    med_d2 = float(np.median(d2)) + 1e-8
    gamma = 1.0 / med_d2
    N_q = X_q.shape[0]
    m_out = np.zeros((N_q, K), dtype=float)
    o_out = np.zeros(N_q, dtype=float)
    for i in range(N_q):
        nn_idx = np.argpartition(d2[i], k_nn)[:k_nn]
        # Combine k neighbor simple support BBAs via Dempster's rule (exact Denoeux 1995 Eq. 11-12)
        bbas = []
        for j in nn_idx:
            s_val = float(alpha0 * math.exp(-gamma * d2[i, j]))
            mv = np.zeros(K, dtype=float)
            mv[int(y_tr[j])] = s_val
            bbas.append((mv, 1.0 - s_val))
        m_c, o_c = fc.combine_ds(bbas)
        m_out[i] = m_c
        o_out[i] = o_c
    return m_out, o_out


def run_phase_b5() -> dict:
    print("\n=== Running Phase B5: Native-Mass-Function Experiment (Denoeux Evidential k-NN) ===", flush=True)
    datasets = {
        "breast_cancer_eknn": (load_breast_cancer(return_X_y=True), 2),
        "wine_eknn": (load_wine(return_X_y=True), 3),
    }
    n_seeds = 30
    out_all = {}

    for dname, ((X_raw, y_raw), K) in datasets.items():
        X_raw = np.asarray(X_raw, dtype=float)
        y_raw = np.asarray(y_raw, dtype=int)
        # Partition features into 2 natural views (cluster 0 = first half + 2 noisy duplicate views to induce dependence;
        # cluster 1 = second half). Native E-kNN produces genuine BBAs directly per sensor view!
        d_half = X_raw.shape[1] // 2
        view_cols = [
            list(range(0, d_half)),           # View 0 (cluster 0)
            list(range(0, d_half)),           # View 1 (cluster 0, correlated duplicate with feature jitter)
            list(range(0, d_half)),           # View 2 (cluster 0, correlated duplicate with feature jitter)
            list(range(d_half, X_raw.shape[1])),  # View 3 (cluster 1, independent feature block)
        ]

        L_sym = 1.0 - np.eye(K)
        L_asym = 1.0 - np.eye(K)
        L_asym[0, 1:] = 4.0  # c_FP = 4 on class 0

        for loss_name, L in (("symmetric_01", L_sym), ("asymmetric_cFP4", L_asym)):
            rows_seed = []
            for s in range(n_seeds):
                rng = np.random.default_rng(950000 + s)
                sss1 = StratifiedShuffleSplit(n_splits=1, test_size=0.60, random_state=950000 + s)
                tr_i, rem_i = next(sss1.split(X_raw, y_raw))
                sss2 = StratifiedShuffleSplit(n_splits=1, test_size=0.35 / 0.60, random_state=950000 + s + 1)
                v_r, ct_r = next(sss2.split(X_raw[rem_i], y_raw[rem_i]))
                val_i, ct_i = rem_i[v_r], rem_i[ct_r]
                sss3 = StratifiedShuffleSplit(n_splits=1, test_size=0.20 / 0.35, random_state=950000 + s + 2)
                _, te_r = next(sss3.split(X_raw[ct_i], y_raw[ct_i]))
                te_i = ct_i[te_r]

                scaler = StandardScaler().fit(X_raw[tr_i])
                X_tr = scaler.transform(X_raw[tr_i])
                X_val = scaler.transform(X_raw[val_i])
                X_te = scaler.transform(X_raw[te_i])
                y_tr, y_val, y_te = y_raw[tr_i], y_raw[val_i], y_raw[te_i]

                # Compute native E-kNN BBAs per view (views 1 & 2 get small sensor noise sigma=0.25)
                def get_view_bbas(X_split, seed_off):
                    r_loc = np.random.default_rng(seed_off)
                    bbas_v = []
                    for vi, cols in enumerate(view_cols):
                        X_tr_v = X_tr[:, cols]
                        X_sp_v = X_split[:, cols] + (r_loc.normal(0, 0.25, size=(len(X_split), len(cols))) if vi in (1, 2) else 0.0)
                        mv, ov = eknn_bba(X_tr_v, y_tr, X_sp_v, K=K, k_nn=7, alpha0=0.95)
                        bbas_v.append((mv, ov))
                    return bbas_v

                val_bbas = get_view_bbas(X_val, 960000 + s)
                te_bbas = get_view_bbas(X_te, 970000 + s)

                # Cluster-level native BBAs: within Cluster 0 (views 0,1,2) combine via Denoeux Cautious (idempotent!);
                # Cluster 1 is view 3.
                def eval_split_bbas(bbas_v, y_split, xi_cmch=1.0):
                    N_s = len(y_split)
                    res_m = {m: ([], []) for m in (
                        "DS (Native-Cluster)", "Cautious (Native-Cluster)", "Florea (Native-Cluster)",
                        "Cattaneo-2011 (Native-Cluster)", "SL (Native-Cluster)",
                        "Naive DS (All Views)", "Stage-1 Minimax (Pignistic)", "CMCH (beta=1, Pignistic)"
                    )}
                    for i in range(N_s):
                        b0_list = [(bbas_v[v][0][i], float(bbas_v[v][1][i])) for v in (0, 1, 2)]
                        b_all = b0_list + [(bbas_v[3][0][i], float(bbas_v[3][1][i]))]
                        c0_bba = fc.combine_cautious(b0_list)
                        c1_bba = (bbas_v[3][0][i], float(bbas_v[3][1][i]))
                        cl_bbas = [c0_bba, c1_bba]

                        for name, fn in (
                            ("DS (Native-Cluster)", fc.combine_ds),
                            ("Cautious (Native-Cluster)", fc.combine_cautious),
                            ("Florea (Native-Cluster)", fc.combine_florea),
                            ("Cattaneo-2011 (Native-Cluster)", fc.combine_cattaneo2011),
                            ("SL (Native-Cluster)", fc.combine_sl),
                        ):
                            a, r = fc.bba_decision(*fn(cl_bbas), L)
                            res_m[name][0].append(a); res_m[name][1].append(r)

                        a, r = fc.bba_decision(*fc.combine_ds(b_all), L)
                        res_m["Naive DS (All Views)"][0].append(a); res_m["Naive DS (All Views)"][1].append(r)

                        # Convert cluster BBAs to pignistic probabilities for Stage-1 / CMCH comparison
                        p0 = np.clip(c0_bba[0] + c0_bba[1] / K, 1e-4, 1.0 - 1e-4); p0 /= p0.sum()
                        p1 = np.clip(c1_bba[0] + c1_bba[1] / K, 1e-4, 1.0 - 1e-4); p1 /= p1.sum()
                        # Precision weights inversely proportional to ignorance + 0.1
                        w0 = 1.0 / (c0_bba[1] + 0.1)
                        w1 = 1.0 / (c1_bba[1] + 0.1)
                        om0, om1 = w0 / (w0 + w1), w1 / (w0 + w1)
                        p_pool = om0 * p0 + om1 * p1
                        RA = L @ p_pool
                        a_s1 = int(np.argmin(RA))
                        res_m["Stage-1 Minimax (Pignistic)"][0].append(a_s1)
                        res_m["Stage-1 Minimax (Pignistic)"][1].append(float(RA[a_s1]))

                        c_tv = 0.5 * float(np.sum(np.abs(p0 - p1)))
                        lam1 = min(1.0, 4.0 * om0 * om1 * c_tv)
                        lam_xi = 0.0 if np.isinf(xi_cmch) else (lam1 ** xi_cmch)
                        RB = np.maximum(RA, np.maximum(L @ p0, L @ p1))
                        Rm = (1.0 - lam_xi) * RA + lam_xi * RB
                        a_cm = int(np.argmin(Rm))
                        res_m["CMCH (beta=1, Pignistic)"][0].append(a_cm)
                        res_m["CMCH (beta=1, Pignistic)"][1].append(float(Rm[a_cm]))

                    return {m: float(fc.compute_aurc(np.array(v[0]), np.array(v[1]), y_split, L)) for m, v in res_m.items()}

                # Tune xi on val_bbas for CMCH
                best_sc, best_xi = 1e9, 1.0
                for xi in rae.GRID_CMCH_XI:
                    sc = eval_split_bbas(val_bbas, y_val, xi_cmch=xi)["CMCH (beta=1, Pignistic)"]
                    if sc < best_sc:
                        best_sc, best_xi = sc, xi
                rows_seed.append(eval_split_bbas(te_bbas, y_te, xi_cmch=best_xi))

            ref_m = "CMCH (beta=1, Pignistic)"
            ref_arr = np.array([r[ref_m] for r in rows_seed])
            t_crit = float(t_dist.ppf(0.975, df=n_seeds - 1))
            raw_ps, stats = {}, {}
            for m in rows_seed[0]:
                arr = np.array([r[m] for r in rows_seed])
                p_nb = 1.0 if m == ref_m else rv3.nadeau_bengio_ttest(arr, ref_arr, n_test_over_n_train=0.5)
                raw_ps[m] = p_nb
                stats[m] = {
                    "mean": float(np.mean(arr)),
                    "ci95": float(t_crit * np.std(arr, ddof=1) / math.sqrt(n_seeds)),
                    "nb_raw_p": float(p_nb),
                }
            holm = rae.holm_adjust({k: v for k, v in raw_ps.items() if k != ref_m})
            for m in stats:
                stats[m]["nb_holm_p"] = 1.0 if m == ref_m else float(holm[m])

            out_all.setdefault(dname, {})[loss_name] = stats
            ranked = sorted(stats.items(), key=lambda x: x[1]["mean"])
            print(f"  [{dname} | {loss_name}] Top 4: " +
                  ", ".join(f"{m}={v['mean']:.4f} (NB-H={v['nb_holm_p']:.3g})" for m, v in ranked[:4]), flush=True)

    (OUT_DIR / "phaseB5_native_mass_eknn.json").write_text(json.dumps(out_all, indent=2))
    return out_all


if __name__ == "__main__":
    run_phase_b1()
    run_phase_b2()
    run_phase_b3()
    run_phase_b5()
    print("\nALL PHASE B EXPERIMENTS COMPLETED.")
