#!/usr/bin/env python3
"""Task 2: Derived Posterior Conflict Probability lambda_Bayes = P(S=1 | S_hat) vs Current Heuristic lambda_1^xi.

Tests the conjecture:
    lambda_Bayes(S_hat = 1) = pi * (1 - eps) / (pi * (1 - eps) + (1 - pi) * eps)
    lambda_Bayes(S_hat = 0) = pi * eps       / (pi * eps       + (1 - pi) * (1 - eps))
derived from a two-state latent ambiguity model (S in {0, 1}), against:
  2A. H >= 3 regimes (G2_H4, H3_K4 C3/C4, H4_K4 C3/C4): clipping saturation & AURC delta.
  2B. Canonical Phase VI K = 4 cost-asymmetry sweep (C1-C4, exact seeds 7000-7019, 24-comparator Holm family).
  2C. Robustness to validation-estimated (pi_hat, eps_hat) and misspecified (pi, eps).
  2D. Conflict-mechanism sweep across p_ind_flip in {0.0, 0.25, 0.50} and eps in {0.0, 0.10, 0.20},
      comparing Derived lambda_Bayes (Oracle & Val-Est), Current CMCH (tuned xi), GradedGate, and SoftGate.

Outputs:
  - results/task2_derived_lambda.json
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import numpy as np
from scipy.stats import ttest_rel

SRC_DIR = Path(__file__).resolve().parent
REPO_ROOT = SRC_DIR.parent
for p in [SRC_DIR, REPO_ROOT / "src"]:
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from fusion_core import compute_aurc
import run_all_experiments as rae
from fusion_core import predict_cmch, predict_action_aware_graded_gate, cluster_posteriors, pooled_posterior_at_beta, summary_to_bba, combine_cattaneo2011, bba_decision
from run_task1b_diagnostics import cluster_variances, sigmoid, _vectorized_aurc_binary


COST_MATRICES = {
    "C1_Symmetric_01": np.array([[0.,1.,1.,1.],[1.,0.,1.,1.],[1.,1.,0.,1.],[1.,1.,1.,0.]]),
    "C2_Mild_2_1": np.array([[0.,2.,2.,2.],[1.,0.,1.,1.],[1.,1.,0.,1.],[1.,1.,1.,0.]]),
    "C3_Clinical_5_2": np.array([[0.,5.,5.,5.],[2.,0.,1.,1.],[2.,1.,0.,1.],[2.,1.,1.,0.]]),
    "C4_SafetyCrit_10_3": np.array([[0.,10.,10.,10.],[3.,0.,1.,1.],[3.,1.,0.,1.],[3.,1.,1.,0.]]),
}

def derived_lambda_bayes(s_hat: np.ndarray, pi: float, eps: float) -> np.ndarray:
    """Exact Bayes posterior P(S=1 | S_hat) for binary indicator S_hat in {0, 1}."""
    pi_c = float(np.clip(pi, 1e-6, 1.0 - 1e-6))
    eps_c = float(np.clip(eps, 0.0, 0.499999))
    lam_1 = (pi_c * (1.0 - eps_c)) / (pi_c * (1.0 - eps_c) + (1.0 - pi_c) * eps_c)
    lam_0 = (pi_c * eps_c) / (pi_c * eps_c + (1.0 - pi_c) * (1.0 - eps_c))
    return np.where(s_hat > 0.5, lam_1, lam_0)


def estimate_pi_eps_val(s_true_val: np.ndarray, s_hat_val: np.ndarray) -> tuple[float, float]:
    """Laplace-smoothed empirical validation estimates of (pi, eps) from labeled validation conflict states."""
    n = len(s_true_val)
    pi_hat = float((np.sum(s_true_val > 0.5) + 0.5) / (n + 1.0))
    n_flip = int(np.sum((s_true_val > 0.5) != (s_hat_val > 0.5)))
    eps_hat = float(np.clip((n_flip + 0.5) / (n + 1.0), 1e-4, 0.49))
    return pi_hat, eps_hat


def run_2a_h_ge_3() -> dict:
    """Compare Derived lambda_Bayes vs Current CMCH (prefactor 4) on H >= 3 regimes."""
    out = {}
    # 1) H=3, H=4 at K=4 C3 (5:2) and C4 (10:3) over 20 seeds (matching Phase B.1)
    for H in (3, 4):
        for cname in ("C3_Clinical_5_2", "C4_SafetyCrit_10_3"):
            L_mat = COST_MATRICES[cname]
            n_seeds = 20
            aurc_curr = np.zeros(n_seeds)
            aurc_bayes = np.zeros(n_seeds)
            sat_curr = 0.0
            sat_bayes = 0.0
            n_q_tot = 0
            for s in range(n_seeds):
                rng = np.random.default_rng(75000 + H * 1000 + (0 if "C3" in cname else 500) + s)
                K = 4
                N = 900
                n_val = 300
                pi_true, eps_true = 0.35, 0.05
                y = rng.integers(0, K, size=N)
                is_c = rng.random(N) < pi_true
                # H clusters: cluster 0 is echo (4 sources, rho=0.8), others independent (2 sources each)
                sig_cl = [math.sqrt((0.9**2) * (1 + 3 * 0.8) / 4)] + [math.sqrt((0.9**2) / 2)] * (H - 1)
                v_cl = np.array([sg**2 for sg in sig_cl])
                lam_cl = 1.0 / v_cl
                w_cl = lam_cl / np.sum(lam_cl)
                v_pool = 1.0 / np.sum(lam_cl)
                mu = 1.15

                z_cl = np.zeros((N, H, K))
                for m in range(H):
                    means = np.zeros((N, K))
                    for i in range(N):
                        if m == 0 and is_c[i] and rng.random() < 0.80:
                            wrong_c = (y[i] + 1) % K
                            means[i, wrong_c] = mu
                        else:
                            means[i, y[i]] = mu
                    z_cl[:, m, :] = means + rng.normal(0.0, sig_cl[m], size=(N, K))

                # External indicator S_hat with flip rate eps_true
                flip = rng.random(N) < eps_true
                s_hat = np.where(is_c, ~flip, flip).astype(float)
                obs_c = np.where(s_hat > 0.5, rng.uniform(0.9, 1.0, N), rng.uniform(0.0, 0.1, N))

                # Pairwise sum_{m<r} w_m w_r C_{mr} (all pairs with cluster 0 have C=obs_c)
                pair_w = sum(w_cl[0] * w_cl[r] for r in range(1, H))
                raw_lam_curr = 4.0 * pair_w * obs_c
                lam_curr = np.minimum(1.0, raw_lam_curr)
                lam_bayes = derived_lambda_bayes(s_hat, pi_true, eps_true)

                sat_curr += float(np.sum(raw_lam_curr[n_val:] > 1.0))
                sat_bayes += float(np.sum(lam_bayes[n_val:] > 1.0))
                n_q_tot += (N - n_val)

                # Posteriors
                def softmax_k(logits):
                    m = np.max(logits, axis=-1, keepdims=True)
                    e = np.exp(np.clip(logits - m, -30, 30))
                    return e / np.sum(e, axis=-1, keepdims=True)

                z_pool = np.tensordot(z_cl, w_cl, axes=([1], [0]))
                P_A = softmax_k(mu * z_pool / v_pool)
                P_cl = np.stack([softmax_k(mu * z_cl[:, m, :] / v_cl[m]) for m in range(H)], axis=1)

                # Risks: R_A(N, K) = P_A @ L^T; R_B(N, K) = max(R_A, max_m P_m @ L^T)
                RA = P_A @ L_mat.T
                R_cl = np.einsum("nmk,ak->nma", P_cl, L_mat)
                RB = np.maximum(RA, np.max(R_cl, axis=1))

                # Tune xi on validation for current CMCH
                best_sc, best_xi = 1e9, 1.0
                for xi in (0.5, 1.0, 2.0, 3.0):
                    lxi = lam_curr[:n_val, None] ** xi
                    R = (1.0 - lxi) * RA[:n_val] + lxi * RB[:n_val]
                    a = np.argmin(R, axis=1); r = np.min(R, axis=1)
                    sc = compute_aurc(a, r, y[:n_val], L_mat)
                    if sc < best_sc:
                        best_sc, best_xi = sc, xi

                lxi_t = lam_curr[n_val:, None] ** best_xi
                R_c = (1.0 - lxi_t) * RA[n_val:] + lxi_t * RB[n_val:]
                aurc_curr[s] = compute_aurc(np.argmin(R_c, axis=1), np.min(R_c, axis=1), y[n_val:], L_mat)

                lb_t = lam_bayes[n_val:, None]
                R_b = (1.0 - lb_t) * RA[n_val:] + lb_t * RB[n_val:]
                aurc_bayes[s] = compute_aurc(np.argmin(R_b, axis=1), np.min(R_b, axis=1), y[n_val:], L_mat)

            diff = aurc_bayes - aurc_curr
            _, p_val = ttest_rel(aurc_bayes, aurc_curr)
            out[f"H{H}_K4_{cname}"] = {
                "H": H, "K": 4, "n_seeds": n_seeds,
                "curr_mean": float(np.mean(aurc_curr)),
                "curr_ci95": float(1.96 * np.std(aurc_curr, ddof=1) / math.sqrt(n_seeds)),
                "bayes_mean": float(np.mean(aurc_bayes)),
                "bayes_ci95": float(1.96 * np.std(aurc_bayes, ddof=1) / math.sqrt(n_seeds)),
                "delta_bayes_minus_curr": float(np.mean(diff)),
                "raw_p": float(p_val) if np.isfinite(p_val) else 1.0,
                "clip_sat_rate_curr": sat_curr / n_q_tot,
                "clip_sat_rate_bayes": sat_bayes / n_q_tot,
            }
    return out


def run_2b_canonical_k4_sweep() -> dict:
    """Canonical Phase VI K=4 cost-asymmetry sweep (exact seeds 7000-7019, exact rae.generate_dataset,
    comparing CMCH (Derived lambda_Bayes, Oracle & Val-Est) vs Current CMCH (beta=1) and baselines).
    """
    n_seeds = 20
    seeds = list(range(7000, 7000 + n_seeds))
    out = {}

    for cname, L_mat in COST_MATRICES.items():
        aurc_curr = np.zeros(n_seeds)
        aurc_bayes_or = np.zeros(n_seeds)
        aurc_bayes_val = np.zeros(n_seeds)
        aurc_s1 = np.zeros(n_seeds)
        aurc_gg = np.zeros(n_seeds)
        aurc_catt = np.zeros(n_seeds)

        for idx_s, seed in enumerate(seeds):
            val_q = rae.generate_dataset(
                n=200, seed=seed * 100 + 1, K=4, m_echo=5, m_ind=2,
                rho_echo=0.80, rho_ind=0.0, conflict_rate=0.35, echo_wrong_rate=0.80,
                mu=0.80, sig_echo_val=0.90, sig_ind_val=0.90,
                det_err_rate=0.05, noisy_cluster_swap=0.05, est_rho_bar=True, variant="standard",
            )
            te_q = rae.generate_dataset(
                n=350, seed=seed * 100 + 2, K=4, m_echo=5, m_ind=2,
                rho_echo=0.80, rho_ind=0.0, conflict_rate=0.35, echo_wrong_rate=0.80,
                mu=0.80, sig_echo_val=0.90, sig_ind_val=0.90,
                det_err_rate=0.05, noisy_cluster_swap=0.05, est_rho_bar=True, variant="standard",
            )
            y_val = np.array([q["y"] for q in val_q])
            y_te = np.array([q["y"] for q in te_q])
            val_sums = [(q["z_cl"], q["v_cl"], q["C_mat"], float(np.mean(q["rho_hats"]))) for q in val_q]
            mu_hat = rae.estimate_mu_from_validation(val_sums, y_val, 4)

            # Estimate (pi_hat, eps_hat) from validation conflict labels & indicator C_mat[0,1]
            s_true_v = np.array([1.0 if q.get("is_conflict", False) else 0.0 for q in val_q])
            s_hat_v = np.array([1.0 if q["C_mat"][0, 1] > 0.5 else 0.0 for q in val_q])
            pi_hat, eps_hat = estimate_pi_eps_val(s_true_v, s_hat_v)

            def eval_queries(qs, ys, pred_fn):
                acts = np.zeros(len(qs), dtype=int)
                risks = np.zeros(len(qs), dtype=float)
                for i, q in enumerate(qs):
                    acts[i], risks[i] = pred_fn(q)
                return compute_aurc(acts, risks, ys, L_mat)

            def predict_cmch_bayes(q, pi_use, eps_use):
                z_cl, v_cl, C_mat = q["z_cl"], q["v_cl"], q["C_mat"]
                inv_v = 1.0 / np.maximum(v_cl, 1e-12)
                w = inv_v / np.sum(inv_v)
                z_pool = np.sum(w[:, None] * z_cl, axis=0)
                v_pool = 1.0 / np.sum(inv_v)
                P_A = pooled_posterior_at_beta(z_pool, v_pool, mu_hat, beta=1.0, K=4)
                P_cl = cluster_posteriors(z_cl, v_cl, mu_hat, beta=1.0, K=4)
                RA = L_mat @ P_A
                R_cl = np.array([L_mat @ P_cl[m] for m in range(len(v_cl))])
                RB = np.maximum(RA, np.max(R_cl, axis=0))
                s_hat_i = 1.0 if C_mat[0, 1] > 0.5 else 0.0
                lam_b = float(derived_lambda_bayes(np.array([s_hat_i]), pi_use, eps_use)[0])
                R = (1.0 - lam_b) * RA + lam_b * RB
                a = int(np.argmin(R))
                return a, float(R[a])

            # 1) Current CMCH (beta=1, tuned xi on val)
            best_sc, best_xi = 1e9, 1.0
            for xi in rae.GRID_CMCH_XI:
                sc = eval_queries(val_q, y_val, lambda q, xi=xi: predict_cmch(q["z_cl"], q["v_cl"], q["C_mat"], mu_hat, L_mat, xi=xi, beta_bounds=(1.0, 1.0)))
                if sc < best_sc:
                    best_sc, best_xi = sc, xi
            aurc_curr[idx_s] = eval_queries(te_q, y_te, lambda q: predict_cmch(q["z_cl"], q["v_cl"], q["C_mat"], mu_hat, L_mat, xi=best_xi, beta_bounds=(1.0, 1.0)))

            # 2) Derived Bayes Oracle & Val-Estimated
            aurc_bayes_or[idx_s] = eval_queries(te_q, y_te, lambda q: predict_cmch_bayes(q, 0.35, 0.05))
            aurc_bayes_val[idx_s] = eval_queries(te_q, y_te, lambda q: predict_cmch_bayes(q, pi_hat, eps_hat))

            # 3) Stage-1 Minimax (lam=0), GradedGate, Cattaneo-2011
            aurc_s1[idx_s] = eval_queries(te_q, y_te, lambda q: predict_cmch(q["z_cl"], q["v_cl"], q["C_mat"], mu_hat, L_mat, xi=1.0, beta_bounds=(1.0, 1.0), disable_conflict=True))
            best_g, best_tau = 1e9, rae.GRID_GATE_TAU[0]
            for tau in rae.GRID_GATE_TAU:
                sc = eval_queries(val_q, y_val, lambda q, tau=tau: predict_action_aware_graded_gate(q["z_cl"], q["v_cl"], q["C_mat"], mu_hat, L_mat, tau_g=tau))
                if sc < best_g:
                    best_g, best_tau = sc, tau
            aurc_gg[idx_s] = eval_queries(te_q, y_te, lambda q: predict_action_aware_graded_gate(q["z_cl"], q["v_cl"], q["C_mat"], mu_hat, L_mat, tau_g=best_tau))
            # Cattaneo-2011 (tuned s, c on val)
            best_cat, best_sc_p = 1e9, (1.0, 0.2)
            for s_p, c_p in rae.GRID_BELIEF_SC:
                sc = eval_queries(val_q, y_val, lambda q, s_p=s_p, c_p=c_p: bba_decision(*combine_cattaneo2011([summary_to_bba(q["z_cl"][m], q["v_cl"][m], mu_hat, s_p, c_p, 4) for m in range(len(q["v_cl"]))]), L_mat))
                if sc < best_cat:
                    best_cat, best_sc_p = sc, (s_p, c_p)
            sp_b, cp_b = best_sc_p
            aurc_catt[idx_s] = eval_queries(te_q, y_te, lambda q: bba_decision(*combine_cattaneo2011([summary_to_bba(q["z_cl"][m], q["v_cl"][m], mu_hat, sp_b, cp_b, 4) for m in range(len(q["v_cl"]))]), L_mat))

        def pair_stats(a, b):
            d = a - b
            _, p = ttest_rel(a, b)
            pv = float(p) if np.isfinite(p) else 1.0
            return {"delta": float(np.mean(d)), "raw_p": pv, "holm_24_upper": min(1.0, 24.0 * pv)}

        out[cname] = {
            "curr_cmch_mean": float(np.mean(aurc_curr)),
            "bayes_oracle_mean": float(np.mean(aurc_bayes_or)),
            "bayes_val_est_mean": float(np.mean(aurc_bayes_val)),
            "stage1_mean": float(np.mean(aurc_s1)),
            "graded_gate_mean": float(np.mean(aurc_gg)),
            "cattaneo_mean": float(np.mean(aurc_catt)),
            "bayes_oracle_vs_curr": pair_stats(aurc_bayes_or, aurc_curr),
            "bayes_val_vs_curr": pair_stats(aurc_bayes_val, aurc_curr),
            "bayes_oracle_vs_catt": pair_stats(aurc_bayes_or, aurc_catt),
            "bayes_oracle_vs_gg": pair_stats(aurc_bayes_or, aurc_gg),
            "bayes_oracle_vs_s1": pair_stats(aurc_bayes_or, aurc_s1),
        }
    return out


def run_2c_and_2d_robustness_and_p_ind_flip() -> dict:
    """2C: Robustness to misspecified/val-estimated (pi, eps).
    2D: Sweep p_ind_flip in {0.0, 0.25, 0.50} x eps in {0.0, 0.10, 0.20} (cFP=4, rho=0.80, pi=0.40, 30 seeds).
    """
    c_fp, rho, pi_true = 4.0, 0.80, 0.40
    cv = cluster_variances(rho)
    v_e, v_i, v_pool = cv["v_e"], cv["v_i"], cv["v_pool"]
    w_e, w_i, c_sc = cv["w_e"], cv["w_i"], cv["c_scale"]
    mu = 0.80
    n_seeds, n_val, n_test = 30, 300, 1200
    L_max0, L_max1 = 1.0, c_fp

    def run_cell(eps_true: float, p_ind_flip: float, seed_base: int) -> dict:
        methods = [
            "CMCH_Curr_Tuned", "CMCH_Bayes_Oracle", "CMCH_Bayes_ValEst",
            "CMCH_Bayes_Misspec_Hi", "CMCH_Bayes_Misspec_Lo",
            "GradedGate", "SoftGate",
        ]
        scores = {m: np.zeros(n_seeds) for m in methods}
        for s in range(n_seeds):
            rng = np.random.default_rng(seed_base + s)
            N = n_val + n_test
            y = rng.integers(0, 2, size=N)
            sgn = np.where(y == 1, 1.0, -1.0)
            is_c = rng.random(N) < pi_true
            echo_w = is_c & (rng.random(N) < 0.80)
            ind_w = is_c & (rng.random(N) < p_ind_flip)
            z_e = np.where(echo_w, -mu * sgn, mu * sgn) + rng.normal(0.0, math.sqrt(v_e), size=N)
            z_i = np.where(ind_w, -mu * sgn, mu * sgn) + rng.normal(0.0, math.sqrt(v_i), size=N)

            if eps_true > 0.0:
                flip = rng.random(N) < eps_true
                obs_c = np.where(
                    is_c,
                    np.where(flip, rng.uniform(0.0, 0.2, N), rng.uniform(0.9, 1.0, N)),
                    np.where(flip, rng.uniform(0.8, 1.0, N), rng.uniform(0.0, 0.1, N)),
                )
            else:
                obs_c = np.where(is_c, 1.0, 0.0)
            s_hat = (obs_c > 0.5).astype(float)
            lam1 = np.minimum(1.0, c_sc * obs_c)

            z_pool = w_e * z_e + w_i * z_i
            pA = sigmoid(2.0 * mu * z_pool / v_pool)
            pe = sigmoid(2.0 * mu * z_e / v_e)
            pi_v = sigmoid(2.0 * mu * z_i / v_i)

            RA0, RA1 = pA, c_fp * (1.0 - pA)
            RB0 = np.maximum(RA0, np.maximum(pe, pi_v))
            RB1 = np.maximum(RA1, c_fp * np.maximum(1.0 - pe, 1.0 - pi_v))

            yv, yt = y[:n_val], y[n_val:]

            def aurc_cmch_lam(sl, lvec):
                R0 = (1.0 - lvec) * RA0[sl] + lvec * RB0[sl]
                R1 = (1.0 - lvec) * RA1[sl] + lvec * RB1[sl]
                return _vectorized_aurc_binary((R1 < R0).astype(int), np.minimum(R0, R1), y[sl], c_fp)

            # 1) Current CMCH (tuned xi on val)
            best_sc, best_xi = 1e9, 1.0
            for xi in (0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0):
                sc = aurc_cmch_lam(slice(0, n_val), lam1[:n_val] ** xi)
                if sc < best_sc:
                    best_sc, best_xi = sc, xi
            scores["CMCH_Curr_Tuned"][s] = aurc_cmch_lam(slice(n_val, N), lam1[n_val:] ** best_xi)

            # 2) Derived Bayes Oracle
            scores["CMCH_Bayes_Oracle"][s] = aurc_cmch_lam(slice(n_val, N), derived_lambda_bayes(s_hat[n_val:], pi_true, eps_true))

            # 3) Derived Bayes Val-Estimated
            pi_h, eps_h = estimate_pi_eps_val(is_c[:n_val].astype(float), s_hat[:n_val])
            scores["CMCH_Bayes_ValEst"][s] = aurc_cmch_lam(slice(n_val, N), derived_lambda_bayes(s_hat[n_val:], pi_h, eps_h))

            # 4) Misspecified Hi (pi+0.15, min(0.45, max(0.05, 2*eps)))
            scores["CMCH_Bayes_Misspec_Hi"][s] = aurc_cmch_lam(
                slice(n_val, N),
                derived_lambda_bayes(s_hat[n_val:], min(0.9, pi_true + 0.15), min(0.45, max(0.05, 2.0 * eps_true)))
            )
            # 5) Misspecified Lo (pi-0.15, 0.5*eps)
            scores["CMCH_Bayes_Misspec_Lo"][s] = aurc_cmch_lam(
                slice(n_val, N),
                derived_lambda_bayes(s_hat[n_val:], max(0.05, pi_true - 0.15), 0.5 * eps_true)
            )

            # 6) GradedGate (tuned tau)
            best_g, best_tau = 1e9, 0.1
            for tau in (0.05, 0.15, 0.25, 0.40, 0.60, 0.80):
                wp = np.where(lam1[:n_val] > tau, 0.5 * lam1[:n_val], 0.0)
                G0 = (1.0 - wp) * RA0[:n_val] + wp * L_max0
                G1 = (1.0 - wp) * RA1[:n_val] + wp * L_max1
                sc = _vectorized_aurc_binary((G1 < G0).astype(int), np.minimum(G0, G1), yv, c_fp)
                if sc < best_g:
                    best_g, best_tau = sc, tau
            wp_t = np.where(lam1[n_val:] > best_tau, 0.5 * lam1[n_val:], 0.0)
            scores["GradedGate"][s] = _vectorized_aurc_binary(
                ((1.0 - wp_t) * RA1[n_val:] + wp_t * L_max1 < (1.0 - wp_t) * RA0[n_val:] + wp_t * L_max0).astype(int),
                np.minimum((1.0 - wp_t) * RA0[n_val:] + wp_t * L_max0, (1.0 - wp_t) * RA1[n_val:] + wp_t * L_max1),
                yt, c_fp,
            )

            # 7) SoftGate (tuned alpha, gamma, c0)
            best_sg, best_p = 1e9, (0.2, 5.0, 0.5)
            for al in (0.05, 0.15, 0.30, 0.50):
                for gm in (3.0, 8.0):
                    for c0 in (0.25, 0.50, 0.75):
                        ws = al * sigmoid(gm * (lam1[:n_val] - c0))
                        G0 = (1.0 - ws) * RA0[:n_val] + ws * L_max0
                        G1 = (1.0 - ws) * RA1[:n_val] + ws * L_max1
                        sc = _vectorized_aurc_binary((G1 < G0).astype(int), np.minimum(G0, G1), yv, c_fp)
                        if sc < best_sg:
                            best_sg, best_p = sc, (al, gm, c0)
            al, gm, c0 = best_p
            ws_t = al * sigmoid(gm * (lam1[n_val:] - c0))
            G0t = (1.0 - ws_t) * RA0[n_val:] + ws_t * L_max0
            G1t = (1.0 - ws_t) * RA1[n_val:] + ws_t * L_max1
            scores["SoftGate"][s] = _vectorized_aurc_binary((G1t < G0t).astype(int), np.minimum(G0t, G1t), yt, c_fp)

        summary = {}
        for m in methods:
            _, p_vs_curr = ttest_rel(scores[m], scores["CMCH_Curr_Tuned"]) if m != "CMCH_Curr_Tuned" else (0.0, 1.0)
            summary[m] = {
                "mean": float(np.mean(scores[m])),
                "ci95": float(1.96 * np.std(scores[m], ddof=1) / math.sqrt(n_seeds)),
                "delta_vs_curr": float(np.mean(scores[m] - scores["CMCH_Curr_Tuned"])),
                "raw_p_vs_curr": float(p_vs_curr) if np.isfinite(p_vs_curr) else 1.0,
            }
        return summary

    grid = {}
    idx = 0
    for p_ind in (0.0, 0.25, 0.50):
        for eps in (0.0, 0.10, 0.20):
            grid[f"p_ind={p_ind:.2f}_eps={eps:.2f}"] = run_cell(eps, p_ind, 610000 + idx * 1000)
            idx += 1
    return grid


def main():
    res_2a = run_2a_h_ge_3()
    res_2b = run_2b_canonical_k4_sweep()
    res_2cd = run_2c_and_2d_robustness_and_p_ind_flip()

    out = {
        "task2a_h_ge_3_saturation": res_2a,
        "task2b_canonical_k4_sweep": res_2b,
        "task2cd_robustness_and_p_ind_flip": res_2cd,
    }
    (REPO_ROOT / "results/task2_derived_lambda.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("=== TASK 2A: H >= 3 Clipping Saturation & AURC ===")
    for k, v in res_2a.items():
        print(f"  {k:24s} | Curr={v['curr_mean']:.4f} (sat={v['clip_sat_rate_curr']*100:.1f}%) | Bayes={v['bayes_mean']:.4f} (sat={v['clip_sat_rate_bayes']*100:.1f}%) | Delta={v['delta_bayes_minus_curr']:+.4f} (p={v['raw_p']:.4f})")

    print("\n=== TASK 2B: Canonical K=4 Sweep (20 seeds 7000-7019) ===")
    for cname, v in res_2b.items():
        bc = v["bayes_oracle_vs_curr"]
        bv = v["bayes_val_vs_curr"]
        print(f"  {cname:20s} | Curr={v['curr_cmch_mean']:.4f} | Bayes(Or)={v['bayes_oracle_mean']:.4f} (d={bc['delta']:+.4f}, p={bc['raw_p']:.4f}) | Bayes(Val)={v['bayes_val_est_mean']:.4f} (d={bv['delta']:+.4f}, p={bv['raw_p']:.4f}) | S1={v['stage1_mean']:.4f} | GG={v['graded_gate_mean']:.4f}")

    print("\n=== TASK 2C & 2D: Misspecification & p_ind_flip Sweep (cFP=4, rho=0.80, pi=0.40, 30 seeds) ===")
    for k, v in res_2cd.items():
        print(
            f"  {k:20s} | Curr={v['CMCH_Curr_Tuned']['mean']:.4f} | B_Or={v['CMCH_Bayes_Oracle']['mean']:.4f} | "
            f"B_Val={v['CMCH_Bayes_ValEst']['mean']:.4f} | B_Hi={v['CMCH_Bayes_Misspec_Hi']['mean']:.4f} | "
            f"B_Lo={v['CMCH_Bayes_Misspec_Lo']['mean']:.4f} | GG={v['GradedGate']['mean']:.4f} | SG={v['SoftGate']['mean']:.4f}"
        )


if __name__ == "__main__":
    main()
