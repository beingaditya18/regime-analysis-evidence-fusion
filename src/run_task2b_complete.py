#!/usr/bin/env python3
"""Task 2b (Items 0-5):
  0. Bit-for-bit reconciliation with canonical Phase VI Table 5 (mu=0.80, seeds 7000-7019).
  1. Data-dependent posterior lambda_data = P(S=1 | z_e, z_i, S_hat) vs constant lambda_Bayes
     vs tuned CMCH on K=4 C1-C4, H>=3, and H=2 (including marginalized & misspecified p_ind_flip).
  2. Hull-coverage proposition & empirical hull coverage vs p_ind_flip (linking coverage failure to gate wins).
  3. Contamination hulls: conv(P_B U {U}) and eps-contamination of P_A on p_ind_flip x eps grid.
  4. Equal validation-tuning budget (9 candidates) for EVERY method.
  5. Task 1c fixes: additional null predictors (constant mean crossing, eps*=0) with exact McNemar p,
     plus 12 held-out prospective settings with 200 seeds/point and calibration slope/intercept.

Outputs:
  - results/task2b_complete.json
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import numpy as np
from scipy.stats import ttest_rel, binomtest, linregress
from sklearn.metrics import roc_auc_score

SRC_DIR = Path(__file__).resolve().parent
REPO_ROOT = SRC_DIR.parent
for p in [SRC_DIR, REPO_ROOT / "src"]:
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import run_all_experiments as rae
from fusion_core import (
    compute_aurc,
    predict_cmch,
    predict_action_aware_graded_gate,
    cluster_posteriors,
    pooled_posterior_at_beta,
    summary_to_bba,
    combine_cattaneo2011,
    bba_decision,
)
from run_task1b_diagnostics import (
    cluster_variances,
    sigmoid,
    compute_population_aurc_curves,
    solve_pop_aurc_eps_star,
    _vectorized_aurc_binary,
)
from run_task2_derived_lambda import COST_MATRICES, derived_lambda_bayes


# ----------------------------------------------------------------------
# Data-dependent posterior lambda_data = P(S=1 | z_cl, S_hat)
# ----------------------------------------------------------------------
def data_dependent_lambda_binary(
    z_e: np.ndarray, z_i: np.ndarray, s_hat: np.ndarray,
    v_e: float, v_i: float, mu: float,
    pi: float, eps: float, p_echo: float = 0.80, p_ind: float | list[float] = 0.0,
) -> np.ndarray:
    """Exact Bayes posterior P(S=1 | z_e, z_i, S_hat) in the binary two-cluster Gaussian model.
    If p_ind is a list of values, marginalizes uniformly over those p_ind values.
    """
    def log_gauss(z, m, v):
        return -0.5 * ((z - m) ** 2) / v

    # Unnormalized log-likelihoods (constants cancel between S=0 and S=1)
    # Same-sign likelihood: 0.5*(N(mu,mu) + N(-mu,-mu))
    ls_pos = log_gauss(z_e, mu, v_e) + log_gauss(z_i, mu, v_i)
    ls_neg = log_gauss(z_e, -mu, v_e) + log_gauss(z_i, -mu, v_i)
    m_same = np.maximum(ls_pos, ls_neg)
    ll_same = m_same + np.log(0.5 * (np.exp(ls_pos - m_same) + np.exp(ls_neg - m_same)))

    # Opposite-sign likelihood: 0.5*(N(-mu,mu) + N(mu,-mu))
    lo_1 = log_gauss(z_e, -mu, v_e) + log_gauss(z_i, mu, v_i)
    lo_2 = log_gauss(z_e, mu, v_e) + log_gauss(z_i, -mu, v_i)
    m_opp = np.maximum(lo_1, lo_2)
    ll_opp = m_opp + np.log(0.5 * (np.exp(lo_1 - m_opp) + np.exp(lo_2 - m_opp)))

    # Under S=0: prob(opp) = 0, prob(same) = 1
    p_z_s0 = np.exp(ll_same - np.maximum(ll_same, ll_opp))
    p_z_opp = np.exp(ll_opp - np.maximum(ll_same, ll_opp))

    # Under S=1: marginalize over p_ind if list
    p_ind_list = [p_ind] if isinstance(p_ind, (int, float)) else list(p_ind)
    p_z_s1 = np.zeros_like(p_z_s0)
    for pi_v in p_ind_list:
        alpha_opp = p_echo * (1.0 - pi_v) + (1.0 - p_echo) * pi_v
        p_z_s1 += (alpha_opp * p_z_opp + (1.0 - alpha_opp) * p_z_s0) / len(p_ind_list)

    eps_c = float(np.clip(eps, 1e-6, 0.499999))
    p_sh_s1 = np.where(s_hat > 0.5, 1.0 - eps_c, eps_c)
    p_sh_s0 = np.where(s_hat > 0.5, eps_c, 1.0 - eps_c)

    num = pi * p_sh_s1 * p_z_s1
    den = num + (1.0 - pi) * p_sh_s0 * p_z_s0
    return num / np.maximum(den, 1e-15)


def data_dependent_lambda_multiclass(
    z_cl: np.ndarray, v_cl: np.ndarray, s_hat: float,
    mu: float, pi: float, eps: float, p_echo: float = 0.80,
) -> float:
    """Exact Bayes posterior P(S=1 | z_cl[0..H-1], S_hat) for K-class H-cluster Gaussian model
    (cluster 0 flips to one of K-1 wrong classes w.p. p_echo under S=1).
    """
    H, K = z_cl.shape
    # Log-likelihood of each cluster m given class c: -0.5 * ||z_m - mu*e_c||^2 / v_m
    ll_mc = np.zeros((H, K))
    for m in range(H):
        for c in range(K):
            mean_vec = np.zeros(K); mean_vec[c] = mu
            ll_mc[m, c] = -0.5 * float(np.sum((z_cl[m] - mean_vec) ** 2)) / v_cl[m]

    # S=0: all clusters share class y
    ll_s0_y = np.sum(ll_mc, axis=0)  # (K,)
    # S=1: cluster 0 is wrong (uniform over K-1 wrong classes) w.p. p_echo, else clean
    ll_other_y = np.sum(ll_mc[1:], axis=0)  # (K,)
    ll_s1_terms = []
    for y in range(K):
        # clean branch
        ll_s1_terms.append(math.log(max(1e-12, 1.0 - p_echo) / K) + ll_s0_y[y])
        # wrong cluster 0 branch
        for w in range(K):
            if w != y:
                ll_s1_terms.append(math.log(p_echo / (K * (K - 1))) + ll_mc[0, w] + ll_other_y[y])

    ll_s0_terms = [math.log(1.0 / K) + ll_s0_y[y] for y in range(K)]
    m_all = max(max(ll_s0_terms), max(ll_s1_terms))
    p_z_s0 = sum(math.exp(v - m_all) for v in ll_s0_terms)
    p_z_s1 = sum(math.exp(v - m_all) for v in ll_s1_terms)

    eps_c = float(np.clip(eps, 1e-6, 0.499999))
    p_sh_s1 = (1.0 - eps_c) if s_hat > 0.5 else eps_c
    p_sh_s0 = eps_c if s_hat > 0.5 else (1.0 - eps_c)
    num = pi * p_sh_s1 * p_z_s1
    den = num + (1.0 - pi) * p_sh_s0 * p_z_s0
    return float(num / max(den, 1e-15))


# ----------------------------------------------------------------------
# ITEM 0 + ITEM 1 (Canonical Phase VI K=4 bit-for-bit reconciliation)
# ----------------------------------------------------------------------
def run_item0_and_1_canonical_k4() -> dict:
    p6_json = json.loads((REPO_ROOT / "results/phase6_asymmetric_sweep.json").read_text())
    n_seeds = 20
    seeds = list(range(7000, 7000 + n_seeds))
    mu_true = 0.80
    out = {}

    for cname, L_mat in COST_MATRICES.items():
        aurc_curr = np.zeros(n_seeds)
        aurc_s1 = np.zeros(n_seeds)
        aurc_gg = np.zeros(n_seeds)
        aurc_b_const = np.zeros(n_seeds)
        aurc_b_data = np.zeros(n_seeds)
        aurc_b_data_tuned = np.zeros(n_seeds)

        for idx_s, seed in enumerate(seeds):
            val_q = rae.generate_dataset(
                n=200, seed=seed * 100 + 1, K=4, m_echo=5, m_ind=2,
                rho_echo=0.80, rho_ind=0.0, conflict_rate=0.35, echo_wrong_rate=0.80,
                mu=mu_true, sig_echo_val=0.90, sig_ind_val=0.90,
                det_err_rate=0.05, noisy_cluster_swap=0.05, est_rho_bar=True, variant="standard",
            )
            te_q = rae.generate_dataset(
                n=350, seed=seed * 100 + 2, K=4, m_echo=5, m_ind=2,
                rho_echo=0.80, rho_ind=0.0, conflict_rate=0.35, echo_wrong_rate=0.80,
                mu=mu_true, sig_echo_val=0.90, sig_ind_val=0.90,
                det_err_rate=0.05, noisy_cluster_swap=0.05, est_rho_bar=True, variant="standard",
            )
            y_val = np.array([q["y"] for q in val_q])
            y_te = np.array([q["y"] for q in te_q])

            def eval_queries(qs, ys, pred_fn):
                acts = np.zeros(len(qs), dtype=int)
                risks = np.zeros(len(qs), dtype=float)
                for i, q in enumerate(qs):
                    acts[i], risks[i] = pred_fn(q)
                return compute_aurc(acts, risks, ys, L_mat)

            def predict_custom_lam(q, lam_val):
                z_cl, v_cl = q["z_cl"], q["v_cl"]
                inv_v = 1.0 / np.maximum(v_cl, 1e-12)
                w = inv_v / np.sum(inv_v)
                z_pool = np.sum(w[:, None] * z_cl, axis=0)
                v_pool = 1.0 / np.sum(inv_v)
                P_A = pooled_posterior_at_beta(z_pool, v_pool, mu_true, beta=1.0, K=4)
                P_cl = cluster_posteriors(z_cl, v_cl, mu_true, beta=1.0, K=4)
                RA = L_mat @ P_A
                R_cl = np.array([L_mat @ P_cl[m] for m in range(len(v_cl))])
                RB = np.maximum(RA, np.max(R_cl, axis=0))
                R = (1.0 - lam_val) * RA + lam_val * RB
                a = int(np.argmin(R))
                return a, float(R[a])

            # Exact canonical baselines (mu=0.80, 9-point grids)
            best_sc, best_xi = 1e9, rae.GRID_CMCH_XI[0]
            for xi in rae.GRID_CMCH_XI:
                sc = eval_queries(val_q, y_val, lambda q, xi=xi: predict_cmch(q["z_cl"], q["v_cl"], q["C_mat"], mu_true, L_mat, xi=xi, beta_bounds=(1.0, 1.0)))
                if sc < best_sc:
                    best_sc, best_xi = sc, xi
            aurc_curr[idx_s] = eval_queries(te_q, y_te, lambda q: predict_cmch(q["z_cl"], q["v_cl"], q["C_mat"], mu_true, L_mat, xi=best_xi, beta_bounds=(1.0, 1.0)))
            aurc_s1[idx_s] = eval_queries(te_q, y_te, lambda q: predict_cmch(q["z_cl"], q["v_cl"], q["C_mat"], mu_true, L_mat, disable_conflict=True, beta_bounds=(1.0, 1.0)))

            best_g, best_tau = 1e9, rae.GRID_GATE_TAU[0]
            for tau in rae.GRID_GATE_TAU:
                sc = eval_queries(val_q, y_val, lambda q, tau=tau: predict_action_aware_graded_gate(q["z_cl"], q["v_cl"], q["C_mat"], mu_true, L_mat, tau_g=tau))
                if sc < best_g:
                    best_g, best_tau = sc, tau
            aurc_gg[idx_s] = eval_queries(te_q, y_te, lambda q: predict_action_aware_graded_gate(q["z_cl"], q["v_cl"], q["C_mat"], mu_true, L_mat, tau_g=best_tau))

            # Constant lambda_Bayes vs Data-dependent lambda_data (untuned xi=1 AND 9-pt equal-budget tuned xi)
            lam_val_data = [data_dependent_lambda_multiclass(q["z_cl"], q["v_cl"], 1.0 if q["C_mat"][0, 1] > 0.5 else 0.0, mu_true, 0.35, 0.05) for q in val_q]
            lam_te_data = [data_dependent_lambda_multiclass(q["z_cl"], q["v_cl"], 1.0 if q["C_mat"][0, 1] > 0.5 else 0.0, mu_true, 0.35, 0.05) for q in te_q]

            aurc_b_const[idx_s] = eval_queries(te_q, y_te, lambda q: predict_custom_lam(q, float(derived_lambda_bayes(np.array([1.0 if q["C_mat"][0, 1] > 0.5 else 0.0]), 0.35, 0.05)[0])))
            aurc_b_data[idx_s] = compute_aurc(
                *zip(*[predict_custom_lam(q, lv) for q, lv in zip(te_q, lam_te_data)]), y_te, L_mat
            ) if False else (lambda pairs: compute_aurc(np.array([a for a, _ in pairs]), np.array([r for _, r in pairs]), y_te, L_mat))(
                [predict_custom_lam(q, lv) for q, lv in zip(te_q, lam_te_data)]
            )

            best_dt, best_xi_dt = 1e9, rae.GRID_CMCH_XI[0]
            for xi in rae.GRID_CMCH_XI:
                pairs = [predict_custom_lam(q, 0.0 if np.isinf(xi) else (lv ** xi)) for q, lv in zip(val_q, lam_val_data)]
                sc = compute_aurc(np.array([a for a, _ in pairs]), np.array([r for _, r in pairs]), y_val, L_mat)
                if sc < best_dt:
                    best_dt, best_xi_dt = sc, xi
            pairs_t = [predict_custom_lam(q, 0.0 if np.isinf(best_xi_dt) else (lv ** best_xi_dt)) for q, lv in zip(te_q, lam_te_data)]
            aurc_b_data_tuned[idx_s] = compute_aurc(np.array([a for a, _ in pairs_t]), np.array([r for _, r in pairs_t]), y_te, L_mat)

        # Bit-for-bit check against canonical phase6_asymmetric_sweep.json
        j_m = p6_json[cname]["methods"]
        diff_cmch = abs(float(np.mean(aurc_curr)) - j_m["CMCH (beta=1)"]["mean"])
        diff_gg = abs(float(np.mean(aurc_gg)) - j_m["GradedGate"]["mean"])
        diff_s1 = abs(float(np.mean(aurc_s1)) - j_m["No-Conflict CMCH (Stage-1 Minimax)"]["mean"]) if "No-Conflict CMCH (Stage-1 Minimax)" in j_m else 0.0
        assert diff_cmch < 1e-12, f"CMCH mismatch {diff_cmch}"
        assert diff_gg < 1e-12, f"GG mismatch {diff_gg}"
        assert diff_s1 < 1e-12, f"S1 mismatch {diff_s1}"

        _, p_data_curr = ttest_rel(aurc_b_data, aurc_curr)
        _, p_dt_curr = ttest_rel(aurc_b_data_tuned, aurc_curr)
        out[cname] = {
            "bit_exact_max_diff": max(diff_cmch, diff_gg, diff_s1),
            "curr_cmch": float(np.mean(aurc_curr)),
            "stage1": float(np.mean(aurc_s1)),
            "graded_gate": float(np.mean(aurc_gg)),
            "const_lambda_bayes": float(np.mean(aurc_b_const)),
            "data_dep_lambda_untuned": float(np.mean(aurc_b_data)),
            "data_dep_lambda_tuned9": float(np.mean(aurc_b_data_tuned)),
            "delta_data_untuned_vs_curr": float(np.mean(aurc_b_data - aurc_curr)),
            "p_data_untuned_vs_curr": float(p_data_curr),
            "delta_data_tuned9_vs_curr": float(np.mean(aurc_b_data_tuned - aurc_curr)),
            "p_data_tuned9_vs_curr": float(p_dt_curr),
        }
    return out


# ----------------------------------------------------------------------
# ITEM 2: Empirical Hull Coverage vs p_ind_flip
# ----------------------------------------------------------------------
def run_item2_hull_coverage() -> list[dict]:
    """Measure exact empirical hull coverage P(p*(x) in conv{p_A, p_e, p_i}) across p_ind_flip."""
    rho, pi, p_echo, mu = 0.80, 0.40, 0.80, 0.80
    cv = cluster_variances(rho)
    v_e, v_i, v_pool = cv["v_e"], cv["v_i"], cv["v_pool"]
    w_e, w_i = cv["w_e"], cv["w_i"]
    n_mc = 200_000
    rows = []

    for p_ind in (0.0, 0.10, 0.25, 0.50):
        rng = np.random.default_rng(50500 + int(p_ind * 100))
        y = rng.integers(0, 2, size=n_mc)
        sgn = np.where(y == 1, 1.0, -1.0)
        is_c = rng.random(n_mc) < pi
        fe = is_c & (rng.random(n_mc) < p_echo)
        fi = is_c & (rng.random(n_mc) < p_ind)

        z_e = np.where(fe, -mu * sgn, mu * sgn) + rng.normal(0.0, math.sqrt(v_e), size=n_mc)
        z_i = np.where(fi, -mu * sgn, mu * sgn) + rng.normal(0.0, math.sqrt(v_i), size=n_mc)
        z_pool = w_e * z_e + w_i * z_i

        logit_e = 2.0 * mu * z_e / v_e
        logit_i = 2.0 * mu * z_i / v_i
        logit_A = logit_e + logit_i

        p_A = sigmoid(logit_A)
        p_e = sigmoid(logit_e)
        p_i = sigmoid(logit_i)
        hull_lo = np.minimum(p_A, np.minimum(p_e, p_i))
        hull_hi = np.maximum(p_A, np.maximum(p_e, p_i))

        # Exact oracle posterior given latent flip state (fe, fi):
        # logit(p*_oracle_state) = (-1)^fe * logit_e + (-1)^fi * logit_i
        s_e = np.where(fe, -1.0, 1.0)
        s_i = np.where(fi, -1.0, 1.0)
        p_star_state = sigmoid(s_e * logit_e + s_i * logit_i)

        # Also marginal true Bayes posterior P(Y=1 | z_e, z_i) marginalizing over (S, fe, fi)
        def lg(z, m, v): return -0.5 * ((z - m) ** 2) / v
        # Mixture weights for (fe, fi) in {(0,0), (1,0), (0,1), (1,1)}
        w00 = (1.0 - pi) + pi * (1.0 - p_echo) * (1.0 - p_ind)
        w10 = pi * p_echo * (1.0 - p_ind)
        w01 = pi * (1.0 - p_echo) * p_ind
        w11 = pi * p_echo * p_ind
        def mix_density(y_val):
            sg = 1.0 if y_val == 1 else -1.0
            l00 = lg(z_e, sg * mu, v_e) + lg(z_i, sg * mu, v_i)
            l10 = lg(z_e, -sg * mu, v_e) + lg(z_i, sg * mu, v_i)
            l01 = lg(z_e, sg * mu, v_e) + lg(z_i, -sg * mu, v_i)
            l11 = lg(z_e, -sg * mu, v_e) + lg(z_i, -sg * mu, v_i)
            m = np.maximum(np.maximum(l00, l10), np.maximum(l01, l11))
            return m, w00 * np.exp(l00 - m) + w10 * np.exp(l10 - m) + w01 * np.exp(l01 - m) + w11 * np.exp(l11 - m)

        m1, d1 = mix_density(1)
        m0, d0 = mix_density(0)
        mm = np.maximum(m1, m0)
        p_star_marg = (d1 * np.exp(m1 - mm)) / (d1 * np.exp(m1 - mm) + d0 * np.exp(m0 - mm))

        cov_state_all = float(np.mean((p_star_state >= hull_lo - 1e-12) & (p_star_state <= hull_hi + 1e-12)))
        cov_state_conf = float(np.mean(((p_star_state >= hull_lo - 1e-12) & (p_star_state <= hull_hi + 1e-12))[is_c]))
        cov_marg_all = float(np.mean((p_star_marg >= hull_lo - 1e-12) & (p_star_marg <= hull_hi + 1e-12)))
        cov_marg_conf = float(np.mean(((p_star_marg >= hull_lo - 1e-12) & (p_star_marg <= hull_hi + 1e-12))[is_c]))
        joint_fail_rate = float(np.mean(fe & fi))

        rows.append({
            "p_ind_flip": p_ind,
            "joint_failure_rate": joint_fail_rate,
            "hull_cov_state_all": cov_state_all,
            "hull_cov_state_conflict": cov_state_conf,
            "hull_cov_marginal_all": cov_marg_all,
            "hull_cov_marginal_conflict": cov_marg_conf,
        })
    return rows


# ----------------------------------------------------------------------
# ITEMS 1 (H=2), 3 (Contamination Hulls), & 4 (Equal 9-pt Tuning Budget)
# ----------------------------------------------------------------------
def run_items_1_3_4_equal_budget_grid() -> dict:
    """Rerun p_ind_flip in {0.0, 0.25, 0.50} x eps in {0.0, 0.10, 0.20} (cFP=4, rho=0.80, pi=0.40, 30 seeds)
    with STRICT EQUAL 9-POINT VALIDATION TUNING BUDGET for every tuned method!
    """
    c_fp, rho, pi_true, p_echo, mu = 4.0, 0.80, 0.40, 0.80, 0.80
    cv = cluster_variances(rho)
    v_e, v_i, v_pool = cv["v_e"], cv["v_i"], cv["v_pool"]
    w_e, w_i, c_sc = cv["w_e"], cv["w_i"], cv["c_scale"]
    n_seeds, n_val, n_test = 30, 300, 1200
    L_max0, L_max1 = 1.0, c_fp
    # Uniform posterior U = (0.5, 0.5) has expected risks (0.5, 0.5*c_fp)
    RU0, RU1 = 0.5, 0.5 * c_fp

    # Equal 9-point validation grids
    GRID_XI_9 = [0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, float("inf")]
    GRID_TAU_9 = [0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.55, 0.70]
    GRID_SOFT_9 = [(al, c0) for al in (0.10, 0.30, 0.55) for c0 in (0.25, 0.50, 0.75)]  # 9 pts, gamma=5.0
    GRID_ETA_9 = [0.0, 0.05, 0.10, 0.20, 0.35, 0.50, 0.65, 0.80, 1.0]

    methods = [
        "CMCH_Curr_9pt",
        "DataDep_Untuned",
        "DataDep_Marg_Untuned",
        "DataDep_Misspec0_Untuned",
        "DataDep_9pt",
        "ContamHull_PB_U_9pt",
        "EpsContam_PA_Lmax_9pt",
        "GradedGate_9pt",
        "SoftGate_9pt",
    ]

    grid_out = {}
    idx = 0
    for p_ind in (0.0, 0.25, 0.50):
        for eps in (0.0, 0.10, 0.20):
            sc_map = {m: np.zeros(n_seeds) for m in methods}
            for s in range(n_seeds):
                rng = np.random.default_rng(610000 + idx * 1000 + s)
                N = n_val + n_test
                y = rng.integers(0, 2, size=N)
                sgn = np.where(y == 1, 1.0, -1.0)
                is_c = rng.random(N) < pi_true
                fe = is_c & (rng.random(N) < p_echo)
                fi = is_c & (rng.random(N) < p_ind)
                z_e = np.where(fe, -mu * sgn, mu * sgn) + rng.normal(0.0, math.sqrt(v_e), size=N)
                z_i = np.where(fi, -mu * sgn, mu * sgn) + rng.normal(0.0, math.sqrt(v_i), size=N)

                if eps > 0.0:
                    flip = rng.random(N) < eps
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

                def score_pair(R0, R1, yy):
                    return _vectorized_aurc_binary((R1 < R0).astype(int), np.minimum(R0, R1), yy, c_fp)

                # 1) Current CMCH (9-pt xi)
                best_v, best_xi = 1e9, 1.0
                for xi in GRID_XI_9:
                    lv = np.where(lam1[:n_val] >= 1.0 - 1e-12, 1.0, 0.0) if np.isinf(xi) else (lam1[:n_val] ** xi)
                    v = score_pair((1 - lv) * RA0[:n_val] + lv * RB0[:n_val], (1 - lv) * RA1[:n_val] + lv * RB1[:n_val], yv)
                    if v < best_v: best_v, best_xi = v, xi
                lt = np.where(lam1[n_val:] >= 1.0 - 1e-12, 1.0, 0.0) if np.isinf(best_xi) else (lam1[n_val:] ** best_xi)
                sc_map["CMCH_Curr_9pt"][s] = score_pair((1 - lt) * RA0[n_val:] + lt * RB0[n_val:], (1 - lt) * RA1[n_val:] + lt * RB1[n_val:], yt)

                # 2) Data-dependent lambda (oracle p_ind, marginalized p_ind, misspecified p_ind=0, and 9-pt tuned xi)
                ld_or = data_dependent_lambda_binary(z_e, z_i, s_hat, v_e, v_i, mu, pi_true, eps, p_echo, p_ind)
                ld_mg = data_dependent_lambda_binary(z_e, z_i, s_hat, v_e, v_i, mu, pi_true, eps, p_echo, [0.0, 0.25, 0.50])
                ld_m0 = data_dependent_lambda_binary(z_e, z_i, s_hat, v_e, v_i, mu, pi_true, eps, p_echo, 0.0)

                for name_d, l_arr in [("DataDep_Untuned", ld_or), ("DataDep_Marg_Untuned", ld_mg), ("DataDep_Misspec0_Untuned", ld_m0)]:
                    lv = l_arr[n_val:]
                    sc_map[name_d][s] = score_pair((1 - lv) * RA0[n_val:] + lv * RB0[n_val:], (1 - lv) * RA1[n_val:] + lv * RB1[n_val:], yt)

                best_v, best_xi = 1e9, 1.0
                for xi in GRID_XI_9:
                    lv = np.where(ld_or[:n_val] >= 1.0 - 1e-12, 1.0, 0.0) if np.isinf(xi) else (ld_or[:n_val] ** xi)
                    v = score_pair((1 - lv) * RA0[:n_val] + lv * RB0[:n_val], (1 - lv) * RA1[:n_val] + lv * RB1[:n_val], yv)
                    if v < best_v: best_v, best_xi = v, xi
                lt = np.where(ld_or[n_val:] >= 1.0 - 1e-12, 1.0, 0.0) if np.isinf(best_xi) else (ld_or[n_val:] ** best_xi)
                sc_map["DataDep_9pt"][s] = score_pair((1 - lt) * RA0[n_val:] + lt * RB0[n_val:], (1 - lt) * RA1[n_val:] + lt * RB1[n_val:], yt)

                # 3) Contamination Hull conv(P_B U {U}) with contamination eta * lam1 (9-pt eta)
                # Upper risk of conv(P_B U {U}) is max(R_B, R_U) where R_U = (0.5, 0.5*c_fp)
                RBU0 = np.maximum(RB0, RU0)
                RBU1 = np.maximum(RB1, RU1)
                best_v, best_eta = 1e9, 0.0
                for eta in GRID_ETA_9:
                    lv = lam1[:n_val]
                    R0 = (1 - lv) * RA0[:n_val] + lv * ((1 - eta) * RB0[:n_val] + eta * RBU0[:n_val])
                    R1 = (1 - lv) * RA1[:n_val] + lv * ((1 - eta) * RB1[:n_val] + eta * RBU1[:n_val])
                    v = score_pair(R0, R1, yv)
                    if v < best_v: best_v, best_eta = v, eta
                lt = lam1[n_val:]
                sc_map["ContamHull_PB_U_9pt"][s] = score_pair(
                    (1 - lt) * RA0[n_val:] + lt * ((1 - best_eta) * RB0[n_val:] + best_eta * RBU0[n_val:]),
                    (1 - lt) * RA1[n_val:] + lt * ((1 - best_eta) * RB1[n_val:] + best_eta * RBU1[n_val:]),
                    yt,
                )

                # 4) Huber eps-contamination of P_A: (1 - eta*lam1)*R_A + (eta*lam1)*L_max (9-pt eta)
                best_v, best_eta = 1e9, 0.0
                for eta in GRID_ETA_9:
                    w_c = eta * lam1[:n_val]
                    v = score_pair((1 - w_c) * RA0[:n_val] + w_c * L_max0, (1 - w_c) * RA1[:n_val] + w_c * L_max1, yv)
                    if v < best_v: best_v, best_eta = v, eta
                w_ct = best_eta * lam1[n_val:]
                sc_map["EpsContam_PA_Lmax_9pt"][s] = score_pair((1 - w_ct) * RA0[n_val:] + w_ct * L_max0, (1 - w_ct) * RA1[n_val:] + w_ct * L_max1, yt)

                # 5) GradedGate (9-pt tau)
                best_v, best_tau = 1e9, 0.1
                for tau in GRID_TAU_9:
                    wp = np.where(lam1[:n_val] > tau, 0.5 * lam1[:n_val], 0.0)
                    v = score_pair((1 - wp) * RA0[:n_val] + wp * L_max0, (1 - wp) * RA1[:n_val] + wp * L_max1, yv)
                    if v < best_v: best_v, best_tau = v, tau
                wpt = np.where(lam1[n_val:] > best_tau, 0.5 * lam1[n_val:], 0.0)
                sc_map["GradedGate_9pt"][s] = score_pair((1 - wpt) * RA0[n_val:] + wpt * L_max0, (1 - wpt) * RA1[n_val:] + wpt * L_max1, yt)

                # 6) SoftGate (equal 9-pt grid!)
                best_v, best_p = 1e9, (0.30, 0.50)
                for al, c0 in GRID_SOFT_9:
                    ws = al * sigmoid(5.0 * (lam1[:n_val] - c0))
                    v = score_pair((1 - ws) * RA0[:n_val] + ws * L_max0, (1 - ws) * RA1[:n_val] + ws * L_max1, yv)
                    if v < best_v: best_v, best_p = v, (al, c0)
                al, c0 = best_p
                wst = al * sigmoid(5.0 * (lam1[n_val:] - c0))
                sc_map["SoftGate_9pt"][s] = score_pair((1 - wst) * RA0[n_val:] + wst * L_max0, (1 - wst) * RA1[n_val:] + wst * L_max1, yt)

            grid_out[f"p_ind={p_ind:.2f}_eps={eps:.2f}"] = {
                m: {"mean": float(np.mean(sc_map[m])), "ci95": float(1.96 * np.std(sc_map[m], ddof=1) / math.sqrt(n_seeds))}
                for m in methods
            }
            idx += 1
    return grid_out


# ----------------------------------------------------------------------
# ITEM 5: Task 1c Fixes (Extra Nulls + 12 Held-Out Settings x 200 Seeds + Calibration Slope)
# ----------------------------------------------------------------------
def run_item5_task1c_fixes() -> dict:
    t1b = json.loads((REPO_ROOT / "results/task1b_diagnostics.json").read_text())
    all_res_path = REPO_ROOT / "results/original_canonical/all_results.json"
    if not all_res_path.exists():
        all_res_path = REPO_ROOT / "results/original_canonical/all_results.json"
    orig_cells = json.loads(all_res_path.read_text())["regime_map_64"]["cells"]
    fixed_cells = t1b["item3_fixed_param_64cell_cells"]
    pop_eps_stars = t1b["item2_pop_aurc_eps_stars"]

    # Extra null predictors with exact McNemar p
    null_comp = {}
    for mlabel, cells in [("original_tuned", orig_cells), ("fixed_params", fixed_cells)]:
        eps_arr = np.array([c.get("eps", c.get("det_err_rate")) for c in cells])
        y_pos = np.array([1 if c["delta_gate_minus_cmch"] > 0 else 0 for c in cells])
        es_arr = np.array([
            pop_eps_stars[f"cFP={c['c_fp']:.0f}_rho={c['rho_echo']:.2f}"][f"{c.get('pi', c.get('conflict_rate')):.2f}"]["eps_star_pop_graded"]
            for c in cells
        ])
        mean_es = float(np.mean(es_arr))

        pred_pop = (eps_arr > es_arr).astype(int)
        pred_eps0 = (eps_arr > 0.0).astype(int)  # eps* = 0 null
        pred_const_mean = (eps_arr > mean_es).astype(int)  # constant mean crossing null

        def exact_mcnemar(pa, pb):
            ok_a = (pa == y_pos).astype(int)
            ok_b = (pb == y_pos).astype(int)
            n10 = int(np.sum((ok_a == 1) & (ok_b == 0)))
            n01 = int(np.sum((ok_a == 0) & (ok_b == 1)))
            p_val = float(binomtest(min(n10, n01), n10 + n01, 0.5).pvalue) if (n10 + n01) > 0 else 1.0
            return {"acc_pop": float(np.mean(ok_a)), "acc_null": float(np.mean(ok_b)), "n10": n10, "n01": n01, "exact_mcnemar_p": p_val}

        null_comp[mlabel] = {
            "mean_eps_star": mean_es,
            "vs_eps_star_0": exact_mcnemar(pred_pop, pred_eps0),
            "vs_const_mean_crossing": exact_mcnemar(pred_pop, pred_const_mean),
        }

    # 12 held-out prospective settings x 200 seeds/point (vectorized across seeds for speed!)
    rho, mu = 0.80, 0.80
    cv = cluster_variances(rho)
    v_e, v_i, v_pool = cv["v_e"], cv["v_i"], cv["v_pool"]
    w_e, w_i, c_sc = cv["w_e"], cv["w_i"], cv["c_scale"]
    eps_grid = np.round(np.arange(0.00, 0.165, 0.01), 2)
    n_seeds, n_test = 200, 1200

    cfp_list = (1.5, 2.0, 3.0, 5.0)
    pi_list = (0.15, 0.30, 0.50)

    # Pre-compute all 12 predictions BEFORE simulating
    pre_preds = {}
    for c_fp in cfp_list:
        curves_g = compute_population_aurc_curves(c_fp, rho, gamma=c_sc, w_g=0.5 * c_sc)
        for pi in pi_list:
            pre_preds[(c_fp, pi)] = solve_pop_aurc_eps_star(curves_g, pi)

    prosp_12 = []
    s_idx = 0
    for c_fp in cfp_list:
        L_max0, L_max1 = 1.0, float(c_fp)
        for pi in pi_list:
            pred_eps = pre_preds[(c_fp, pi)]
            delta_mat = np.zeros((n_seeds, len(eps_grid)))
            for j, eps in enumerate(eps_grid):
                for s in range(n_seeds):
                    rng = np.random.default_rng(980000 + s_idx * 10000 + j * 300 + s)
                    y = rng.integers(0, 2, size=n_test)
                    sgn = np.where(y == 1, 1.0, -1.0)
                    is_c = rng.random(n_test) < pi
                    fe = is_c & (rng.random(n_test) < 0.80)
                    z_e = np.where(fe, -mu * sgn, mu * sgn) + rng.normal(0.0, math.sqrt(v_e), size=n_test)
                    z_i = mu * sgn + rng.normal(0.0, math.sqrt(v_i), size=n_test)
                    if eps > 0.0:
                        flip = rng.random(n_test) < eps
                        obs_c = np.where(
                            is_c,
                            np.where(flip, rng.uniform(0.0, 0.2, n_test), rng.uniform(0.9, 1.0, n_test)),
                            np.where(flip, rng.uniform(0.8, 1.0, n_test), rng.uniform(0.0, 0.1, n_test)),
                        )
                    else:
                        obs_c = np.where(is_c, 1.0, 0.0)
                    lam1 = np.minimum(1.0, c_sc * obs_c)
                    z_pool = w_e * z_e + w_i * z_i
                    p_100 = sigmoid(2.0 * mu * z_pool / v_pool)
                    p_e = sigmoid(2.0 * mu * z_e / v_e)
                    p_i = sigmoid(2.0 * mu * z_i / v_i)
                    RA0, RA1 = p_100, c_fp * (1.0 - p_100)
                    RB0 = np.maximum(RA0, np.maximum(p_e, p_i))
                    RB1 = np.maximum(RA1, c_fp * np.maximum(1.0 - p_e, 1.0 - p_i))
                    R0 = (1.0 - lam1) * RA0 + lam1 * RB0
                    R1 = (1.0 - lam1) * RA1 + lam1 * RB1
                    cmch_a = _vectorized_aurc_binary((R1 < R0).astype(int), np.minimum(R0, R1), y, c_fp)
                    w_pen = np.where(lam1 > 0.25, 0.5 * lam1, 0.0)
                    G0 = (1.0 - w_pen) * RA0 + w_pen * L_max0
                    G1 = (1.0 - w_pen) * RA1 + w_pen * L_max1
                    gate_a = _vectorized_aurc_binary((G1 < G0).astype(int), np.minimum(G0, G1), y, c_fp)
                    delta_mat[s, j] = gate_a - cmch_a

            def zcross(mc):
                if mc[0] >= 0.0: return 0.0
                for k in range(len(mc) - 1):
                    if mc[k] < 0.0 and mc[k + 1] >= 0.0:
                        return float(eps_grid[k] + (-mc[k] / (mc[k + 1] - mc[k])) * (eps_grid[k + 1] - eps_grid[k]))
                return float(eps_grid[-1])

            obs_c = zcross(np.mean(delta_mat, axis=0))
            rng_b = np.random.default_rng(88800 + s_idx)
            bc = np.array([zcross(np.mean(delta_mat[rng_b.integers(0, n_seeds, size=n_seeds)], axis=0)) for _ in range(2000)])
            lo, hi = float(np.percentile(bc, 2.5)), float(np.percentile(bc, 97.5))
            prosp_12.append({
                "c_fp": c_fp, "pi": pi, "pred_eps_star": pred_eps,
                "obs_crossing": obs_c, "ci95_lo": lo, "ci95_hi": hi,
                "in_ci95": bool(lo <= pred_eps <= hi), "abs_err": abs(pred_eps - obs_c),
            })
            s_idx += 1

    preds = np.array([r["pred_eps_star"] for r in prosp_12])
    obss = np.array([r["obs_crossing"] for r in prosp_12])
    lr = linregress(preds, obss)
    return {
        "extra_nulls_exact_mcnemar": null_comp,
        "prospective_12_settings_200seeds": prosp_12,
        "calibration_summary": {
            "n_settings": len(prosp_12),
            "n_in_ci95": sum(1 for r in prosp_12 if r["in_ci95"]),
            "mae": float(np.mean(np.abs(preds - obss))),
            "calibration_slope": float(lr.slope),
            "calibration_intercept": float(lr.intercept),
            "calibration_r2": float(lr.rvalue ** 2),
            "calibration_p": float(lr.pvalue),
        },
    }


def main():
    r01 = run_item0_and_1_canonical_k4()
    r2 = run_item2_hull_coverage()
    r134 = run_items_1_3_4_equal_budget_grid()
    r5 = run_item5_task1c_fixes()

    out = {
        "item0_and_1_canonical_k4_reconciled": r01,
        "item2_hull_coverage_vs_p_ind_flip": r2,
        "items_1_3_4_equal_budget_9pt_grid": r134,
        "item5_task1c_fixes": r5,
    }
    (REPO_ROOT / "results/task2b_complete.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("=== ITEM 0 & 1: Canonical K=4 Reconciled Bit-for-Bit (mu=0.80, seeds 7000-7019) ===")
    for cname, v in r01.items():
        print(f"  {cname:20s} | bit_diff={v['bit_exact_max_diff']:.1e} | Curr={v['curr_cmch']:.4f} | S1={v['stage1']:.4f} | GG={v['graded_gate']:.4f} | ConstB={v['const_lambda_bayes']:.4f} | DataUnt={v['data_dep_lambda_untuned']:.4f} (p={v['p_data_untuned_vs_curr']:.4f}) | Data9pt={v['data_dep_lambda_tuned9']:.4f} (p={v['p_data_tuned9_vs_curr']:.4f})")

    print("\n=== ITEM 2: Empirical Hull Coverage vs p_ind_flip (200k MC, rho=0.80, pi=0.40) ===")
    for r in r2:
        print(f"  p_ind={r['p_ind_flip']:.2f} | joint_fail={r['joint_failure_rate']*100:4.1f}% | state_cov(all/conf)={r['hull_cov_state_all']*100:5.1f}%/{r['hull_cov_state_conflict']*100:5.1f}% | marg_cov(all/conf)={r['hull_cov_marginal_all']*100:5.1f}%/{r['hull_cov_marginal_conflict']*100:5.1f}%")

    print("\n=== ITEMS 1, 3, 4: Equal 9-pt Budget Grid (cFP=4, rho=0.80, pi=0.40, 30 seeds) ===")
    for k, v in r134.items():
        print(f"  {k:20s} | Curr={v['CMCH_Curr_9pt']['mean']:.4f} | DD_Unt={v['DataDep_Untuned']['mean']:.4f} | DD_Mrg={v['DataDep_Marg_Untuned']['mean']:.4f} | DD_M0={v['DataDep_Misspec0_Untuned']['mean']:.4f} | DD_9pt={v['DataDep_9pt']['mean']:.4f} | PBU_9pt={v['ContamHull_PB_U_9pt']['mean']:.4f} | EpsPA_9pt={v['EpsContam_PA_Lmax_9pt']['mean']:.4f} | GG_9pt={v['GradedGate_9pt']['mean']:.4f} | SG_9pt={v['SoftGate_9pt']['mean']:.4f}")

    print("\n=== ITEM 5: Task 1c Extra Nulls & 12-Setting Prospective Calibration (200 seeds) ===")
    for ml, d in r5["extra_nulls_exact_mcnemar"].items():
        print(f"  [{ml}] mean_eps*={d['mean_eps_star']:.4f} | vs(eps*=0): {d['vs_eps_star_0']} | vs(const_mean): {d['vs_const_mean_crossing']}")
    cal = r5["calibration_summary"]
    print(f"  12-setting 200-seed calibration: in_CI95={cal['n_in_ci95']}/12, MAE={cal['mae']:.4f}, slope={cal['calibration_slope']:.3f}, intercept={cal['calibration_intercept']:+.4f}, R2={cal['calibration_r2']:.3f} (p={cal['calibration_p']:.2e})")
    for r in r5["prospective_12_settings_200seeds"]:
        print(f"    cFP={r['c_fp']:3.1f} pi={r['pi']:.2f} | pred={r['pred_eps_star']:.4f} | obs={r['obs_crossing']:.4f} [{r['ci95_lo']:.4f}, {r['ci95_hi']:.4f}] | inCI={r['in_ci95']}")


if __name__ == "__main__":
    main()
