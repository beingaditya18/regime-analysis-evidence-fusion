#!/usr/bin/env python3
"""Task 2c (Items 1-5):
  1. Canonical K=4 sweep (seeds 7000-7019, C1-C4) with validation-estimated mu_hat for ALL methods
     (CMCH, Stage-1, GradedGate, SoftGate, DS, Cautious, Cattaneo, ContamHull, EpsContam) +
     paired t-tests vs Table 5 (oracle mu=0.80).
  2. Validation-only estimation of (pi, p_echo, p_ind, eps, mu) via EM on labeled validation data
     (zero access to latent is_conflict or oracle params) for lambda_data; rerun H=2 (K=4),
     H>=3 (H in {3,4}, K=4), and p_ind x eps grid; add 2H/(H-1) CMCH baseline vs canonical 4*sum.
  3. Paired t-tests with 95% CIs and Holm-adjusted p for ContamHull & EpsContam vs SoftGate,
     GradedGate, and Current CMCH on the p_ind x eps grid (30 seeds, 9-pt equal budget).
  4. Task 1c: rerun the 12 held-out prospective settings (200 seeds) with a binary-flip indicator
     (no jitter); report predicted vs observed crossings, 95% CI coverage, MAE, slope, R^2.
  5. Task 3: test identifiability when class prior q = P(Y=1) != 0.5 (q in {0.50, 0.65, 0.80}),
     computing exact max|P_A-P_B|, KL(P_A||P_B), Bayes-optimal detector-free AUROC, and AUROC(S_hat).

Outputs:
  - results/task2c_part1.json
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import numpy as np
from scipy.stats import ttest_rel, linregress, ks_2samp
from sklearn.metrics import roc_auc_score

SRC_DIR = Path(__file__).resolve().parent
REPO_ROOT = SRC_DIR.parent
for p in [SRC_DIR, REPO_ROOT / "src"]:
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import run_all_experiments as rae
from fusion_core import (
    compute_aurc,
    compute_lambda1,
    predict_cmch,
    predict_action_aware_graded_gate,
    cluster_posteriors,
    pooled_posterior_at_beta,
    summary_to_bba,
    combine_ds,
    combine_cautious,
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
from run_task2_derived_lambda import COST_MATRICES
from run_task2b_complete import (
    data_dependent_lambda_binary,
    data_dependent_lambda_multiclass,
)

GRID_XI_9 = [0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, float("inf")]
GRID_TAU_9 = [0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.55, 0.70]
GRID_SOFT_9 = [(al, c0) for al in (0.10, 0.30, 0.55) for c0 in (0.25, 0.50, 0.75)]
GRID_ETA_9 = [0.0, 0.05, 0.10, 0.20, 0.35, 0.50, 0.65, 0.80, 1.0]
GRID_BELIEF_9 = [(s, c) for s in (0.5, 1.0, 2.0) for c in (0.25, 1.0, 4.0)]


def holm_adjust(p_dict: dict[str, float]) -> dict[str, float]:
    items = sorted(p_dict.items(), key=lambda kv: kv[1])
    m = len(items)
    out = {}
    running = 0.0
    for idx, (k, p) in enumerate(items):
        adj = min(1.0, (m - idx) * p)
        running = max(running, adj)
        out[k] = float(running)
    return out


# ----------------------------------------------------------------------
# Validation-only EM estimators for (pi, eps, p_echo, p_ind) from (z_cl, y, s_hat)
# Zero access to latent is_conflict or oracle parameters!
# ----------------------------------------------------------------------
def estimate_params_binary_val_em(
    z_e: np.ndarray, z_i: np.ndarray, y: np.ndarray, s_hat: np.ndarray,
    v_e: float, v_i: float, mu_hat: float, n_iter: int = 20,
) -> dict:
    """Estimate (pi, eps, p_echo, p_ind) strictly from labeled validation (z_e, z_i, y, s_hat)."""
    sgn = np.where(y == 1, 1.0, -1.0)
    def lg(z, m, v): return -0.5 * ((z - m) ** 2) / v

    le_clean = lg(z_e, mu_hat * sgn, v_e)
    le_flip = lg(z_e, -mu_hat * sgn, v_e)
    li_clean = lg(z_i, mu_hat * sgn, v_i)
    li_flip = lg(z_i, -mu_hat * sgn, v_i)

    # Normalize per-query log-likelihoods
    me = np.maximum(le_clean, le_flip)
    pe_c, pe_f = np.exp(le_clean - me), np.exp(le_flip - me)
    mi = np.maximum(li_clean, li_flip)
    pi_c, pi_f = np.exp(li_clean - mi), np.exp(li_flip - mi)

    pi, eps, p_echo, p_ind = float(np.clip(np.mean(s_hat), 0.05, 0.90)), 0.10, 0.70, 0.15
    for _ in range(n_iter):
        p_sh1 = np.where(s_hat > 0.5, 1.0 - eps, eps)
        p_sh0 = np.where(s_hat > 0.5, eps, 1.0 - eps)

        # Joint likelihoods for 5 latent states: S=0 (00), and S=1 x {(00),(10),(01),(11)}
        L_s0 = (1.0 - pi) * p_sh0 * pe_c * pi_c
        L_1_00 = pi * p_sh1 * (1.0 - p_echo) * (1.0 - p_ind) * pe_c * pi_c
        L_1_10 = pi * p_sh1 * p_echo * (1.0 - p_ind) * pe_f * pi_c
        L_1_01 = pi * p_sh1 * (1.0 - p_echo) * p_ind * pe_c * pi_f
        L_1_11 = pi * p_sh1 * p_echo * p_ind * pe_f * pi_f

        Z = np.maximum(L_s0 + L_1_00 + L_1_10 + L_1_01 + L_1_11, 1e-300)
        g_s1 = (L_1_00 + L_1_10 + L_1_01 + L_1_11) / Z
        g_fe_s1 = (L_1_10 + L_1_11) / Z
        g_fi_s1 = (L_1_01 + L_1_11) / Z

        sum_s1 = float(np.sum(g_s1))
        pi = float(np.clip(np.mean(g_s1), 0.02, 0.95))
        p_echo = float(np.clip(np.sum(g_fe_s1) / max(sum_s1, 1e-6), 0.05, 0.98))
        p_ind = float(np.clip(np.sum(g_fi_s1) / max(sum_s1, 1e-6), 0.0, 0.95))
        # eps = P(S_hat != S)
        mismatch = np.where(s_hat > 0.5, 1.0 - g_s1, g_s1)
        eps = float(np.clip(np.mean(mismatch), 0.005, 0.45))

    return {"pi": pi, "eps": eps, "p_echo": p_echo, "p_ind": p_ind, "mu": mu_hat}


def estimate_params_multiclass_val_em(
    z_cl: np.ndarray, v_cl: np.ndarray, y: np.ndarray, s_hat: np.ndarray,
    mu_hat: float, n_iter: int = 15,
) -> dict:
    """Estimate (pi, eps, p_echo) strictly from labeled validation (z_cl, y, s_hat) for K>=3."""
    N, H, K = z_cl.shape
    # Cluster 0 clean vs wrong-class log-likelihood given y
    v0 = v_cl[:, 0] if v_cl.ndim == 2 else np.full(N, v_cl[0])
    ll_c = np.zeros(N)
    ll_w = np.zeros(N)
    for i in range(N):
        yi = int(y[i])
        m_c = np.zeros(K); m_c[yi] = mu_hat
        ll_c[i] = -0.5 * float(np.sum((z_cl[i, 0] - m_c) ** 2)) / max(v0[i], 1e-8)
        w_terms = []
        for w in range(K):
            if w != yi:
                m_w = np.zeros(K); m_w[w] = mu_hat
                w_terms.append(-0.5 * float(np.sum((z_cl[i, 0] - m_w) ** 2)) / max(v0[i], 1e-8))
        mw = max(w_terms)
        ll_w[i] = mw + math.log(sum(math.exp(t - mw) for t in w_terms) / (K - 1))

    m0 = np.maximum(ll_c, ll_w)
    p0_c, p0_w = np.exp(ll_c - m0), np.exp(ll_w - m0)

    pi, eps, p_echo = float(np.clip(np.mean(s_hat), 0.05, 0.90)), 0.08, 0.75
    for _ in range(n_iter):
        p_sh1 = np.where(s_hat > 0.5, 1.0 - eps, eps)
        p_sh0 = np.where(s_hat > 0.5, eps, 1.0 - eps)
        L_s0 = (1.0 - pi) * p_sh0 * p0_c
        L_1_c = pi * p_sh1 * (1.0 - p_echo) * p0_c
        L_1_w = pi * p_sh1 * p_echo * p0_w
        Z = np.maximum(L_s0 + L_1_c + L_1_w, 1e-300)
        g_s1 = (L_1_c + L_1_w) / Z
        g_w = L_1_w / Z
        pi = float(np.clip(np.mean(g_s1), 0.02, 0.95))
        p_echo = float(np.clip(np.sum(g_w) / max(float(np.sum(g_s1)), 1e-6), 0.05, 0.98))
        eps = float(np.clip(np.mean(np.where(s_hat > 0.5, 1.0 - g_s1, g_s1)), 0.005, 0.45))

    return {"pi": pi, "eps": eps, "p_echo": p_echo, "mu": mu_hat}


# ----------------------------------------------------------------------
# ITEM 1 + ITEM 2 (K=4 canonical sweep with est. mu_hat vs oracle mu=0.80)
# ----------------------------------------------------------------------
def run_item1_and_2_k4_muhat() -> dict:
    n_seeds = 20
    seeds = list(range(7000, 7000 + n_seeds))
    mu_oracle = 0.80
    method_names = [
        "CMCH (beta=1)",
        "Stage-1 (Minimax lam=0)",
        "GradedGate",
        "SoftGate",
        "DS (Cluster)",
        "Cautious (Cluster)",
        "MinConflict-BBA (Cattaneo)",
        "ContamHull conv(PB U {U})",
        "EpsContam PA",
        "DataDep_ValEM_Untuned",
        "DataDep_ValEM_9pt",
    ]
    out = {}

    for cname, L_mat in COST_MATRICES.items():
        L_max = np.max(L_mat, axis=1)
        R_U = L_mat @ np.full(4, 0.25)
        res_oracle = {m: np.zeros(n_seeds) for m in method_names}
        res_muhat = {m: np.zeros(n_seeds) for m in method_names}
        est_logs = []

        for idx_s, seed in enumerate(seeds):
            val_q = rae.generate_dataset(
                n=200, seed=seed * 100 + 1, K=4, m_echo=5, m_ind=2,
                rho_echo=0.80, rho_ind=0.0, conflict_rate=0.35, echo_wrong_rate=0.80,
                mu=mu_oracle, sig_echo_val=0.90, sig_ind_val=0.90,
                det_err_rate=0.05, noisy_cluster_swap=0.05, est_rho_bar=True, variant="standard",
            )
            te_q = rae.generate_dataset(
                n=350, seed=seed * 100 + 2, K=4, m_echo=5, m_ind=2,
                rho_echo=0.80, rho_ind=0.0, conflict_rate=0.35, echo_wrong_rate=0.80,
                mu=mu_oracle, sig_echo_val=0.90, sig_ind_val=0.90,
                det_err_rate=0.05, noisy_cluster_swap=0.05, est_rho_bar=True, variant="standard",
            )
            y_val = np.array([q["y"] for q in val_q])
            y_te = np.array([q["y"] for q in te_q])
            val_sums = [(q["z_cl"], q["v_cl"], q["C_mat"], float(np.mean(q["rho_hats"]))) for q in val_q]
            mu_hat = rae.estimate_mu_from_validation(val_sums, y_val, 4)

            # Validation-only EM for lambda_data
            z_val_arr = np.array([q["z_cl"] for q in val_q])
            v_val_arr = np.array([q["v_cl"] for q in val_q])
            sh_val = np.array([1.0 if q["C_mat"][0, 1] > 0.5 else 0.0 for q in val_q])
            em_p = estimate_params_multiclass_val_em(z_val_arr, v_val_arr, y_val, sh_val, mu_hat)
            est_logs.append(em_p)

            def eval_all_for_mu(mu_use: float, use_em_for_dd: bool) -> dict[str, float]:
                # Precompute per-query RA, RB, lam1
                def precomp(qs):
                    RA_l, RB_l, lam_l, ld_l = [], [], [], []
                    for q in qs:
                        z_cl, v_cl, C_mat = q["z_cl"], q["v_cl"], q["C_mat"]
                        inv_v = 1.0 / np.maximum(v_cl, 1e-12)
                        om = inv_v / np.sum(inv_v)
                        z_pool = np.sum(om[:, None] * z_cl, axis=0)
                        v_pool = float(1.0 / np.sum(inv_v))
                        P_A = pooled_posterior_at_beta(z_pool, v_pool, mu_use, beta=1.0, K=4)
                        P_cl = cluster_posteriors(z_cl, v_cl, mu_use, beta=1.0, K=4)
                        RA = L_mat @ P_A
                        R_cl = np.array([L_mat @ P_cl[m] for m in range(len(v_cl))])
                        RB = np.maximum(RA, np.max(R_cl, axis=0))
                        lam1 = compute_lambda1(om, C_mat)
                        sh = 1.0 if C_mat[0, 1] > 0.5 else 0.0
                        if use_em_for_dd:
                            ld = data_dependent_lambda_multiclass(z_cl, v_cl, sh, em_p["mu"], em_p["pi"], em_p["eps"], em_p["p_echo"])
                        else:
                            ld = data_dependent_lambda_multiclass(z_cl, v_cl, sh, mu_oracle, 0.35, 0.05, 0.80)
                        RA_l.append(RA); RB_l.append(RB); lam_l.append(lam1); ld_l.append(ld)
                    return np.array(RA_l), np.array(RB_l), np.array(lam_l), np.array(ld_l)

                RAv, RBv, lamv, ldv = precomp(val_q)
                RAt, RBt, lamt, ldt = precomp(te_q)
                RBUv, RBUt = np.maximum(RBv, R_U[None, :]), np.maximum(RBt, R_U[None, :])

                def score_R(R_mat, yy):
                    return compute_aurc(np.argmin(R_mat, axis=1), np.min(R_mat, axis=1), yy, L_mat)

                r = {}
                # 1) CMCH (beta=1, 9-pt xi)
                best_sc, best_xi = 1e9, 1.0
                for xi in GRID_XI_9:
                    lv = np.where(lamv >= 1.0 - 1e-12, 1.0, 0.0) if np.isinf(xi) else (lamv ** xi)
                    sc = score_R((1 - lv[:, None]) * RAv + lv[:, None] * RBv, y_val)
                    if sc < best_sc: best_sc, best_xi = sc, xi
                lt = np.where(lamt >= 1.0 - 1e-12, 1.0, 0.0) if np.isinf(best_xi) else (lamt ** best_xi)
                r["CMCH (beta=1)"] = score_R((1 - lt[:, None]) * RAt + lt[:, None] * RBt, y_te)

                # 2) Stage-1
                r["Stage-1 (Minimax lam=0)"] = score_R(RAt, y_te)

                # 3) GradedGate (9-pt tau)
                best_sc, best_tau = 1e9, 0.0
                for tau in GRID_TAU_9:
                    wp = np.where(lamv > tau, 0.5 * lamv, 0.0)[:, None]
                    sc = score_R((1 - wp) * RAv + wp * L_max[None, :], y_val)
                    if sc < best_sc: best_sc, best_tau = sc, tau
                wpt = np.where(lamt > best_tau, 0.5 * lamt, 0.0)[:, None]
                r["GradedGate"] = score_R((1 - wpt) * RAt + wpt * L_max[None, :], y_te)

                # 4) SoftGate (9-pt)
                best_sc, best_p = 1e9, (0.30, 0.50)
                for al, c0 in GRID_SOFT_9:
                    ws = (al * sigmoid(5.0 * (lamv - c0)))[:, None]
                    sc = score_R((1 - ws) * RAv + ws * L_max[None, :], y_val)
                    if sc < best_sc: best_sc, best_p = sc, (al, c0)
                al, c0 = best_p
                wst = (al * sigmoid(5.0 * (lamt - c0)))[:, None]
                r["SoftGate"] = score_R((1 - wst) * RAt + wst * L_max[None, :], y_te)

                # 5) BBA baselines (DS, Cautious, Cattaneo; 9-pt (s, c))
                for bname, comb_fn in [
                    ("DS (Cluster)", combine_ds),
                    ("Cautious (Cluster)", combine_cautious),
                    ("MinConflict-BBA (Cattaneo)", combine_cattaneo2011),
                ]:
                    best_sc, best_hp = 1e9, (1.0, 1.0)
                    for sc_v, cr_v in GRID_BELIEF_9:
                        acts, risks = np.zeros(len(val_q), dtype=int), np.zeros(len(val_q))
                        for i, q in enumerate(val_q):
                            bbas = [summary_to_bba(q["z_cl"][m], q["v_cl"][m], mu_use, sc_v, cr_v, 4) for m in range(len(q["v_cl"]))]
                            acts[i], risks[i] = bba_decision(*comb_fn(bbas), L_mat)
                        sc = compute_aurc(acts, risks, y_val, L_mat)
                        if sc < best_sc: best_sc, best_hp = sc, (sc_v, cr_v)
                    sc_v, cr_v = best_hp
                    acts, risks = np.zeros(len(te_q), dtype=int), np.zeros(len(te_q))
                    for i, q in enumerate(te_q):
                        bbas = [summary_to_bba(q["z_cl"][m], q["v_cl"][m], mu_use, sc_v, cr_v, 4) for m in range(len(q["v_cl"]))]
                        acts[i], risks[i] = bba_decision(*comb_fn(bbas), L_mat)
                    r[bname] = compute_aurc(acts, risks, y_te, L_mat)

                # 6) ContamHull conv(PB U {U}) (9-pt eta)
                best_sc, best_eta = 1e9, 0.0
                for eta in GRID_ETA_9:
                    R_v = (1 - lamv[:, None]) * RAv + lamv[:, None] * ((1 - eta) * RBv + eta * RBUv)
                    sc = score_R(R_v, y_val)
                    if sc < best_sc: best_sc, best_eta = sc, eta
                r["ContamHull conv(PB U {U})"] = score_R(
                    (1 - lamt[:, None]) * RAt + lamt[:, None] * ((1 - best_eta) * RBt + best_eta * RBUt), y_te
                )

                # 7) EpsContam PA (9-pt eta)
                best_sc, best_eta = 1e9, 0.0
                for eta in GRID_ETA_9:
                    wc = (eta * lamv)[:, None]
                    sc = score_R((1 - wc) * RAv + wc * L_max[None, :], y_val)
                    if sc < best_sc: best_sc, best_eta = sc, eta
                wct = (best_eta * lamt)[:, None]
                r["EpsContam PA"] = score_R((1 - wct) * RAt + wct * L_max[None, :], y_te)

                # 8) DataDep (untuned & 9-pt tuned)
                r["DataDep_ValEM_Untuned"] = score_R((1 - ldt[:, None]) * RAt + ldt[:, None] * RBt, y_te)
                best_sc, best_xi = 1e9, 1.0
                for xi in GRID_XI_9:
                    lv = np.where(ldv >= 1.0 - 1e-12, 1.0, 0.0) if np.isinf(xi) else (ldv ** xi)
                    sc = score_R((1 - lv[:, None]) * RAv + lv[:, None] * RBv, y_val)
                    if sc < best_sc: best_sc, best_xi = sc, xi
                lt = np.where(ldt >= 1.0 - 1e-12, 1.0, 0.0) if np.isinf(best_xi) else (ldt ** best_xi)
                r["DataDep_ValEM_9pt"] = score_R((1 - lt[:, None]) * RAt + lt[:, None] * RBt, y_te)
                return r

            ro = eval_all_for_mu(mu_oracle, use_em_for_dd=False)
            rm = eval_all_for_mu(mu_hat, use_em_for_dd=True)
            for m in method_names:
                res_oracle[m][idx_s] = ro[m]
                res_muhat[m][idx_s] = rm[m]

        c_out = {
            "mean_val_em_params": {
                k: float(np.mean([e[k] for e in est_logs])) for k in ("mu", "pi", "eps", "p_echo")
            },
            "methods": {},
        }
        for m in method_names:
            diff = res_muhat[m] - res_oracle[m]
            _, pv = ttest_rel(res_muhat[m], res_oracle[m])
            c_out["methods"][m] = {
                "oracle_mu_mean": float(np.mean(res_oracle[m])),
                "est_muhat_mean": float(np.mean(res_muhat[m])),
                "delta_muhat_minus_oracle": float(np.mean(diff)),
                "ci95_delta": float(1.96 * np.std(diff, ddof=1) / math.sqrt(n_seeds)),
                "paired_p": float(pv) if np.isfinite(pv) else 1.0,
            }
        out[cname] = c_out
    return out


# ----------------------------------------------------------------------
# ITEM 2 (H >= 3 with Val-EM lambda_data AND explicit 4*sum vs 2H/(H-1)*sum CMCH)
# ----------------------------------------------------------------------
def run_item2_h34_val_em() -> dict:
    """Compare canonical fusion_core CMCH (4 * sum w_m w_r c_mr) vs normalized 2H/(H-1) CMCH
    vs Val-EM DataDep (untuned & 9-pt) vs GradedGate on H in {3, 4}, K=4, C3 & C4.
    """
    K, mu_true, rho_echo, pi_true, eps_true, p_echo_true = 4, 0.80, 0.80, 0.35, 0.05, 0.80
    n_seeds, n_val, n_test = 20, 200, 350
    out = {}

    def softmax_k(logits):
        m = np.max(logits, axis=-1, keepdims=True)
        e = np.exp(np.clip(logits - m, -30, 30))
        return e / np.sum(e, axis=-1, keepdims=True)

    for H in (3, 4):
        v_cl = np.array([0.9**2 * (1.0 + 4 * rho_echo) / 5.0] + [0.9**2 / 2.0] * (H - 1))
        inv_v = 1.0 / v_cl
        w_cl = inv_v / np.sum(inv_v)
        v_pool = float(1.0 / np.sum(inv_v))
        # Exact pairwise weight sum for cluster 0 against clusters 1..H-1:
        # S_0 = w_cl[0] * sum_{r=1}^{H-1} w_cl[r] = w_cl[0] * (1 - w_cl[0])
        s0_weight = float(w_cl[0] * (1.0 - w_cl[0]))
        pref_canon = 4.0
        pref_norm = 2.0 * H / (H - 1.0)

        for cname in ("C3_Clinical_5_2", "C4_SafetyCrit_10_3"):
            L_mat = COST_MATRICES[cname]
            L_max = np.max(L_mat, axis=1)
            m_canon = np.zeros(n_seeds)
            m_2hh1 = np.zeros(n_seeds)
            m_dd_unt = np.zeros(n_seeds)
            m_dd_9pt = np.zeros(n_seeds)
            m_gg = np.zeros(n_seeds)

            for s in range(n_seeds):
                rng = np.random.default_rng(74000 + H * 1000 + (0 if "C3" in cname else 500) + s)
                N = n_val + n_test
                y = rng.integers(0, K, size=N)
                is_c = rng.random(N) < pi_true
                fe = is_c & (rng.random(N) < p_echo_true)
                wrong_y = (y + rng.integers(1, K, size=N)) % K
                y_cl0 = np.where(fe, wrong_y, y)

                z_cl = np.zeros((N, H, K))
                for m in range(H):
                    ym = y_cl0 if m == 0 else y
                    means = np.zeros((N, K))
                    means[np.arange(N), ym] = mu_true
                    z_cl[:, m, :] = means + rng.normal(0.0, math.sqrt(v_cl[m]), size=(N, K))

                flip = rng.random(N) < eps_true
                obs_c = np.where(
                    is_c,
                    np.where(flip, rng.uniform(0.0, 0.2, N), rng.uniform(0.9, 1.0, N)),
                    np.where(flip, rng.uniform(0.8, 1.0, N), rng.uniform(0.0, 0.1, N)),
                )
                s_hat = (obs_c > 0.5).astype(float)

                # Exact fusion_core formulas:
                # 1) Canonical fusion_core.compute_lambda1: min(1, 4 * sum_{m<r} w_m w_r c_mr)
                lam_canon = np.minimum(1.0, pref_canon * s0_weight * obs_c)
                # 2) Normalized 2H/(H-1) CMCH: min(1, (2H/(H-1)) * sum_{m<r} w_m w_r c_mr)
                lam_2hh1 = np.minimum(1.0, pref_norm * s0_weight * obs_c)

                # Estimate mu_hat & EM params from validation ONLY
                z_pool = np.tensordot(z_cl, w_cl, axes=([1], [0]))
                yv, yt = y[:n_val], y[n_val:]
                vals_mu = []
                for i in range(n_val):
                    yi = int(yv[i])
                    other = (float(np.sum(z_pool[i])) - float(z_pool[i, yi])) / (K - 1)
                    vals_mu.append((float(z_pool[i, yi]) - other) * ((K - 1.0) / K))
                mu_hat = float(np.clip(np.mean(vals_mu), 0.05, 5.0))
                em_p = estimate_params_multiclass_val_em(z_cl[:n_val], v_cl, yv, s_hat[:n_val], mu_hat)

                P_A = softmax_k(mu_hat * z_pool / v_pool)
                P_cl = np.stack([softmax_k(mu_hat * z_cl[:, m, :] / v_cl[m]) for m in range(H)], axis=1)
                RA = P_A @ L_mat.T
                R_cl = np.einsum("nmk,ak->nma", P_cl, L_mat)
                RB = np.maximum(RA, np.max(R_cl, axis=1))

                def eval_r(R_mat, yy):
                    return compute_aurc(np.argmin(R_mat, axis=1), np.min(R_mat, axis=1), yy, L_mat)

                def tune_xi(lam_arr):
                    best_v, best_xi = 1e9, 1.0
                    for xi in GRID_XI_9:
                        lv = np.where(lam_arr[:n_val] >= 1.0 - 1e-12, 1.0, 0.0) if np.isinf(xi) else (lam_arr[:n_val] ** xi)
                        sc = eval_r((1 - lv[:, None]) * RA[:n_val] + lv[:, None] * RB[:n_val], yv)
                        if sc < best_v: best_v, best_xi = sc, xi
                    lt = np.where(lam_arr[n_val:] >= 1.0 - 1e-12, 1.0, 0.0) if np.isinf(best_xi) else (lam_arr[n_val:] ** best_xi)
                    return eval_r((1 - lt[:, None]) * RA[n_val:] + lt[:, None] * RB[n_val:], yt)

                m_canon[s] = tune_xi(lam_canon)
                m_2hh1[s] = tune_xi(lam_2hh1)

                ld_all = np.array([
                    data_dependent_lambda_multiclass(z_cl[i], v_cl, s_hat[i], em_p["mu"], em_p["pi"], em_p["eps"], em_p["p_echo"])
                    for i in range(N)
                ])
                m_dd_unt[s] = eval_r((1 - ld_all[n_val:, None]) * RA[n_val:] + ld_all[n_val:, None] * RB[n_val:], yt)
                m_dd_9pt[s] = tune_xi(ld_all)

                best_v, best_tau = 1e9, 0.1
                for tau in GRID_TAU_9:
                    wp = np.where(lam_canon[:n_val] > tau, 0.5 * lam_canon[:n_val], 0.0)[:, None]
                    sc = eval_r((1 - wp) * RA[:n_val] + wp * L_max[None, :], yv)
                    if sc < best_v: best_v, best_tau = sc, tau
                wpt = np.where(lam_canon[n_val:] > best_tau, 0.5 * lam_canon[n_val:], 0.0)[:, None]
                m_gg[s] = eval_r((1 - wpt) * RA[n_val:] + wpt * L_max[None, :], yt)

            _, p_dd9_vs_canon = ttest_rel(m_dd_9pt, m_canon)
            _, p_2hh1_vs_canon = ttest_rel(m_2hh1, m_canon)
            out[f"H{H}_{cname}"] = {
                "prefactor_canon": pref_canon,
                "prefactor_2H_Hminus1": pref_norm,
                "s0_weight": s0_weight,
                "cmch_canon_4sum": float(np.mean(m_canon)),
                "cmch_2H_Hminus1": float(np.mean(m_2hh1)),
                "p_2hh1_vs_canon": float(p_2hh1_vs_canon),
                "datadep_valem_untuned": float(np.mean(m_dd_unt)),
                "datadep_valem_9pt": float(np.mean(m_dd_9pt)),
                "p_dd9_vs_canon": float(p_dd9_vs_canon),
                "graded_gate_9pt": float(np.mean(m_gg)),
            }
    return out


# ----------------------------------------------------------------------
# ITEM 2 (p_ind x eps grid with Val-EM) + ITEM 3 (Paired tests + CIs + Holm)
# ----------------------------------------------------------------------
def run_item2_and_3_pind_grid() -> dict:
    c_fp, rho, pi_true, p_echo_true, mu_true = 4.0, 0.80, 0.40, 0.80, 0.80
    cv = cluster_variances(rho)
    v_e, v_i, v_pool = cv["v_e"], cv["v_i"], cv["v_pool"]
    w_e, w_i, c_sc = cv["w_e"], cv["w_i"], cv["c_scale"]
    n_seeds, n_val, n_test = 30, 300, 1200
    L_max0, L_max1 = 1.0, c_fp
    RU0, RU1 = 0.5, 0.5 * c_fp

    methods = [
        "CMCH_Curr_9pt",
        "DataDep_ValEM_Untuned",
        "DataDep_ValEM_9pt",
        "ContamHull_PB_U_9pt",
        "EpsContam_PA_Lmax_9pt",
        "GradedGate_9pt",
        "SoftGate_9pt",
    ]

    cells_raw = {}
    idx = 0
    for p_ind in (0.0, 0.25, 0.50):
        for eps in (0.0, 0.10, 0.20):
            key = f"p_ind={p_ind:.2f}_eps={eps:.2f}"
            sc_map = {m: np.zeros(n_seeds) for m in methods}
            for s in range(n_seeds):
                rng = np.random.default_rng(610000 + idx * 1000 + s)
                N = n_val + n_test
                y = rng.integers(0, 2, size=N)
                sgn = np.where(y == 1, 1.0, -1.0)
                is_c = rng.random(N) < pi_true
                fe = is_c & (rng.random(N) < p_echo_true)
                fi = is_c & (rng.random(N) < p_ind)
                z_e = np.where(fe, -mu_true * sgn, mu_true * sgn) + rng.normal(0.0, math.sqrt(v_e), size=N)
                z_i = np.where(fi, -mu_true * sgn, mu_true * sgn) + rng.normal(0.0, math.sqrt(v_i), size=N)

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
                yv, yt = y[:n_val], y[n_val:]

                # Validation-only mu_hat & EM parameters for lambda_data
                mu_hat = float(np.clip(np.mean((2.0 * yv - 1.0) * z_pool[:n_val]), 0.05, 5.0))
                em_p = estimate_params_binary_val_em(z_e[:n_val], z_i[:n_val], yv, s_hat[:n_val], v_e, v_i, mu_hat)

                pA = sigmoid(2.0 * mu_true * z_pool / v_pool)
                pe = sigmoid(2.0 * mu_true * z_e / v_e)
                pi_v = sigmoid(2.0 * mu_true * z_i / v_i)
                RA0, RA1 = pA, c_fp * (1.0 - pA)
                RB0 = np.maximum(RA0, np.maximum(pe, pi_v))
                RB1 = np.maximum(RA1, c_fp * np.maximum(1.0 - pe, 1.0 - pi_v))
                RBU0, RBU1 = np.maximum(RB0, RU0), np.maximum(RB1, RU1)

                def score_pair(R0, R1, yy):
                    return _vectorized_aurc_binary((R1 < R0).astype(int), np.minimum(R0, R1), yy, c_fp)

                # 1) Current CMCH (9-pt)
                best_v, best_xi = 1e9, 1.0
                for xi in GRID_XI_9:
                    lv = np.where(lam1[:n_val] >= 1.0 - 1e-12, 1.0, 0.0) if np.isinf(xi) else (lam1[:n_val] ** xi)
                    v = score_pair((1 - lv) * RA0[:n_val] + lv * RB0[:n_val], (1 - lv) * RA1[:n_val] + lv * RB1[:n_val], yv)
                    if v < best_v: best_v, best_xi = v, xi
                lt = np.where(lam1[n_val:] >= 1.0 - 1e-12, 1.0, 0.0) if np.isinf(best_xi) else (lam1[n_val:] ** best_xi)
                sc_map["CMCH_Curr_9pt"][s] = score_pair((1 - lt) * RA0[n_val:] + lt * RB0[n_val:], (1 - lt) * RA1[n_val:] + lt * RB1[n_val:], yt)

                # 2) Val-EM DataDep (untuned & 9-pt) using validation-estimated (mu, pi, eps, p_echo, p_ind)
                ld_em = data_dependent_lambda_binary(
                    z_e, z_i, s_hat, v_e, v_i, em_p["mu"], em_p["pi"], em_p["eps"], em_p["p_echo"], em_p["p_ind"]
                )
                lv_t = ld_em[n_val:]
                sc_map["DataDep_ValEM_Untuned"][s] = score_pair((1 - lv_t) * RA0[n_val:] + lv_t * RB0[n_val:], (1 - lv_t) * RA1[n_val:] + lv_t * RB1[n_val:], yt)

                best_v, best_xi = 1e9, 1.0
                for xi in GRID_XI_9:
                    lv = np.where(ld_em[:n_val] >= 1.0 - 1e-12, 1.0, 0.0) if np.isinf(xi) else (ld_em[:n_val] ** xi)
                    v = score_pair((1 - lv) * RA0[:n_val] + lv * RB0[:n_val], (1 - lv) * RA1[:n_val] + lv * RB1[:n_val], yv)
                    if v < best_v: best_v, best_xi = v, xi
                lt = np.where(ld_em[n_val:] >= 1.0 - 1e-12, 1.0, 0.0) if np.isinf(best_xi) else (ld_em[n_val:] ** best_xi)
                sc_map["DataDep_ValEM_9pt"][s] = score_pair((1 - lt) * RA0[n_val:] + lt * RB0[n_val:], (1 - lt) * RA1[n_val:] + lt * RB1[n_val:], yt)

                # 3) ContamHull conv(PB U {U}) (9-pt)
                best_v, best_eta = 1e9, 0.0
                for eta in GRID_ETA_9:
                    lv = lam1[:n_val]
                    v = score_pair((1 - lv) * RA0[:n_val] + lv * ((1 - eta) * RB0[:n_val] + eta * RBU0[:n_val]),
                                   (1 - lv) * RA1[:n_val] + lv * ((1 - eta) * RB1[:n_val] + eta * RBU1[:n_val]), yv)
                    if v < best_v: best_v, best_eta = v, eta
                lt = lam1[n_val:]
                sc_map["ContamHull_PB_U_9pt"][s] = score_pair(
                    (1 - lt) * RA0[n_val:] + lt * ((1 - best_eta) * RB0[n_val:] + best_eta * RBU0[n_val:]),
                    (1 - lt) * RA1[n_val:] + lt * ((1 - best_eta) * RB1[n_val:] + best_eta * RBU1[n_val:]), yt,
                )

                # 4) EpsContam PA (9-pt)
                best_v, best_eta = 1e9, 0.0
                for eta in GRID_ETA_9:
                    wc = eta * lam1[:n_val]
                    v = score_pair((1 - wc) * RA0[:n_val] + wc * L_max0, (1 - wc) * RA1[:n_val] + wc * L_max1, yv)
                    if v < best_v: best_v, best_eta = v, eta
                wct = best_eta * lam1[n_val:]
                sc_map["EpsContam_PA_Lmax_9pt"][s] = score_pair((1 - wct) * RA0[n_val:] + wct * L_max0, (1 - wct) * RA1[n_val:] + wct * L_max1, yt)

                # 5) GradedGate (9-pt)
                best_v, best_tau = 1e9, 0.1
                for tau in GRID_TAU_9:
                    wp = np.where(lam1[:n_val] > tau, 0.5 * lam1[:n_val], 0.0)
                    v = score_pair((1 - wp) * RA0[:n_val] + wp * L_max0, (1 - wp) * RA1[:n_val] + wp * L_max1, yv)
                    if v < best_v: best_v, best_tau = v, tau
                wpt = np.where(lam1[n_val:] > best_tau, 0.5 * lam1[n_val:], 0.0)
                sc_map["GradedGate_9pt"][s] = score_pair((1 - wpt) * RA0[n_val:] + wpt * L_max0, (1 - wpt) * RA1[n_val:] + wpt * L_max1, yt)

                # 6) SoftGate (9-pt)
                best_v, best_p = 1e9, (0.30, 0.50)
                for al, c0 in GRID_SOFT_9:
                    ws = al * sigmoid(5.0 * (lam1[:n_val] - c0))
                    v = score_pair((1 - ws) * RA0[:n_val] + ws * L_max0, (1 - ws) * RA1[:n_val] + ws * L_max1, yv)
                    if v < best_v: best_v, best_p = v, (al, c0)
                al, c0 = best_p
                wst = al * sigmoid(5.0 * (lam1[n_val:] - c0))
                sc_map["SoftGate_9pt"][s] = score_pair((1 - wst) * RA0[n_val:] + wst * L_max0, (1 - wst) * RA1[n_val:] + wst * L_max1, yt)

            cells_raw[key] = sc_map
            idx += 1

    # Compute means + Item 3 paired tests with 95% CIs and Holm-adjusted p across 9 cells
    means_out = {k: {m: float(np.mean(v[m])) for m in methods} for k, v in cells_raw.items()}
    pairs_to_test = [
        ("ContamHull_PB_U_9pt", "CMCH_Curr_9pt"),
        ("ContamHull_PB_U_9pt", "GradedGate_9pt"),
        ("ContamHull_PB_U_9pt", "SoftGate_9pt"),
        ("EpsContam_PA_Lmax_9pt", "CMCH_Curr_9pt"),
        ("EpsContam_PA_Lmax_9pt", "GradedGate_9pt"),
        ("EpsContam_PA_Lmax_9pt", "SoftGate_9pt"),
    ]
    paired_out = {}
    for mA, mB in pairs_to_test:
        pname = f"{mA}_minus_{mB}"
        raw_ps = {}
        per_cell = {}
        for k, v in cells_raw.items():
            diff = v[mA] - v[mB]
            _, pv = ttest_rel(v[mA], v[mB])
            pv = float(pv) if np.isfinite(pv) else 1.0
            raw_ps[k] = pv
            per_cell[k] = {
                "mean_diff": float(np.mean(diff)),
                "ci95": float(1.96 * np.std(diff, ddof=1) / math.sqrt(n_seeds)),
                "raw_p": pv,
            }
        holm = holm_adjust(raw_ps)
        for k in per_cell:
            per_cell[k]["holm_p"] = holm[k]
        paired_out[pname] = per_cell

    return {"means": means_out, "paired_tests_holm9": paired_out}


# ----------------------------------------------------------------------
# ITEM 4: Task 1c 12 Held-Out Settings (200 seeds) with BINARY-FLIP Indicator (No Jitter)
# ----------------------------------------------------------------------
def run_item4_binary_flip_no_jitter() -> dict:
    rho, mu = 0.80, 0.80
    cv = cluster_variances(rho)
    v_e, v_i, v_pool = cv["v_e"], cv["v_i"], cv["v_pool"]
    w_e, w_i, c_sc = cv["w_e"], cv["w_i"], cv["c_scale"]
    eps_grid = np.round(np.arange(0.00, 0.165, 0.01), 2)
    n_seeds, n_test = 200, 1200

    cfp_list = (1.5, 2.0, 3.0, 5.0)
    pi_list = (0.15, 0.30, 0.50)

    pre_preds = {}
    for c_fp in cfp_list:
        curves_g = compute_population_aurc_curves(c_fp, rho, gamma=c_sc, w_g=0.5 * c_sc)
        for pi in pi_list:
            pre_preds[(c_fp, pi)] = solve_pop_aurc_eps_star(curves_g, pi)

    rows = []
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
                    # EXACT BINARY-FLIP INDICATOR (NO JITTER)
                    flip = rng.random(n_test) < eps if eps > 0.0 else np.zeros(n_test, dtype=bool)
                    obs_c = np.where(is_c ^ flip, 1.0, 0.0)
                    lam1 = np.minimum(1.0, c_sc * obs_c)

                    z_pool = w_e * z_e + w_i * z_i
                    pA = sigmoid(2.0 * mu * z_pool / v_pool)
                    pe = sigmoid(2.0 * mu * z_e / v_e)
                    pi_v = sigmoid(2.0 * mu * z_i / v_i)
                    RA0, RA1 = pA, c_fp * (1.0 - pA)
                    RB0 = np.maximum(RA0, np.maximum(pe, pi_v))
                    RB1 = np.maximum(RA1, c_fp * np.maximum(1.0 - pe, 1.0 - pi_v))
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
            rows.append({
                "c_fp": c_fp, "pi": pi, "pred_eps_star": pred_eps,
                "obs_crossing": obs_c, "ci95_lo": lo, "ci95_hi": hi,
                "in_ci95": bool(lo <= pred_eps <= hi), "abs_err": abs(pred_eps - obs_c),
            })
            s_idx += 1

    preds = np.array([r["pred_eps_star"] for r in rows])
    obss = np.array([r["obs_crossing"] for r in rows])
    lr = linregress(preds, obss)
    return {
        "settings": rows,
        "summary": {
            "n_in_ci95": sum(1 for r in rows if r["in_ci95"]),
            "mae": float(np.mean(np.abs(preds - obss))),
            "slope": float(lr.slope),
            "intercept": float(lr.intercept),
            "r2": float(lr.rvalue ** 2),
            "p": float(lr.pvalue),
        },
    }


# ----------------------------------------------------------------------
# ITEM 5: Task 3 Imbalanced Class Prior q = P(Y=1) != 0.5 Identifiability Test
# ----------------------------------------------------------------------
def run_item5_task3_imbalanced_prior() -> list[dict]:
    rho, mu, p_echo, eps = 0.80, 0.80, 0.80, 0.10
    cv = cluster_variances(rho)
    v_e, v_i = cv["v_e"], cv["v_i"]
    # Matched iso-contour alpha_opp = 0.24: Regime A (pi=0.30, p_ind=0.00) vs Regime B (pi=0.48, p_ind=0.50)
    pi_A, pind_A = 0.30, 0.00
    pi_B, pind_B = 0.48, 0.50

    def exact_density_q(ze, zi, pi, pind, q):
        def g(z, m, v): return np.exp(-0.5 * ((z - m) ** 2) / v) / math.sqrt(2.0 * math.pi * v)
        w00 = (1.0 - pi) + pi * (1.0 - p_echo) * (1.0 - pind)
        w10 = pi * p_echo * (1.0 - pind)
        w01 = pi * (1.0 - p_echo) * pind
        w11 = pi * p_echo * pind
        # Y=1 (prob q) vs Y=0 (prob 1-q)
        p_y1 = (
            w00 * g(ze, mu, v_e) * g(zi, mu, v_i)
            + w10 * g(ze, -mu, v_e) * g(zi, mu, v_i)
            + w01 * g(ze, mu, v_e) * g(zi, -mu, v_i)
            + w11 * g(ze, -mu, v_e) * g(zi, -mu, v_i)
        )
        p_y0 = (
            w00 * g(ze, -mu, v_e) * g(zi, -mu, v_i)
            + w10 * g(ze, mu, v_e) * g(zi, -mu, v_i)
            + w01 * g(ze, -mu, v_e) * g(zi, mu, v_i)
            + w11 * g(ze, mu, v_e) * g(zi, mu, v_i)
        )
        return q * p_y1 + (1.0 - q) * p_y0

    # 2D Riemann grid for exact KL(P_A || P_B) and max|P_A - P_B|
    xs = np.linspace(-5.0, 5.0, 201)
    dx = xs[1] - xs[0]
    g_e, g_i = np.meshgrid(xs, xs)
    n_mc = 50_000
    rows = []

    for q in (0.50, 0.65, 0.80):
        dA = exact_density_q(g_e, g_i, pi_A, pind_A, q)
        dB = exact_density_q(g_e, g_i, pi_B, pind_B, q)
        max_diff = float(np.max(np.abs(dA - dB)))
        kl_ab = float(np.sum(np.where(dA > 1e-300, dA * np.log(np.maximum(dA, 1e-300) / np.maximum(dB, 1e-300)), 0.0)) * dx * dx)

        # Simulate n_mc from A and B to get Bayes-optimal LR AUROC & C_TV AUROC & S_hat AUROC
        def sim_q(seed, pi, pind):
            rng = np.random.default_rng(seed)
            y = (rng.random(n_mc) < q).astype(int)
            sgn = np.where(y == 1, 1.0, -1.0)
            is_c = rng.random(n_mc) < pi
            fe = is_c & (rng.random(n_mc) < p_echo)
            fi = is_c & (rng.random(n_mc) < pind)
            ze = np.where(fe, -mu * sgn, mu * sgn) + rng.normal(0.0, math.sqrt(v_e), size=n_mc)
            zi = np.where(fi, -mu * sgn, mu * sgn) + rng.normal(0.0, math.sqrt(v_i), size=n_mc)
            c_tv = np.abs(sigmoid(2 * mu * ze / v_e) - sigmoid(2 * mu * zi / v_i))
            sh = (is_c ^ (rng.random(n_mc) < eps)).astype(float)
            return ze, zi, c_tv, sh

        zeA, ziA, tvA, shA = sim_q(81000 + int(q * 100), pi_A, pind_A)
        zeB, ziB, tvB, shB = sim_q(82000 + int(q * 100), pi_B, pind_B)
        ze_all = np.concatenate([zeA, zeB])
        zi_all = np.concatenate([ziA, ziB])
        y_reg = np.concatenate([np.zeros(n_mc), np.ones(n_mc)])

        lr_score = np.log(np.maximum(exact_density_q(ze_all, zi_all, pi_B, pind_B, q), 1e-300) /
                          np.maximum(exact_density_q(ze_all, zi_all, pi_A, pind_A, q), 1e-300))
        auroc_lr = float(roc_auc_score(y_reg, lr_score))
        auroc_tv = float(roc_auc_score(y_reg, np.concatenate([tvA, tvB])))
        auroc_sh = float(roc_auc_score(y_reg, np.concatenate([shA, shB])))
        auroc_sh_theory = 0.5 * (1.0 + (1.0 - 2.0 * eps) * (pi_B - pi_A))
        ks_tv = ks_2samp(tvA, tvB)

        rows.append({
            "class_prior_q": q,
            "max_abs_density_diff": max_diff,
            "kl_PA_PB": kl_ab,
            "auroc_bayes_opt_df_lr": auroc_lr,
            "auroc_c_tv": auroc_tv,
            "ks_c_tv_p": float(ks_tv.pvalue),
            "auroc_s_hat_emp": auroc_sh,
            "auroc_s_hat_theory": auroc_sh_theory,
        })
    return rows


def main():
    r12 = run_item1_and_2_k4_muhat()
    r2_h34 = run_item2_h34_val_em()
    r23 = run_item2_and_3_pind_grid()
    r4 = run_item4_binary_flip_no_jitter()
    r5 = run_item5_task3_imbalanced_prior()

    out = {
        "item1_and_2_k4_est_muhat": r12,
        "item2_h34_val_em_and_prefactors": r2_h34,
        "item2_and_3_pind_grid_val_em_and_paired_tests": r23,
        "item4_task1c_binary_flip_no_jitter": r4,
        "item5_task3_imbalanced_prior": r5,
    }
    (REPO_ROOT / "results/task2c_part1.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("=== ITEM 1 & 2: K=4 Sweep (Oracle mu=0.80 vs Est mu_hat, 20 seeds) ===")
    for cname, d in r12.items():
        em = d["mean_val_em_params"]
        print(f"\n  [{cname}] mean Val-EM: mu^={em['mu']:.3f}, pi^={em['pi']:.3f}, eps^={em['eps']:.3f}, p_echo^={em['p_echo']:.3f}")
        for m, v in d["methods"].items():
            print(f"    {m:28s} | Oracle={v['oracle_mu_mean']:.4f} | EstMu={v['est_muhat_mean']:.4f} | d={v['delta_muhat_minus_oracle']:+.4f} +/- {v['ci95_delta']:.4f} (p={v['paired_p']:.4f})")

    print("\n=== ITEM 2: H >= 3 (K=4, Val-EM & 4*sum vs 2H/(H-1)*sum CMCH, 20 seeds) ===")
    for k, v in r2_h34.items():
        print(f"  {k:22s} | Canon(4*sum)={v['cmch_canon_4sum']:.4f} | 2H/(H-1)={v['cmch_2H_Hminus1']:.4f} (p={v['p_2hh1_vs_canon']:.4f}) | ValEM_Unt={v['datadep_valem_untuned']:.4f} | ValEM_9pt={v['datadep_valem_9pt']:.4f} (p={v['p_dd9_vs_canon']:.4f}) | GG9={v['graded_gate_9pt']:.4f}")

    print("\n=== ITEM 2 & 3: p_ind x eps Grid (Val-EM + Paired Holm Tests, 30 seeds) ===")
    for k, v in r23["means"].items():
        print(f"  {k:20s} | Curr={v['CMCH_Curr_9pt']:.4f} | DD_EM_Unt={v['DataDep_ValEM_Untuned']:.4f} | DD_EM_9pt={v['DataDep_ValEM_9pt']:.4f} | PBU={v['ContamHull_PB_U_9pt']:.4f} | EpsPA={v['EpsContam_PA_Lmax_9pt']:.4f} | GG={v['GradedGate_9pt']:.4f} | SG={v['SoftGate_9pt']:.4f}")

    print("\n--- Item 3 Paired Tests (ContamHull / EpsContam vs Baselines, Holm-adjusted across 9 cells) ---")
    for pname, cells in r23["paired_tests_holm9"].items():
        sig_wins = sum(1 for c in cells.values() if c["mean_diff"] < 0 and c["holm_p"] < 0.05)
        sig_loss = sum(1 for c in cells.values() if c["mean_diff"] > 0 and c["holm_p"] < 0.05)
        print(f"  {pname:42s} | Holm wins={sig_wins}/9, Holm losses={sig_loss}/9")

    print("\n=== ITEM 4: Task 1c 12 Held-Out Settings (200 seeds, BINARY-FLIP NO JITTER) ===")
    s4 = r4["summary"]
    print(f"  in_CI95={s4['n_in_ci95']}/12 | MAE={s4['mae']:.4f} | slope={s4['slope']:.3f} | intercept={s4['intercept']:+.4f} | R2={s4['r2']:.4f} (p={s4['p']:.2e})")
    for r in r4["settings"]:
        print(f"    cFP={r['c_fp']:3.1f} pi={r['pi']:.2f} | pred={r['pred_eps_star']:.4f} | obs={r['obs_crossing']:.4f} [{r['ci95_lo']:.4f}, {r['ci95_hi']:.4f}] | inCI={r['in_ci95']}")

    print("\n=== ITEM 5: Task 3 Imbalanced Class Prior q = P(Y=1) != 0.5 (alpha_opp=0.24) ===")
    for r in r5:
        print(f"  q={r['class_prior_q']:.2f} | max|PA-PB|={r['max_abs_density_diff']:.2e} | KL={r['kl_PA_PB']:.5f} | AUROC(DF-LR)={r['auroc_bayes_opt_df_lr']:.4f} | AUROC(C_TV)={r['auroc_c_tv']:.4f} (KS p={r['ks_c_tv_p']:.3f}) | AUROC(S_hat)={r['auroc_s_hat_emp']:.4f} (theory={r['auroc_s_hat_theory']:.4f})")


if __name__ == "__main__":
    main()
