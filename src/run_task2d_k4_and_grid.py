#!/usr/bin/env python3
"""Task 2d (Items B, C, D):
  B. Add SoftGate and EpsContam PA to K=4 sweep (oracle mu=0.80 & est mu_hat),
     with paired t-tests + 95% CIs + Holm-adjusted p vs CMCH (beta=1), Cattaneo-2011, Stage-1.
  C. Robust mu_hat (exclude S_hat=1 queries; plus EM clean-weighted mu_hat) AND equal 9-point
     temperature calibration (3x3 (beta_temp, hyperparam) grid for all probabilistic methods)
     to re-evaluate C7 (scale-estimation sensitivity vs oracle mu=0.80).
  D. Add Tempered Stage-1 baseline (9-pt beta_temp, no credal structure, no conflict signal)
     to BOTH K=4 sweep and the 9-cell p_ind x eps binary grid.

Outputs:
  - results/task2d_k4_and_grid.json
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

import run_all_experiments as rae
from fusion_core import (
    compute_aurc,
    compute_lambda1,
    cluster_posteriors,
    pooled_posterior_at_beta,
    summary_to_bba,
    combine_ds,
    combine_cattaneo2011,
    bba_decision,
)
from run_task1b_diagnostics import cluster_variances, sigmoid, _vectorized_aurc_binary
from run_task2_derived_lambda import COST_MATRICES
from run_task2c_part1 import holm_adjust

GRID_XI_9 = [0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, float("inf")]
GRID_TAU_9 = [0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.55, 0.70]
GRID_SOFT_9 = [(al, c0) for al in (0.10, 0.30, 0.55) for c0 in (0.25, 0.50, 0.75)]
GRID_ETA_9 = [0.0, 0.05, 0.10, 0.20, 0.35, 0.50, 0.65, 0.80, 1.0]
GRID_TEMP_9 = [0.25, 0.50, 0.75, 1.0, 1.25, 1.50, 2.0, 3.0, 4.0]
GRID_BELIEF_9 = [(s, c) for s in (0.5, 1.0, 2.0) for c in (0.25, 1.0, 4.0)]

# 3x3 = strictly 9 candidates for equal-budget joint (temp, hyperparam) tuning!
TEMP_3 = [0.75, 1.25, 1.75]
XI_3 = [1.0, 4.0, 16.0]
TAU_3 = [0.05, 0.20, 0.40]
ETA_3 = [0.10, 0.35, 0.65]
SOFT_3 = [(0.15, 0.50), (0.35, 0.50), (0.55, 0.25)]


def estimate_mu_em_multiclass(val_q: list[dict], y_val: np.ndarray, K: int = 4, n_iter: int = 10) -> float:
    """Validation-only EM-weighted mu_hat: downweights queries where cluster 0 disagrees with y_val."""
    N = len(val_q)
    # Initial mu from clean S_hat=0 subset
    clean_sums = [
        (q["z_cl"], q["v_cl"], q["C_mat"], float(np.mean(q["rho_hats"])))
        for q in val_q if q["C_mat"][0, 1] <= 0.5
    ]
    clean_y = np.array([q["y"] for q in val_q if q["C_mat"][0, 1] <= 0.5])
    mu = rae.estimate_mu_from_validation(clean_sums, clean_y, K) if len(clean_y) >= 10 else 0.80

    z0 = np.array([q["z_cl"][0] for q in val_q])
    v0 = np.array([q["v_cl"][0] for q in val_q])
    sh = np.array([1.0 if q["C_mat"][0, 1] > 0.5 else 0.0 for q in val_q])
    # Per-query z_pool estimate of mu
    mu_i = np.zeros(N)
    for i, q in enumerate(val_q):
        inv_v = 1.0 / np.maximum(q["v_cl"], 1e-8)
        om = inv_v / np.sum(inv_v)
        zp = om @ q["z_cl"]
        yi = int(y_val[i])
        other = (float(np.sum(zp)) - float(zp[yi])) / (K - 1)
        mu_i[i] = (float(zp[yi]) - other) * ((K - 1.0) / K)

    pi, eps = float(np.clip(np.mean(sh), 0.05, 0.90)), 0.05
    for _ in range(n_iter):
        # E-step: posterior P(cluster 0 is clean | z0, y, s_hat)
        w_clean = np.zeros(N)
        for i in range(N):
            yi = int(y_val[i])
            mc = np.zeros(K); mc[yi] = mu
            lc = -0.5 * float(np.sum((z0[i] - mc) ** 2)) / max(v0[i], 1e-8)
            wt = []
            for w in range(K):
                if w != yi:
                    mw = np.zeros(K); mw[w] = mu
                    wt.append(-0.5 * float(np.sum((z0[i] - mw) ** 2)) / max(v0[i], 1e-8))
            m_w = max(wt)
            lw = m_w + math.log(sum(math.exp(t - m_w) for t in wt) / (K - 1))
            mm = max(lc, lw)
            pc, pw = math.exp(lc - mm), math.exp(lw - mm)
            p_sh0 = eps if sh[i] > 0.5 else (1.0 - eps)
            p_sh1 = (1.0 - eps) if sh[i] > 0.5 else eps
            num_c = (1.0 - pi) * p_sh0 * pc + pi * p_sh1 * 0.2 * pc
            num_w = pi * p_sh1 * 0.8 * pw
            w_clean[i] = num_c / max(num_c + num_w, 1e-300)
        mu = float(np.clip(np.sum(w_clean * mu_i) / max(np.sum(w_clean), 1e-6), 0.05, 5.0))
    return mu


def run_k4_all_regimes() -> dict:
    n_seeds = 20
    seeds = list(range(7000, 7000 + n_seeds))
    mu_oracle = 0.80

    regimes = ["oracle_mu", "est_mu_std", "est_mu_clean", "est_mu_em", "est_mu_std_temp9"]
    methods = [
        "CMCH (beta=1)",
        "Stage-1 (lam=0)",
        "Tempered Stage-1 (9-pt)",
        "GradedGate",
        "SoftGate",
        "EpsContam PA",
        "DS (Cluster)",
        "Cattaneo-2011",
    ]
    out = {}

    for cname, L_mat in COST_MATRICES.items():
        L_max = np.max(L_mat, axis=1)
        raw_scores = {reg: {m: np.zeros(n_seeds) for m in methods} for reg in regimes}
        mu_logs = {"std": [], "clean": [], "em": []}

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

            val_sums_all = [(q["z_cl"], q["v_cl"], q["C_mat"], float(np.mean(q["rho_hats"]))) for q in val_q]
            mu_std = rae.estimate_mu_from_validation(val_sums_all, y_val, 4)

            # Robust mu_hat (exclude S_hat=1 queries)
            val_sums_clean = [
                (q["z_cl"], q["v_cl"], q["C_mat"], float(np.mean(q["rho_hats"])))
                for q in val_q if q["C_mat"][0, 1] <= 0.5
            ]
            y_val_clean = np.array([q["y"] for q in val_q if q["C_mat"][0, 1] <= 0.5])
            mu_clean = rae.estimate_mu_from_validation(val_sums_clean, y_val_clean, 4)
            mu_em = estimate_mu_em_multiclass(val_q, y_val, K=4)
            mu_logs["std"].append(mu_std); mu_logs["clean"].append(mu_clean); mu_logs["em"].append(mu_em)

            def score_R(R_mat, yy):
                return compute_aurc(np.argmin(R_mat, axis=1), np.min(R_mat, axis=1), yy, L_mat)

            def precomp(qs, mu_eff):
                RA_l, RB_l, lam_l = [], [], []
                for q in qs:
                    z_cl, v_cl, C_mat = q["z_cl"], q["v_cl"], q["C_mat"]
                    inv_v = 1.0 / np.maximum(v_cl, 1e-12)
                    om = inv_v / np.sum(inv_v)
                    z_pool = np.sum(om[:, None] * z_cl, axis=0)
                    v_pool = float(1.0 / np.sum(inv_v))
                    P_A = pooled_posterior_at_beta(z_pool, v_pool, mu_eff, beta=1.0, K=4)
                    P_cl = cluster_posteriors(z_cl, v_cl, mu_eff, beta=1.0, K=4)
                    RA = L_mat @ P_A
                    R_cl = np.array([L_mat @ P_cl[m] for m in range(len(v_cl))])
                    RB = np.maximum(RA, np.max(R_cl, axis=0))
                    RA_l.append(RA); RB_l.append(RB); lam_l.append(compute_lambda1(om, C_mat))
                return np.array(RA_l), np.array(RB_l), np.array(lam_l)

            def eval_fixed_mu(mu_use: float) -> dict[str, float]:
                RAv, RBv, lamv = precomp(val_q, mu_use)
                RAt, RBt, lamt = precomp(te_q, mu_use)
                r = {}

                # 1) CMCH (9-pt xi)
                best_sc, best_xi = 1e9, 1.0
                for xi in GRID_XI_9:
                    lv = np.where(lamv >= 1.0 - 1e-12, 1.0, 0.0) if np.isinf(xi) else (lamv ** xi)
                    sc = score_R((1 - lv[:, None]) * RAv + lv[:, None] * RBv, y_val)
                    if sc < best_sc: best_sc, best_xi = sc, xi
                lt = np.where(lamt >= 1.0 - 1e-12, 1.0, 0.0) if np.isinf(best_xi) else (lamt ** best_xi)
                r["CMCH (beta=1)"] = score_R((1 - lt[:, None]) * RAt + lt[:, None] * RBt, y_te)

                # 2) Stage-1 (lam=0)
                r["Stage-1 (lam=0)"] = score_R(RAt, y_te)

                # 3) Tempered Stage-1 (9-pt beta_temp, no credal hull, no conflict signal)
                best_sc, best_b = 1e9, 1.0
                for bt in GRID_TEMP_9:
                    RAv_b, _, _ = precomp(val_q, mu_use * bt)
                    sc = score_R(RAv_b, y_val)
                    if sc < best_sc: best_sc, best_b = sc, bt
                RAt_b, _, _ = precomp(te_q, mu_use * best_b)
                r["Tempered Stage-1 (9-pt)"] = score_R(RAt_b, y_te)

                # 4) GradedGate (9-pt tau)
                best_sc, best_tau = 1e9, 0.0
                for tau in GRID_TAU_9:
                    wp = np.where(lamv > tau, 0.5 * lamv, 0.0)[:, None]
                    sc = score_R((1 - wp) * RAv + wp * L_max[None, :], y_val)
                    if sc < best_sc: best_sc, best_tau = sc, tau
                wpt = np.where(lamt > best_tau, 0.5 * lamt, 0.0)[:, None]
                r["GradedGate"] = score_R((1 - wpt) * RAt + wpt * L_max[None, :], y_te)

                # 5) SoftGate (9-pt)
                best_sc, best_p = 1e9, (0.30, 0.50)
                for al, c0 in GRID_SOFT_9:
                    ws = (al * sigmoid(5.0 * (lamv - c0)))[:, None]
                    sc = score_R((1 - ws) * RAv + ws * L_max[None, :], y_val)
                    if sc < best_sc: best_sc, best_p = sc, (al, c0)
                al, c0 = best_p
                wst = (al * sigmoid(5.0 * (lamt - c0)))[:, None]
                r["SoftGate"] = score_R((1 - wst) * RAt + wst * L_max[None, :], y_te)

                # 6) EpsContam PA (9-pt eta)
                best_sc, best_eta = 1e9, 0.0
                for eta in GRID_ETA_9:
                    wc = (eta * lamv)[:, None]
                    sc = score_R((1 - wc) * RAv + wc * L_max[None, :], y_val)
                    if sc < best_sc: best_sc, best_eta = sc, eta
                wct = (best_eta * lamt)[:, None]
                r["EpsContam PA"] = score_R((1 - wct) * RAt + wct * L_max[None, :], y_te)

                # 7) BBA baselines (9-pt (s, c))
                for bname, comb_fn in [("DS (Cluster)", combine_ds), ("Cattaneo-2011", combine_cattaneo2011)]:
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
                return r

            def eval_temp9_joint(mu_use: float) -> dict[str, float]:
                """Equal 9-point budget: 3x3 (beta_temp, hyperparam) for probabilistic methods."""
                cache_v = {bt: precomp(val_q, mu_use * bt) for bt in TEMP_3}
                cache_t = {bt: precomp(te_q, mu_use * bt) for bt in TEMP_3}
                r = {}

                # CMCH (3x3 temp x xi)
                best_sc, best_hp = 1e9, (1.0, 1.0)
                for bt in TEMP_3:
                    RAv, RBv, lamv = cache_v[bt]
                    for xi in XI_3:
                        lv = lamv ** xi
                        sc = score_R((1 - lv[:, None]) * RAv + lv[:, None] * RBv, y_val)
                        if sc < best_sc: best_sc, best_hp = sc, (bt, xi)
                bt, xi = best_hp; RAt, RBt, lamt = cache_t[bt]
                lt = lamt ** xi
                r["CMCH (beta=1)"] = score_R((1 - lt[:, None]) * RAt + lt[:, None] * RBt, y_te)

                # Stage-1 (9-pt temp = Tempered Stage-1)
                best_sc, best_b = 1e9, 1.0
                for bt in GRID_TEMP_9:
                    RAv_b, _, _ = precomp(val_q, mu_use * bt)
                    sc = score_R(RAv_b, y_val)
                    if sc < best_sc: best_sc, best_b = sc, bt
                RAt_b, _, _ = precomp(te_q, mu_use * best_b)
                r["Stage-1 (lam=0)"] = score_R(RAt_b, y_te)
                r["Tempered Stage-1 (9-pt)"] = r["Stage-1 (lam=0)"]

                # GradedGate (3x3 temp x tau)
                best_sc, best_hp = 1e9, (1.0, 0.2)
                for bt in TEMP_3:
                    RAv, _, lamv = cache_v[bt]
                    for tau in TAU_3:
                        wp = np.where(lamv > tau, 0.5 * lamv, 0.0)[:, None]
                        sc = score_R((1 - wp) * RAv + wp * L_max[None, :], y_val)
                        if sc < best_sc: best_sc, best_hp = sc, (bt, tau)
                bt, tau = best_hp; RAt, _, lamt = cache_t[bt]
                wpt = np.where(lamt > tau, 0.5 * lamt, 0.0)[:, None]
                r["GradedGate"] = score_R((1 - wpt) * RAt + wpt * L_max[None, :], y_te)

                # SoftGate (3x3 temp x (al, c0))
                best_sc, best_hp = 1e9, (1.0, 0.35, 0.50)
                for bt in TEMP_3:
                    RAv, _, lamv = cache_v[bt]
                    for al, c0 in SOFT_3:
                        ws = (al * sigmoid(5.0 * (lamv - c0)))[:, None]
                        sc = score_R((1 - ws) * RAv + ws * L_max[None, :], y_val)
                        if sc < best_sc: best_sc, best_hp = sc, (bt, al, c0)
                bt, al, c0 = best_hp; RAt, _, lamt = cache_t[bt]
                wst = (al * sigmoid(5.0 * (lamt - c0)))[:, None]
                r["SoftGate"] = score_R((1 - wst) * RAt + wst * L_max[None, :], y_te)

                # EpsContam PA (3x3 temp x eta)
                best_sc, best_hp = 1e9, (1.0, 0.35)
                for bt in TEMP_3:
                    RAv, _, lamv = cache_v[bt]
                    for eta in ETA_3:
                        wc = (eta * lamv)[:, None]
                        sc = score_R((1 - wc) * RAv + wc * L_max[None, :], y_val)
                        if sc < best_sc: best_sc, best_hp = sc, (bt, eta)
                bt, eta = best_hp; RAt, _, lamt = cache_t[bt]
                wct = (eta * lamt)[:, None]
                r["EpsContam PA"] = score_R((1 - wct) * RAt + wct * L_max[None, :], y_te)

                # BBA baselines unchanged (already 9-pt (s, c))
                r["DS (Cluster)"] = raw_scores["est_mu_std"]["DS (Cluster)"][idx_s]
                r["Cattaneo-2011"] = raw_scores["est_mu_std"]["Cattaneo-2011"][idx_s]
                return r

            for reg_name, mu_v in [
                ("oracle_mu", mu_oracle),
                ("est_mu_std", mu_std),
                ("est_mu_clean", mu_clean),
                ("est_mu_em", mu_em),
            ]:
                rv = eval_fixed_mu(mu_v)
                for m in methods:
                    raw_scores[reg_name][m][idx_s] = rv[m]

            rt9 = eval_temp9_joint(mu_std)
            for m in methods:
                raw_scores["est_mu_std_temp9"][m][idx_s] = rt9[m]

        # Summarize means + paired tests vs oracle_mu (Item C) + Item B paired tests (SoftGate & EpsContam vs CMCH, Cattaneo, Stage-1)
        summary = {
            "mean_mu": {k: float(np.mean(v)) for k, v in mu_logs.items()},
            "means": {reg: {m: float(np.mean(raw_scores[reg][m])) for m in methods} for reg in regimes},
            "vs_oracle_mu": {},
            "itemB_paired_vs_baselines": {},
        }
        for reg in ("est_mu_std", "est_mu_clean", "est_mu_em", "est_mu_std_temp9"):
            summary["vs_oracle_mu"][reg] = {}
            for m in methods:
                diff = raw_scores[reg][m] - raw_scores["oracle_mu"][m]
                _, pv = ttest_rel(raw_scores[reg][m], raw_scores["oracle_mu"][m])
                summary["vs_oracle_mu"][reg][m] = {
                    "mean_diff": float(np.mean(diff)),
                    "ci95": float(1.96 * np.std(diff, ddof=1) / math.sqrt(n_seeds)),
                    "raw_p": float(pv) if np.isfinite(pv) else 1.0,
                }
        for reg in ("oracle_mu", "est_mu_std", "est_mu_clean"):
            summary["itemB_paired_vs_baselines"][reg] = {}
            for mA in ("SoftGate", "EpsContam PA"):
                for mB in ("CMCH (beta=1)", "Cattaneo-2011", "Stage-1 (lam=0)", "Tempered Stage-1 (9-pt)"):
                    diff = raw_scores[reg][mA] - raw_scores[reg][mB]
                    _, pv = ttest_rel(raw_scores[reg][mA], raw_scores[reg][mB])
                    summary["itemB_paired_vs_baselines"][reg][f"{mA}_minus_{mB}"] = {
                        "mean_diff": float(np.mean(diff)),
                        "ci95": float(1.96 * np.std(diff, ddof=1) / math.sqrt(n_seeds)),
                        "raw_p": float(pv) if np.isfinite(pv) else 1.0,
                    }
        out[cname] = summary

    # Holm-adjust Item B across the 4 cost matrices for each (regime, pair)
    for reg in ("oracle_mu", "est_mu_std", "est_mu_clean"):
        for pair_key in list(out["C1_Symmetric_01"]["itemB_paired_vs_baselines"][reg].keys()):
            ps = {c: out[c]["itemB_paired_vs_baselines"][reg][pair_key]["raw_p"] for c in COST_MATRICES}
            hm = holm_adjust(ps)
            for c in COST_MATRICES:
                out[c]["itemB_paired_vs_baselines"][reg][pair_key]["holm_p4"] = hm[c]
    return out


# ----------------------------------------------------------------------
# ITEM D: Add Tempered Stage-1 (9-pt) to the 9-cell p_ind x eps binary grid
# ----------------------------------------------------------------------
def run_itemD_pind_grid_tempered_s1() -> dict:
    c_fp, rho, pi_true, p_echo_true, mu_true = 4.0, 0.80, 0.40, 0.80, 0.80
    cv = cluster_variances(rho)
    v_e, v_i, v_pool = cv["v_e"], cv["v_i"], cv["v_pool"]
    w_e, w_i, c_sc = cv["w_e"], cv["w_i"], cv["c_scale"]
    n_seeds, n_val, n_test = 30, 300, 1200
    L_max0, L_max1 = 1.0, c_fp

    methods = ["Stage1_Plain", "Tempered_S1_9pt", "CMCH_Curr_9pt", "EpsContam_PA_9pt", "GradedGate_9pt", "SoftGate_9pt"]
    out = {}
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
                lam1 = np.minimum(1.0, c_sc * obs_c)
                z_pool = w_e * z_e + w_i * z_i
                yv, yt = y[:n_val], y[n_val:]

                def score_pair(R0, R1, yy):
                    return _vectorized_aurc_binary((R1 < R0).astype(int), np.minimum(R0, R1), yy, c_fp)

                pA = sigmoid(2.0 * mu_true * z_pool / v_pool)
                pe = sigmoid(2.0 * mu_true * z_e / v_e)
                pi_v = sigmoid(2.0 * mu_true * z_i / v_i)
                RA0, RA1 = pA, c_fp * (1.0 - pA)
                RB0 = np.maximum(RA0, np.maximum(pe, pi_v))
                RB1 = np.maximum(RA1, c_fp * np.maximum(1.0 - pe, 1.0 - pi_v))

                # Plain Stage-1
                sc_map["Stage1_Plain"][s] = score_pair(RA0[n_val:], RA1[n_val:], yt)

                # Tempered Stage-1 (9-pt beta_temp, ZERO credal structure, ZERO conflict signal)
                best_v, best_b = 1e9, 1.0
                for bt in GRID_TEMP_9:
                    pAb = sigmoid(2.0 * bt * mu_true * z_pool[:n_val] / v_pool)
                    v = score_pair(pAb, c_fp * (1.0 - pAb), yv)
                    if v < best_v: best_v, best_b = v, bt
                pAbt = sigmoid(2.0 * best_b * mu_true * z_pool[n_val:] / v_pool)
                sc_map["Tempered_S1_9pt"][s] = score_pair(pAbt, c_fp * (1.0 - pAbt), yt)

                # CMCH (9-pt xi)
                best_v, best_xi = 1e9, 1.0
                for xi in GRID_XI_9:
                    lv = np.where(lam1[:n_val] >= 1.0 - 1e-12, 1.0, 0.0) if np.isinf(xi) else (lam1[:n_val] ** xi)
                    v = score_pair((1 - lv) * RA0[:n_val] + lv * RB0[:n_val], (1 - lv) * RA1[:n_val] + lv * RB1[:n_val], yv)
                    if v < best_v: best_v, best_xi = v, xi
                lt = np.where(lam1[n_val:] >= 1.0 - 1e-12, 1.0, 0.0) if np.isinf(best_xi) else (lam1[n_val:] ** best_xi)
                sc_map["CMCH_Curr_9pt"][s] = score_pair((1 - lt) * RA0[n_val:] + lt * RB0[n_val:], (1 - lt) * RA1[n_val:] + lt * RB1[n_val:], yt)

                # EpsContam PA (9-pt eta)
                best_v, best_eta = 1e9, 0.0
                for eta in GRID_ETA_9:
                    wc = eta * lam1[:n_val]
                    v = score_pair((1 - wc) * RA0[:n_val] + wc * L_max0, (1 - wc) * RA1[:n_val] + wc * L_max1, yv)
                    if v < best_v: best_v, best_eta = v, eta
                wct = best_eta * lam1[n_val:]
                sc_map["EpsContam_PA_9pt"][s] = score_pair((1 - wct) * RA0[n_val:] + wct * L_max0, (1 - wct) * RA1[n_val:] + wct * L_max1, yt)

                # GradedGate (9-pt tau)
                best_v, best_tau = 1e9, 0.1
                for tau in GRID_TAU_9:
                    wp = np.where(lam1[:n_val] > tau, 0.5 * lam1[:n_val], 0.0)
                    v = score_pair((1 - wp) * RA0[:n_val] + wp * L_max0, (1 - wp) * RA1[:n_val] + wp * L_max1, yv)
                    if v < best_v: best_v, best_tau = v, tau
                wpt = np.where(lam1[n_val:] > best_tau, 0.5 * lam1[n_val:], 0.0)
                sc_map["GradedGate_9pt"][s] = score_pair((1 - wpt) * RA0[n_val:] + wpt * L_max0, (1 - wpt) * RA1[n_val:] + wpt * L_max1, yt)

                # SoftGate (9-pt)
                best_v, best_p = 1e9, (0.30, 0.50)
                for al, c0 in GRID_SOFT_9:
                    ws = al * sigmoid(5.0 * (lam1[:n_val] - c0))
                    v = score_pair((1 - ws) * RA0[:n_val] + ws * L_max0, (1 - ws) * RA1[:n_val] + ws * L_max1, yv)
                    if v < best_v: best_v, best_p = v, (al, c0)
                al, c0 = best_p
                wst = al * sigmoid(5.0 * (lam1[n_val:] - c0))
                sc_map["SoftGate_9pt"][s] = score_pair((1 - wst) * RA0[n_val:] + wst * L_max0, (1 - wst) * RA1[n_val:] + wst * L_max1, yt)

            _, p_ts1_eps = ttest_rel(sc_map["EpsContam_PA_9pt"], sc_map["Tempered_S1_9pt"])
            out[key] = {
                **{m: float(np.mean(sc_map[m])) for m in methods},
                "delta_epsPA_minus_tempS1": float(np.mean(sc_map["EpsContam_PA_9pt"] - sc_map["Tempered_S1_9pt"])),
                "p_epsPA_vs_tempS1": float(p_ts1_eps),
            }
            idx += 1
    return out


def main():
    r_k4 = run_k4_all_regimes()
    r_grid = run_itemD_pind_grid_tempered_s1()
    out = {
        "k4_indicator_model": "jittered continuous external indicator (5% error, U[0,0.2]/U[0.8,1.0])",
        "grid_indicator_model": "jittered continuous external indicator (eps in {0.0,0.1,0.2}, U[0,0.2]/U[0.8,1.0])",
        "k4_all_regimes": r_k4,
        "pind_grid_with_tempered_s1": r_grid,
    }
    (REPO_ROOT / "results/task2d_k4_and_grid.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("=== ITEMS B, C, D: K=4 Sweep (Oracle mu vs Std mu_hat vs Clean mu_hat vs EM mu_hat vs Std+Temp9) ===")
    for cname, d in r_k4.items():
        mm = d["mean_mu"]
        print(f"\n  [{cname}] mean mu_hat: std={mm['std']:.3f}, clean(S_hat=0)={mm['clean']:.3f}, EM={mm['em']:.3f}")
        for m in ["CMCH (beta=1)", "Stage-1 (lam=0)", "Tempered Stage-1 (9-pt)", "GradedGate", "SoftGate", "EpsContam PA", "DS (Cluster)", "Cattaneo-2011"]:
            ms = d["means"]
            v_cl = d["vs_oracle_mu"]["est_mu_clean"][m]
            v_t9 = d["vs_oracle_mu"]["est_mu_std_temp9"][m]
            print(f"    {m:24s} | Or={ms['oracle_mu'][m]:.4f} | Std={ms['est_mu_std'][m]:.4f} | Clean={ms['est_mu_clean'][m]:.4f} (p={v_cl['raw_p']:.3f}) | EM={ms['est_mu_em'][m]:.4f} | Std+T9={ms['est_mu_std_temp9'][m]:.4f} (p={v_t9['raw_p']:.3f})")

    print("\n=== ITEM B: Paired Tests (SoftGate & EpsContam PA vs CMCH, Cattaneo, Stage-1, TempS1; Holm across 4 cost matrices) ===")
    for reg in ("oracle_mu", "est_mu_std", "est_mu_clean"):
        print(f"\n  [Regime: {reg}]")
        for cname in ("C3_Clinical_5_2", "C4_SafetyCrit_10_3"):
            for pk, v in r_k4[cname]["itemB_paired_vs_baselines"][reg].items():
                print(f"    {cname:18s} | {pk:38s} | d={v['mean_diff']:+.4f} +/- {v['ci95']:.4f} | raw={v['raw_p']:.4f} | holm4={v['holm_p4']:.4f}")

    print("\n=== ITEM D: p_ind x eps Grid with Tempered Stage-1 (9-pt, no credal hull, no conflict signal) ===")
    for k, v in r_grid.items():
        print(f"  {k:20s} | S1={v['Stage1_Plain']:.4f} | TempS1={v['Tempered_S1_9pt']:.4f} | CMCH={v['CMCH_Curr_9pt']:.4f} | EpsPA={v['EpsContam_PA_9pt']:.4f} (vs TempS1 p={v['p_epsPA_vs_tempS1']:.4f}) | GG={v['GradedGate_9pt']:.4f} | SG={v['SoftGate_9pt']:.4f}")


if __name__ == "__main__":
    main()
