#!/usr/bin/env python3
"""Task 1: Hedging-vs.-Gating Phase Boundary — Analytical Derivation & Numerical Verification.

Computes:
  1. Exact 2D Gauss-Hermite quadrature for:
     - Expected worst-case risk E[r_gate] and E[r_CMCH] (Proposition 1A)
     - Expected realized selective risk E[R_gate(tau)] and E[R_CMCH(tau)]
       under abstention cost tau, yielding the exact closed-form phase boundary:
           eps*(c_FP, pi, tau, rho_echo) = pi * D_conf / (pi * D_conf + (1 - pi) * S_clean)
       (Theorem 1B)
     - AURC-integrated phase boundary eps*_AURC (integrating over tau) for both:
         (i) Hard Abstain Gate (w_g = 1 on S_hat = 1)
         (ii) GradedGate (w_g = 0.5 * lambda_1 on S_hat = 1, matching fusion_core.py)
  2. Monte Carlo verification (N = 200,000 samples per regime) of Proposition 1A and Theorem 1B.
  3. Exact overlay of eps* onto all 64 cells of results/original_canonical/all_results.json['regime_map_64'],
     reporting agreement, sign accuracy, Holm-win recall/precision, and exact cells of disagreement.

Outputs:
  - results/task1_phase_boundary.json
  - results/figures/Figure_Task1_Phase_Boundary.png
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import numpy as np
from numpy.polynomial.hermite import hermgauss
from scipy.stats import spearmanr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parent.parent


def cluster_variances(rho_echo: float, m_echo: int = 5, m_ind: int = 2,
                      sig_e: float = 0.90, sig_i: float = 0.90) -> dict:
    """Exact Stage-1 equicorrelation-bound cluster variances and weights matching run_all_experiments.py."""
    v_e = (sig_e ** 2) * (1.0 + (m_echo - 1) * rho_echo) / m_echo
    v_i = (sig_i ** 2) / m_ind
    lam_e, lam_i = 1.0 / v_e, 1.0 / v_i
    lam_tot = lam_e + lam_i
    w_e, w_i = lam_e / lam_tot, lam_i / lam_tot
    v_pool = 1.0 / lam_tot
    c_scale = min(1.0, 4.0 * w_e * w_i)
    return {
        "v_e": v_e, "v_i": v_i, "v_pool": v_pool,
        "w_e": w_e, "w_i": w_i, "c_scale": c_scale,
    }


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def gauss_hermite_2d_expectations(
    c_fp: float,
    rho_echo: float,
    tau: float,
    gamma: float = 1.0,
    w_g: float = 1.0,
    mu: float = 0.80,
    p_echo_flip: float = 0.80,
    n_gh: int = 64,
) -> dict:
    """Exact 2D Gauss-Hermite expectations over (z_e, z_i) given Y in {0, 1} and S in {0, 1}.

    Returns exact values of:
      - E[r_A | S=0], E[r_A | S=1]
      - E[r_gate | S=0, S_hat=1], E[r_gate | S=1, S_hat=1]
      - E[r_CMCH | S=0, S_hat=1], E[r_CMCH | S=1, S_hat=1]
      - S_clean(c, tau, rho) = E[(tau - L(a_CMCH, Y)) * 1{r_CMCH <= tau} | S=0, S_hat=1]
        (for Hard Gate w_g=1 where gate always abstains on S_hat=1, or generalized gate difference)
      - D_conf(c, tau, rho)  = E[(L(a_CMCH, Y) - tau) * 1{r_CMCH <= tau} | S=1, S_hat=1]
      - R0_clean, R0_conf (realized selective risk under S_hat=0)
      - R1_gate_clean, R1_gate_conf, R1_cmch_clean, R1_cmch_conf (realized selective risk under S_hat=1)
    """
    cv = cluster_variances(rho_echo)
    v_e, v_i, v_pool = cv["v_e"], cv["v_i"], cv["v_pool"]
    w_e, w_i = cv["w_e"], cv["w_i"]

    nodes, weights = hermgauss(n_gh)
    # Standard normal nodes/weights: Z = sqrt(2) * x, prob = w / sqrt(pi)
    z_std = math.sqrt(2.0) * nodes
    w_std = weights / math.sqrt(math.pi)
    Ze_std, Zi_std = np.meshgrid(z_std, z_std, indexing="ij")
    W2 = np.outer(w_std, w_std)  # sums to 1.0

    def eval_branch(y_val: int, echo_flipped: bool):
        sgn = 1.0 if y_val == 1 else -1.0
        mean_e = -mu * sgn if echo_flipped else mu * sgn
        mean_i = mu * sgn
        z_e = mean_e + math.sqrt(v_e) * Ze_std
        z_i = mean_i + math.sqrt(v_i) * Zi_std
        z_pool = w_e * z_e + w_i * z_i

        p_A = sigmoid(2.0 * mu * z_pool / v_pool)
        p_e = sigmoid(2.0 * mu * z_e / v_e)
        p_i = sigmoid(2.0 * mu * z_i / v_i)

        RA0 = p_A
        RA1 = c_fp * (1.0 - p_A)
        r_A = np.minimum(RA0, RA1)
        a_A = (RA1 < RA0).astype(int)

        # Proposition 2: R_B(a) = max(R_A(a), max_m R_m(a))
        RB0 = np.maximum(RA0, np.maximum(p_e, p_i))
        RB1 = np.maximum(RA1, c_fp * np.maximum(1.0 - p_e, 1.0 - p_i))

        RC0 = (1.0 - gamma) * RA0 + gamma * RB0
        RC1 = (1.0 - gamma) * RA1 + gamma * RB1
        r_C = np.minimum(RC0, RC1)
        a_C = (RC1 < RC0).astype(int)

        RG0 = (1.0 - w_g) * RA0 + w_g * 1.0
        RG1 = (1.0 - w_g) * RA1 + w_g * c_fp
        r_G = np.minimum(RG0, RG1)
        a_G = (RG1 < RG0).astype(int)

        def realized_loss(a_arr):
            if y_val == 0:
                return np.where(a_arr == 1, c_fp, 0.0)
            else:
                return np.where(a_arr == 0, 1.0, 0.0)

        L_A = realized_loss(a_A)
        L_C = realized_loss(a_C)
        L_G = realized_loss(a_G)

        # Realized selective risk with abstention cost tau:
        # abstain if score > tau, else incur realized loss
        sel_A = np.where(r_A <= tau, L_A, tau)
        sel_C = np.where(r_C <= tau, L_C, tau)
        sel_G = np.where(r_G <= tau, L_G, tau)

        # For hard abstain gate (always abstain when S_hat = 1, i.e., w_g = 1 and tau < 1):
        # sel_G == tau identically; difference (sel_G - sel_C) = (tau - L_C) * 1{r_C <= tau}
        return {
            "r_A": float(np.sum(W2 * r_A)),
            "r_G": float(np.sum(W2 * r_G)),
            "r_C": float(np.sum(W2 * r_C)),
            "sel_A": float(np.sum(W2 * sel_A)),
            "sel_G": float(np.sum(W2 * sel_G)),
            "sel_C": float(np.sum(W2 * sel_C)),
            "acc_C": float(np.sum(W2 * (r_C <= tau))),
            "acc_G": float(np.sum(W2 * (r_G <= tau))),
            "disp_ratio_num": float(np.sum(W2 * (r_C - r_A))),
            "disp_ratio_den": float(np.sum(W2 * (r_G - r_A))),
        }

    # Clean state (S=0): echo_flipped = False, averaged over Y in {0, 1}
    b0_y0 = eval_branch(0, False)
    b0_y1 = eval_branch(1, False)
    clean = {k: 0.5 * (b0_y0[k] + b0_y1[k]) for k in b0_y0}

    # Conflict state (S=1): echo_flipped = True w.p. p_echo_flip, False w.p. (1 - p_echo_flip)
    b1f_y0 = eval_branch(0, True)
    b1f_y1 = eval_branch(1, True)
    conf_flip = {k: 0.5 * (b1f_y0[k] + b1f_y1[k]) for k in b1f_y0}
    conf = {k: p_echo_flip * conf_flip[k] + (1.0 - p_echo_flip) * clean[k] for k in clean}

    # False-alarm salvage gain S_clean = E[sel_G - sel_C | S=0, S_hat=1]
    # True-conflict leakage penalty D_conf = E[sel_C - sel_G | S=1, S_hat=1]
    S_clean = clean["sel_G"] - clean["sel_C"]
    D_conf = conf["sel_C"] - conf["sel_G"]

    return {
        "clean": clean,
        "conf": conf,
        "S_clean": S_clean,
        "D_conf": D_conf,
        "c_scale": cv["c_scale"],
    }


def compute_eps_star(pi: float, S_clean: float, D_conf: float) -> float:
    """Closed-form phase boundary eps*(c_FP, pi, tau, rho_echo) from Theorem 1B."""
    if D_conf <= 0.0 and S_clean > 0.0:
        return 0.0
    if S_clean <= 0.0 and D_conf >= 0.0:
        return 1.0  # Gate dominates for all eps in [0, 0.5)
    denom = pi * D_conf + (1.0 - pi) * S_clean
    if denom <= 1e-15:
        return 0.5
    return float(np.clip((pi * D_conf) / denom, 0.0, 1.0))


def mc_verify_theorem1(
    c_fp: float, rho_echo: float, pi: float, eps: float, tau: float,
    gamma: float = 1.0, w_g: float = 1.0, n_mc: int = 200_000, seed: int = 202601
) -> dict:
    """Independent Monte Carlo verification of Proposition 1A and Theorem 1B."""
    cv = cluster_variances(rho_echo)
    v_e, v_i, v_pool = cv["v_e"], cv["v_i"], cv["v_pool"]
    w_e, w_i = cv["w_e"], cv["w_i"]
    mu = 0.80

    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, size=n_mc)
    sgn = np.where(y == 1, 1.0, -1.0)
    is_c = rng.random(n_mc) < pi
    echo_wrong = is_c & (rng.random(n_mc) < 0.80)
    z_e = np.where(echo_wrong, -mu * sgn, mu * sgn) + rng.normal(0.0, math.sqrt(v_e), size=n_mc)
    z_i = mu * sgn + rng.normal(0.0, math.sqrt(v_i), size=n_mc)

    flip = rng.random(n_mc) < eps
    s_hat = np.where(is_c, ~flip, flip)

    z_pool = w_e * z_e + w_i * z_i
    p_A = sigmoid(2.0 * mu * z_pool / v_pool)
    p_e = sigmoid(2.0 * mu * z_e / v_e)
    p_i = sigmoid(2.0 * mu * z_i / v_i)

    RA0, RA1 = p_A, c_fp * (1.0 - p_A)
    RB0 = np.maximum(RA0, np.maximum(p_e, p_i))
    RB1 = np.maximum(RA1, c_fp * np.maximum(1.0 - p_e, 1.0 - p_i))

    g_arr = np.where(s_hat, gamma, 0.0)
    wg_arr = np.where(s_hat, w_g, 0.0)

    RC0, RC1 = (1.0 - g_arr) * RA0 + g_arr * RB0, (1.0 - g_arr) * RA1 + g_arr * RB1
    RG0, RG1 = (1.0 - wg_arr) * RA0 + wg_arr * 1.0, (1.0 - wg_arr) * RA1 + wg_arr * c_fp

    r_C, a_C = np.minimum(RC0, RC1), (RC1 < RC0).astype(int)
    r_G, a_G = np.minimum(RG0, RG1), (RG1 < RG0).astype(int)

    L_C = np.where(a_C == y, 0.0, np.where((a_C == 1) & (y == 0), c_fp, 1.0))
    L_G = np.where(a_G == y, 0.0, np.where((a_G == 1) & (y == 0), c_fp, 1.0))

    sel_C = np.where(r_C <= tau, L_C, tau)
    sel_G = np.where(r_G <= tau, L_G, tau)

    return {
        "mc_E_r_gate": float(np.mean(r_G)),
        "mc_E_r_cmch": float(np.mean(r_C)),
        "mc_E_sel_gate": float(np.mean(sel_G)),
        "mc_E_sel_cmch": float(np.mean(sel_C)),
        "mc_delta_sel": float(np.mean(sel_G - sel_C)),
        "mc_se_delta_sel": float(np.std(sel_G - sel_C, ddof=1) / math.sqrt(n_mc)),
    }


def main():
    # Load existing canonical 64-cell results
    all_res_path = REPO_ROOT / "results/original_canonical/all_results.json"
    if not all_res_path.exists():
        all_res_path = REPO_ROOT / "results/original_canonical/all_results.json"
    all_res = json.loads(all_res_path.read_text())
    cells64 = all_res["regime_map_64"]["cells"]

    # ------------------------------------------------------------------
    # PART 1: Exact Monte Carlo Verification of Proposition 1A & Theorem 1B
    # ------------------------------------------------------------------
    # Test 8 representative operating points across (c_FP, rho_echo, pi, eps, tau, gate_type)
    mc_checks = []
    test_specs = [
        ("HardGate_Sym_LowEps",   1.0, 0.50, 0.25, 0.02, 0.35, 0.90, 1.0),
        ("HardGate_Sym_HighEps",  1.0, 0.50, 0.25, 0.20, 0.35, 0.90, 1.0),
        ("HardGate_Asym_LowEps",  4.0, 0.80, 0.40, 0.02, 0.50, 0.90, 1.0),
        ("HardGate_Asym_HighEps", 4.0, 0.80, 0.40, 0.20, 0.50, 0.90, 1.0),
        ("Graded_Sym_Eps0",       1.0, 0.80, 0.40, 0.00, 0.35, 0.90, 0.45),
        ("Graded_Sym_Eps20",      1.0, 0.80, 0.40, 0.20, 0.35, 0.90, 0.45),
        ("Graded_Asym_Eps0",      4.0, 0.50, 0.25, 0.00, 0.50, 0.90, 0.45),
        ("Graded_Asym_Eps20",     4.0, 0.50, 0.25, 0.20, 0.50, 0.90, 0.45),
    ]
    max_abs_err_r = 0.0
    max_abs_err_sel = 0.0
    for idx, (name, c_fp, rho, pi, eps, tau, gamma, w_g) in enumerate(test_specs):
        gh = gauss_hermite_2d_expectations(c_fp, rho, tau, gamma=gamma, w_g=w_g)
        p_s1 = (1.0 - pi) * eps + pi * (1.0 - eps)
        th_r_gate = (1.0 - pi) * (1.0 - eps) * gh["clean"]["r_A"] + pi * eps * gh["conf"]["r_A"] \
                    + (1.0 - pi) * eps * gh["clean"]["r_G"] + pi * (1.0 - eps) * gh["conf"]["r_G"]
        th_r_cmch = (1.0 - pi) * (1.0 - eps) * gh["clean"]["r_A"] + pi * eps * gh["conf"]["r_A"] \
                    + (1.0 - pi) * eps * gh["clean"]["r_C"] + pi * (1.0 - eps) * gh["conf"]["r_C"]
        th_sel_gate = (1.0 - pi) * (1.0 - eps) * gh["clean"]["sel_A"] + pi * eps * gh["conf"]["sel_A"] \
                      + (1.0 - pi) * eps * gh["clean"]["sel_G"] + pi * (1.0 - eps) * gh["conf"]["sel_G"]
        th_sel_cmch = th_sel_gate - (1.0 - pi) * eps * gh["S_clean"] + pi * (1.0 - eps) * gh["D_conf"]
        th_delta_sel = th_sel_gate - th_sel_cmch
        eps_star = compute_eps_star(pi, gh["S_clean"], gh["D_conf"])

        mc = mc_verify_theorem1(c_fp, rho, pi, eps, tau, gamma=gamma, w_g=w_g, seed=202601 + idx)
        err_r = max(abs(th_r_gate - mc["mc_E_r_gate"]), abs(th_r_cmch - mc["mc_E_r_cmch"]))
        err_sel = max(abs(th_sel_gate - mc["mc_E_sel_gate"]), abs(th_sel_cmch - mc["mc_E_sel_cmch"]))
        max_abs_err_r = max(max_abs_err_r, err_r)
        max_abs_err_sel = max(max_abs_err_sel, err_sel)

        mc_checks.append({
            "name": name, "c_fp": c_fp, "rho_echo": rho, "pi": pi, "eps": eps, "tau": tau,
            "gamma": gamma, "w_g": w_g,
            "S_clean": gh["S_clean"], "D_conf": gh["D_conf"], "eps_star": eps_star,
            "th_E_r_gate": th_r_gate, "mc_E_r_gate": mc["mc_E_r_gate"],
            "th_E_r_cmch": th_r_cmch, "mc_E_r_cmch": mc["mc_E_r_cmch"],
            "th_delta_sel": th_delta_sel, "mc_delta_sel": mc["mc_delta_sel"],
            "mc_se_delta_sel": mc["mc_se_delta_sel"],
            "abs_err_r": err_r, "abs_err_sel": err_sel,
        })

    # ------------------------------------------------------------------
    # PART 2: Exact Phase Boundary eps*(c_FP, pi, rho_echo) Overlay on 64-Cell Grid
    # ------------------------------------------------------------------
    # Compute BOTH:
    # (a) Canonical Hard Abstain Gate (w_g = 1.0, gamma = c_scale^1.0) integrated over tau in [0.05, 0.95]
    # (b) GradedGate-matched model (w_g = 0.5 * c_scale, gamma = c_scale^1.0) integrated over tau in [0.05, 0.95]
    tau_grid_sym = np.linspace(0.05, 0.85, 17)
    tau_grid_asym = np.linspace(0.10, 1.60, 17)

    panel_boundaries = {}
    for c_fp in (1.0, 4.0):
        tgrid = tau_grid_sym if c_fp == 1.0 else tau_grid_asym
        for rho in (0.50, 0.80):
            cv = cluster_variances(rho)
            c_sc = cv["c_scale"]
            # Integrate S_clean and D_conf across abstention thresholds tau (AURC proxy)
            S_hard_list, D_hard_list = [], []
            S_grad_list, D_grad_list = [], []
            for tau in tgrid:
                gh_h = gauss_hermite_2d_expectations(c_fp, rho, float(tau), gamma=c_sc, w_g=1.0)
                gh_g = gauss_hermite_2d_expectations(c_fp, rho, float(tau), gamma=c_sc, w_g=0.5 * c_sc)
                S_hard_list.append(gh_h["S_clean"]); D_hard_list.append(gh_h["D_conf"])
                S_grad_list.append(gh_g["S_clean"]); D_grad_list.append(gh_g["D_conf"])
            S_hard_int = float(np.mean(S_hard_list))
            D_hard_int = float(np.mean(D_hard_list))
            S_grad_int = float(np.mean(S_grad_list))
            D_grad_int = float(np.mean(D_grad_list))

            # Also evaluate at single canonical operating threshold tau0 = 0.35 (sym) / 0.50 (asym)
            tau0 = 0.35 if c_fp == 1.0 else 0.50
            gh_h0 = gauss_hermite_2d_expectations(c_fp, rho, tau0, gamma=c_sc, w_g=1.0)
            gh_g0 = gauss_hermite_2d_expectations(c_fp, rho, tau0, gamma=c_sc, w_g=0.5 * c_sc)

            by_pi = {}
            for pi in (0.10, 0.25, 0.40, 0.60):
                by_pi[f"{pi:.2f}"] = {
                    "pi": pi,
                    "eps_star_hard_tau0": compute_eps_star(pi, gh_h0["S_clean"], gh_h0["D_conf"]),
                    "eps_star_graded_tau0": compute_eps_star(pi, gh_g0["S_clean"], gh_g0["D_conf"]),
                    "eps_star_hard_integrated": compute_eps_star(pi, S_hard_int, D_hard_int),
                    "eps_star_graded_integrated": compute_eps_star(pi, S_grad_int, D_grad_int),
                    "S_hard_int": S_hard_int, "D_hard_int": D_hard_int,
                    "S_grad_int": S_grad_int, "D_grad_int": D_grad_int,
                }
            panel_boundaries[f"cFP={c_fp:.0f}_rho={rho:.2f}"] = {
                "c_fp": c_fp, "rho_echo": rho, "c_scale": c_sc, "tau0": tau0,
                "S_hard_int": S_hard_int, "D_hard_int": D_hard_int,
                "S_grad_int": S_grad_int, "D_grad_int": D_grad_int,
                "by_pi": by_pi,
            }

    # Overlay onto all 64 canonical cells
    overlay_cells = []
    for c in cells64:
        pk = f"cFP={c['c_fp']:.0f}_rho={c['rho_echo']:.2f}"
        pb = panel_boundaries[pk]["by_pi"][f"{c['conflict_rate']:.2f}"]
        eps = c["det_err_rate"]
        pi = c["conflict_rate"]
        # Theoretical integrated selective-risk advantage of CMCH over GradedGate
        th_adv_grad = (1.0 - pi) * eps * pb["S_grad_int"] - pi * (1.0 - eps) * pb["D_grad_int"]
        th_adv_hard = (1.0 - pi) * eps * pb["S_hard_int"] - pi * (1.0 - eps) * pb["D_hard_int"]

        eps_star_grad = pb["eps_star_graded_integrated"]
        eps_star_hard = pb["eps_star_hard_integrated"]
        obs_d = c["delta_gate_minus_cmch"]
        holm_p = c["holm_p"]

        pred_cmch_grad = eps > eps_star_grad
        obs_cmch_pos = obs_d > 0.0
        obs_cmch_holm = (obs_d > 0.0) and (holm_p < 0.05)
        obs_gate_holm = (obs_d < 0.0) and (holm_p < 0.05)

        overlay_cells.append({
            "c_fp": c["c_fp"], "rho_echo": c["rho_echo"],
            "pi": pi, "eps": eps,
            "obs_delta_aurc": obs_d, "holm_p": holm_p,
            "obs_cmch_holm_win": obs_cmch_holm,
            "obs_gate_holm_win": obs_gate_holm,
            "eps_star_graded": eps_star_grad,
            "eps_star_hard": eps_star_hard,
            "th_adv_graded": th_adv_grad,
            "th_adv_hard": th_adv_hard,
            "pred_cmch_wins_graded": pred_cmch_grad,
            "sign_match_graded": bool(pred_cmch_grad == obs_cmch_pos),
        })

    # Summary agreement & disagreement metrics
    n_sign_match = sum(1 for r in overlay_cells if r["sign_match_graded"])
    n_cmch_holm_total = sum(1 for r in overlay_cells if r["obs_cmch_holm_win"])
    n_cmch_holm_above = sum(1 for r in overlay_cells if r["obs_cmch_holm_win"] and r["pred_cmch_wins_graded"])
    n_gate_holm_total = sum(1 for r in overlay_cells if r["obs_gate_holm_win"])
    n_gate_holm_below = sum(1 for r in overlay_cells if r["obs_gate_holm_win"] and not r["pred_cmch_wins_graded"])

    # Correlations between analytical th_adv_graded / th_adv_hard and observed 64-cell delta_aurc
    sp_grad = spearmanr([r["th_adv_graded"] for r in overlay_cells], [r["obs_delta_aurc"] for r in overlay_cells])
    sp_hard = spearmanr([r["th_adv_hard"] for r in overlay_cells], [r["obs_delta_aurc"] for r in overlay_cells])

    # Explicit list of disagreements (where sign_match_graded is False)
    disagreements = [r for r in overlay_cells if not r["sign_match_graded"]]

    out = {
        "mc_verification": {
            "n_mc_per_point": 200_000,
            "max_abs_err_worst_case_risk": max_abs_err_r,
            "max_abs_err_selective_risk": max_abs_err_sel,
            "points": mc_checks,
        },
        "panel_boundaries": panel_boundaries,
        "overlay_64cell_summary": {
            "n_cells": 64,
            "sign_agreement_graded_model": f"{n_sign_match}/64",
            "sign_agreement_rate": n_sign_match / 64.0,
            "cmch_holm_wins_captured_above_eps_star": f"{n_cmch_holm_above}/{n_cmch_holm_total}",
            "gate_holm_wins_captured_below_eps_star": f"{n_gate_holm_below}/{n_gate_holm_total}",
            "spearman_r_graded_theory_vs_64cell": float(sp_grad.statistic),
            "spearman_p_graded_theory_vs_64cell": float(sp_grad.pvalue),
            "spearman_r_hard_theory_vs_64cell": float(sp_hard.statistic),
            "spearman_p_hard_theory_vs_64cell": float(sp_hard.pvalue),
            "n_sign_disagreements": len(disagreements),
            "disagreements": disagreements,
        },
        "overlay_64cell_cells": overlay_cells,
    }

    out_path = REPO_ROOT / "results/task1_phase_boundary.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")

    # ------------------------------------------------------------------
    # PART 3: Publication-Quality 2x2 Overlay Figure
    # ------------------------------------------------------------------
    p_cs = [0.10, 0.25, 0.40, 0.60]
    errs = [0.00, 0.05, 0.10, 0.20]
    panels = [(1.0, 0.50), (1.0, 0.80), (4.0, 0.50), (4.0, 0.80)]
    vmax = max(max(abs(c["delta_gate_minus_cmch"]) for c in cells64), 0.01)

    fig, axes = plt.subplots(2, 2, figsize=(9.4, 7.2), dpi=300)
    for ax, (cfp, rho) in zip(axes.flat, panels):
        mat = np.zeros((4, 4))
        ann = [["" for _ in range(4)] for _ in range(4)]
        for c in cells64:
            if c["c_fp"] == cfp and c["rho_echo"] == rho:
                i = p_cs.index(c["conflict_rate"])
                j = errs.index(c["det_err_rate"])
                d = c["delta_gate_minus_cmch"]
                mat[i, j] = d
                star = "**" if c["holm_p"] < 0.05 else ("*" if c["fdr_q"] < 0.05 else "")
                ann[i][j] = f"{d:+.3f}{star}"
        im = ax.imshow(mat, cmap="RdBu", vmin=-vmax, vmax=vmax, aspect="auto")
        ax.set_xticks(range(4)); ax.set_xticklabels([f"{e:.2f}" for e in errs])
        ax.set_yticks(range(4)); ax.set_yticklabels([f"{p:.2f}" for p in p_cs])
        ax.set_xlabel("Detector error rate $\\varepsilon$")
        ax.set_ylabel("Conflict prior $\\pi$")
        ax.set_title(f"$c_{{FP}}={cfp:.0f},\\ \\rho_{{echo}}={rho:.2f}$", fontsize=10.5, fontweight="bold")

        # Overlay theoretical eps*(pi) curve mapped onto x-axis coordinate [0..3]
        pk = f"cFP={cfp:.0f}_rho={rho:.2f}"
        xs_grad, xs_hard, ys = [], [], []
        for idx_p, pi in enumerate(p_cs):
            eg = panel_boundaries[pk]["by_pi"][f"{pi:.2f}"]["eps_star_graded_integrated"]
            eh = panel_boundaries[pk]["by_pi"][f"{pi:.2f}"]["eps_star_hard_integrated"]
            # Piece-wise linear map from eps value to imshow column index [0,1,2,3]
            def eps_to_x(val):
                return float(np.interp(val, errs, [0.0, 1.0, 2.0, 3.0]))
            xs_grad.append(eps_to_x(eg))
            xs_hard.append(eps_to_x(eh))
            ys.append(idx_p)
        ax.plot(xs_grad, ys, color="#111111", lw=2.3, ls="-", marker="o", ms=4.5, label="$\\varepsilon^*$ (GradedGate theory)")
        ax.plot(xs_hard, ys, color="#D97706", lw=1.8, ls="--", marker="s", ms=4.0, label="$\\varepsilon^*$ (Hard Gate theory)")

        for i in range(4):
            for j in range(4):
                txt_col = "white" if abs(mat[i, j]) > 0.55 * vmax else "black"
                ax.text(j, i, ann[i][j], ha="center", va="center", fontsize=8.0, color=txt_col, fontweight="bold")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=True, fontsize=9.0, bbox_to_anchor=(0.46, 0.965))
    fig.subplots_adjust(right=0.86, hspace=0.38, wspace=0.28, top=0.88)
    cbar_ax = fig.add_axes([0.89, 0.14, 0.025, 0.72])
    cbar = fig.colorbar(im, cax=cbar_ax)
    cbar.set_label("$\\Delta$ AURC = GradedGate $-$ CMCH (+ favors CMCH)")
    fig.suptitle("Task 1: Theoretical Phase Boundary $\\varepsilon^*(c_{FP}, \\pi, \\rho_{echo})$ Overlaid on 64-Cell Simulation",
                 fontsize=11.0, fontweight="bold", y=0.995)
    fig_path = REPO_ROOT / "results" / "figures" / "Figure_Task1_Phase_Boundary.png"
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=300)
    plt.close(fig)

    print(f"=== TASK 1 COMPLETE ===")
    print(f"MC Verification max |err| worst-case risk: {max_abs_err_r:.5f}")
    print(f"MC Verification max |err| selective risk : {max_abs_err_sel:.5f}")
    print(f"64-Cell Sign Agreement (GradedGate theory): {n_sign_match}/64 ({n_sign_match/64*100:.1f}%)")
    print(f"CMCH Holm Wins Captured Above eps*       : {n_cmch_holm_above}/{n_cmch_holm_total}")
    print(f"Gate Holm Wins Captured Below eps*       : {n_gate_holm_below}/{n_gate_holm_total}")
    print(f"Spearman r (Graded theory vs 64-cell)    : {sp_grad.statistic:.4f} (p={sp_grad.pvalue:.2e})")
    print(f"Spearman r (Hard Gate theory vs 64-cell) : {sp_hard.statistic:.4f} (p={sp_hard.pvalue:.2e})")
    print(f"\nPanel eps* (GradedGate integrated / Hard Gate integrated):")
    for pk, pv in panel_boundaries.items():
        row_g = ", ".join(f"pi={k}:{v['eps_star_graded_integrated']:.3f}" for k, v in pv["by_pi"].items())
        row_h = ", ".join(f"pi={k}:{v['eps_star_hard_integrated']:.3f}" for k, v in pv["by_pi"].items())
        print(f"  {pk} | Graded: {row_g}")
        print(f"  {pk} | Hard  : {row_h}")
    print(f"\nSign disagreements ({len(disagreements)}):")
    for d in disagreements:
        print(f"  cFP={d['c_fp']:.0f} rho={d['rho_echo']:.2f} pi={d['pi']:.2f} eps={d['eps']:.2f} | obs={d['obs_delta_aurc']:+.4f} (holm={d['holm_p']:.4f}) | eps*={d['eps_star_graded']:.3f}")


if __name__ == "__main__":
    main()
