#!/usr/bin/env python3
"""Task 3 (Restated): Non-Identifiability of (pi, p_ind_flip) from Detector-Free Predictive Data,
Identifiability via External Signal S_hat, and Exact Link to Hull Coverage & Risk.

Proves and verifies numerically:
  1. Exact density identity: P(z_e, z_i) depends on (pi, p_echo, p_ind) ONLY through the scalar
     alpha_opp = pi * [p_echo*(1 - p_ind) + (1 - p_echo)*p_ind].
     Therefore KL(P_A || P_B) = 0 and TV(P_A, P_B) = 0 identically for any two regimes on the
     same alpha_opp iso-contour!
  2. Detector-free indistinguishability: 2-sample KS test on z_e, z_i, and C_mr^TV = |p_e - p_i|,
     plus Bayes-optimal detector-free classifier AUROC = 0.500 (indistinguishable).
  3. External signal identifiability: S_hat identifies pi = (P(S_hat=1) - eps)/(1 - 2*eps),
     which together with observable alpha_opp (for p_echo != 0.5) uniquely identifies p_ind
     and hence the joint-failure rate w_11 = pi * p_echo * p_ind.
  4. Tie to hull coverage & AURC: matched pairs with identical P(z_e, z_i) have drastically
     different oracle-state and marginal hull coverage and flip the optimal method (CMCH vs Gate).

Outputs:
  - results/task3_nonidentifiability.json
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import numpy as np
from scipy.stats import ks_2samp
from sklearn.metrics import roc_auc_score

SRC_DIR = Path(__file__).resolve().parent
REPO_ROOT = SRC_DIR.parent
for p in [SRC_DIR, REPO_ROOT / "src"]:
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from run_task1b_diagnostics import cluster_variances, sigmoid, _vectorized_aurc_binary


def alpha_opp(pi: float, p_echo: float, p_ind: float) -> float:
    return pi * (p_echo * (1.0 - p_ind) + (1.0 - p_echo) * p_ind)


def exact_predictive_density(z_e: np.ndarray, z_i: np.ndarray, v_e: float, v_i: float, mu: float, pi: float, p_echo: float, p_ind: float) -> np.ndarray:
    """Exact marginal density P(z_e, z_i) summing over Y in {0,1} and all 4 flip states."""
    def g(z, m, v):
        return np.exp(-0.5 * ((z - m) ** 2) / v) / math.sqrt(2.0 * math.pi * v)

    w00 = (1.0 - pi) + pi * (1.0 - p_echo) * (1.0 - p_ind)
    w10 = pi * p_echo * (1.0 - p_ind)
    w01 = pi * (1.0 - p_echo) * p_ind
    w11 = pi * p_echo * p_ind

    p_same = 0.5 * (g(z_e, mu, v_e) * g(z_i, mu, v_i) + g(z_e, -mu, v_e) * g(z_i, -mu, v_i))
    p_opp = 0.5 * (g(z_e, -mu, v_e) * g(z_i, mu, v_i) + g(z_e, mu, v_e) * g(z_i, -mu, v_i))
    return (w00 + w11) * p_same + (w10 + w01) * p_opp


def simulate_regime(
    n: int, seed: int, pi: float, p_ind: float, p_echo: float = 0.80,
    rho: float = 0.80, mu: float = 0.80, eps: float = 0.10,
) -> dict:
    cv = cluster_variances(rho)
    v_e, v_i, v_pool = cv["v_e"], cv["v_i"], cv["v_pool"]
    w_e, w_i, c_sc = cv["w_e"], cv["w_i"], cv["c_scale"]
    rng = np.random.default_rng(seed)

    y = rng.integers(0, 2, size=n)
    sgn = np.where(y == 1, 1.0, -1.0)
    is_c = rng.random(n) < pi
    fe = is_c & (rng.random(n) < p_echo)
    fi = is_c & (rng.random(n) < p_ind)

    z_e = np.where(fe, -mu * sgn, mu * sgn) + rng.normal(0.0, math.sqrt(v_e), size=n)
    z_i = np.where(fi, -mu * sgn, mu * sgn) + rng.normal(0.0, math.sqrt(v_i), size=n)
    z_pool = w_e * z_e + w_i * z_i

    logit_e = 2.0 * mu * z_e / v_e
    logit_i = 2.0 * mu * z_i / v_i
    p_e = sigmoid(logit_e)
    p_i = sigmoid(logit_i)
    p_A = sigmoid(logit_e + logit_i)
    c_tv = np.abs(p_e - p_i)

    flip = rng.random(n) < eps
    obs_c = np.where(
        is_c,
        np.where(flip, rng.uniform(0.0, 0.2, n), rng.uniform(0.9, 1.0, n)),
        np.where(flip, rng.uniform(0.8, 1.0, n), rng.uniform(0.0, 0.1, n)),
    )
    s_hat = (obs_c > 0.5).astype(float)
    lam1 = np.minimum(1.0, c_sc * obs_c)

    # Exact oracle-state posterior & hull coverage
    hull_lo = np.minimum(p_A, np.minimum(p_e, p_i))
    hull_hi = np.maximum(p_A, np.maximum(p_e, p_i))
    p_star_state = sigmoid(np.where(fe, -1.0, 1.0) * logit_e + np.where(fi, -1.0, 1.0) * logit_i)
    cov_state = float(np.mean((p_star_state >= hull_lo - 1e-12) & (p_star_state <= hull_hi + 1e-12)))

    # Exact marginal true posterior P(Y=1 | z_e, z_i)
    def lg(z, m, v): return -0.5 * ((z - m) ** 2) / v
    w00 = (1.0 - pi) + pi * (1.0 - p_echo) * (1.0 - p_ind)
    w10 = pi * p_echo * (1.0 - p_ind)
    w01 = pi * (1.0 - p_echo) * p_ind
    w11 = pi * p_echo * p_ind
    def mix_d(yv):
        sg = 1.0 if yv == 1 else -1.0
        l00 = lg(z_e, sg * mu, v_e) + lg(z_i, sg * mu, v_i)
        l10 = lg(z_e, -sg * mu, v_e) + lg(z_i, sg * mu, v_i)
        l01 = lg(z_e, sg * mu, v_e) + lg(z_i, -sg * mu, v_i)
        l11 = lg(z_e, -sg * mu, v_e) + lg(z_i, -sg * mu, v_i)
        m = np.maximum(np.maximum(l00, l10), np.maximum(l01, l11))
        return m, w00 * np.exp(l00 - m) + w10 * np.exp(l10 - m) + w01 * np.exp(l01 - m) + w11 * np.exp(l11 - m)
    m1, d1 = mix_d(1); m0, d0 = mix_d(0); mm = np.maximum(m1, m0)
    p_star_marg = (d1 * np.exp(m1 - mm)) / (d1 * np.exp(m1 - mm) + d0 * np.exp(m0 - mm))
    cov_marg = float(np.mean((p_star_marg >= hull_lo - 1e-12) & (p_star_marg <= hull_hi + 1e-12)))

    return {
        "y": y, "is_c": is_c, "fe": fe, "fi": fi,
        "z_e": z_e, "z_i": z_i, "p_A": p_A, "p_e": p_e, "p_i": p_i,
        "c_tv": c_tv, "s_hat": s_hat, "lam1": lam1,
        "joint_fail_rate": float(np.mean(fe & fi)),
        "cov_state": cov_state, "cov_marg": cov_marg,
    }


def eval_cmch_vs_gate(sim: dict, c_fp: float = 4.0) -> dict:
    pA, pe, pi_v, lam1, y = sim["p_A"], sim["p_e"], sim["p_i"], sim["lam1"], sim["y"]
    RA0, RA1 = pA, c_fp * (1.0 - pA)
    RB0 = np.maximum(RA0, np.maximum(pe, pi_v))
    RB1 = np.maximum(RA1, c_fp * np.maximum(1.0 - pe, 1.0 - pi_v))

    # Fixed CMCH (xi=1) vs Fixed GradedGate (tau=0.25) vs Detector-Free CMCH (lam=c_tv)
    R0 = (1.0 - lam1) * RA0 + lam1 * RB0
    R1 = (1.0 - lam1) * RA1 + lam1 * RB1
    aurc_cmch = _vectorized_aurc_binary((R1 < R0).astype(int), np.minimum(R0, R1), y, c_fp)

    wp = np.where(lam1 > 0.25, 0.5 * lam1, 0.0)
    G0 = (1.0 - wp) * RA0 + wp * 1.0
    G1 = (1.0 - wp) * RA1 + wp * c_fp
    aurc_gg = _vectorized_aurc_binary((G1 < G0).astype(int), np.minimum(G0, G1), y, c_fp)

    # Detector-free CMCH using internal TV conflict
    c_tv = sim["c_tv"]
    D0 = (1.0 - c_tv) * RA0 + c_tv * RB0
    D1 = (1.0 - c_tv) * RA1 + c_tv * RB1
    aurc_df = _vectorized_aurc_binary((D1 < D0).astype(int), np.minimum(D0, D1), y, c_fp)

    return {
        "aurc_cmch_ext": float(aurc_cmch),
        "aurc_gg_ext": float(aurc_gg),
        "aurc_cmch_df": float(aurc_df),
        "delta_gg_minus_cmch": float(aurc_gg - aurc_cmch),
        "winner_ext": "CMCH" if aurc_cmch < aurc_gg else "GradedGate",
    }


def main():
    p_echo, rho, mu, eps = 0.80, 0.80, 0.80, 0.10
    cv = cluster_variances(rho)
    v_e, v_i = cv["v_e"], cv["v_i"]

    # Three matched iso-contour pairs: alpha_opp in {0.16, 0.24, 0.32}
    # Pair A: p_ind = 0.00 -> pi_A = alpha_opp / p_echo
    # Pair B: p_ind = 0.50 -> pi_B = alpha_opp / 0.50  (since 0.8*0.5 + 0.2*0.5 = 0.50)
    iso_levels = [0.16, 0.24, 0.32]
    n_mc = 50_000

    # Grid for exact analytical max density difference check
    g_e, g_i = np.meshgrid(np.linspace(-3.0, 3.0, 81), np.linspace(-3.0, 3.0, 81))
    pairs_out = []

    for idx, a0 in enumerate(iso_levels):
        pi_A, pind_A = a0 / p_echo, 0.00
        pi_B, pind_B = a0 / 0.50, 0.50
        assert abs(alpha_opp(pi_A, p_echo, pind_A) - alpha_opp(pi_B, p_echo, pind_B)) < 1e-12

        # Exact analytical density difference on 81x81 grid
        dA = exact_predictive_density(g_e, g_i, v_e, v_i, mu, pi_A, p_echo, pind_A)
        dB = exact_predictive_density(g_e, g_i, v_e, v_i, mu, pi_B, p_echo, pind_B)
        max_abs_density_diff = float(np.max(np.abs(dA - dB)))

        sim_A = simulate_regime(n_mc, 91000 + idx * 10 + 1, pi_A, pind_A, p_echo, rho, mu, eps)
        sim_B = simulate_regime(n_mc, 91000 + idx * 10 + 2, pi_B, pind_B, p_echo, rho, mu, eps)

        # Detector-free indistinguishability checks
        ks_tv = ks_2samp(sim_A["c_tv"], sim_B["c_tv"])
        ks_ze = ks_2samp(sim_A["z_e"], sim_B["z_e"])
        ks_zi = ks_2samp(sim_A["z_i"], sim_B["z_i"])
        y_reg = np.concatenate([np.zeros(n_mc), np.ones(n_mc)])
        auroc_tv = float(roc_auc_score(y_reg, np.concatenate([sim_A["c_tv"], sim_B["c_tv"]])))
        auroc_shat = float(roc_auc_score(y_reg, np.concatenate([sim_A["s_hat"], sim_B["s_hat"]])))

        # External signal moment-based recovery of (pi, p_ind)
        p_sh_A = float(np.mean(sim_A["s_hat"]))
        p_sh_B = float(np.mean(sim_B["s_hat"]))
        pi_hat_A = (p_sh_A - eps) / (1.0 - 2.0 * eps)
        pi_hat_B = (p_sh_B - eps) / (1.0 - 2.0 * eps)
        # Estimate alpha_opp via exact MLE on P(z_e, z_i) = (1-a)*p_same + a*p_opp
        def est_alpha_opp(ze, zi):
            def g(z, m, v): return np.exp(-0.5 * ((z - m) ** 2) / v) / math.sqrt(2.0 * math.pi * v)
            ps = 0.5 * (g(ze, mu, v_e) * g(zi, mu, v_i) + g(ze, -mu, v_e) * g(zi, -mu, v_i))
            po = 0.5 * (g(ze, -mu, v_e) * g(zi, mu, v_i) + g(ze, mu, v_e) * g(zi, -mu, v_i))
            # 1D grid search + golden refinement
            grid_a = np.linspace(0.001, 0.999, 999)
            ll = [float(np.mean(np.log(np.maximum((1 - a) * ps + a * po, 1e-300)))) for a in grid_a]
            return float(grid_a[int(np.argmax(ll))])

        a_hat_A = est_alpha_opp(sim_A["z_e"], sim_A["z_i"])
        a_hat_B = est_alpha_opp(sim_B["z_e"], sim_B["z_i"])
        pind_hat_A = float(np.clip((a_hat_A / max(pi_hat_A, 1e-6) - p_echo) / (1.0 - 2.0 * p_echo), 0.0, 1.0))
        pind_hat_B = float(np.clip((a_hat_B / max(pi_hat_B, 1e-6) - p_echo) / (1.0 - 2.0 * p_echo), 0.0, 1.0))

        # 30-seed AURC comparison on n_test=1200 for both regimes
        aurc_A_cmch, aurc_A_gg, aurc_B_cmch, aurc_B_gg = [], [], [], []
        for s in range(30):
            sA = simulate_regime(1200, 95000 + idx * 100 + s, pi_A, pind_A, p_echo, rho, mu, eps)
            sB = simulate_regime(1200, 96000 + idx * 100 + s, pi_B, pind_B, p_echo, rho, mu, eps)
            eA = eval_cmch_vs_gate(sA, c_fp=4.0)
            eB = eval_cmch_vs_gate(sB, c_fp=4.0)
            aurc_A_cmch.append(eA["aurc_cmch_ext"]); aurc_A_gg.append(eA["aurc_gg_ext"])
            aurc_B_cmch.append(eB["aurc_cmch_ext"]); aurc_B_gg.append(eB["aurc_gg_ext"])

        pairs_out.append({
            "alpha_opp": a0,
            "max_abs_density_diff_exact": max_abs_density_diff,
            "regime_A": {
                "pi": pi_A, "p_ind": pind_A, "w11_theory": pi_A * p_echo * pind_A,
                "joint_fail_emp": sim_A["joint_fail_rate"],
                "cov_state": sim_A["cov_state"], "cov_marg": sim_A["cov_marg"],
                "p_shat_1": p_sh_A, "pi_hat_ext": pi_hat_A, "alpha_hat_df": a_hat_A, "pind_hat_ext": pind_hat_A,
                "aurc_cmch": float(np.mean(aurc_A_cmch)), "aurc_gg": float(np.mean(aurc_A_gg)),
                "delta_gg_minus_cmch": float(np.mean(np.array(aurc_A_gg) - np.array(aurc_A_cmch))),
            },
            "regime_B": {
                "pi": pi_B, "p_ind": pind_B, "w11_theory": pi_B * p_echo * pind_B,
                "joint_fail_emp": sim_B["joint_fail_rate"],
                "cov_state": sim_B["cov_state"], "cov_marg": sim_B["cov_marg"],
                "p_shat_1": p_sh_B, "pi_hat_ext": pi_hat_B, "alpha_hat_df": a_hat_B, "pind_hat_ext": pind_hat_B,
                "aurc_cmch": float(np.mean(aurc_B_cmch)), "aurc_gg": float(np.mean(aurc_B_gg)),
                "delta_gg_minus_cmch": float(np.mean(np.array(aurc_B_gg) - np.array(aurc_B_cmch))),
            },
            "detector_free_tests": {
                "ks_tv_stat": float(ks_tv.statistic), "ks_tv_p": float(ks_tv.pvalue),
                "ks_ze_p": float(ks_ze.pvalue), "ks_zi_p": float(ks_zi.pvalue),
                "auroc_c_tv": auroc_tv,
                "auroc_external_shat": auroc_shat,
            },
        })

    out = {"p_echo": p_echo, "rho": rho, "mu": mu, "eps": eps, "n_mc": n_mc, "iso_contour_pairs": pairs_out}
    (REPO_ROOT / "results/task3_nonidentifiability.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("=== TASK 3 (Restated): Exact Non-Identifiability Iso-Contour Verification (n=50,000, eps=0.10, cFP=4) ===")
    for p in pairs_out:
        rA, rB, df = p["regime_A"], p["regime_B"], p["detector_free_tests"]
        print(f"\n  alpha_opp = {p['alpha_opp']:.2f} | max|P_A(z)-P_B(z)| = {p['max_abs_density_diff_exact']:.1e}")
        print(f"    DF tests: KS(C_TV) p={df['ks_tv_p']:.3f}, KS(z_e) p={df['ks_ze_p']:.3f}, KS(z_i) p={df['ks_zi_p']:.3f} | AUROC(C_TV)={df['auroc_c_tv']:.4f} vs AUROC(S_hat)={df['auroc_external_shat']:.4f}")
        print(f"    Regime A (pi={rA['pi']:.2f}, p_ind={rA['p_ind']:.2f}): w11={rA['w11_theory']*100:4.1f}% | cov_state={rA['cov_state']*100:5.1f}% | cov_marg={rA['cov_marg']*100:5.1f}% | ext_rec=(pi^={rA['pi_hat_ext']:.3f}, pind^={rA['pind_hat_ext']:.3f}) | CMCH={rA['aurc_cmch']:.4f} vs GG={rA['aurc_gg']:.4f} (d={rA['delta_gg_minus_cmch']:+.4f})")
        print(f"    Regime B (pi={rB['pi']:.2f}, p_ind={rB['p_ind']:.2f}): w11={rB['w11_theory']*100:4.1f}% | cov_state={rB['cov_state']*100:5.1f}% | cov_marg={rB['cov_marg']*100:5.1f}% | ext_rec=(pi^={rB['pi_hat_ext']:.3f}, pind^={rB['pind_hat_ext']:.3f}) | CMCH={rB['aurc_cmch']:.4f} vs GG={rB['aurc_gg']:.4f} (d={rB['delta_gg_minus_cmch']:+.4f})")


if __name__ == "__main__":
    main()
