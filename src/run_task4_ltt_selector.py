#!/usr/bin/env python3
"""Task 4: Finite-Sample Distribution-Free Do-No-Harm Selector via LTT.

Tests Theorem 4: Given a safe Stage-1 baseline f_0 and M candidate conflict-conditioned
operators {f_1, ..., f_M}, for bounded per-query selective loss (with abstention cost c_abs)
or full-coverage bounded loss l(f(x), y) in [0, L_max], paired loss differences
d_i^(m) = l(f_m(x_i), y_i) - l(f_0(x_i), y_i) in [-L_max, L_max] are i.i.d. bounded.

Compares four selectors (all with Bonferroni delta_bonf = delta / M, delta = 0.05):
  1. HB_LTT: Strictly finite-sample Hoeffding-Bentkus UCB on u_i = (d_i + L_max)/(2 L_max)
  2. EB_LTT: Strictly finite-sample Empirical Bernstein UCB (Maurer & Pontil 2009, Thm 4)
  3. PairedT_LTT: Asymptotic one-sided paired t-test UCB (mean + t_{1-delta/M, n-1} * s / sqrt(n))
  4. Naive_ValMin: Uncalibrated argmin on calibration set (no safety guarantee)

Evaluates empirical harm rate P(Delta_{m_hat} > 0) and switching power across
n_cal in {200, 500, 1000, 2000, 10000, 20000} (200 MC seeds, N_pop = 200,000),
plus exact theoretical minimum sample-size formula for EB_LTT vs PairedT_LTT.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import time
import numpy as np
from scipy.stats import t as t_dist

SRC_DIR = Path(__file__).resolve().parent
INT_DIR = SRC_DIR.parent
for p in [SRC_DIR, INT_DIR / "src"]:
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from run_all_experiments import clopper_pearson_ci
from fusion_core import pool_cluster, hoeffding_bentkus_ucb
from run_task1b_diagnostics import sigmoid


def empirical_bernstein_ucb(x: np.ndarray, low: float, high: float, delta: float) -> float:
    n = len(x)
    if n < 2:
        return high
    R = high - low
    mean_x = float(np.mean(x))
    v_n = float(np.var(x, ddof=1))
    log_term = math.log(2.0 / delta)
    rad = math.sqrt(2.0 * v_n * log_term / n) + (7.0 * R * log_term) / (3.0 * (n - 1))
    return min(high, mean_x + rad)


def hb_paired_ucb(d: np.ndarray, l_max: float, delta: float) -> float:
    u = (d + l_max) / (2.0 * l_max)
    u_ucb = hoeffding_bentkus_ucb(u, 1.0, delta)
    return 2.0 * l_max * u_ucb - l_max


def paired_t_ucb(d: np.ndarray, delta: float) -> float:
    n = len(d)
    if n < 2:
        return float("inf")
    s = float(np.std(d, ddof=1))
    mean_d = float(np.mean(d))
    if s < 1e-15:
        return mean_d
    return mean_d + float(t_dist.ppf(1.0 - delta, df=n - 1)) * s / math.sqrt(n)


def sample_binary_candidates(
    n_pts: int,
    rng: np.random.Generator,
    c_fp: float = 4.0,
    pi: float = 0.35,
    eps: float = 0.05,
    p_echo_flip: float = 0.80,
    p_ind_flip: float = 0.00,
    c_abs: float | None = None,
    tau_abs: float = 0.35,
):
    m_echo, m_ind, rho_echo, sig_e, sig_i, mu = 5, 2, 0.80, 0.90, 0.90, 0.80
    _, v_e, _ = pool_cluster(np.zeros(m_echo), np.full(m_echo, sig_e), rho_echo, use_dep_correction=True)
    _, v_i, _ = pool_cluster(np.zeros(m_ind), np.full(m_ind, sig_i), 0.0, use_dep_correction=True)
    lam_e, lam_i = 1.0 / v_e, 1.0 / v_i
    lam_tot = lam_e + lam_i
    w_e, w_i = lam_e / lam_tot, lam_i / lam_tot
    v_pool = 1.0 / lam_tot
    c_scale = 4.0 * w_e * w_i

    y = rng.integers(0, 2, size=n_pts)
    sgn = np.where(y == 1, 1.0, -1.0)
    is_c = rng.random(n_pts) < pi
    echo_wrong = is_c & (rng.random(n_pts) < p_echo_flip)
    ind_wrong = is_c & (rng.random(n_pts) < p_ind_flip)
    z_e = np.where(echo_wrong, -mu * sgn, mu * sgn) + rng.normal(0.0, math.sqrt(v_e), size=n_pts)
    z_i = np.where(ind_wrong, -mu * sgn, mu * sgn) + rng.normal(0.0, math.sqrt(v_i), size=n_pts)

    flip_det = rng.random(n_pts) < eps
    s_hat = np.where(flip_det, ~is_c, is_c)
    lam1 = np.where(s_hat, min(1.0, c_scale), 0.0)

    z_pool = w_e * z_e + w_i * z_i
    p_A = sigmoid(2.0 * mu * z_pool / v_pool)
    p_e = sigmoid(2.0 * mu * z_e / v_e)
    p_i = sigmoid(2.0 * mu * z_i / v_i)

    RA0, RA1 = p_A, c_fp * (1.0 - p_A)
    RB0 = np.maximum(RA0, np.maximum(p_e, p_i))
    RB1 = np.maximum(RA1, c_fp * np.maximum(1.0 - p_e, 1.0 - p_i))
    Lmax0, Lmax1 = 1.0, c_fp

    def eval_risks(R0, R1):
        a = np.where(R1 < R0, 1, 0)
        r = np.minimum(R0, R1)
        raw_loss = np.where(a == y, 0.0, np.where((a == 1) & (y == 0), c_fp, 1.0))
        return np.where(r <= tau_abs, raw_loss, c_abs) if c_abs is not None else raw_loss

    l0 = eval_risks(RA0, RA1)
    lxi = lam1 ** 2.0
    l1 = eval_risks((1.0 - lxi) * RA0 + lxi * RB0, (1.0 - lxi) * RA1 + lxi * RB1)
    ws = 0.50 * sigmoid(5.0 * (lam1 - 0.35))
    l2 = eval_risks((1.0 - ws) * RA0 + ws * Lmax0, (1.0 - ws) * RA1 + ws * Lmax1)
    wc = 0.35 * lam1
    l3 = eval_risks((1.0 - wc) * RA0 + wc * Lmax0, (1.0 - wc) * RA1 + wc * Lmax1)
    lxi_agg = np.where(lam1 > 0, lam1 ** 0.25, 0.0)
    l4 = eval_risks((1.0 - lxi_agg) * RA0 + lxi_agg * RB0, (1.0 - lxi_agg) * RA1 + lxi_agg * RB1)

    return {
        "Stage-1": l0,
        "CMCH (xi=2)": l1,
        "SoftGate": l2,
        "EpsContam PA": l3,
        "Aggressive CMCH": l4,
    }


def run_selector_experiment():
    t0 = time.time()
    delta = 0.05
    gamma = 0.0
    c_fp = 4.0
    l_max = c_fp
    n_pop = 200_000
    n_seeds = 200
    n_cals = [200, 500, 2000, 10000, 20000]
    cand_names = ["CMCH (xi=2)", "SoftGate", "EpsContam PA", "Aggressive CMCH"]
    M = len(cand_names)
    delta_bonf = delta / M

    regimes = [
        ("Beneficial (eps=0.00, selective)", 0.35, 0.00, 0.80, 0.00, 0.45, 0.35, "beneficial"),
        ("Beneficial (eps=0.05, selective)", 0.35, 0.05, 0.80, 0.00, 0.45, 0.35, "beneficial"),
        ("Beneficial: Full-Coverage (eps=0.05)", 0.35, 0.05, 0.80, 0.00, None, 0.35, "beneficial"),
        ("Near-Null (eps=0.15, selective)", 0.35, 0.15, 0.80, 0.00, 0.45, 0.35, "harmful"),
        ("Harmful: Random Detector (eps=0.50)", 0.35, 0.50, 0.80, 0.00, 0.45, 0.35, "harmful"),
        ("Harmful: Inverted Detector (eps=0.90)", 0.35, 0.90, 0.80, 0.00, 0.45, 0.35, "harmful"),
        ("Harmful: Zero Conflict (pi=0.00)", 0.00, 0.20, 0.80, 0.00, 0.45, 0.35, "harmful"),
    ]

    results = {
        "protocol": {
            "delta": delta,
            "gamma": gamma,
            "M_candidates": M,
            "candidates": cand_names,
            "delta_bonf": delta_bonf,
            "n_pop": n_pop,
            "n_seeds": n_seeds,
            "n_cals": n_cals,
            "c_fp": c_fp,
            "loss_bound": f"[0, {l_max}]",
        },
        "regimes": {},
    }

    for r_idx, (r_name, pi, eps, p_ef, p_if, c_abs, tau_abs, r_type) in enumerate(regimes):
        rng_pop = np.random.default_rng(400000 + r_idx)
        pop_data = sample_binary_candidates(n_pop, rng_pop, c_fp=c_fp, pi=pi, eps=eps, p_echo_flip=p_ef, p_ind_flip=p_if, c_abs=c_abs, tau_abs=tau_abs)
        pop_l0 = pop_data["Stage-1"]
        pop_deltas = {m: float(np.mean(pop_data[m] - pop_l0)) for m in cand_names}
        pop_stds = {m: float(np.std(pop_data[m] - pop_l0, ddof=1)) for m in cand_names}
        best_cand = min(cand_names, key=lambda m: pop_deltas[m])

        # Exact theoretical sample size for EB_LTT & PairedT_LTT at best candidate (if beneficial)
        n_min_eb, n_min_t = None, None
        if pop_deltas[best_cand] < 0:
            gap = -pop_deltas[best_cand]
            sig = pop_stds[best_cand]
            R = 2.0 * l_max
            log_t = math.log(2.0 / delta_bonf)
            # Solve sqrt(2*sig^2*log_t/n) + 7*R*log_t/(3*n) = gap
            # Let u = 1/sqrt(n): (7*R*log_t/3)*u^2 + sqrt(2*sig^2*log_t)*u - gap = 0
            A_q = 7.0 * R * log_t / 3.0
            B_q = math.sqrt(2.0 * sig * sig * log_t)
            u_sol = (-B_q + math.sqrt(B_q * B_q + 4.0 * A_q * gap)) / (2.0 * A_q)
            n_min_eb = int(math.ceil(1.0 / (u_sol * u_sol)))
            z_bonf = float(t_dist.ppf(1.0 - delta_bonf, df=10000))
            n_min_t = int(math.ceil((z_bonf * sig / gap) ** 2))

        by_ncal = {}
        for n_cal in n_cals:
            stats = {
                sel: {"harm_count": 0, "switch_count": 0, "pop_deltas": []}
                for sel in ("HB_LTT", "EB_LTT", "PairedT_LTT", "Naive_ValMin")
            }
            for s in range(n_seeds):
                rng_s = np.random.default_rng(410000 + r_idx * 100000 + n_cal + s)
                cal_data = sample_binary_candidates(n_cal, rng_s, c_fp=c_fp, pi=pi, eps=eps, p_echo_flip=p_ef, p_ind_flip=p_if, c_abs=c_abs, tau_abs=tau_abs)
                l0 = cal_data["Stage-1"]
                means, ucb_hb, ucb_eb, ucb_t = {}, {}, {}, {}
                for m in cand_names:
                    d = cal_data[m] - l0
                    means[m] = float(np.mean(d))
                    ucb_hb[m] = hb_paired_ucb(d, l_max, delta_bonf)
                    ucb_eb[m] = empirical_bernstein_ucb(d, -l_max, l_max, delta_bonf)
                    ucb_t[m] = paired_t_ucb(d, delta_bonf)

                def pick(ucb_map):
                    acc = [m for m in cand_names if ucb_map[m] <= gamma]
                    return min(acc, key=lambda m: means[m]) if acc else "Stage-1"

                best_naive = min(cand_names, key=lambda m: means[m])
                ch_map = {
                    "HB_LTT": pick(ucb_hb),
                    "EB_LTT": pick(ucb_eb),
                    "PairedT_LTT": pick(ucb_t),
                    "Naive_ValMin": best_naive if means[best_naive] < 0.0 else "Stage-1",
                }
                for sel, ch in ch_map.items():
                    pd = 0.0 if ch == "Stage-1" else pop_deltas[ch]
                    stats[sel]["pop_deltas"].append(pd)
                    if ch != "Stage-1":
                        stats[sel]["switch_count"] += 1
                    if pd > gamma + 1e-12:
                        stats[sel]["harm_count"] += 1

            ncal_res = {}
            for sel, st in stats.items():
                ci_lo, ci_hi = clopper_pearson_ci(st["harm_count"], n_seeds)
                ncal_res[sel] = {
                    "harm_rate": st["harm_count"] / n_seeds,
                    "harm_ci95": [ci_lo, ci_hi],
                    "switch_rate": st["switch_count"] / n_seeds,
                    "mean_pop_delta": float(np.mean(st["pop_deltas"])),
                }
            by_ncal[str(n_cal)] = ncal_res

        results["regimes"][r_name] = {
            "regime_type": r_type,
            "pop_deltas": pop_deltas,
            "pop_paired_stds": pop_stds,
            "best_candidate": best_cand,
            "best_pop_delta": pop_deltas[best_cand],
            "n_min_eb_theoretical": n_min_eb,
            "n_min_t_theoretical": n_min_t,
            "by_ncal": by_ncal,
        }

    results["elapsed_sec"] = round(time.time() - t0, 2)
    out_path = INT_DIR / "results/task4_ltt_selector.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved {out_path} in {results['elapsed_sec']}s")

    print("\n=== TASK 4: DO-NO-HARM SELECTOR (delta=0.05, M=4, 200 seeds) ===")
    for r_name, rv in results["regimes"].items():
        print(f"\n[{rv['regime_type'].upper()}] {r_name} | best={rv['best_candidate']} ({rv['best_pop_delta']:+.4f}, std={rv['pop_paired_stds'][rv['best_candidate']]:.3f}) | n_min_EB={rv['n_min_eb_theoretical']} n_min_t={rv['n_min_t_theoretical']}")
        for nc in n_cals:
            b = rv["by_ncal"][str(nc)]
            print(
                f"  n={nc:5d} | "
                f"HB: h={b['HB_LTT']['harm_rate']:.3f} sw={b['HB_LTT']['switch_rate']:.2f} | "
                f"EB: h={b['EB_LTT']['harm_rate']:.3f} sw={b['EB_LTT']['switch_rate']:.2f} | "
                f"t:  h={b['PairedT_LTT']['harm_rate']:.3f} sw={b['PairedT_LTT']['switch_rate']:.2f} d={b['PairedT_LTT']['mean_pop_delta']:+.4f} | "
                f"Naive: h={b['Naive_ValMin']['harm_rate']:.3f} sw={b['Naive_ValMin']['switch_rate']:.2f}"
            )


if __name__ == "__main__":
    run_selector_experiment()
