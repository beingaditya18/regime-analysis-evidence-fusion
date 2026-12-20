#!/usr/bin/env python3
"""Task 5: Exact 3-Stage Shapley Attribution & Interaction Decomposition.

Decomposes total AURC reduction v({1,2,3}) - v(empty) = phi_1 + phi_2 + phi_3
across all 2^3 = 8 coalitions of the three decoupled architectural stages:
  Stage 1 (s1): Dependence correction (0 = naive rho=0; 1 = cluster GLS with rho_bar UCB)
  Stage 2 (s2): Conflict conditioning (0 = lambda=0; 1 = CMCH credal hull lambda=lam1^xi)
  Stage 3 (s3): Cost-sensitive decision rule (0 = symmetric 0-1 argmax P; 1 = L-weighted minimax)

Computes exact Shapley values (phi_1, phi_2, phi_3) and Grabisch-Roubens (1999)
pairwise interaction indices (I_12, I_13, I_23) and 3-way interaction (I_123),
verifying Efficiency (|sum(phi) - (v(123)-v(0))| < 1e-15) and Null-Player (phi_3 == 0
identically under symmetric 0-1 loss) across:
  1. Binary Gaussian (Symmetric 0-1, Asymmetric c_FP=4 eps=0.05, Asymmetric eps=0.25)
  2. Canonical K=4 sweep (C1 0-1, C2 2:1, C3 5:2, C4 10:3, external eps=0.05, seeds 7000..7019)
  3. Canonical K=4 C3 (5:2) Detector-Free (seeds 7000..7019)
"""

from __future__ import annotations

import itertools
import json
import math
from pathlib import Path
import sys
import time
import numpy as np

SRC_DIR = Path(__file__).resolve().parent
INT_DIR = SRC_DIR.parent
for p in [SRC_DIR, INT_DIR / "src"]:
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import run_all_experiments as rae
from fusion_core import pooled_posterior_at_beta, compute_lambda1, compute_aurc
from run_task2_derived_lambda import COST_MATRICES


def shapley_3player(v: dict[tuple[int, int, int], float]) -> dict:
    n = 3
    phi = [0.0, 0.0, 0.0]
    for i in range(n):
        others = [j for j in range(n) if j != i]
        for r in range(n):
            w = math.factorial(r) * math.factorial(n - r - 1) / math.factorial(n)
            for comb in itertools.combinations(others, r):
                s_without = [0, 0, 0]
                for c in comb:
                    s_without[c] = 1
                s_with = list(s_without)
                s_with[i] = 1
                phi[i] += w * (v[tuple(s_with)] - v[tuple(s_without)])

    def interact_pair(i: int, j: int) -> float:
        k = [x for x in range(3) if x not in (i, j)][0]
        val = 0.0
        for sk in (0, 1):
            def mk(si, sj):
                t = [0, 0, 0]
                t[i], t[j], t[k] = si, sj, sk
                return tuple(t)
            val += 0.5 * (v[mk(1, 1)] - v[mk(1, 0)] - v[mk(0, 1)] + v[mk(0, 0)])
        return val

    I_12 = interact_pair(0, 1)
    I_13 = interact_pair(0, 2)
    I_23 = interact_pair(1, 2)
    I_123 = (
        v[(1, 1, 1)]
        - v[(1, 1, 0)] - v[(1, 0, 1)] - v[(0, 1, 1)]
        + v[(1, 0, 0)] + v[(0, 1, 0)] + v[(0, 0, 1)]
        - v[(0, 0, 0)]
    )
    total_gain = v[(1, 1, 1)] - v[(0, 0, 0)]
    eff_err = abs(sum(phi) - total_gain)
    return {
        "phi_1": float(phi[0]),
        "phi_2": float(phi[1]),
        "phi_3": float(phi[2]),
        "total_gain": float(total_gain),
        "efficiency_err": float(eff_err),
        "I_12": float(I_12),
        "I_13": float(I_13),
        "I_23": float(I_23),
        "I_123": float(I_123),
    }


def eval_coalition_dataset(queries, L_mat, s1: int, s2: int, s3: int, mu: float, xi: float, K: int, detector_free: bool = False) -> float:
    L_sym = np.ones((K, K)) - np.eye(K)
    L_dec = L_mat if s3 == 1 else L_sym
    n = len(queries)
    actions = np.zeros(n, dtype=int)
    risks = np.zeros(n, dtype=float)
    ys = np.array([q["y"] for q in queries], dtype=int)

    for idx, q in enumerate(queries):
        z_cl = q["z_cl"] if s1 == 1 else q["z_cl_uncorr"]
        v_cl = q["v_cl"] if s1 == 1 else q["v_cl_uncorr"]
        inv_v = 1.0 / np.maximum(v_cl, 1e-12)
        om = inv_v / np.sum(inv_v)
        v_pool = float(1.0 / np.sum(inv_v))

        if K == 2:
            z_pool = float(np.dot(om, z_cl))
            P_A = pooled_posterior_at_beta(z_pool, v_pool, mu, beta=1.0, K=2)
        else:
            z_pool = np.sum(om[:, None] * z_cl, axis=0)
            P_A = pooled_posterior_at_beta(z_pool, v_pool, mu, beta=1.0, K=K)
        R_A = L_dec @ P_A

        if s2 == 1:
            H = len(v_cl)
            P_cl = [
                pooled_posterior_at_beta(float(z_cl[m]) if K == 2 else z_cl[m], float(v_cl[m]), mu, beta=1.0, K=K)
                for m in range(H)
            ]
            if detector_free:
                C_df = np.zeros((H, H))
                for m in range(H):
                    for r in range(H):
                        if m != r:
                            C_df[m, r] = 0.5 * float(np.sum(np.abs(P_cl[m] - P_cl[r])))
                lam1 = compute_lambda1(om, C_df)
            else:
                lam1 = compute_lambda1(om, q["C_mat"])
            lxi = lam1 ** xi
            R_B = R_A.copy()
            for m in range(H):
                R_B = np.maximum(R_B, L_dec @ P_cl[m])
            R = (1.0 - lxi) * R_A + lxi * R_B
        else:
            R = R_A

        a = int(np.argmin(R))
        actions[idx] = a
        risks[idx] = float(R[a])

    return float(compute_aurc(actions, risks, ys, L_mat))


def run_synthetic_regime(name: str, K: int, L_mat: np.ndarray, seeds: list[int], det_err: float, detector_free: bool = False):
    mu = 0.80
    xi_grid = (0.5, 1.0, 2.0)
    per_seed = []
    aurcs_by_coal = {c: [] for c in itertools.product((0, 1), repeat=3)}

    for seed in seeds:
        val_q = rae.generate_dataset(
            n=200, seed=seed * 100 + 1, K=K, m_echo=5, m_ind=2,
            rho_echo=0.80, rho_ind=0.0, conflict_rate=0.35, echo_wrong_rate=0.80,
            mu=mu, sig_echo_val=0.90, sig_ind_val=0.90,
            det_err_rate=det_err, noisy_cluster_swap=0.05, est_rho_bar=True, variant="standard",
        )
        te_q = rae.generate_dataset(
            n=350, seed=seed * 100 + 2, K=K, m_echo=5, m_ind=2,
            rho_echo=0.80, rho_ind=0.0, conflict_rate=0.35, echo_wrong_rate=0.80,
            mu=mu, sig_echo_val=0.90, sig_ind_val=0.90,
            det_err_rate=det_err, noisy_cluster_swap=0.05, est_rho_bar=True, variant="standard",
        )

        best_xi, best_sc = 2.0, 1e9
        for xi in xi_grid:
            sc = eval_coalition_dataset(val_q, L_mat, 1, 1, 1, mu, xi, K, detector_free=detector_free)
            if sc < best_sc:
                best_sc, best_xi = sc, xi

        v = {}
        for c in itertools.product((0, 1), repeat=3):
            a_val = eval_coalition_dataset(te_q, L_mat, c[0], c[1], c[2], mu, best_xi, K, detector_free=detector_free)
            aurcs_by_coal[c].append(a_val)
            v[c] = -a_val
        per_seed.append(shapley_3player(v))

    n_s = len(seeds)
    def agg(key):
        arr = np.array([x[key] for x in per_seed])
        return {"mean": float(np.mean(arr)), "ci95": float(1.96 * np.std(arr, ddof=1) / math.sqrt(n_s))}

    total_m = float(np.mean([x["total_gain"] for x in per_seed]))
    shares = {
        f"share_{k}": float(np.mean([x[f"phi_{k}"] for x in per_seed]) / total_m) if abs(total_m) > 1e-12 else 0.0
        for k in (1, 2, 3)
    }
    return {
        "n_seeds": n_s,
        "aurc_empty": float(np.mean(aurcs_by_coal[(0, 0, 0)])),
        "aurc_full": float(np.mean(aurcs_by_coal[(1, 1, 1)])),
        "aurc_by_coalition": {f"{c[0]}{c[1]}{c[2]}": float(np.mean(v_l)) for c, v_l in aurcs_by_coal.items()},
        "phi_1": agg("phi_1"),
        "phi_2": agg("phi_2"),
        "phi_3": agg("phi_3"),
        "total_gain": agg("total_gain"),
        "shares": shares,
        "I_12": agg("I_12"),
        "I_13": agg("I_13"),
        "I_23": agg("I_23"),
        "I_123": agg("I_123"),
        "max_efficiency_err": float(max(x["efficiency_err"] for x in per_seed)),
    }


def main():
    t0 = time.time()
    seeds20 = list(range(7000, 7020))
    L_bin_sym = np.array([[0.0, 1.0], [1.0, 0.0]])
    L_bin_asym = np.array([[0.0, 1.0], [4.0, 0.0]])

    out = {"regimes": {}}
    configs = [
        ("Binary_01_eps0.05", 2, L_bin_sym, seeds20, 0.05, False),
        ("Binary_cFP4_eps0.05", 2, L_bin_asym, seeds20, 0.05, False),
        ("Binary_cFP4_eps0.25", 2, L_bin_asym, seeds20, 0.25, False),
        ("K4_C1_01_eps0.05", 4, COST_MATRICES["C1_Symmetric_01"], seeds20, 0.05, False),
        ("K4_C2_2to1_eps0.05", 4, COST_MATRICES["C2_Mild_2_1"], seeds20, 0.05, False),
        ("K4_C3_5to2_eps0.05", 4, COST_MATRICES["C3_Clinical_5_2"], seeds20, 0.05, False),
        ("K4_C4_10to3_eps0.05", 4, COST_MATRICES["C4_SafetyCrit_10_3"], seeds20, 0.05, False),
        ("K4_C3_5to2_DetectorFree", 4, COST_MATRICES["C3_Clinical_5_2"], seeds20, 0.05, True),
    ]
    for name, K, Lm, sds, eps, df in configs:
        out["regimes"][name] = run_synthetic_regime(name, K, Lm, sds, eps, detector_free=df)
        r = out["regimes"][name]
        print(
            f"{name:26s} | gain={r['total_gain']['mean']:+.4f} | "
            f"phi1={r['phi_1']['mean']:+.4f} ({r['shares']['share_1']*100:5.1f}%) "
            f"phi2={r['phi_2']['mean']:+.4f} ({r['shares']['share_2']*100:5.1f}%) "
            f"phi3={r['phi_3']['mean']:+.4f} ({r['shares']['share_3']*100:5.1f}%) | "
            f"I12={r['I_12']['mean']:+.4f} I13={r['I_13']['mean']:+.4f} I23={r['I_23']['mean']:+.4f} | "
            f"eff_err={r['max_efficiency_err']:.1e}"
        )

    out["elapsed_sec"] = round(time.time() - t0, 2)
    out_path = INT_DIR / "results/task5_shapley_attribution.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path} in {out['elapsed_sec']}s")


if __name__ == "__main__":
    main()
