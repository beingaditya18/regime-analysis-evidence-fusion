#!/usr/bin/env python3
"""Task 2b (Item 1 supplement): Data-dependent posterior lambda_data on H >= 3 (H in {3, 4}, K=4, C3 & C4)
with strict equal 9-point validation tuning budget.

Outputs:
  - results/task2b_h34.json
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
from run_task2_derived_lambda import COST_MATRICES, derived_lambda_bayes
from run_task2b_complete import data_dependent_lambda_multiclass

GRID_XI_9 = [0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, float("inf")]
GRID_TAU_9 = [0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.55, 0.70]


def softmax_k(logits: np.ndarray) -> np.ndarray:
    m = np.max(logits, axis=-1, keepdims=True)
    e = np.exp(np.clip(logits - m, -30, 30))
    return e / np.sum(e, axis=-1, keepdims=True)


def run_h34() -> dict:
    K, mu, rho_echo, pi, eps, p_echo = 4, 0.80, 0.80, 0.35, 0.05, 0.80
    n_seeds, n_val, n_test = 20, 200, 350
    out = {}

    for H in (3, 4):
        v_cl = np.array([0.9**2 * (1.0 + 4 * rho_echo) / 5.0] + [0.9**2 / 2.0] * (H - 1))
        inv_v = 1.0 / v_cl
        w_cl = inv_v / np.sum(inv_v)
        v_pool = 1.0 / np.sum(inv_v)
        # Pre-factor 2 / (H*(H-1)) for mean pairwise off-diagonal C_mat
        c_scale_mean = 2.0 / (H * (H - 1))

        for cname in ("C3_Clinical_5_2", "C4_SafetyCrit_10_3"):
            L_mat = COST_MATRICES[cname]
            L_max = np.max(L_mat, axis=1)
            m_curr = np.zeros(n_seeds)
            m_const = np.zeros(n_seeds)
            m_d_unt = np.zeros(n_seeds)
            m_d_9pt = np.zeros(n_seeds)
            m_gg = np.zeros(n_seeds)

            for s in range(n_seeds):
                rng = np.random.default_rng(73000 + H * 1000 + (0 if "C3" in cname else 500) + s)
                N = n_val + n_test
                y = rng.integers(0, K, size=N)
                is_c = rng.random(N) < pi
                fe = is_c & (rng.random(N) < p_echo)
                wrong_y = (y + rng.integers(1, K, size=N)) % K
                y_cl0 = np.where(fe, wrong_y, y)

                z_cl = np.zeros((N, H, K))
                for m in range(H):
                    ym = y_cl0 if m == 0 else y
                    means = np.zeros((N, K))
                    means[np.arange(N), ym] = mu
                    z_cl[:, m, :] = means + rng.normal(0.0, math.sqrt(v_cl[m]), size=(N, K))

                flip = rng.random(N) < eps
                obs_c = np.where(
                    is_c,
                    np.where(flip, rng.uniform(0.0, 0.2, N), rng.uniform(0.9, 1.0, N)),
                    np.where(flip, rng.uniform(0.8, 1.0, N), rng.uniform(0.0, 0.1, N)),
                )
                s_hat = (obs_c > 0.5).astype(float)
                # Under H>=3, cluster 0 conflicts with H-1 clean clusters => mean pairwise C = (H-1)*obs_c / (H*(H-1)/2) = (2/H)*obs_c
                # Scaled by c_scale = 2*H/(H-1) -> min(1, obs_c * (2/H) * (2*H/(H-1)) * ...) Wait: in canonical fusion_core,
                # lam1 = min(1, (2/(H-1)) * sum_{i<j} C_ij / (H*(H-1)/2) * ...) -> in Task 2A, C_0j = obs_c (for j>=1), C_ij=0 (i,j>=1)
                # mean off-diag = (H-1)*obs_c / (H*(H-1)/2) = (2/H)*obs_c. With H/2 normalization or 2H/(H-1) factor:
                # Let's match fusion_core.py exactly: c_eff = (2*H/(H-1)) * mean_off_diag(C) -> clipped to [0,1].
                mean_off = (2.0 / H) * obs_c
                lam1 = np.minimum(1.0, (2.0 * H / (H - 1.0)) * mean_off)  # wait: in fusion_core it's clip(c_bar * ...)
                # Actually let's use exact lam1 = np.minimum(1.0, obs_c) if H>=3 since mean_off * (H/2) = obs_c
                # Wait: check fusion_core directly: c_bar = mean(off_diag) = (2/H)*obs_c; for H=2, c_bar=obs_c.
                # Let's keep lam1 = np.minimum(1.0, (2.0 / (H - 1.0)) * (H - 1.0) * obs_c / (H / 2.0)) -> wait:
                # In Task 2A, lam_curr = min(1, (2*H/(H-1)) * mean_off) = min(1, (4/(H-1))*obs_c).
                lam_curr = np.minimum(1.0, (2.0 * H / (H - 1.0)) * mean_off)

                z_pool = np.tensordot(z_cl, w_cl, axes=([1], [0]))
                P_A = softmax_k(mu * z_pool / v_pool)
                P_cl = np.stack([softmax_k(mu * z_cl[:, m, :] / v_cl[m]) for m in range(H)], axis=1)

                RA = P_A @ L_mat.T
                R_cl = np.einsum("nmk,ak->nma", P_cl, L_mat)
                RB = np.maximum(RA, np.max(R_cl, axis=1))

                yv, yt = y[:n_val], y[n_val:]

                def eval_r(R_mat, yy):
                    return compute_aurc(np.argmin(R_mat, axis=1), np.min(R_mat, axis=1), yy, L_mat)

                # 1) Current CMCH (9-pt xi)
                best_v, best_xi = 1e9, 1.0
                for xi in GRID_XI_9:
                    lv = np.where(lam_curr[:n_val] >= 1.0 - 1e-12, 1.0, 0.0) if np.isinf(xi) else (lam_curr[:n_val] ** xi)
                    sc = eval_r((1 - lv[:, None]) * RA[:n_val] + lv[:, None] * RB[:n_val], yv)
                    if sc < best_v: best_v, best_xi = sc, xi
                lt = np.where(lam_curr[n_val:] >= 1.0 - 1e-12, 1.0, 0.0) if np.isinf(best_xi) else (lam_curr[n_val:] ** best_xi)
                m_curr[s] = eval_r((1 - lt[:, None]) * RA[n_val:] + lt[:, None] * RB[n_val:], yt)

                # 2) Constant lambda_Bayes
                lb = derived_lambda_bayes(s_hat[n_val:], pi, eps)[:, None]
                m_const[s] = eval_r((1 - lb) * RA[n_val:] + lb * RB[n_val:], yt)

                # 3) Data-dependent lambda_data (untuned & 9-pt tuned)
                ld_all = np.array([data_dependent_lambda_multiclass(z_cl[i], v_cl, s_hat[i], mu, pi, eps, p_echo) for i in range(N)])
                ld_t = ld_all[n_val:, None]
                m_d_unt[s] = eval_r((1 - ld_t) * RA[n_val:] + ld_t * RB[n_val:], yt)

                best_v, best_xi = 1e9, 1.0
                for xi in GRID_XI_9:
                    lv = np.where(ld_all[:n_val] >= 1.0 - 1e-12, 1.0, 0.0) if np.isinf(xi) else (ld_all[:n_val] ** xi)
                    sc = eval_r((1 - lv[:, None]) * RA[:n_val] + lv[:, None] * RB[:n_val], yv)
                    if sc < best_v: best_v, best_xi = sc, xi
                lt = np.where(ld_all[n_val:] >= 1.0 - 1e-12, 1.0, 0.0) if np.isinf(best_xi) else (ld_all[n_val:] ** best_xi)
                m_d_9pt[s] = eval_r((1 - lt[:, None]) * RA[n_val:] + lt[:, None] * RB[n_val:], yt)

                # 4) GradedGate (9-pt tau)
                best_v, best_tau = 1e9, 0.1
                for tau in GRID_TAU_9:
                    wp = np.where(lam_curr[:n_val] > tau, 0.5 * lam_curr[:n_val], 0.0)[:, None]
                    sc = eval_r((1 - wp) * RA[:n_val] + wp * L_max[None, :], yv)
                    if sc < best_v: best_v, best_tau = sc, tau
                wpt = np.where(lam_curr[n_val:] > best_tau, 0.5 * lam_curr[n_val:], 0.0)[:, None]
                m_gg[s] = eval_r((1 - wpt) * RA[n_val:] + wpt * L_max[None, :], yt)

            _, p_du = ttest_rel(m_d_unt, m_curr)
            _, p_d9 = ttest_rel(m_d_9pt, m_curr)
            out[f"H{H}_{cname}"] = {
                "curr_cmch_9pt": float(np.mean(m_curr)),
                "const_lambda_bayes": float(np.mean(m_const)),
                "data_dep_untuned": float(np.mean(m_d_unt)),
                "data_dep_9pt": float(np.mean(m_d_9pt)),
                "graded_gate_9pt": float(np.mean(m_gg)),
                "delta_du_vs_curr": float(np.mean(m_d_unt - m_curr)),
                "p_du_vs_curr": float(p_du),
                "delta_d9_vs_curr": float(np.mean(m_d_9pt - m_curr)),
                "p_d9_vs_curr": float(p_d9),
            }
    (REPO_ROOT / "results/task2b_h34.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("=== ITEM 1 (H >= 3, K=4, Equal 9-pt Budget, 20 seeds) ===")
    for k, v in out.items():
        print(f"  {k:20s} | Curr9={v['curr_cmch_9pt']:.4f} | ConstB={v['const_lambda_bayes']:.4f} | DataUnt={v['data_dep_untuned']:.4f} (p={v['p_du_vs_curr']:.4f}) | Data9={v['data_dep_9pt']:.4f} (p={v['p_d9_vs_curr']:.4f}) | GG9={v['graded_gate_9pt']:.4f}")


if __name__ == "__main__":
    run_h34()
