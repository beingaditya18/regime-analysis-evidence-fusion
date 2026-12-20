#!/usr/bin/env python3
"""Task 1c: Null-Predictor Inference, Prospective Out-of-Sample Zero-Crossing Test,
Partial Spearman, Box-Inclusion Lemma Verification, and D_conf(w_g) Sign-Change Curve.

Outputs:
  - results/task1c_diagnostics.json
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import numpy as np
from scipy.stats import spearmanr, binomtest
from sklearn.metrics import roc_auc_score

SRC_DIR = Path(__file__).resolve().parent
REPO_ROOT = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from run_task1b_diagnostics import (
    cluster_variances,
    sigmoid,
    compute_population_aurc_curves,
    eval_pop_aurc,
    solve_pop_aurc_eps_star,
    exact_interval_expectations_single_tau,
    _vectorized_aurc_binary,
)


def mcnemar_and_bootstrap_diff(pred_a: np.ndarray, pred_b: np.ndarray, y_true: np.ndarray,
                               n_boot: int = 10_000, seed: int = 202612) -> dict:
    """Exact binomial McNemar p-value and paired bootstrap 95% CI for acc(pred_a) - acc(pred_b)."""
    ok_a = (pred_a == y_true).astype(int)
    ok_b = (pred_b == y_true).astype(int)
    n10 = int(np.sum((ok_a == 1) & (ok_b == 0)))
    n01 = int(np.sum((ok_a == 0) & (ok_b == 1)))
    mcnemar_p = float(binomtest(min(n10, n01), n10 + n01, 0.5).pvalue) if (n10 + n01) > 0 else 1.0

    rng = np.random.default_rng(seed)
    n = len(y_true)
    diff_vec = ok_a - ok_b
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_diffs = np.mean(diff_vec[idx], axis=1)
    ci_lo, ci_hi = float(np.percentile(boot_diffs, 2.5)), float(np.percentile(boot_diffs, 97.5))
    return {
        "acc_a": float(np.mean(ok_a)),
        "acc_b": float(np.mean(ok_b)),
        "diff": float(np.mean(diff_vec)),
        "n10_a_only": n10,
        "n01_b_only": n01,
        "mcnemar_p": mcnemar_p,
        "boot_ci95_lo": ci_lo,
        "boot_ci95_hi": ci_hi,
    }


def partial_spearman(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> dict:
    """Partial Spearman rank correlation between x and y controlling for z."""
    from scipy.stats import rankdata, t as t_dist
    rx = rankdata(x)
    ry = rankdata(y)
    rz = rankdata(z)
    # Residualize rx and ry on rz linearly
    def resid(v, c):
        b = np.cov(v, c, ddof=1)[0, 1] / np.var(c, ddof=1)
        return v - b * (c - np.mean(c))
    ex = resid(rx, rz)
    ey = resid(ry, rz)
    r = float(np.corrcoef(ex, ey)[0, 1])
    df = len(x) - 3
    t_stat = r * math.sqrt(df / max(1e-15, 1.0 - r * r))
    p_val = float(2.0 * (1.0 - t_dist.cdf(abs(t_stat), df=df)))
    return {"partial_r": r, "p_val": p_val, "df": df}


def run_prospective_test() -> list[dict]:
    """Item 1c.2: Held-out settings (pi in {0.15, 0.50}, cFP in {2.0, 3.0}, rho=0.80).
    Step A: Compute eps*_pop BEFORE simulating.
    Step B: Simulate fine eps grid (0.00..0.15, step 0.01, 50 seeds/point, fixed xi=1.0, tau_g=0.25)
            and compute observed zero-crossing with 2000-rep seed-level bootstrap 95% CI.
    """
    rho = 0.80
    cv = cluster_variances(rho)
    v_e, v_i, v_pool = cv["v_e"], cv["v_i"], cv["v_pool"]
    w_e, w_i, c_sc = cv["w_e"], cv["w_i"], cv["c_scale"]
    mu = 0.80
    eps_grid = np.round(np.arange(0.00, 0.155, 0.01), 2)
    n_seeds, n_test = 50, 1200

    # STEP A: Pre-register / compute all 4 eps*_pop predictions BEFORE any simulation
    pre_preds = {}
    for c_fp in (2.0, 3.0):
        curves_g = compute_population_aurc_curves(c_fp, rho, gamma=c_sc, w_g=0.5 * c_sc)
        for pi in (0.15, 0.50):
            pre_preds[(c_fp, pi)] = solve_pop_aurc_eps_star(curves_g, pi)

    # STEP B: Simulate fine eps grid for all 4 held-out settings
    results = []
    setting_idx = 0
    for c_fp in (2.0, 3.0):
        L_max0, L_max1 = 1.0, float(c_fp)
        for pi in (0.15, 0.50):
            pred_eps = pre_preds[(c_fp, pi)]
            # Matrix of deltas: shape (n_seeds, len(eps_grid))
            delta_mat = np.zeros((n_seeds, len(eps_grid)))
            for j, eps in enumerate(eps_grid):
                for s in range(n_seeds):
                    rng = np.random.default_rng(950000 + setting_idx * 10000 + j * 100 + s)
                    y = rng.integers(0, 2, size=n_test)
                    sgn = np.where(y == 1, 1.0, -1.0)
                    is_c = rng.random(n_test) < pi
                    echo_wrong = is_c & (rng.random(n_test) < 0.80)
                    z_e = np.where(echo_wrong, -mu * sgn, mu * sgn) + rng.normal(0.0, math.sqrt(v_e), size=n_test)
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

            def zero_crossing(mean_curve: np.ndarray) -> float:
                if mean_curve[0] >= 0.0:
                    return 0.0
                for k in range(len(mean_curve) - 1):
                    if mean_curve[k] < 0.0 and mean_curve[k + 1] >= 0.0:
                        t = -mean_curve[k] / (mean_curve[k + 1] - mean_curve[k])
                        return float(eps_grid[k] + t * (eps_grid[k + 1] - eps_grid[k]))
                return float(eps_grid[-1])

            mean_curve = np.mean(delta_mat, axis=0)
            obs_cross = zero_crossing(mean_curve)

            # Seed-level bootstrap 95% CI for zero-crossing
            rng_b = np.random.default_rng(77700 + setting_idx)
            boot_cross = np.zeros(2000)
            for b in range(2000):
                b_idx = rng_b.integers(0, n_seeds, size=n_seeds)
                boot_cross[b] = zero_crossing(np.mean(delta_mat[b_idx], axis=0))
            ci_lo, ci_hi = float(np.percentile(boot_cross, 2.5)), float(np.percentile(boot_cross, 97.5))

            results.append({
                "c_fp": c_fp, "pi": pi, "rho_echo": rho,
                "predicted_eps_star_pop": pred_eps,
                "observed_zero_crossing": obs_cross,
                "obs_ci95_lo": ci_lo, "obs_ci95_hi": ci_hi,
                "pred_in_ci95": bool(ci_lo <= pred_eps <= ci_hi),
                "abs_err": abs(pred_eps - obs_cross),
            })
            setting_idx += 1
    return results


def verify_box_inclusion_lemma() -> list[dict]:
    """Item 1c.4: Numerical verification of Lemma (B1 U B0 subset {r_CMCH <= tau}) over 100k samples per regime."""
    rng = np.random.default_rng(4242)
    mu = 0.80
    rows = []
    for c_fp, tau in [(1.0, 0.25), (1.0, 0.35), (4.0, 0.25), (4.0, 0.35)]:
        for rho in (0.50, 0.80):
            cv = cluster_variances(rho)
            v_e, v_i, v_pool = cv["v_e"], cv["v_i"], cv["v_pool"]
            w_e, w_i, gamma = cv["w_e"], cv["w_i"], cv["c_scale"]

            z_e_star = (v_e / (2.0 * mu)) * math.log((c_fp - tau) / tau)
            z_i_star = (v_i / (2.0 * mu)) * math.log((c_fp - tau) / tau)
            z_e_dag = (v_e / (2.0 * mu)) * math.log((1.0 - tau) / tau)
            z_i_dag = (v_i / (2.0 * mu)) * math.log((1.0 - tau) / tau)

            # Sample 50k points inside B1 and 50k points inside B0
            ze_b1 = z_e_star + rng.exponential(1.0, size=50_000)
            zi_b1 = z_i_star + rng.exponential(1.0, size=50_000)
            ze_b0 = -z_e_dag - rng.exponential(1.0, size=50_000)
            zi_b0 = -z_i_dag - rng.exponential(1.0, size=50_000)

            def eval_box(ze, zi, expected_a):
                zp = w_e * ze + w_i * zi
                pA = sigmoid(2 * mu * zp / v_pool)
                pe = sigmoid(2 * mu * ze / v_e)
                pi_v = sigmoid(2 * mu * zi / v_i)
                RA0, RA1 = pA, c_fp * (1.0 - pA)
                RB0 = np.maximum(RA0, np.maximum(pe, pi_v))
                RB1 = np.maximum(RA1, c_fp * np.maximum(1.0 - pe, 1.0 - pi_v))
                RC0 = (1.0 - gamma) * RA0 + gamma * RB0
                RC1 = (1.0 - gamma) * RA1 + gamma * RB1
                rC = np.minimum(RC0, RC1)
                aC = (RC1 < RC0).astype(int)
                n_viol_r = int(np.sum(rC > tau + 1e-12))
                n_viol_a = int(np.sum(aC != expected_a))
                return float(np.max(rC)), n_viol_r, n_viol_a

            max_r1, vr1, va1 = eval_box(ze_b1, zi_b1, 1)
            max_r0, vr0, va0 = eval_box(ze_b0, zi_b0, 0)
            assert vr1 == 0 and va1 == 0 and vr0 == 0 and va0 == 0
            rows.append({
                "c_fp": c_fp, "rho_echo": rho, "tau": tau,
                "max_r_in_B1": max_r1, "max_r_in_B0": max_r0,
                "violations_100k": vr1 + va1 + vr0 + va0,
            })
    return rows


def sweep_d_conf_vs_wg() -> dict:
    """Item 1c.5: Sweep D_conf(w_g) across w_g in [0.10, 1.00] and find exact sign-change w_g*."""
    wg_grid = [0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.00]
    curves = {}
    for label, c_fp, rho, tau in [
        ("Sym_c1_rho080_tau025", 1.0, 0.80, 0.25),
        ("Sym_c1_rho080_tau035", 1.0, 0.80, 0.35),
        ("Asym_c4_rho080_tau035", 4.0, 0.80, 0.35),
        ("Asym_c4_rho080_tau050", 4.0, 0.80, 0.50),
    ]:
        cv = cluster_variances(rho)
        pts = []
        for wg in wg_grid:
            ex = exact_interval_expectations_single_tau(c_fp, rho, tau, gamma=cv["c_scale"], w_g=wg)
            pts.append({"w_g": wg, "D_conf": ex["D_conf"], "S_clean": ex["S_clean"]})
        # Find sign change(s) where D_conf crosses 0
        crossings = []
        for k in range(len(pts) - 1):
            d1, d2 = pts[k]["D_conf"], pts[k + 1]["D_conf"]
            if (d1 <= 0.0 < d2) or (d1 >= 0.0 > d2):
                t = -d1 / (d2 - d1)
                crossings.append(float(pts[k]["w_g"] + t * (pts[k + 1]["w_g"] - pts[k]["w_g"])))
        curves[label] = {"c_fp": c_fp, "rho_echo": rho, "tau": tau, "points": pts, "sign_change_wg": crossings}
    return curves


def main():
    t1b = json.loads((REPO_ROOT / "results/task1b_diagnostics.json").read_text())
    all_res_path = REPO_ROOT / "results/original_canonical/all_results.json"
    if not all_res_path.exists():
        all_res_path = REPO_ROOT / "results/original_canonical/all_results.json"
    orig_cells = json.loads(all_res_path.read_text())["regime_map_64"]["cells"]
    fixed_cells = t1b["item3_fixed_param_64cell_cells"]
    pop_eps_stars = t1b["item2_pop_aurc_eps_stars"]

    # Recompute pop_delta_aurc for exact partial Spearman (Item 1c.3)
    pop_curves = {}
    for c_fp in (1.0, 4.0):
        for rho in (0.50, 0.80):
            cv = cluster_variances(rho)
            c_sc = cv["c_scale"]
            pop_curves[f"cFP={c_fp:.0f}_rho={rho:.2f}"] = compute_population_aurc_curves(c_fp, rho, gamma=c_sc, w_g=0.5 * c_sc)

    # ------------------------------------------------------------------
    # ITEMS 1c.1 & 1c.3: Null Predictors (eps alone, eps*cFP), McNemar/Bootstrap, Partial Spearman
    # ------------------------------------------------------------------
    eval_maps = {}
    for mlabel, cells in [("original_tuned", orig_cells), ("fixed_params", fixed_cells)]:
        eps_arr = np.array([c.get("eps", c.get("det_err_rate")) for c in cells])
        cfp_arr = np.array([c["c_fp"] for c in cells])
        obs_d = np.array([c["delta_gate_minus_cmch"] for c in cells])
        y_pos = (obs_d > 0.0).astype(int)
        y_holm = ((obs_d > 0.0) & (np.array([c["holm_p"] for c in cells]) < 0.05)).astype(int)

        es_arr, pa_delta = [], []
        for c in cells:
            eps = c.get("eps", c.get("det_err_rate"))
            pi = c.get("pi", c.get("conflict_rate"))
            pk = f"cFP={c['c_fp']:.0f}_rho={c['rho_echo']:.2f}"
            es_arr.append(pop_eps_stars[pk][f"{pi:.2f}"]["eps_star_pop_graded"])
            pa_delta.append(eval_pop_aurc(pop_curves[pk], pi, eps, "Gate") - eval_pop_aurc(pop_curves[pk], pi, eps, "CMCH"))
        es_arr = np.array(es_arr)
        pa_delta = np.array(pa_delta)

        margin = eps_arr - es_arr
        pred_pop = (eps_arr > es_arr).astype(int)
        pred_null_eps = (eps_arr >= 0.05).astype(int)
        # Best threshold for eps*cFP: eps*cFP >= 0.05 (equivalent to eps >= 0.05 for cFP=1 and eps >= 0.0125 for cFP=4)
        score_eps_cfp = eps_arr * cfp_arr
        pred_null_ec = (score_eps_cfp >= 0.05).astype(int)

        eval_maps[mlabel] = {
            "auc_pos_eps_alone": float(roc_auc_score(y_pos, eps_arr)),
            "auc_holm_eps_alone": float(roc_auc_score(y_holm, eps_arr)),
            "auc_pos_eps_x_cfp": float(roc_auc_score(y_pos, score_eps_cfp)),
            "auc_holm_eps_x_cfp": float(roc_auc_score(y_holm, score_eps_cfp)),
            "auc_pos_pop_margin": float(roc_auc_score(y_pos, margin)),
            "auc_holm_pop_margin": float(roc_auc_score(y_holm, margin)),
            "sign_acc_pop": float(np.mean(pred_pop == y_pos)),
            "sign_acc_null_eps": float(np.mean(pred_null_eps == y_pos)),
            "sign_acc_null_eps_x_cfp": float(np.mean(pred_null_ec == y_pos)),
            "pop_vs_null_eps": mcnemar_and_bootstrap_diff(pred_pop, pred_null_eps, y_pos),
            "pop_vs_null_eps_x_cfp": mcnemar_and_bootstrap_diff(pred_pop, pred_null_ec, y_pos),
            "spearman_margin_vs_delta": {
                "r": float(spearmanr(margin, obs_d).statistic),
                "p": float(spearmanr(margin, obs_d).pvalue),
            },
            "partial_spearman_margin_given_eps": partial_spearman(margin, obs_d, eps_arr),
            "partial_spearman_pop_delta_given_eps": partial_spearman(pa_delta, obs_d, eps_arr),
        }

    prospective = run_prospective_test()
    lemma_check = verify_box_inclusion_lemma()
    dconf_wg = sweep_d_conf_vs_wg()

    out = {
        "item1c_1_and_3_null_and_partial": eval_maps,
        "item1c_2_prospective_test": prospective,
        "item1c_4_box_lemma_verification": lemma_check,
        "item1c_5_dconf_vs_wg": dconf_wg,
    }
    (REPO_ROOT / "results/task1c_diagnostics.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("=== 1c.1 & 1c.3: Null Predictors, McNemar/Bootstrap, Partial Spearman ===")
    for k, v in eval_maps.items():
        print(f"  [{k}]")
        print(f"    Sign Acc: pop={v['sign_acc_pop']*100:.1f}%, null(eps>=0.05)={v['sign_acc_null_eps']*100:.1f}%, null(eps*cFP>=0.05)={v['sign_acc_null_eps_x_cfp']*100:.1f}%")
        d1 = v["pop_vs_null_eps"]
        print(f"    pop - null(eps): {d1['diff']*100:+.1f} pp (95% CI [{d1['boot_ci95_lo']*100:+.1f}, {d1['boot_ci95_hi']*100:+.1f}] pp, McNemar p={d1['mcnemar_p']:.4f}, n10={d1['n10_a_only']}, n01={d1['n01_b_only']})")
        print(f"    ROC-AUC(pos) : eps={v['auc_pos_eps_alone']:.3f}, eps*cFP={v['auc_pos_eps_x_cfp']:.3f}, (eps-eps*)={v['auc_pos_pop_margin']:.3f}")
        print(f"    ROC-AUC(Holm): eps={v['auc_holm_eps_alone']:.3f}, eps*cFP={v['auc_holm_eps_x_cfp']:.3f}, (eps-eps*)={v['auc_holm_pop_margin']:.3f}")
        print(f"    Spearman(eps-eps*, Delta): r={v['spearman_margin_vs_delta']['r']:.4f} (p={v['spearman_margin_vs_delta']['p']:.2e})")
        print(f"    Partial Spearman((eps-eps*), Delta | eps): r={v['partial_spearman_margin_given_eps']['partial_r']:.4f} (p={v['partial_spearman_margin_given_eps']['p_val']:.2e})")
        print(f"    Partial Spearman(Delta_pop, Delta | eps) : r={v['partial_spearman_pop_delta_given_eps']['partial_r']:.4f} (p={v['partial_spearman_pop_delta_given_eps']['p_val']:.2e})")

    print("\n=== 1c.2: Prospective Out-of-Sample Zero-Crossing Test (rho=0.80, step=0.01, 50 seeds) ===")
    for r in prospective:
        print(f"  cFP={r['c_fp']:.0f} pi={r['pi']:.2f} | pred eps*={r['predicted_eps_star_pop']:.4f} | obs={r['observed_zero_crossing']:.4f} (95% CI [{r['obs_ci95_lo']:.4f}, {r['obs_ci95_hi']:.4f}]) | in_CI={r['pred_in_ci95']} | |err|={r['abs_err']:.4f}")

    print("\n=== 1c.4: Box Inclusion Lemma Verification (100k samples/regime) ===")
    print(f"  All {len(lemma_check)} regimes verified with 0 violations (max r_CMCH <= tau everywhere).")

    print("\n=== 1c.5: D_conf(w_g) Sign-Change Curve ===")
    for lbl, d in dconf_wg.items():
        pts_s = ", ".join(f"{p['w_g']:.1f}:{p['D_conf']:+.4f}" for p in d["points"][::2])
        print(f"  {lbl:22s} | crossings={d['sign_change_wg']} | {pts_s}")


if __name__ == "__main__":
    main()
