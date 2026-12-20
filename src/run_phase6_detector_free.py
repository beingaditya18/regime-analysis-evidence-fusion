#!/usr/bin/env python3
"""Phase VI (Detector-Free): K=4 multi-class asymmetric cost sweep across 4 cost structures
(C1 1:1, C2 2:1, C3 5:2, C4 10:3), 20 seeds each (same seeds 7000..7019, same 24 comparators,
same Holm family vs CMCH (beta=1)), replacing the external conflict indicator C_mr with the
detector-free predictive-TV proxy c_mr = 0.5 * ||p_m(1) - p_r(1)||_1.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import sys
import numpy as np
from scipy import stats

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import fusion_core as fc  # noqa: E402
import run_all_experiments as rae  # noqa: E402

OUT_DIR = REPO_ROOT / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def compute_obs_C(z_cl: np.ndarray, v_cl: np.ndarray, mu: float, K: int) -> np.ndarray:
    """Detector-free observable contradiction matrix: c_mr = 0.5 * ||p_m(1) - p_r(1)||_1 in [0, 1]."""
    H = len(v_cl)
    ps = [fc.pooled_posterior_at_beta(z_cl[h], float(v_cl[h]), mu, beta=1.0, K=K) for h in range(H)]
    C = np.zeros((H, H), dtype=float)
    for a in range(H):
        for b in range(a + 1, H):
            val = 0.5 * float(np.sum(np.abs(ps[a] - ps[b])))
            C[a, b] = C[b, a] = float(np.clip(val, 0.0, 1.0))
    return C


def _eval_one_seed_detector_free(args):
    """Evaluate one seed identically to rae._eval_one_seed_full, swapping C_mat for predictive-TV proxy."""
    seed, cfg = args
    orig_gen = rae.generate_dataset

    def _gen_df(*g_args, **g_kwargs):
        queries = orig_gen(*g_args, **g_kwargs)
        K_val = g_kwargs.get("K", cfg["K"])
        mu_val = g_kwargs.get("mu", cfg["mu"])
        for q in queries:
            q["C_mat"] = compute_obs_C(q["z_cl"], q["v_cl"], mu_val, K_val)
        return queries

    rae.generate_dataset = _gen_df
    try:
        return rae._eval_one_seed_full((seed, cfg))
    finally:
        rae.generate_dataset = orig_gen


def run_phase6_detector_free(n_seeds: int = 20) -> dict:
    cost_matrices = {
        "C1_Symmetric_01": [
            [0.0, 1.0, 1.0, 1.0],
            [1.0, 0.0, 1.0, 1.0],
            [1.0, 1.0, 0.0, 1.0],
            [1.0, 1.0, 1.0, 0.0],
        ],
        "C2_Mild_2_1": [
            [0.0, 2.0, 2.0, 2.0],
            [1.0, 0.0, 1.0, 1.0],
            [1.0, 1.0, 0.0, 1.0],
            [1.0, 1.0, 1.0, 0.0],
        ],
        "C3_Clinical_5_2": [
            [0.0, 5.0, 5.0, 5.0],
            [2.0, 0.0, 1.0, 1.0],
            [2.0, 1.0, 0.0, 1.0],
            [2.0, 1.0, 1.0, 0.0],
        ],
        "C4_SafetyCrit_10_3": [
            [0.0, 10.0, 10.0, 10.0],
            [3.0,  0.0,  1.0,  1.0],
            [3.0,  1.0,  0.0,  1.0],
            [3.0,  1.0,  1.0,  0.0],
        ],
    }

    key_comparators = [
        "MinConflict-BBA (Cattaneo)",
        "GradedGate",
        "DS (Cluster)",
        "Minimax (lambda=0)",
    ]

    sweep_out = {}
    with ProcessPoolExecutor(max_workers=min(4, os.cpu_count() or 2)) as pool:
        for cname, L in cost_matrices.items():
            print(f"\n=== Phase VI Detector-Free Sweep: {cname} ({n_seeds} seeds) ===", flush=True)
            cfg = {
                "K": 4,
                "loss_matrix": L,
                "mu": 0.80,
                "n_val": 200,
                "n_test": 350,
                "conflict_rate": 0.35,
                "det_err_rate": 0.05,
                "noisy_swap": 0.05,
                "est_rho_bar": True,
                "variant": "standard",
            }
            seeds_out = list(
                pool.map(_eval_one_seed_detector_free, [(7000 + s, cfg) for s in range(n_seeds)])
            )
            summ = rae.summarize_benchmark(seeds_out, n_seeds=n_seeds, ref_method="CMCH (beta=1)")

            cmch_vals = np.array([so[0]["CMCH (beta=1)"] for so in seeds_out])
            pairwise = {}
            for comp in key_comparators:
                comp_vals = np.array([so[0][comp] for so in seeds_out])
                diff = cmch_vals - comp_vals
                t_stat, p_raw = stats.ttest_rel(cmch_vals, comp_vals)
                d_cohen = float(np.mean(diff) / (np.std(diff, ddof=1) + 1e-12))
                pairwise[comp] = {
                    "delta_cmch_minus_comp": float(np.mean(diff)),
                    "ci95": float(stats.t.ppf(0.975, n_seeds - 1) * np.std(diff, ddof=1) / np.sqrt(n_seeds)),
                    "cohens_d": d_cohen,
                    "t_stat": float(t_stat),
                    "raw_p": float(p_raw),
                    "holm_p": float(summ["methods"][comp]["holm_p"]),
                }
            summ["pairwise_vs_key_comparators"] = pairwise
            sweep_out[cname] = summ

            print(
                f"  CMCH (beta=1): {summ['methods']['CMCH (beta=1)']['mean']:.4f} "
                f"+/- {summ['methods']['CMCH (beta=1)']['ci95']:.4f}"
            )
            for comp in key_comparators:
                pw = pairwise[comp]
                print(
                    f"  CMCH - {comp:26s}: delta={pw['delta_cmch_minus_comp']:+.4f}, "
                    f"d={pw['cohens_d']:+.2f}, raw_p={pw['raw_p']:.4g}, holm_p={pw['holm_p']:.4g}"
                )

    out_path = OUT_DIR / "phase6_detector_free.json"
    with open(out_path, "w") as f:
        json.dump(sweep_out, f, indent=2)
    print(f"\nSaved {out_path}")
    return sweep_out


if __name__ == "__main__":
    run_phase6_detector_free(n_seeds=20)
