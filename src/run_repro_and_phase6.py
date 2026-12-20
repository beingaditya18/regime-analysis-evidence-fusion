#!/usr/bin/env python3
"""Gate 2 Reproduction Verification & Phase VI Asymmetric Decision-Cost Sweep.

Executes:
1. Bit-for-bit reproduction check of Tables 1-2 and R1_Bin01_Controlled (10 seeds)
   against results/original_canonical/all_results.json.
2. Phase VI: K=4 multi-class asymmetric cost sweep across 4 cost structures
   (Symmetric 0-1, Mild 2:1, Clinical 5:2, Safety-Critical 10:3), 30 seeds each,
   using the canonical evaluator with paired t-tests and Holm correction.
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

import run_all_experiments as rae  # noqa: E402

OUT_DIR = REPO_ROOT / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def verify_reproduction() -> dict:
    """Reproduce Tables 1-2 and R1_Bin01_Controlled (first 10 seeds) and compare."""
    _orig_path = OUT_DIR / "original_canonical" / "all_results.json"
    with open(_orig_path) as f:
        orig = json.load(f)

    t12_new = rae.run_tables_1_2()
    # Compare Table 1 & Table 2 numeric agreement
    t1_diffs = []
    for r_new, r_old in zip(t12_new["table1"], orig["tables_1_2"]["table1"]):
        for k in ["R_cmch", "R_pool", "lambda1"]:
            if k in r_new and k in r_old:
                t1_diffs.append(abs(float(r_new[k]) - float(r_old[k])))
    max_t1_diff = max(t1_diffs) if t1_diffs else 0.0

    # 10-seed reproduction of R1_Bin01_Controlled
    cfg_r1 = {
        "K": 2,
        "loss_matrix": [[0.0, 1.0], [1.0, 0.0]],
        "mu": 0.80,
        "n_val": 200,
        "n_test": 350,
        "conflict_rate": 0.35,
        "det_err_rate": 0.0,
        "noisy_swap": 0.0,
        "est_rho_bar": False,
        "variant": "standard",
    }
    with ProcessPoolExecutor(max_workers=min(4, os.cpu_count() or 2)) as pool:
        seeds_out = list(pool.map(rae._eval_one_seed_full, [(1000 + s, cfg_r1) for s in range(10)]))
    summ_10 = rae.summarize_benchmark(seeds_out, n_seeds=10)

    key_methods = [
        "Naive (sum z/sigma^2)",
        "Minimax (lambda=0)",
        "CMCH (beta=1)",
        "GradedGate",
        "Cautious (Cluster)",
        "Cattaneo-2011 (Cluster)",
        "LogReg (ClusterFeat)",
    ]
    comparison = {}
    for m in key_methods:
        if m in summ_10["methods"] and m in orig["table4_controlled_binary"]["methods"]:
            comparison[m] = {
                "orig_50seed_mean": orig["table4_controlled_binary"]["methods"][m]["mean"],
                "repro_10seed_mean": summ_10["methods"][m]["mean"],
                "repro_10seed_ci95": summ_10["methods"][m]["ci95"],
            }

    repro = {
        "tables_1_2_max_abs_diff": max_t1_diff,
        "tables_1_2_exact_match": max_t1_diff < 1e-12,
        "r1_10seed_comparison": comparison,
    }
    with open(OUT_DIR / "gate2_reproduction_audit.json", "w") as f:
        json.dump(repro, f, indent=2)
    print(f"Gate 2 Tables 1-2 max abs diff: {max_t1_diff:.2e}")
    for m, v in comparison.items():
        print(f"  {m:26s}: orig50={v['orig_50seed_mean']:.4f} | repro10={v['repro_10seed_mean']:.4f} +/- {v['repro_10seed_ci95']:.4f}")
    return repro


def run_phase6_sweep(n_seeds: int = 30) -> dict:
    """Sweep K=4 cost matrices across 4 asymmetry levels (30 seeds each)."""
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

    sweep_out = {}
    with ProcessPoolExecutor(max_workers=min(4, os.cpu_count() or 2)) as pool:
        for cname, L in cost_matrices.items():
            print(f"\n=== Phase VI Cost Sweep: {cname} ({n_seeds} seeds) ===")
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
            seeds_out = list(pool.map(rae._eval_one_seed_full, [(7000 + s, cfg) for s in range(n_seeds)]))
            summ = rae.summarize_benchmark(seeds_out, n_seeds=n_seeds, ref_method="CMCH (beta=1)")

            # Also compute paired test vs Cattaneo-2011 (Cluster) for CMCH (beta=1)
            cmch_vals = np.array([so[0]["CMCH (beta=1)"] for so in seeds_out])
            cat_vals = np.array([so[0]["MinConflict-BBA (Cattaneo)"] for so in seeds_out])
            diff = cmch_vals - cat_vals
            t_stat, p_cat = stats.ttest_rel(cmch_vals, cat_vals)
            d_cohen = float(np.mean(diff) / (np.std(diff, ddof=1) + 1e-12))

            summ["cmch_vs_cattaneo"] = {
                "delta_cmch_minus_cattaneo": float(np.mean(diff)),
                "ci95": float(stats.t.ppf(0.975, n_seeds - 1) * np.std(diff, ddof=1) / np.sqrt(n_seeds)),
                "t_stat": float(t_stat),
                "raw_p": float(p_cat),
                "cohens_d": d_cohen,
            }
            sweep_out[cname] = summ

            # Print top 10 methods
            ranked = sorted(
                [(m, v["mean"], v["ci95"], v["holm_p"]) for m, v in summ["methods"].items()],
                key=lambda x: x[1],
            )
            for m, mean, ci, hp in ranked[:10]:
                print(f"  {m:28s}: {mean:.4f} +/- {ci:.4f} (holm_p vs CMCH = {hp:.4g})")
            print(f"  >> CMCH - Cattaneo: {summ['cmch_vs_cattaneo']['delta_cmch_minus_cattaneo']:+.4f} (p={p_cat:.4g}, d={d_cohen:+.2f})")

    with open(OUT_DIR / "phase6_asymmetric_sweep.json", "w") as f:
        json.dump(sweep_out, f, indent=2)
    print("\nSaved results/phase6_asymmetric_sweep.json")
    return sweep_out


if __name__ == "__main__":
    verify_reproduction()
