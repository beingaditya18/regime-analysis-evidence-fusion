#!/usr/bin/env python3
"""Phase VI: K=4 multi-class asymmetric cost sweep across 4 realistic cost structures
(Symmetric 0-1, Mild 2:1, Clinical 5:2, Safety-Critical 10:3), 30 seeds each."""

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


def run_phase6_sweep(n_seeds: int = 30) -> dict:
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
            print(f"\n=== Phase VI Cost Sweep: {cname} ({n_seeds} seeds) ===", flush=True)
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

            # Extract per-seed arrays for CMCH vs Cattaneo paired comparison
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

            ranked = sorted(
                [(m, v["mean"], v["ci95"], v["holm_p"]) for m, v in summ["methods"].items()],
                key=lambda x: x[1],
            )
            for m, mean, ci, hp in ranked[:8]:
                print(f"  {m:28s}: {mean:.4f} +/- {ci:.4f} (holm_p vs CMCH = {hp:.4g})")
            print(
                f"  >> CMCH - Cattaneo: {summ['cmch_vs_cattaneo']['delta_cmch_minus_cattaneo']:+.4f} "
                f"(p={p_cat:.4g}, d={d_cohen:+.2f})"
            )

    with open(OUT_DIR / "phase6_asymmetric_sweep.json", "w") as f:
        json.dump(sweep_out, f, indent=2)
    print("\nSaved results/phase6_asymmetric_sweep.json")
    return sweep_out


if __name__ == "__main__":
    run_phase6_sweep(n_seeds=20)
