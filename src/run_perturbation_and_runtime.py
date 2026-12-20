#!/usr/bin/env python3
"""Reproduces ESM Table S7 (2,000-trial Monte Carlo variance-perturbation bound verification)
and the Section 4.1 / ESM KKT active-set solver runtime benchmark (100 warm-up + 2,000 timed queries).
Saves canonical output to results/perturbation_and_runtime.json.
"""

from __future__ import annotations

import json
import math
import platform
from pathlib import Path
import sys
import time
import numpy as np
import scipy
import sklearn

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import fusion_core as fc  # noqa: E402

OUT_DIR = REPO_ROOT / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def run_perturbation_verification(n_trials: int = 2000, m: int = 6, rho_bar: float = 0.60, seed: int = 202612) -> dict:
    """Verify the variance-perturbation inflation factor gamma_sigma^2 = (1 - eps_sigma)^(-2)."""
    rng = np.random.default_rng(seed)
    R_bar = (1.0 - rho_bar) * np.eye(m) + rho_bar * np.ones((m, m))
    rows = []
    for eps in (0.05, 0.10, 0.15, 0.20):
        gamma_sq = 1.0 / ((1.0 - eps) ** 2)
        uninflated_viol = 0
        inflated_viol = 0
        max_ratio = 0.0
        for _ in range(n_trials):
            sigma_true = rng.uniform(0.5, 1.5, size=m)
            delta = rng.uniform(-eps, eps, size=m)
            sigma_hat = sigma_true * (1.0 + delta)
            _, v_hat, w = fc.pool_cluster(np.zeros(m), sigma_hat, rho_bar, use_dep_correction=True)
            cov_true = np.outer(sigma_true, sigma_true) * R_bar
            v_true = float(w @ cov_true @ w)
            ratio = v_true / max(v_hat, 1e-15)
            if ratio > max_ratio:
                max_ratio = ratio
            if v_true > v_hat + 1e-12:
                uninflated_viol += 1
            if v_true > gamma_sq * v_hat + 1e-12:
                inflated_viol += 1
        # Clopper-Pearson 95% upper bound for 0/n_trials is 1 - 0.025^(1/n)
        cp_upper = 1.0 - (0.025 ** (1.0 / n_trials)) if inflated_viol == 0 else float("nan")
        rows.append({
            "eps_sigma": eps,
            "gamma_sigma_sq": round(gamma_sq, 6),
            "n_trials": n_trials,
            "uninflated_violations": uninflated_viol,
            "uninflated_violation_rate": uninflated_viol / n_trials,
            "inflated_violations": inflated_viol,
            "inflated_violation_rate": inflated_viol / n_trials,
            "inflated_cp95_upper": cp_upper,
            "max_observed_ratio": max_ratio,
        })
    return {"m": m, "rho_bar": rho_bar, "seed": seed, "n_trials": n_trials, "rows": rows}


def run_runtime_benchmark(n_warmup: int = 100, n_timed: int = 2000, seed: int = 202612) -> dict:
    """Benchmark Stage-1 KKT active-set solver wall-clock time across cluster sizes n in {5, 10, 20, 50}."""
    rng = np.random.default_rng(seed)
    timings = {}
    for n in (5, 10, 20, 50):
        z_batch = rng.normal(0.0, 1.0, size=(n_warmup + n_timed, n))
        sig_batch = rng.uniform(0.5, 1.5, size=(n_warmup + n_timed, n))
        rho_bar = 0.60
        for i in range(n_warmup):
            fc.pool_cluster(z_batch[i], sig_batch[i], rho_bar, use_dep_correction=True)
        t0 = time.perf_counter()
        for i in range(n_warmup, n_warmup + n_timed):
            fc.pool_cluster(z_batch[i], sig_batch[i], rho_bar, use_dep_correction=True)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        timings[str(n)] = {
            "n": n,
            "n_warmup": n_warmup,
            "n_timed": n_timed,
            "total_ms": elapsed_ms,
            "ms_per_query": elapsed_ms / n_timed,
        }
    return {
        "environment": {
            "os": f"{platform.system()}-{platform.release()}-{platform.machine()}",
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "scikit_learn": sklearn.__version__,
        },
        "timings": timings,
    }


def main():
    out = {
        "perturbation_s7": run_perturbation_verification(),
        "runtime_kkt": run_runtime_benchmark(),
    }
    out_path = OUT_DIR / "perturbation_and_runtime.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print("Perturbation S7:")
    for r in out["perturbation_s7"]["rows"]:
        print(
            f"  eps={r['eps_sigma']:.2f}: gamma^2={r['gamma_sigma_sq']:.4f}, "
            f"uninfl={r['uninflated_violation_rate']*100:.2f}%, "
            f"infl={r['inflated_violation_rate']*100:.2f}%"
        )
    print("Runtime KKT (ms/query):")
    for n, t in out["runtime_kkt"]["timings"].items():
        print(f"  n={n}: {t['ms_per_query']:.4f} ms/query")
    print("Environment:", out["runtime_kkt"]["environment"])
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
