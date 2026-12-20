#!/usr/bin/env python3
"""Task 2d (Item A): Fix Satimage drift to drift the FULL correlated cluster (clusters[1])
so GLS cannot trivially zero out drifted models, and rerun the exact 30-seed v3 Satimage
benchmark (seeds 810000..810029, Nadeau-Bengio t-tests, Holm-adjusted p vs CMCH (beta=1)).

Outputs:
  - results/task2d_satimage_drift_v3.json
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.stats import t as t_dist
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

SRC_DIR = Path(__file__).resolve().parent
REPO_ROOT = SRC_DIR.parent
for p in [SRC_DIR, REPO_ROOT / "src"]:
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import run_tabular_benchmark as rtb
from run_v3_revision_experiments import holm_adjust, nadeau_bengio_ttest
from fusion_core import estimate_mu_from_validation


def _run_satimage_full_cluster_drift_seed(args):
    X, y, seed = args
    K = 6
    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=0.60, random_state=seed)
    tr_idx, rem_idx = next(sss1.split(X, y))
    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=0.35 / 0.60, random_state=seed + 1)
    v_rel, ct_rel = next(sss2.split(X[rem_idx], y[rem_idx]))
    val_idx, ct_idx = rem_idx[v_rel], rem_idx[ct_rel]
    sss3 = StratifiedShuffleSplit(n_splits=1, test_size=0.20 / 0.35, random_state=seed + 2)
    _, te_rel = next(sss3.split(X[ct_idx], y[ct_idx]))
    te_idx = ct_idx[te_rel]

    scaler = StandardScaler().fit(X[tr_idx])
    X_tr, X_val, X_te = scaler.transform(X[tr_idx]), scaler.transform(X[val_idx]), scaler.transform(X[te_idx])
    y_tr, y_val, y_te = y[tr_idx], y[val_idx], y[te_idx]

    models = rtb.fit_base_ensemble(X_tr, y_tr, seed)
    Z_val = np.stack([rtb.probs_to_scores(m.predict_proba(X_val), K) for m in models], axis=1)
    Z_te = np.stack([rtb.probs_to_scores(m.predict_proba(X_te), K) for m in models], axis=1)

    clusters = rtb.label_free_clusters(Z_val, H=2)
    sigmas, rho_hats, rho_bars = rtb.estimate_val_scales_and_rhobars(Z_val, y_val, clusters, K)

    # Drift the FULL larger cluster (contains the 5 LR models AND any co-clustered model like HGB)
    drift_cl = max(clusters, key=len)
    rng = np.random.default_rng(seed + 888)
    for Z_arr in (Z_val, Z_te):
        mask = rng.random(len(Z_arr)) < 0.35
        for m_idx in drift_cl:
            Z_arr[mask, m_idx, 1] += 3.5
            Z_arr[mask, m_idx, 0] -= 3.5

    val_q = rtb.build_queries(Z_val, y_val, sigmas, clusters, rho_hats, rho_bars, K)
    te_q = rtb.build_queries(Z_te, y_te, sigmas, clusters, rho_hats, rho_bars, K)
    val_sums = [(q["z_cl"], q["v_cl"], q["C_mat"], float(np.mean(rho_hats))) for q in val_q]
    mu_hat = estimate_mu_from_validation(val_sums, y_val, K)
    L_asym = rtb.make_loss_matrix(K, True)
    return rtb._eval_methods_for_loss(val_q, te_q, y_val, y_te, mu_hat, K, L_asym, seed)


def main():
    data_dir = Path(os.environ.get("TABULAR_DATA_DIR", str(REPO_ROOT / "tabular_data")))
    sat_path = data_dir / "satimage.npz"
    if not sat_path.exists():
        raise FileNotFoundError(
            f"Missing {sat_path}. Run `python scripts/fetch_tabular_data.py` first."
        )
    d = np.load(sat_path)
    X, y = d["X"], d["y"]
    n_seeds = 30
    tasks = [(X, y, 810000 + s) for s in range(n_seeds)]
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(_run_satimage_full_cluster_drift_seed, tasks))

    ref_m = "CMCH (beta=1)"
    ref_arr = np.array([r[ref_m] for r in rows])
    t_crit = float(t_dist.ppf(0.975, df=n_seeds - 1))
    raw_ps, stats = {}, {}
    for m in rows[0].keys():
        arr = np.array([r[m] for r in rows])
        p_nb = 1.0 if m == ref_m else nadeau_bengio_ttest(arr, ref_arr, n_test_over_n_train=0.5)
        raw_ps[m] = p_nb
        stats[m] = {
            "mean": float(np.mean(arr)),
            "ci95": float(t_crit * np.std(arr, ddof=1) / math.sqrt(n_seeds)),
            "nb_raw_p": float(p_nb),
        }
    holm = holm_adjust({k: v for k, v in raw_ps.items() if k != ref_m})
    for m in stats:
        stats[m]["nb_holm_p"] = 1.0 if m == ref_m else float(holm[m])

    old_v3 = json.loads((REPO_ROOT / "results/original_canonical/v3_revision_results.json").read_text())["satimage_k6_drift_asym"]
    out = {
        "n_seeds": n_seeds,
        "seed_range": "810000..810029",
        "drift_protocol": "Full larger cluster (max(clusters, key=len)) shifted +3.5 on class 1, -3.5 on class 0 on 35% of val/test episodes",
        "indicator_model": "detector-free predictive TV C_mr",
        "waveform_pin_note": {
            "dataset": "UCI Waveform-5000 v1",
            "openml_data_id": 60,
            "canonical_sha256": "625dce40429ebd237942e9313b4906c33a07b873ca8d32a49c18ae7fd649aa19",
            "n_samples": 5000,
            "n_features": 40,
            "n_classes": 3,
            "download_issue": "OpenML server returned MD5 c8ec5666219d69a08365dd6e6d685e44 vs expected 996d42ae027122265c642efb845897ef during fetch_openml(60); canonical Table 7/ESM results remain pinned to tabular_manifest.json SHA-256.",
        },
        "new_full_cluster_drift": stats,
        "old_partial_0_4_drift": old_v3,
    }
    (REPO_ROOT / "results/task2d_satimage_drift_v3.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("=== ITEM A: Satimage K=6 Drift (30 seeds, 810000..810029, Old Partial 0..4 vs New Full-Cluster Drift) ===")
    for m, nv in stats.items():
        ov = old_v3.get(m, {})
        print(f"  {m:28s} | OLD={ov.get('mean', float('nan')):.4f} (H={ov.get('nb_holm_p', float('nan')):.4f}) | NEW={nv['mean']:.4f} +/- {nv['ci95']:.4f} (raw={nv['nb_raw_p']:.4f}, H={nv['nb_holm_p']:.4f})")


if __name__ == "__main__":
    main()
