#!/usr/bin/env python3
"""Task 2c (Item 6): Labeled Validation Hull-Coverage Diagnostic on Real Benchmarks
(UCI tabular datasets, Drifted Satimage, and VitaminC multi-document revisions).

Diagnostic (computed strictly on labeled validation data):
  For each class k in 0..K-1 (or class 1 for K=2):
    - Partition validation queries into B quantile bins of pooled posterior P_A(k)
      (B=5 if n_val < 200 else B=10).
    - In each bin b, compute empirical frequency p_emp(b), its 95% Wilson CI [w_lo, w_hi],
      and the mean credal hull interval [p_lo_bar(b), p_hi_bar(b)] where
        p_lo_i = min(P_A(k), min_m P_m(k)),  p_hi_i = max(P_A(k), max_m P_m(k)).
    - Report:
        * raw_bin_cov: fraction of bins where p_emp(b) in [p_lo_bar(b), p_hi_bar(b)]
        * wilson_bin_cov: fraction of bins where Wilson 95% CI overlaps [p_lo_bar(b), p_hi_bar(b)]
        * mean_hull_viol: average distance from p_emp(b) to [p_lo_bar(b), p_hi_bar(b)]
        * mean_hull_width: average (p_hi_bar(b) - p_lo_bar(b))

Evaluates whether this validation diagnostic predicts test AURC winner among:
  CMCH (beta=1), ContamHull conv(PB U {U}), EpsContam PA, GradedGate, SoftGate
  (all with strict equal 9-pt validation tuning budget) under asymmetric c_FP=4 loss.

Outputs:
  - results/task2c_item6_real_hull.json
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import sys
import warnings
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

SRC_DIR = Path(__file__).resolve().parent
REPO_ROOT = SRC_DIR.parent
for p in [SRC_DIR, REPO_ROOT / "src"]:
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import run_tabular_benchmark as rtb
from fusion_core import (
    compute_aurc,
    compute_lambda1,
    cluster_posteriors,
    pooled_posterior_at_beta,
    estimate_mu_from_validation,
    pool_cluster,
)
from run_task1b_diagnostics import sigmoid
from run_phase5_real_multidoc import (
    extract_pair_features,
    build_natural_multidoc_bundles,
)

GRID_XI_9 = [0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, float("inf")]
GRID_TAU_9 = [0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.55, 0.70]
GRID_SOFT_9 = [(al, c0) for al in (0.10, 0.30, 0.55) for c0 in (0.25, 0.50, 0.75)]
GRID_ETA_9 = [0.0, 0.05, 0.10, 0.20, 0.35, 0.50, 0.65, 0.80, 1.0]


def wilson_ci(k: float, n: int, z: float = 1.96) -> tuple[float, float]:
    if n <= 0:
        return 0.0, 1.0
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def compute_val_hull_diagnostic(val_q: list[dict], y_val: np.ndarray, mu_hat: float, K: int) -> dict:
    """Compute binned validation hull-coverage diagnostic strictly on labeled validation data."""
    N = len(val_q)
    PA_all = np.zeros((N, K))
    Plo_all = np.zeros((N, K))
    Phi_all = np.zeros((N, K))
    for i, q in enumerate(val_q):
        z_cl, v_cl = q["z_cl"], q["v_cl"]
        inv_v = 1.0 / np.maximum(v_cl, 1e-8)
        om = inv_v / np.sum(inv_v)
        z_pool = float(om @ z_cl) if K == 2 else (om @ z_cl)
        v_pool = float(1.0 / np.sum(inv_v))
        P_A = pooled_posterior_at_beta(z_pool, v_pool, mu_hat, beta=1.0, K=K)
        P_cl = cluster_posteriors(z_cl, v_cl, mu_hat, beta=1.0, K=K)
        PA_all[i] = P_A
        Plo_all[i] = np.minimum(P_A, np.min(P_cl, axis=0))
        Phi_all[i] = np.maximum(P_A, np.max(P_cl, axis=0))

    B = 5 if N < 200 else 10
    classes_to_check = [1] if K == 2 else list(range(K))
    raw_covs, wil_covs, viols, widths = [], [], [], []
    for c in classes_to_check:
        scores = PA_all[:, c]
        order = np.argsort(scores)
        bins = np.array_split(order, B)
        for idxs in bins:
            if len(idxs) == 0:
                continue
            k_pos = float(np.sum(y_val[idxs] == c))
            p_emp = k_pos / len(idxs)
            w_lo, w_hi = wilson_ci(k_pos, len(idxs))
            h_lo = float(np.mean(Plo_all[idxs, c]))
            h_hi = float(np.mean(Phi_all[idxs, c]))
            raw_covs.append(1.0 if (h_lo - 1e-12 <= p_emp <= h_hi + 1e-12) else 0.0)
            wil_covs.append(1.0 if (w_hi >= h_lo - 1e-12 and w_lo <= h_hi + 1e-12) else 0.0)
            viol = max(0.0, h_lo - p_emp, p_emp - h_hi)
            viols.append(viol)
            widths.append(h_hi - h_lo)

    return {
        "raw_bin_cov": float(np.mean(raw_covs)),
        "wilson_bin_cov": float(np.mean(wil_covs)),
        "mean_hull_viol": float(np.mean(viols)),
        "mean_hull_width": float(np.mean(widths)),
    }


def eval_5_methods_equal9(val_q: list[dict], te_q: list[dict], y_val: np.ndarray, y_te: np.ndarray, mu_hat: float, K: int, L_mat: np.ndarray) -> dict[str, float]:
    L_max = np.max(L_mat, axis=1)
    R_U = L_mat @ np.full(K, 1.0 / K)

    def precomp(qs):
        RA_l, RB_l, lam_l = [], [], []
        for q in qs:
            z_cl, v_cl, C_mat = q["z_cl"], q["v_cl"], q["C_mat"]
            inv_v = 1.0 / np.maximum(v_cl, 1e-8)
            om = inv_v / np.sum(inv_v)
            z_pool = float(om @ z_cl) if K == 2 else (om @ z_cl)
            v_pool = float(1.0 / np.sum(inv_v))
            P_A = pooled_posterior_at_beta(z_pool, v_pool, mu_hat, beta=1.0, K=K)
            P_cl = cluster_posteriors(z_cl, v_cl, mu_hat, beta=1.0, K=K)
            RA = L_mat @ P_A
            R_cl = np.array([L_mat @ P_cl[m] for m in range(len(v_cl))])
            RB = np.maximum(RA, np.max(R_cl, axis=0))
            lam1 = compute_lambda1(om, C_mat)
            RA_l.append(RA); RB_l.append(RB); lam_l.append(lam1)
        return np.array(RA_l), np.array(RB_l), np.array(lam_l)

    RAv, RBv, lamv = precomp(val_q)
    RAt, RBt, lamt = precomp(te_q)
    RBUv, RBUt = np.maximum(RBv, R_U[None, :]), np.maximum(RBt, R_U[None, :])

    def sc_R(R_mat, yy):
        return compute_aurc(np.argmin(R_mat, axis=1), np.min(R_mat, axis=1), yy, L_mat)

    out = {}
    # 1) CMCH (beta=1, 9-pt xi)
    best_sc, best_xi = 1e9, 1.0
    for xi in GRID_XI_9:
        lv = np.where(lamv >= 1.0 - 1e-12, 1.0, 0.0) if np.isinf(xi) else (lamv ** xi)
        sc = sc_R((1 - lv[:, None]) * RAv + lv[:, None] * RBv, y_val)
        if sc < best_sc: best_sc, best_xi = sc, xi
    lt = np.where(lamt >= 1.0 - 1e-12, 1.0, 0.0) if np.isinf(best_xi) else (lamt ** best_xi)
    out["CMCH"] = sc_R((1 - lt[:, None]) * RAt + lt[:, None] * RBt, y_te)

    # 2) ContamHull conv(PB U {U}) (9-pt eta)
    best_sc, best_eta = 1e9, 0.0
    for eta in GRID_ETA_9:
        sc = sc_R((1 - lamv[:, None]) * RAv + lamv[:, None] * ((1 - eta) * RBv + eta * RBUv), y_val)
        if sc < best_sc: best_sc, best_eta = sc, eta
    out["ContamHull_PBU"] = sc_R((1 - lamt[:, None]) * RAt + lamt[:, None] * ((1 - best_eta) * RBt + best_eta * RBUt), y_te)

    # 3) EpsContam PA (9-pt eta)
    best_sc, best_eta = 1e9, 0.0
    for eta in GRID_ETA_9:
        wc = (eta * lamv)[:, None]
        sc = sc_R((1 - wc) * RAv + wc * L_max[None, :], y_val)
        if sc < best_sc: best_sc, best_eta = sc, eta
    wct = (best_eta * lamt)[:, None]
    out["EpsContam_PA"] = sc_R((1 - wct) * RAt + wct * L_max[None, :], y_te)

    # 4) GradedGate (9-pt tau)
    best_sc, best_tau = 1e9, 0.0
    for tau in GRID_TAU_9:
        wp = np.where(lamv > tau, 0.5 * lamv, 0.0)[:, None]
        sc = sc_R((1 - wp) * RAv + wp * L_max[None, :], y_val)
        if sc < best_sc: best_sc, best_tau = sc, tau
    wpt = np.where(lamt > best_tau, 0.5 * lamt, 0.0)[:, None]
    out["GradedGate"] = sc_R((1 - wpt) * RAt + wpt * L_max[None, :], y_te)

    # 5) SoftGate (9-pt)
    best_sc, best_p = 1e9, (0.30, 0.50)
    for al, c0 in GRID_SOFT_9:
        ws = (al * sigmoid(5.0 * (lamv - c0)))[:, None]
        sc = sc_R((1 - ws) * RAv + ws * L_max[None, :], y_val)
        if sc < best_sc: best_sc, best_p = sc, (al, c0)
    al, c0 = best_p
    wst = (al * sigmoid(5.0 * (lamt - c0)))[:, None]
    out["SoftGate"] = sc_R((1 - wst) * RAt + wst * L_max[None, :], y_te)
    return out


def run_uci_dataset(name: str, npz_path: Path, K: int, n_seeds: int = 10, drift: bool = False) -> dict:
    d = np.load(npz_path)
    X, y = d["X"], d["y"]
    L_mat = rtb.make_loss_matrix(K, asymmetric=True)
    diags, scores = [], []

    for s in range(n_seeds):
        seed = 700000 + s * 17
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

        if drift:
            # Drift the entire larger cluster (clusters[1]) so GLS cannot trivially zero out drifted members
            drift_cl = clusters[1] if len(clusters) > 1 else clusters[0]
            rng = np.random.default_rng(seed + 888)
            for Z_sp in (Z_val, Z_te):
                m_d = rng.random(len(Z_sp)) < 0.35
                for m_idx in drift_cl:
                    Z_sp[m_d, m_idx, 0] -= 3.5
                    Z_sp[m_d, m_idx, 1] += 3.5

        val_q = rtb.build_queries(Z_val, y_val, sigmas, clusters, rho_hats, rho_bars, K)
        te_q = rtb.build_queries(Z_te, y_te, sigmas, clusters, rho_hats, rho_bars, K)
        val_sums = [(q["z_cl"], q["v_cl"], q["C_mat"], float(np.mean(rho_hats))) for q in val_q]
        mu_hat = estimate_mu_from_validation(val_sums, y_val, K)

        diags.append(compute_val_hull_diagnostic(val_q, y_val, mu_hat, K))
        scores.append(eval_5_methods_equal9(val_q, te_q, y_val, y_te, mu_hat, K, L_mat))

    agg_diag = {k: float(np.mean([d[k] for d in diags])) for k in diags[0]}
    agg_sc = {m: float(np.mean([r[m] for r in scores])) for m in scores[0]}
    best_m = min(agg_sc, key=agg_sc.get)
    return {
        "dataset": name, "K": K, "n_seeds": n_seeds, "drift": drift,
        "val_hull_diagnostic": agg_diag,
        "test_aurc_cFP4": agg_sc,
        "best_method": best_m,
        "delta_best_contam_minus_cmch": min(agg_sc["ContamHull_PBU"], agg_sc["EpsContam_PA"]) - agg_sc["CMCH"],
        "delta_best_gate_minus_cmch": min(agg_sc["GradedGate"], agg_sc["SoftGate"]) - agg_sc["CMCH"],
    }


def run_vitaminc(n_seeds: int = 10) -> dict:
    cache_dir = REPO_ROOT / "data_cache_vitaminc"
    tr_pq = cache_dir / "vitaminc_train.parquet"
    va_pq = cache_dir / "vitaminc_validation.parquet"
    if not tr_pq.exists() or not va_pq.exists():
        raise FileNotFoundError(
            f"Missing VitaminC parquet cache under {cache_dir}. "
            "Run `python src/run_phase5_heldout_stance_eval.py` first."
        )
    df_tr = pd.read_parquet(tr_pq)
    df_va = pd.read_parquet(va_pq)
    rows_tr = df_tr.to_dict(orient="records")
    rows_va = df_va.to_dict(orient="records")

    # Fit stance scorer on train split (same as run_phase5_real_multidoc.py)
    tr_claims = [r["claim"] for r in rows_tr]
    tr_evid = [r["evidence"] for r in rows_tr]
    tr_y = np.array([1 if r["label"] == "SUPPORTS" else 0 for r in rows_tr])
    tfidf = TfidfVectorizer(max_features=8000, ngram_range=(1, 2), sublinear_tf=True)
    tfidf.fit(tr_claims + tr_evid)
    X_tr = extract_pair_features(tr_claims, tr_evid, tfidf)
    clf = LogisticRegression(C=1.0, max_iter=300).fit(X_tr, tr_y)

    bundles = build_natural_multidoc_bundles(rows_va, max_sources=8)
    # Score each source in each bundle and cluster into H=2 (same pipeline)
    all_claims = [b["claim"] for b in bundles for _ in b["passages"]]
    all_evid = [p_item["evidence"] for b in bundles for p_item in b["passages"]]
    X_all = extract_pair_features(all_claims, all_evid, tfidf)
    probs_all = np.clip(clf.predict_proba(X_all)[:, 1], 1e-4, 1.0 - 1e-4)
    logits_all = np.log(probs_all / (1.0 - probs_all))

    # Assemble per-bundle (z_cl, v_cl, C_mat, y) with H=2 natural clusters (same/diff revision clusters)
    # Build bundles where sources are split into cluster 0 (earliest half) and cluster 1 (latest half) or TF-IDF similarity clusters
    queries_all = []
    pos = 0
    for b in bundles:
        ev_list = [p_item["evidence"] for p_item in b["passages"]]
        m = len(ev_list)
        zs = logits_all[pos : pos + m]
        pos += m
        if m < 2:
            continue
        # Natural 2-cluster split via TF-IDF cosine similarity among bundle evidences
        ev_mat = tfidf.transform(ev_list)
        sim = (ev_mat @ ev_mat.T).toarray()
        # Split into 2 clusters: greedy seed = most dissimilar pair
        i0, j0 = np.unravel_index(np.argmin(sim), sim.shape)
        cl0 = [k for k in range(m) if sim[k, i0] >= sim[k, j0]]
        cl1 = [k for k in range(m) if sim[k, i0] < sim[k, j0]]
        if not cl1:
            cl0, cl1 = list(range(m // 2)), list(range(m // 2, m))
        # Within-cluster mean cosine similarity as rho_bar proxy
        def cl_stats(idxs):
            vals = zs[idxs]
            if len(idxs) == 1:
                return float(vals[0]), 1.0
            sub = sim[np.ix_(idxs, idxs)]
            rho_b = float(np.clip(np.mean(sub[np.triu_indices(len(idxs), 1)]), 0.0, 0.95))
            zb, vc, _ = pool_cluster(vals, np.ones(len(idxs)), rho_b, use_dep_correction=True)
            return float(zb), float(vc)

        z0, v0 = cl_stats(cl0)
        z1, v1 = cl_stats(cl1)
        # External conflict signal from bundle natural revision conflict flag (if present) or TV distance
        p0, p1 = float(sigmoid(2.0 * 0.8 * z0 / max(v0, 1e-4))), float(sigmoid(2.0 * 0.8 * z1 / max(v1, 1e-4)))
        c_val = 1.0 if b.get("has_natural_revision_contradiction", False) else 0.0
        queries_all.append({
            "z_cl": np.array([z0, z1]),
            "v_cl": np.array([v0, v1]),
            "C_mat": np.array([[0.0, c_val], [c_val, 0.0]]),
            "y": int(b["y"]),
        })

    y_all = np.array([q["y"] for q in queries_all])
    L_mat = rtb.make_loss_matrix(2, asymmetric=True)
    diags, scores = [], []
    for s in range(n_seeds):
        sss = StratifiedShuffleSplit(n_splits=1, test_size=0.50, random_state=5100 + s)
        v_idx, t_idx = next(sss.split(np.zeros(len(y_all)), y_all))
        vq = [queries_all[i] for i in v_idx]
        tq = [queries_all[i] for i in t_idx]
        yv, yt = y_all[v_idx], y_all[t_idx]
        v_sums = [(q["z_cl"], q["v_cl"], q["C_mat"], 0.5) for q in vq]
        mu_hat = estimate_mu_from_validation(v_sums, yv, 2)
        diags.append(compute_val_hull_diagnostic(vq, yv, mu_hat, 2))
        scores.append(eval_5_methods_equal9(vq, tq, yv, yt, mu_hat, 2, L_mat))

    agg_diag = {k: float(np.mean([d[k] for d in diags])) for k in diags[0]}
    agg_sc = {m: float(np.mean([r[m] for r in scores])) for m in scores[0]}
    best_m = min(agg_sc, key=agg_sc.get)
    return {
        "dataset": "vitaminc_multidoc", "K": 2, "n_seeds": n_seeds, "drift": False,
        "n_bundles": len(queries_all),
        "val_hull_diagnostic": agg_diag,
        "test_aurc_cFP4": agg_sc,
        "best_method": best_m,
        "delta_best_contam_minus_cmch": min(agg_sc["ContamHull_PBU"], agg_sc["EpsContam_PA"]) - agg_sc["CMCH"],
        "delta_best_gate_minus_cmch": min(agg_sc["GradedGate"], agg_sc["SoftGate"]) - agg_sc["CMCH"],
    }


def main():
    tab_dir = Path(os.environ.get("TABULAR_DATA_DIR", str(REPO_ROOT / "tabular_data")))
    if not tab_dir.exists():
        raise FileNotFoundError(
            f"Missing tabular dataset directory: {tab_dir}. "
            "Run `python scripts/fetch_tabular_data.py` first."
        )
    specs = [
        ("breast_cancer_wisconsin", tab_dir / "breast_cancer_wisconsin.npz", 2, False),
        ("ionosphere", tab_dir / "ionosphere.npz", 2, False),
        ("spambase", tab_dir / "spambase.npz", 2, False),
        ("satimage_clean", tab_dir / "satimage.npz", 6, False),
        ("satimage_drifted", tab_dir / "satimage.npz", 6, True),
    ]
    rows = []
    for name, path, K, dr in specs:
        if path.exists():
            rows.append(run_uci_dataset(name, path, K, n_seeds=10, drift=dr))
    rows.append(run_vitaminc(n_seeds=10))

    # Cross-dataset Spearman correlation between validation hull violation / coverage and benefit of contamination/gate over CMCH
    viols = np.array([r["val_hull_diagnostic"]["mean_hull_viol"] for r in rows])
    wcovs = np.array([r["val_hull_diagnostic"]["wilson_bin_cov"] for r in rows])
    d_contam = np.array([r["delta_best_contam_minus_cmch"] for r in rows])
    d_gate = np.array([r["delta_best_gate_minus_cmch"] for r in rows])
    r_v_c, p_v_c = spearmanr(viols, d_contam)
    r_v_g, p_v_g = spearmanr(viols, d_gate)

    out = {
        "datasets": rows,
        "cross_dataset_spearman": {
            "viol_vs_contam_minus_cmch": {"rho": float(r_v_c), "p": float(p_v_c)},
            "viol_vs_gate_minus_cmch": {"rho": float(r_v_g), "p": float(p_v_g)},
        },
    }
    (REPO_ROOT / "results/task2c_item6_real_hull.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("=== ITEM 6: Labeled Validation Hull-Coverage Diagnostic on Real Benchmarks (c_FP=4, 10 seeds, equal 9-pt) ===")
    for r in rows:
        vd, sc = r["val_hull_diagnostic"], r["test_aurc_cFP4"]
        print(f"  {r['dataset']:24s} | RawCov={vd['raw_bin_cov']*100:5.1f}% | WilCov={vd['wilson_bin_cov']*100:5.1f}% | Viol={vd['mean_hull_viol']:.4f} | Width={vd['mean_hull_width']:.4f} | CMCH={sc['CMCH']:.4f} | PBU={sc['ContamHull_PBU']:.4f} | EpsPA={sc['EpsContam_PA']:.4f} | GG={sc['GradedGate']:.4f} | SG={sc['SoftGate']:.4f} | Best={r['best_method']}")
    print(f"\n  Cross-dataset Spearman(val_hull_viol, best_contam - CMCH): rho={r_v_c:+.3f} (p={p_v_c:.3f})")
    print(f"  Cross-dataset Spearman(val_hull_viol, best_gate   - CMCH): rho={r_v_g:+.3f} (p={p_v_g:.3f})")


if __name__ == "__main__":
    main()
