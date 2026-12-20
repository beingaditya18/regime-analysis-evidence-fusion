#!/usr/bin/env python3
"""Phase V: Genuine Real-World Multi-Document Benchmark on VitaminC Real Wikipedia Revisions.

ZERO synthetic mirror-copy injection.
Protocol:
1. Fetches real human-verified Wikipedia revision rows from tals/vitaminc (HuggingFace).
2. Restricts strictly to revision_type == 'real' and labels in {'SUPPORTS', 'REFUTES'}.
3. Constructs multi-document claim bundles using ONLY naturally occurring real passages
   from the same Wikipedia article (page) — capturing genuine near-duplicate revision
   provenance (high natural TF-IDF overlap) and genuine human-verified factual
   contradiction (when historical/contrastive revisions of the same page flip stance).
4. Trains a strictly page-disjoint stance scorer (TF-IDF cosine + token overlap +
   numeric mismatch + negation asymmetry -> calibrated LogisticRegression) on train pages,
   extracting per-source evidence log-odds scores z_i and uncertainty sigma_i.
5. Clusters sources non-oracularly via agglomerative TF-IDF/stance clustering, estimates
   empirical within-cluster correlation rho_hat on validation pages, and evaluates 11
   fusion operators across 20 page-disjoint splits under both Symmetric 0-1 and
   Asymmetric (c_FP = 4) costs with Nadeau-Bengio corrected paired t-tests and Holm adjustment.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import re
import sys
import urllib.request
import numpy as np
from scipy import stats
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
import fusion_core as fc  # noqa: E402

OUT_DIR = REPO_ROOT / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)
UA = "regime-analysis-evidence-fusion/1.0 (+https://github.com/beingaditya18/regime-analysis-evidence-fusion)"
NUM_RE = re.compile(r"\b\d+(?:[.,]\d+)?\b")
NEG_WORDS = {"no", "not", "never", "none", "neither", "nor", "without", "cannot", "didn't", "doesn't", "wasn't", "weren't", "isn't", "aren't"}


def fetch_vitaminc_split(split: str, n_rows: int) -> list[dict]:
    rows = []
    for offset in range(0, n_rows, 100):
        length = min(100, n_rows - offset)
        url = (
            "https://datasets-server.huggingface.co/rows"
            f"?dataset=tals/vitaminc&config=default&split={split}&offset={offset}&length={length}"
        )
        req = urllib.request.Request(url, headers={"User-Agent": UA})
        with urllib.request.urlopen(req, timeout=20) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            rows.extend([r["row"] for r in data.get("rows", [])])
    return rows


def extract_pair_features(claims: list[str], evidences: list[str], tfidf: TfidfVectorizer) -> np.ndarray:
    c_mat = tfidf.transform(claims)
    e_mat = tfidf.transform(evidences)
    cos = np.asarray(c_mat.multiply(e_mat).sum(axis=1)).ravel()

    feats = []
    for c, e, cs in zip(claims, evidences, cos):
        c_toks = set(re.findall(r"[a-z0-9]+", c.lower()))
        e_toks = set(re.findall(r"[a-z0-9]+", e.lower()))
        jacc = len(c_toks & e_toks) / max(1, len(c_toks | e_toks))
        cov = len(c_toks & e_toks) / max(1, len(c_toks))
        c_nums = set(NUM_RE.findall(c))
        e_nums = set(NUM_RE.findall(e))
        num_match = len(c_nums & e_nums) / max(1, len(c_nums)) if c_nums else 0.5
        num_mismatch = float(bool(c_nums) and bool(e_nums) and not (c_nums & e_nums))
        c_neg = float(bool(c_toks & NEG_WORDS))
        e_neg = float(bool(e_toks & NEG_WORDS))
        neg_xor = float(c_neg != e_neg)
        len_ratio = min(5.0, len(e_toks) / max(1.0, len(c_toks)))
        feats.append([cs, jacc, cov, num_match, num_mismatch, c_neg, e_neg, neg_xor, len_ratio])
    return np.asarray(feats, dtype=float)


def build_natural_multidoc_bundles(rows: list[dict], max_sources: int = 8) -> list[dict]:
    """Group real human-verified VitaminC rows into natural multi-document bundles.

    Each target claim (with ground-truth binary label SUPPORTS=1, REFUTES=0) is paired
    with ALL naturally occurring real evidence passages from the same Wikipedia article
    (same page), prioritizing its own contrastive revision group (case_id) plus
    distinct real revisions/passages on the same page (up to max_sources).
    ZERO synthetic copies are injected.
    """
    real_rows = [r for r in rows if r.get("revision_type") == "real" and r.get("label") in ("SUPPORTS", "REFUTES")]
    by_page: dict[str, list[dict]] = {}
    by_case: dict[str, list[dict]] = {}
    for r in real_rows:
        by_page.setdefault(r["page"], []).append(r)
        by_case.setdefault(r["case_id"], []).append(r)

    bundles = []
    seen_target = set()
    for r in real_rows:
        uid = r["unique_id"]
        if uid in seen_target:
            continue
        page = r["page"]
        case_rows = by_case.get(r["case_id"], [])
        page_rows = by_page.get(page, [])

        # Gather distinct real passages (by revision_id + text) from same case then same page
        passages = []
        seen_ev = set()
        for src in [r] + case_rows + page_rows:
            ev_text = src["evidence"].strip()
            key = (src.get("wiki_revision_id", ""), ev_text[:120])
            if key in seen_ev:
                continue
            seen_ev.add(key)
            passages.append({
                "evidence": ev_text,
                "rev_id": str(src.get("wiki_revision_id", "")),
                "true_label_for_src": 1 if src["label"] == "SUPPORTS" else 0,
                "same_case": src["case_id"] == r["case_id"],
            })
            if len(passages) >= max_sources:
                break

        if len(passages) >= 3:
            seen_target.add(uid)
            # Natural human-verified contradiction indicator: case has both SUPPORTS and REFUTES
            case_labels = {x["label"] for x in case_rows}
            bundles.append({
                "unique_id": uid,
                "page": page,
                "case_id": r["case_id"],
                "claim": r["claim"].strip(),
                "y": 1 if r["label"] == "SUPPORTS" else 0,
                "has_natural_revision_contradiction": len(case_labels) >= 2,
                "passages": passages,
            })
    return bundles


def aurc_metric(actions: np.ndarray, risks: np.ndarray, y: np.ndarray, L: np.ndarray) -> float:
    order = np.argsort(risks, kind="mergesort")
    losses = L[y[order], actions[order]]
    n = len(losses)
    cum = np.cumsum(losses) / np.arange(1, n + 1)
    return float(np.mean(cum))


def nadeau_bengio_ttest(diff: np.ndarray, n_train: int, n_test: int) -> tuple[float, float]:
    n_splits = len(diff)
    mean_d = float(np.mean(diff))
    var_d = float(np.var(diff, ddof=1))
    corr_var = (1.0 / n_splits + n_test / max(1, n_train)) * var_d
    se = math.sqrt(max(corr_var, 1e-18))
    t_stat = mean_d / se
    p_val = float(2.0 * stats.t.sf(abs(t_stat), df=n_splits - 1))
    return t_stat, p_val


def run_phase5_benchmark():
    print("Fetching real VitaminC train (1500 rows) and validation (1500 rows)...", flush=True)
    train_rows = fetch_vitaminc_split("train", 1500)
    val_rows = fetch_vitaminc_split("validation", 1500)
    print(f"Fetched train={len(train_rows)}, validation={len(val_rows)}", flush=True)

    # Fit strictly on train split (real SUPPORTS/REFUTES only)
    tr_real = [r for r in train_rows if r.get("revision_type") == "real" and r.get("label") in ("SUPPORTS", "REFUTES")]
    tr_pages = {r["page"] for r in tr_real}
    # Ensure strict page disjointness for evaluation split
    eval_rows = [r for r in val_rows if r["page"] not in tr_pages]

    tfidf = TfidfVectorizer(max_features=8000, ngram_range=(1, 2), sublinear_tf=True)
    tfidf.fit([r["claim"] for r in tr_real] + [r["evidence"] for r in tr_real])

    X_tr = extract_pair_features([r["claim"] for r in tr_real], [r["evidence"] for r in tr_real], tfidf)
    y_tr = np.array([1 if r["label"] == "SUPPORTS" else 0 for r in tr_real])
    stance_clf = LogisticRegression(C=1.0, max_iter=1000)
    stance_clf.fit(X_tr, y_tr)
    tr_acc = float(stance_clf.score(X_tr, y_tr))

    bundles = build_natural_multidoc_bundles(eval_rows, max_sources=8)
    print(f"Constructed {len(bundles)} page-disjoint natural multi-doc bundles (train acc={tr_acc:.3f})", flush=True)

    # Precompute natural TF-IDF overlap, stance scores, non-oracle clustering, and natural conflict diagnostics
    natural_cos_means = []
    natural_conflict_rate = float(np.mean([b["has_natural_revision_contradiction"] for b in bundles]))
    processed = []

    for b in bundles:
        n_src = len(b["passages"])
        claims_rep = [b["claim"]] * n_src
        evs = [p["evidence"] for p in b["passages"]]
        X_b = extract_pair_features(claims_rep, evs, tfidf)
        probs = np.clip(stance_clf.predict_proba(X_b)[:, 1], 0.02, 0.98)
        z = np.log(probs / (1.0 - probs))  # log-odds evidence score
        # Entropy-calibrated reliability sigma_i in [0.45, 1.50]
        ent = -(probs * np.log(probs) + (1.0 - probs) * np.log(1.0 - probs)) / math.log(2.0)
        sigmas = 0.45 + 1.05 * ent

        # Natural pairwise TF-IDF cosine between real passages
        ev_mat = tfidf.transform(evs)
        sim_mat = (ev_mat @ ev_mat.T).toarray()
        np.fill_diagonal(sim_mat, 1.0)
        sim_mat = np.clip(sim_mat, 0.0, 1.0)
        tri = sim_mat[np.triu_indices(n_src, k=1)]
        natural_cos_means.append(float(np.mean(tri)))

        # Non-oracle clustering: combine lexical similarity and stance agreement
        # Distance = 0.5*(1 - sim) + 0.5*|p_i - p_j|
        p_diff = np.abs(probs[:, None] - probs[None, :])
        dist_mat = 0.5 * (1.0 - sim_mat) + 0.5 * p_diff
        np.fill_diagonal(dist_mat, 0.0)
        dist_mat = np.maximum(0.0, 0.5 * (dist_mat + dist_mat.T))
        Z_link = linkage(squareform(dist_mat, checks=False), method="average")
        cl_ids = fcluster(Z_link, t=0.42, criterion="distance")

        clusters = {}
        for idx_s, cid in enumerate(cl_ids):
            clusters.setdefault(int(cid), []).append(idx_s)
        cluster_list = list(clusters.values())
        H = len(cluster_list)

        # Within-cluster equicorrelation bound from natural lexical overlap
        z_cl = []
        v_cl = []
        rho_hats = []
        for idxs in cluster_list:
            m = len(idxs)
            sig_m = sigmas[idxs]
            if m == 1:
                rho_bar = 0.0
                z_m = float(z[idxs[0]])
                v_m = float(sig_m[0] ** 2)
            else:
                sub_sim = sim_mat[np.ix_(idxs, idxs)]
                rho_hat = float(np.mean(sub_sim[np.triu_indices(m, k=1)]))
                rho_bar = min(0.95, max(0.0, rho_hat))
                w_m, v_m = fc.solve_equicorr_minvar_qp(sig_m, rho_bar)
                z_m = float(np.dot(w_m, z[idxs]))
            z_cl.append(z_m)
            v_cl.append(max(1e-4, v_m))
            rho_hats.append(rho_bar)

        z_cl = np.array(z_cl, dtype=float)
        v_cl = np.array(v_cl, dtype=float)
        # Detector-free inter-cluster disagreement matrix via TV distance between cluster posteriors
        p_cl = 1.0 / (1.0 + np.exp(-np.clip(z_cl, -12, 12)))
        C_mat = np.abs(p_cl[:, None] - p_cl[None, :])
        np.fill_diagonal(C_mat, 0.0)

        processed.append({
            "page": b["page"],
            "y": b["y"],
            "z_raw": z,
            "sig_raw": sigmas,
            "z_cl": z_cl,
            "v_cl": v_cl,
            "C_mat": C_mat,
            "H": H,
            "rho_mean": float(np.mean(rho_hats)),
            "has_natural_contradiction": b["has_natural_revision_contradiction"],
        })

    # Page-disjoint 20 random 50/50 val/test splits
    unique_pages = sorted({p["page"] for p in processed})
    print(
        f"Natural stats: pages={len(unique_pages)}, bundles={len(processed)}, "
        f"mean_natural_tfidf_cos={np.mean(natural_cos_means):.3f}, "
        f"natural_contradiction_rate={natural_conflict_rate:.3f}, "
        f"mean_H={np.mean([p['H'] for p in processed]):.2f}",
        flush=True,
    )

    modes = {
        "symmetric_01": np.array([[0.0, 1.0], [1.0, 0.0]]),
        "asymmetric_cFP4": np.array([[0.0, 4.0], [1.0, 0.0]]),
    }

    def eval_method_on_set(items, L, method_name, hyper=None):
        actions = np.zeros(len(items), dtype=int)
        risks = np.zeros(len(items), dtype=float)
        y_arr = np.array([it["y"] for it in items], dtype=int)
        for i, it in enumerate(items):
            z_raw, sig_raw = it["z_raw"], it["sig_raw"]
            z_cl, v_cl, C_mat = it["z_cl"], it["v_cl"], it["C_mat"]
            lam_cl = 1.0 / v_cl
            w_cl = lam_cl / np.sum(lam_cl)
            z_pool = float(np.sum(lam_cl * z_cl) / np.sum(lam_cl))
            v_pool = float(1.0 / np.sum(lam_cl))
            p_pool = float(1.0 / (1.0 + math.exp(-max(-12.0, min(12.0, z_pool)))))
            p_vec_pool = np.array([1.0 - p_pool, p_pool])

            if method_name == "Naive (mean)":
                z_n = float(np.mean(z_raw))
                p_n = 1.0 / (1.0 + math.exp(-max(-12.0, min(12.0, z_n))))
                pv = np.array([1.0 - p_n, p_n])
                er = L.T @ pv
                actions[i] = int(np.argmin(er))
                risks[i] = float(np.min(er))
            elif method_name == "Naive (sum z/sigma^2)":
                z_n = float(np.sum(z_raw / (sig_raw ** 2)))
                p_n = 1.0 / (1.0 + math.exp(-max(-12.0, min(12.0, z_n))))
                pv = np.array([1.0 - p_n, p_n])
                er = L.T @ pv
                actions[i] = int(np.argmin(er))
                risks[i] = float(np.min(er))
            elif method_name == "Minimax (lambda=0)":
                er = L.T @ p_vec_pool
                actions[i] = int(np.argmin(er))
                risks[i] = float(np.min(er))
            elif method_name in ("CMCH (beta=1)", "CMCH (B={0.85,1.15})"):
                xi = hyper
                betas = [1.0] if method_name == "CMCH (beta=1)" else [0.85, 1.15]
                lam1 = float(min(1.0, 4.0 * sum(w_cl[a] * w_cl[b] * C_mat[a, b] for a in range(len(w_cl)) for b in range(a + 1, len(w_cl)))))
                lam_xi = lam1 ** xi
                # Agreement set P_A
                pA_list = [np.array([1.0 - 1.0 / (1.0 + math.exp(-max(-12, min(12, bt * z_pool)))),
                                     1.0 / (1.0 + math.exp(-max(-12, min(12, bt * z_pool))))]) for bt in betas]
                # Disagreement set P_B = P_A U {P_m}
                pB_list = list(pA_list)
                for zm in z_cl:
                    pm = 1.0 / (1.0 + math.exp(-max(-12, min(12, zm))))
                    pB_list.append(np.array([1.0 - pm, pm]))
                r_actions = []
                for a in range(2):
                    rA = max(float(np.dot(p, L[:, a])) for p in pA_list)
                    rB = max(float(np.dot(p, L[:, a])) for p in pB_list)
                    r_actions.append((1.0 - lam_xi) * rA + lam_xi * rB)
                actions[i] = int(np.argmin(r_actions))
                risks[i] = float(np.min(r_actions))
            elif method_name == "GradedGate":
                tau_g = hyper
                lam1 = float(min(1.0, 4.0 * sum(w_cl[a] * w_cl[b] * C_mat[a, b] for a in range(len(w_cl)) for b in range(a + 1, len(w_cl)))))
                er = L.T @ p_vec_pool
                actions[i] = int(np.argmin(er))
                r0 = float(np.min(er))
                r_max = float(np.max(L))
                risks[i] = (0.5 * r_max + 0.5 * r0 + 0.25 * lam1) if lam1 >= tau_g else r0
            elif method_name == "AbstainConflict":
                tau_g = hyper
                max_c = float(np.max(C_mat)) if len(z_cl) > 1 else 0.0
                er = L.T @ p_vec_pool
                actions[i] = int(np.argmin(er))
                r0 = float(np.min(er))
                r_max = float(np.max(L))
                risks[i] = (0.5 * r_max + 0.5 * r0) if max_c >= tau_g else r0
            elif method_name in ("DS (Cluster)", "SL (Cluster)", "Cautious (Cluster)"):
                disc_c = hyper
                # Convert cluster scores to binary BBAs (m({0}), m({1}), m({0,1}))
                bbas = []
                for zm, vm in zip(z_cl, v_cl):
                    pm = 1.0 / (1.0 + math.exp(-max(-12, min(12, zm))))
                    d = 1.0 / (1.0 + disc_c * vm)
                    bbas.append((d * (1.0 - pm), d * pm, 1.0 - d))
                if method_name == "DS (Cluster)":
                    m0, m1, m01 = bbas[0]
                    for b0, b1, b01 in bbas[1:]:
                        k = m0 * b1 + m1 * b0
                        denom = max(1e-9, 1.0 - k)
                        nm0 = (m0 * b0 + m0 * b01 + m01 * b0) / denom
                        nm1 = (m1 * b1 + m1 * b01 + m01 * b1) / denom
                        nm01 = (m01 * b01) / denom
                        m0, m1, m01 = nm0, nm1, nm01
                elif method_name == "SL (Cluster)":
                    # Cumulative fusion of subjective opinions
                    b0, b1, u = bbas[0]
                    for x0, x1, xu in bbas[1:]:
                        denom = u + xu - u * xu
                        if denom < 1e-9:
                            b0, b1, u = 0.5 * (b0 + x0), 0.5 * (b1 + x1), 0.0
                        else:
                            b0 = (b0 * xu + x0 * u) / denom
                            b1 = (b1 * xu + x1 * u) / denom
                            u = (u * xu) / denom
                    m0, m1, m01 = b0, b1, u
                else:
                    # Cautious combination (min canonical weights)
                    # Equivalent closed-form on binary frame via simple support discounting
                    w0 = min(1.0 - b0 for b0, _, _ in bbas)
                    w1 = min(1.0 - b1 for _, b1, _ in bbas)
                    denom = max(1e-9, 1.0 - (1.0 - w0) * (1.0 - w1))
                    m0 = ((1.0 - w0) * w1) / denom
                    m1 = (w0 * (1.0 - w1)) / denom
                    m01 = (w0 * w1) / denom
                pbet = np.array([m0 + 0.5 * m01, m1 + 0.5 * m01])
                er = L.T @ pbet
                actions[i] = int(np.argmin(er))
                risks[i] = float(np.min(er))
        return aurc_metric(actions, risks, y_arr, L)

    final_out = {
        "dataset": "tals/vitaminc (real Wikipedia revisions, zero synthetic copy injection)",
        "n_pages_disjoint": len(unique_pages),
        "n_bundles": len(processed),
        "train_stance_acc": tr_acc,
        "mean_natural_tfidf_cos": float(np.mean(natural_cos_means)),
        "natural_contradiction_rate": natural_conflict_rate,
        "mean_clusters_H": float(np.mean([p["H"] for p in processed])),
        "n_splits": 20,
        "modes": {},
    }

    rng = np.random.default_rng(20261219)
    splits = []
    for _ in range(20):
        perm = rng.permutation(len(unique_pages))
        half = len(unique_pages) // 2
        val_p = set(unique_pages[i] for i in perm[:half])
        val_items = [p for p in processed if p["page"] in val_p]
        te_items = [p for p in processed if p["page"] not in val_p]
        splits.append((val_items, te_items))

    method_grids = {
        "Naive (mean)": [None],
        "Naive (sum z/sigma^2)": [None],
        "Minimax (lambda=0)": [None],
        "CMCH (beta=1)": [0.5, 1.0, 2.0, 4.0, 8.0],
        "CMCH (B={0.85,1.15})": [0.5, 1.0, 2.0, 4.0, 8.0],
        "GradedGate": [0.05, 0.15, 0.30, 0.50, 0.70],
        "AbstainConflict": [0.05, 0.15, 0.30, 0.50, 0.70],
        "DS (Cluster)": [0.5, 1.0, 2.0],
        "SL (Cluster)": [0.5, 1.0, 2.0],
        "Cautious (Cluster)": [0.5, 1.0, 2.0],
    }

    for mode_name, L in modes.items():
        print(f"\n=== Phase V Real VitaminC Revisions ({mode_name}) ===", flush=True)
        scores = {m: [] for m in list(method_grids.keys()) + ["LogReg (ClusterFeat)"]}
        for val_items, te_items in splits:
            for m, grid in method_grids.items():
                best_h = min(grid, key=lambda h: eval_method_on_set(val_items, L, m, h))
                scores[m].append(eval_method_on_set(te_items, L, m, best_h))

            # Supervised LogReg on cluster features
            def cl_feats(items):
                F = []
                for it in items:
                    lam = 1.0 / it["v_cl"]
                    w = lam / np.sum(lam)
                    zp = float(np.sum(lam * it["z_cl"]) / np.sum(lam))
                    vp = float(1.0 / np.sum(lam))
                    lam1 = float(min(1.0, 4.0 * sum(w[a] * w[b] * it["C_mat"][a, b] for a in range(len(w)) for b in range(a + 1, len(w)))))
                    F.append([zp, abs(zp), vp, lam1, float(it["H"]), it["rho_mean"]])
                return np.asarray(F, dtype=float)

            clf_meta = LogisticRegression(C=1.0, max_iter=500)
            clf_meta.fit(cl_feats(val_items), np.array([it["y"] for it in val_items]))
            p_te = clf_meta.predict_proba(cl_feats(te_items))
            er_te = p_te @ L
            acts = np.argmin(er_te, axis=1)
            rsk = np.min(er_te, axis=1)
            scores["LogReg (ClusterFeat)"].append(aurc_metric(acts, rsk, np.array([it["y"] for it in te_items]), L))

        # Summarize with Nadeau-Bengio paired tests vs CMCH (beta=1)
        ref = np.array(scores["CMCH (beta=1)"])
        n_val_avg = int(np.mean([len(v) for v, _ in splits]))
        n_te_avg = int(np.mean([len(t) for _, t in splits]))
        mode_res = {}
        raw_ps = {}
        for m, arr in scores.items():
            a = np.array(arr)
            mean = float(np.mean(a))
            sd = float(np.std(a, ddof=1))
            ci95 = float(stats.t.ppf(0.975, len(a) - 1) * sd / math.sqrt(len(a)))
            if m == "CMCH (beta=1)":
                p_nb = 1.0
                d_nb = 0.0
            else:
                diff = a - ref
                d_nb = float(np.mean(diff))
                _, p_nb = nadeau_bengio_ttest(diff, n_val_avg, n_te_avg)
            raw_ps[m] = p_nb
            mode_res[m] = {"mean": mean, "sd": sd, "ci95": ci95, "delta_vs_cmch": d_nb, "nb_raw_p": p_nb}

        others = [m for m in mode_res if m != "CMCH (beta=1)"]
        order = sorted(others, key=lambda m: mode_res[m]["nb_raw_p"])
        M = len(order)
        rmax = 0.0
        for rank, m in enumerate(order):
            rmax = max(rmax, min(1.0, mode_res[m]["nb_raw_p"] * (M - rank)))
            mode_res[m]["nb_holm_p"] = rmax
        mode_res["CMCH (beta=1)"]["nb_holm_p"] = 1.0
        final_out["modes"][mode_name] = mode_res

        for m, v in sorted(mode_res.items(), key=lambda kv: kv[1]["mean"]):
            print(f"  {m:26s}: {v['mean']:.4f} +/- {v['ci95']:.4f} (NB Holm p vs CMCH = {v['nb_holm_p']:.4g})")

    with open(OUT_DIR / "phase5_real_vitaminc_revisions.json", "w") as f:
        json.dump(final_out, f, indent=2)
    print("\nSaved results/phase5_real_vitaminc_revisions.json")


if __name__ == "__main__":
    run_phase5_benchmark()
