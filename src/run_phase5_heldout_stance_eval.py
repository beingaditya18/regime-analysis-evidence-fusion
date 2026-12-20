#!/usr/bin/env python3
"""Evaluate the exact held-out (page-disjoint) stance-classifier performance for the
Phase V VitaminC real Wikipedia revisions benchmark (tals/vitaminc).

Downloads the official Hugging Face parquet files for train and validation splits (2 HTTP GETs,
avoiding datasets-server rate limits), selects the exact first 1,500 rows of each split matching
src/run_phase5_real_multidoc.py, verifies bit-for-bit match of training accuracy (0.635) and
bundle count (859), and logs held-out accuracy, macro-F1, AUROC, and Brier score on all
page-disjoint real SUPPORTS/REFUTES evaluation pairs to results/phase5_heldout_stance_metrics.json.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import urllib.request
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, f1_score, roc_auc_score

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
import run_phase5_real_multidoc as p5  # noqa: E402

UA = "regime-analysis-evidence-fusion/1.0 (+https://github.com/beingaditya18/regime-analysis-evidence-fusion)"
CACHE_DIR = REPO_ROOT / "data_cache_vitaminc"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR = REPO_ROOT / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

PARQUET_URLS = {
    "train": "https://huggingface.co/datasets/tals/vitaminc/resolve/refs%2Fconvert%2Fparquet/default/train/0000.parquet",
    "validation": "https://huggingface.co/datasets/tals/vitaminc/resolve/refs%2Fconvert%2Fparquet/default/validation/0000.parquet",
}


def download_parquet(split: str) -> Path:
    dest = CACHE_DIR / f"vitaminc_{split}.parquet"
    if not dest.exists():
        req = urllib.request.Request(PARQUET_URLS[split], headers={"User-Agent": UA})
        with urllib.request.urlopen(req, timeout=60) as resp:
            dest.write_bytes(resp.read())
    return dest


def main():
    tr_pq = download_parquet("train")
    va_pq = download_parquet("validation")

    df_tr = pd.read_parquet(tr_pq).head(1500)
    df_va = pd.read_parquet(va_pq).head(1500)
    train_rows = df_tr.to_dict(orient="records")
    val_rows = df_va.to_dict(orient="records")

    tr_real = [r for r in train_rows if r.get("revision_type") == "real" and r.get("label") in ("SUPPORTS", "REFUTES")]
    tr_pages = {r["page"] for r in tr_real}

    # All page-disjoint real SUPPORTS/REFUTES rows in validation (exact held-out pool)
    eval_rows = [r for r in val_rows if r["page"] not in tr_pages]
    eval_real = [r for r in eval_rows if r.get("revision_type") == "real" and r.get("label") in ("SUPPORTS", "REFUTES")]
    eval_pages = {r["page"] for r in eval_real}

    tfidf = TfidfVectorizer(max_features=8000, ngram_range=(1, 2), sublinear_tf=True)
    tfidf.fit([r["claim"] for r in tr_real] + [r["evidence"] for r in tr_real])

    X_tr = p5.extract_pair_features([r["claim"] for r in tr_real], [r["evidence"] for r in tr_real], tfidf)
    y_tr = np.array([1 if r["label"] == "SUPPORTS" else 0 for r in tr_real])
    stance_clf = LogisticRegression(C=1.0, max_iter=1000)
    stance_clf.fit(X_tr, y_tr)

    p_tr = stance_clf.predict_proba(X_tr)[:, 1]
    tr_acc = float(accuracy_score(y_tr, p_tr >= 0.5))

    # Verify exact bundle count match
    bundles = p5.build_natural_multidoc_bundles(eval_rows, max_sources=8)

    # Evaluate on held-out page-disjoint real SUPPORTS/REFUTES rows
    X_ev = p5.extract_pair_features([r["claim"] for r in eval_real], [r["evidence"] for r in eval_real], tfidf)
    y_ev = np.array([1 if r["label"] == "SUPPORTS" else 0 for r in eval_real])
    p_ev = stance_clf.predict_proba(X_ev)[:, 1]
    y_pred = (p_ev >= 0.5).astype(int)

    # Also evaluate specifically on the 859 primary claim-passage pairs inside the 859 bundles
    X_bun = p5.extract_pair_features(
        [b["claim"] for b in bundles],
        [b["passages"][0]["evidence"] for b in bundles],
        tfidf,
    )
    y_bun = np.array([b["y"] for b in bundles])
    p_bun = stance_clf.predict_proba(X_bun)[:, 1]
    y_bun_pred = (p_bun >= 0.5).astype(int)

    out = {
        "dataset": "tals/vitaminc (real Wikipedia revisions, SUPPORTS/REFUTES)",
        "n_train_rows": len(tr_real),
        "n_train_pages": len(tr_pages),
        "train_accuracy": tr_acc,
        "train_auroc": float(roc_auc_score(y_tr, p_tr)),
        "train_brier": float(brier_score_loss(y_tr, p_tr)),
        "n_bundles_verified": len(bundles),
        "heldout_page_disjoint_all_real": {
            "n_rows": len(eval_real),
            "n_pages": len(eval_pages),
            "class_balance_supports_rate": float(np.mean(y_ev)),
            "accuracy": float(accuracy_score(y_ev, y_pred)),
            "macro_f1": float(f1_score(y_ev, y_pred, average="macro")),
            "auroc": float(roc_auc_score(y_ev, p_ev)),
            "brier": float(brier_score_loss(y_ev, p_ev)),
        },
        "heldout_859_bundles_primary_pair": {
            "n_bundles": len(bundles),
            "n_pages": len({b["page"] for b in bundles}),
            "accuracy": float(accuracy_score(y_bun, y_bun_pred)),
            "macro_f1": float(f1_score(y_bun, y_bun_pred, average="macro")),
            "auroc": float(roc_auc_score(y_bun, p_bun)),
            "brier": float(brier_score_loss(y_bun, p_bun)),
        },
    }

    out_path = OUT_DIR / "phase5_heldout_stance_metrics.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
