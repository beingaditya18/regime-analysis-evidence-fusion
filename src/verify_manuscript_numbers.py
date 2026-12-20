#!/usr/bin/env python3
"""Comprehensive automated audit of canonical results/*.json, publication figures,
and (optionally) external manuscript / Electronic Supplementary Material (ESM)
.docx files for the Information Sciences (Elsevier) submission & Zenodo archive.

Usage (from repository root):
    python3 src/verify_manuscript_numbers.py --check-archive
    python3 src/verify_manuscript_numbers.py \
        --manuscript path/to/Manuscript.docx \
        --esm path/to/ESM.docx \
        --results-dir results \
        --report verification_report.md \
        --check-task2d --check-theory --check-rev6 --check-rev7

When --manuscript / --esm are omitted and no .docx files exist in the repository,
runs comprehensive archive verification across all results/*.json files,
figures/ (vector PDF + 600 dpi TIFF + PNG), and figures_alt_text.md.
Fails loudly (exit 1) on any check failure.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import re
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent


def resolve_default_docx(*filenames: str) -> Path:
    for filename in filenames:
        candidates = [
            REPO_ROOT / "manuscript" / filename,
            REPO_ROOT / filename,
            Path.cwd() / "manuscript" / filename,
            Path.cwd() / filename,
        ]
        for c in candidates:
            if c.exists():
                return c
    raise FileNotFoundError(
        f"Could not locate any of {filenames}. Pass --manuscript / --esm explicitly."
    )


def load_jsons(results_dir: Path) -> dict:
    def find(rel_a: str, rel_b: str | None = None) -> Path:
        cands = [results_dir / rel_a, REPO_ROOT / "results" / rel_a, REPO_ROOT / rel_a]
        if rel_b:
            cands.extend([results_dir / rel_b, REPO_ROOT / "results" / rel_b, REPO_ROOT / rel_b])
        for c in cands:
            if c.exists():
                return c
        raise FileNotFoundError(f"Missing JSON: {rel_a} (searched under {results_dir} and {REPO_ROOT})")

    return {
        "all": json.loads(find("original_canonical/all_results.json", "all_results.json").read_text()),
        "tab": json.loads(find("original_canonical/tabular_results.json", "tabular_results.json").read_text()),
        "v3": json.loads(find("original_canonical/v3_revision_results.json", "v3_revision_results.json").read_text()),
        "p5": json.loads(find("phase5_real_vitaminc_revisions.json").read_text()),
        "p6": json.loads(find("phase6_asymmetric_sweep.json").read_text()),
        "p6_df": json.loads(find("phase6_detector_free.json").read_text()),
        "pert_rt": json.loads(find("perturbation_and_runtime.json").read_text()),
        "gate2": json.loads(find("gate2_reproduction_audit.json").read_text()),
        "p5_ho": json.loads(find("phase5_heldout_stance_metrics.json").read_text()),
        "b1": json.loads(find("phaseB1_prefactor_2H_Hminus1.json").read_text()),
        "b2": json.loads(find("phaseB2_soft_gate_64cell.json").read_text()),
        "b3": json.loads(find("phaseB3_binary_hedging_theory.json").read_text()),
        "b5": json.loads(find("phaseB5_native_mass_eknn.json").read_text()),
    }


def accepted_text(elem) -> str:
    """Return accepted-revision text for a paragraph or cell XML element (ignoring <w:del>)."""
    from docx.oxml.ns import qn
    parts = []
    for node in elem.iter():
        if node.tag == qn("w:t"):
            # Check if any ancestor is w:del
            cur = node.getparent()
            in_del = False
            while cur is not None:
                if cur.tag == qn("w:del"):
                    in_del = True
                    break
                cur = cur.getparent()
            if not in_del and node.text:
                parts.append(node.text)
    return "".join(parts)


def run_archive_checks(results_dir: Path) -> list[tuple[bool, str, str]]:
    """Verify canonical JSON outputs, dataset manifest, figures, and alt text without requiring .docx files."""
    from PIL import Image as _PILImg

    checks: list[tuple[bool, str, str]] = []
    J = load_jsons(results_dir)

    # 1. Gate-2 and 64-cell canonical invariants
    g2_diff = J["gate2"]["tables_1_2_max_abs_diff"]
    checks.append((g2_diff == 0.0, "Archive Gate2: tables_1_2_max_abs_diff == 0.0", f"max_abs_diff={g2_diff}"))

    cells64 = J["all"]["regime_map_64"]["cells"]
    n_cmch_wins = sum(1 for c in cells64 if c["holm_p"] < 0.05 and c["delta_gate_minus_cmch"] > 0)
    n_cmch_tost = sum(1 for c in cells64 if c["holm_p"] < 0.05 and c["delta_gate_minus_cmch"] > 0 and c["equivalent_at_0.005"])
    checks.append((len(cells64) == 64 and n_cmch_wins == 27 and n_cmch_tost == 7,
                   "Archive 64-cell map: 27 CMCH Holm wins, 7 TOST-equiv",
                   f"cells={len(cells64)}, wins={n_cmch_wins}, tost={n_cmch_tost}"))

    # 2. Tabular manifest integrity
    man_p = results_dir / "original_canonical" / "tabular_manifest.json"
    man = json.loads(man_p.read_text(encoding="utf-8"))
    checks.append((len(man) == 6 and all(len(r.get("sha256", "")) == 64 for r in man),
                   "Archive tabular_manifest.json: 6 datasets with SHA-256",
                   f"count={len(man)}"))

    # 3. Phase B controls (prefactor, SoftGate/LearnedGate, binary hedging, native E-kNN)
    max_pref_delta = max(abs(v["delta_2H_minus_4"]) for v in J["b1"].values())
    checks.append((max_pref_delta <= 0.001, "Archive Phase B1: prefactor delta <= 0.001", f"max_abs_delta={max_pref_delta:.4f}"))
    s_sg = J["b2"]["summary"]["vs_soft_gate"]
    s_lg = J["b2"]["summary"]["vs_learned_gate"]
    checks.append((s_sg["total_cmch_holm_wins"] == 6 and s_sg["total_base_holm_wins"] == 15,
                   "Archive Phase B2: SoftGate 64-cell wins (6 vs 15)",
                   f"cmch={s_sg['total_cmch_holm_wins']}, soft={s_sg['total_base_holm_wins']}"))
    checks.append((s_lg["total_cmch_holm_wins"] == 0 and s_lg["total_base_holm_wins"] == 64,
                   "Archive Phase B2: LearnedGate 64-cell wins (0 vs 64)",
                   f"cmch={s_lg['total_cmch_holm_wins']}, learned={s_lg['total_base_holm_wins']}"))
    checks.append((abs(J["b3"]["spearman_r_theory_vs_64cell_delta"] - 0.8129) < 5e-4,
                   "Archive Phase B3: binary hedging Spearman r ~ 0.8129",
                   f"r={J['b3']['spearman_r_theory_vs_64cell_delta']:.4f}"))
    checks.append(("breast_cancer_eknn" in J["b5"] and "wine_eknn" in J["b5"],
                   "Archive Phase B5: native E-kNN datasets present",
                   ",".join(sorted(J["b5"].keys()))))

    # 4. Task 1-5 & Task 2d JSONs
    t1_p = results_dir / "task1_phase_boundary.json"
    t1b_p = results_dir / "task1b_diagnostics.json"
    t1c_p = results_dir / "task1c_diagnostics.json"
    t2_p = results_dir / "task2_derived_lambda.json"
    t2b_p = results_dir / "task2b_complete.json"
    t2bh_p = results_dir / "task2b_h34.json"
    t2c_p = results_dir / "task2c_part1.json"
    t6h_p = results_dir / "task2c_item6_real_hull.json"
    t2d_k4_p = results_dir / "task2d_k4_and_grid.json"
    t2d_sat_p = results_dir / "task2d_satimage_drift_v3.json"
    t2d_t5_p = results_dir / "task2d_table5_cis.json"
    t3_p = results_dir / "task3_nonidentifiability.json"
    t4_p = results_dir / "task4_ltt_selector.json"
    t5_p = results_dir / "task5_shapley_attribution.json"
    for p in [t1_p, t1b_p, t1c_p, t2_p, t2b_p, t2bh_p, t2c_p, t6h_p, t2d_k4_p, t2d_sat_p, t2d_t5_p, t3_p, t4_p, t5_p]:
        ok = p.exists() and bool(json.loads(p.read_text(encoding="utf-8")))
        checks.append((ok, f"Archive JSON valid: {p.name}", "ok" if ok else "MISSING"))

    sat_new = json.loads(t2d_sat_p.read_text(encoding="utf-8"))["new_full_cluster_drift"]
    checks.append((abs(sat_new["CMCH (beta=1)"]["mean"] - 0.0313) < 5e-4,
                   "Archive Task2d: Satimage full-cluster CMCH ~ 0.0313",
                   f"{sat_new['CMCH (beta=1)']['mean']:.4f}"))
    checks.append((abs(sat_new["LogReg (ClusterFeat)"]["mean"] - 0.0201) < 5e-4,
                   "Archive Task2d: Satimage full-cluster LogReg ~ 0.0201",
                   f"{sat_new['LogReg (ClusterFeat)']['mean']:.4f}"))

    t2d_k4 = json.loads(t2d_k4_p.read_text(encoding="utf-8"))["k4_all_regimes"]["C3_Clinical_5_2"]["means"]
    checks.append((abs(t2d_k4["oracle_mu"]["EpsContam PA"] - 0.2924) < 5e-4,
                   "Archive Task2d: K=4 C3 EpsContam PA ~ 0.2924",
                   f"{t2d_k4['oracle_mu']['EpsContam PA']:.4f}"))

    t3_d = json.loads(t3_p.read_text(encoding="utf-8"))
    max_d = max(x["max_abs_density_diff_exact"] for x in t3_d["iso_contour_pairs"])
    checks.append((max_d < 1e-15, "Archive Task3: exact iso-contour density identity (<1e-15)", f"max_diff={max_d:.1e}"))

    d2c = json.loads(t2c_p.read_text(encoding="utf-8"))
    t1c_s = d2c["item4_task1c_binary_flip_no_jitter"]["summary"]
    checks.append((t1c_s["n_in_ci95"] == 10 and abs(t1c_s["r2"] - 0.9879) < 5e-4,
                   "Archive Task1c: 10/12 in 95% CI, R2 ~ 0.9879",
                   f"in_ci={t1c_s['n_in_ci95']}/12, r2={t1c_s['r2']:.4f}"))

    d4 = json.loads(t4_p.read_text(encoding="utf-8"))
    eb_harm = d4["regimes"]["Near-Null (eps=0.15, selective)"]["by_ncal"]["500"]["EB_LTT"]["harm_rate"]
    nv_harm = d4["regimes"]["Near-Null (eps=0.15, selective)"]["by_ncal"]["500"]["Naive_ValMin"]["harm_rate"]
    checks.append((eb_harm == 0.0 and nv_harm > 0.4,
                   "Archive Task4: EB_LTT 0 harm vs Naive near-null harm",
                   f"EB={eb_harm:.3f}, Naive={nv_harm:.3f}"))

    d5 = json.loads(t5_p.read_text(encoding="utf-8"))
    max_eff_err = max(abs((rv["phi_1"]["mean"] + rv["phi_2"]["mean"] + rv["phi_3"]["mean"]) - rv["total_gain"]["mean"]) for rv in d5["regimes"].values())
    checks.append((max_eff_err < 1e-12, "Archive Task5: Shapley efficiency identity (<1e-12)", f"max_err={max_eff_err:.2e}"))

    # 5. Publication figures + alt text
    fig_root = REPO_ROOT / "figures"
    for fn in ["Fig1", "Fig2", "Fig3", "Fig4", "FigS1"]:
        pdf_f = fig_root / f"{fn}.pdf"
        tif_f = fig_root / f"{fn}.tif"
        png_f = fig_root / f"{fn}.png"
        checks.append((pdf_f.exists() and pdf_f.stat().st_size > 1000, f"Archive Figure: vector PDF exists ({fn}.pdf)", str(pdf_f.name)))
        checks.append((png_f.exists() and png_f.stat().st_size > 1000, f"Archive Figure: PNG exists ({fn}.png)", str(png_f.name)))
        dpi_ok = False
        dpi_val = None
        if tif_f.exists():
            with _PILImg.open(tif_f) as _im:
                dpi_val = _im.info.get("dpi", (0, 0))
                dpi_ok = dpi_val[0] >= 599 and dpi_val[1] >= 599
        checks.append((dpi_ok, f"Archive Figure: 600 dpi TIFF exists ({fn}.tif)", f"dpi={dpi_val}"))

    alt_p = REPO_ROOT / "figures_alt_text.md"
    alt_txt = alt_p.read_text(encoding="utf-8") if alt_p.exists() else ""
    alt_ok = all(fn in alt_txt for fn in ["Fig1", "Fig2", "Fig3", "Fig4", "FigS1"])
    checks.append((alt_ok, "Archive figures_alt_text.md covers Fig1-Fig4 & FigS1", f"bytes={len(alt_txt)}"))

    return checks


def cell_text(cell) -> str:
    return " ".join(accepted_text(p._p).strip() for p in cell.paragraphs).strip()


def parse_first_float(s: str) -> float | None:
    s_clean = s.replace("−", "-").replace("–", "-").replace(",", "")
    m = re.search(r"[+-]?\d+\.\d+(?:[eE][+-]?\d+)?", s_clean)
    return float(m.group(0)) if m else None


def decimals_of(s: str) -> int:
    s_clean = s.replace("−", "-").replace("–", "-").replace(",", "")
    m = re.search(r"[+-]?\d+\.(\d+)", s_clean)
    return len(m.group(1)) if m else 4


def check_val(checks: list, label: str, printed_str: str, expected: float, tol_override: float | None = None):
    val = parse_first_float(printed_str)
    if val is None:
        checks.append((False, label, f"Could not parse float from {printed_str!r} (expected {expected:.6f})"))
        return
    dec = decimals_of(printed_str)
    tol = tol_override if tol_override is not None else (0.5 * (10 ** (-dec)) + 1e-9)
    diff = abs(val - expected)
    ok = diff <= tol
    checks.append((ok, label, f"printed={val} vs json={expected:.6f} (diff={diff:.2e}, tol={tol:.2e})"))


def main():
    parser = argparse.ArgumentParser(description="Verify canonical results/*.json, figures/, and optional manuscript/ESM .docx files")
    parser.add_argument("--manuscript", type=Path, default=None, help="Optional path to manuscript .docx")
    parser.add_argument("--esm", type=Path, default=None, help="Optional path to ESM .docx")
    parser.add_argument("--results-dir", type=Path, default=REPO_ROOT / "results", help="Path to results/ directory")
    parser.add_argument("--report", type=Path, default=None, help="Optional path to write a Markdown verification report")
    parser.add_argument("--check-archive", action="store_true", help="Verify canonical results/*.json, figures/, and alt text without requiring .docx files")
    parser.add_argument("--check-task2d", action="store_true", help="Verify Task 2d edits in external manuscript .docx")
    parser.add_argument("--check-theory", action="store_true", help="Verify Tasks 1-5 theory insertions in external manuscript/ESM .docx")
    parser.add_argument("--check-rev6", action="store_true", help="Verify table captions, Table 8, ESM Table S0 & S8b, gate counts in external .docx")
    parser.add_argument("--check-rev7", action="store_true", help="Verify production figures, booktabs tables, & wording checks")
    args = parser.parse_args()

    default_ms_cands = (
        "InformationSciences_Manuscript.docx",
        "InformationFusion_Manuscript_Revision_7_Tracked.docx",
        "InformationFusion_Manuscript_Revision_7_Clean.docx",
    )
    default_esm_cands = (
        "InformationSciences_ESM.docx",
        "InformationFusion_ESM_Revision_7_Tracked.docx",
        "InformationFusion_ESM_Revision_7_Clean.docx",
    )

    if args.check_archive:
        ms_path = None
        esm_path = None
    elif args.manuscript is not None or args.esm is not None:
        ms_path = args.manuscript if args.manuscript else resolve_default_docx(*default_ms_cands)
        esm_path = args.esm if args.esm else resolve_default_docx(*default_esm_cands)
    else:
        try:
            ms_path = resolve_default_docx(*default_ms_cands)
            esm_path = resolve_default_docx(*default_esm_cands)
        except FileNotFoundError:
            ms_path = None
            esm_path = None

    if ms_path is None or esm_path is None:
        checks = run_archive_checks(args.results_dir)
        n_pass = sum(1 for ok, _, _ in checks if ok)
        n_fail = sum(1 for ok, _, _ in checks if not ok)
        if args.report:
            report_lines = [
                "# Verification Report — Information Sciences Archive",
                "",
                f"- **Total automated checks**: {len(checks)}",
                f"- **Passed**: {n_pass}",
                f"- **Failed**: {n_fail}",
                "",
                "## Check Breakdown",
                "",
                "| Status | Check | Detail |",
                "| :-: | :--- | :--- |",
            ]
            for ok, lbl, det in checks:
                report_lines.append(f"| {'PASS' if ok else 'FAIL'} | {lbl} | {det} |")
            args.report.write_text("\n".join(report_lines) + "\n", encoding="utf-8")
            print(f"VERIFICATION SUMMARY: {n_pass}/{len(checks)} PASSED, {n_fail} FAILED -> {args.report}")
        else:
            print(f"VERIFICATION SUMMARY: {n_pass}/{len(checks)} PASSED, {n_fail} FAILED")
        if n_fail > 0:
            print("\nFAILURES:")
            for ok, lbl, det in checks:
                if not ok:
                    print(f"  [FAIL] {lbl}: {det}")
            sys.exit(1)
        return

    import docx
    from docx.oxml.ns import qn

    J = load_jsons(args.results_dir)

    ms = docx.Document(str(ms_path))
    esm = docx.Document(str(esm_path))

    ms_full = "\n".join(accepted_text(p._p) for p in ms.paragraphs)
    esm_full = "\n".join(accepted_text(p._p) for p in esm.paragraphs)

    checks: list[tuple[bool, str, str]] = []

    # 1. Negative / Stale-Claim Checks (Task 2, Task 3, Task 5c)
    checks.append(("480-cell" not in ms_full.lower() and "0/480" not in ms_full, "Task2: No 480-cell claim in MS accepted text", "Checked full accepted prose"))
    checks.append(("480-cell" not in esm_full.lower() and "0/480" not in esm_full, "Task2: No 480-cell claim in ESM accepted text", "Checked full accepted prose"))
    checks.append(("0.0285; d=" not in ms_full and "−0.0285" not in ms_full and "-0.0285" not in ms_full, "Task5c: No stale -0.0285 C4 delta in MS prose", "Checked full accepted prose"))
    checks.append((re.search(r"(?<!/)20 splits each", ms_full, re.I) is None, "Task3: No stale standalone '20 splits each' for UCI in MS", "Checked full accepted prose"))
    checks.append((re.search(r"(?<!/)20 splits,", esm_full, re.I) is None, "Task3: No stale standalone '20 Splits' for UCI in ESM", "Checked full accepted prose"))

    # Check Table 2 (T01) Row 3 deleted & Row 5 == 30 splits
    t2 = ms.tables[1]
    checks.append((cell_text(t2.rows[3].cells[0]) == "", "Task2: Table 2 Row 3 (480-cell) deleted in accepted text", f"cell={cell_text(t2.rows[3].cells[0])!r}"))
    checks.append(("30 splits" in cell_text(t2.rows[5].cells[3]), "Task3: Table 2 Row 5 UCI split count == 30 splits", f"cell={cell_text(t2.rows[5].cells[3])!r}"))

    # 2. Gate-2 Reproduction Check
    g2_diff = J["gate2"]["tables_1_2_max_abs_diff"]
    checks.append((g2_diff == 0.0, "Gate2: tables_1_2_max_abs_diff == 0.0", f"max_abs_diff={g2_diff}"))

    # 3. Manuscript Table 4 (Controlled & Non-Oracle Binary, T03)
    t4 = ms.tables[3]
    map_t4 = {
        "Naive (sum z/σ²)": "Naive (sum z/sigma^2)",
        "Stage-1 Minimax (λ=0)": "Minimax (lambda=0)",
        "CMCH (β=1)": "CMCH (beta=1)",
        "GradedGate": "GradedGate",
        "DS (Cluster)": "DS (Cluster)",
        "SL (Cluster)": "SL (Cluster)",
        "Cattaneo-2011 (Cluster)": "Cattaneo-2011 (Cluster)",
        "Cautious (Cluster)": "Cautious (Cluster)",
        "LogReg (ClusterFeat)": "LogReg (ClusterFeat)",
        "Oracle Bayes": "Oracle Bayes",
    }
    for row in t4.rows[1:]:
        m_lbl = cell_text(row.cells[0])
        for k_lbl, k_json in map_t4.items():
            if k_lbl in m_lbl:
                if k_json in J["all"]["table4_controlled_binary"]["methods"]:
                    check_val(checks, f"MS Table4 Ctrl {k_lbl}", cell_text(row.cells[1]), J["all"]["table4_controlled_binary"]["methods"][k_json]["mean"])
                if k_json in J["all"]["table5_non_oracle_binary"]["methods"]:
                    c3 = cell_text(row.cells[3])
                    if parse_first_float(c3) is not None:
                        check_val(checks, f"MS Table4 NonOracle {k_lbl}", c3, J["all"]["table5_non_oracle_binary"]["methods"][k_json]["mean"])

    # 4. Manuscript Table 5 (Phase VI External, T04)
    t5 = ms.tables[4]
    cost_keys = ["C1_Symmetric_01", "C2_Mild_2_1", "C3_Clinical_5_2", "C4_SafetyCrit_10_3"]
    map_p6 = {
        "CMCH (β=1)": "CMCH (beta=1)",
        "CMCH (B={0.85,1.15})": "CMCH",
        "Stage-1 Minimax": "Minimax (lambda=0)",
        "GradedGate": "GradedGate",
        "DS (Cluster)": "DS (Cluster)",
        "SL (Cluster)": "SL (Cluster)",
        "Cattaneo-2011": "MinConflict-BBA (Cattaneo)",
        "LogReg": "LogReg (ClusterFeat)",
        "Naive (sum": "Naive (sum z/sigma^2)",
    }
    for row in t5.rows[1:]:
        m_lbl = cell_text(row.cells[0])
        if "Δ" in m_lbl or "CMCH" in m_lbl and "Cattaneo" in m_lbl:
            # Verify paired delta row (including C4 == -0.0284!)
            for ci, ck in enumerate(cost_keys, start=1):
                check_val(checks, f"MS Table5 Delta {ck}", cell_text(row.cells[ci]), J["p6"][ck]["cmch_vs_cattaneo"]["delta_cmch_minus_cattaneo"])
        else:
            matched_p6 = False
            for k_lbl, k_json in map_p6.items():
                if m_lbl.startswith(k_lbl):
                    for ci, ck in enumerate(cost_keys, start=1):
                        check_val(checks, f"MS Table5 {k_lbl} {ck}", cell_text(row.cells[ci]), J["p6"][ck]["methods"][k_json]["mean"])
                    matched_p6 = True
                    break
            if not matched_p6 and (REPO_ROOT / "results/task2d_table5_cis.json").exists():
                t5_2d = json.loads((REPO_ROOT / "results/task2d_table5_cis.json").read_text())
                if m_lbl in t5_2d["C1_Symmetric_01"]:
                    for ci, ck in enumerate(cost_keys, start=1):
                        check_val(checks, f"MS Table5 (Task2d) {m_lbl} {ck}", cell_text(row.cells[ci]), t5_2d[ck][m_lbl]["mean"])

    # 5. Manuscript Table 5b (NEW Task 4 Detector-Free Phase VI, T05 after insertion!)
    t5b = ms.tables[5]
    comps = ["MinConflict-BBA (Cattaneo)", "GradedGate", "DS (Cluster)", "Minimax (lambda=0)"]
    for ri, ck in enumerate(cost_keys, start=1):
        check_val(checks, f"MS Table5b CMCH {ck}", cell_text(t5b.rows[ri].cells[1]), J["p6_df"][ck]["methods"]["CMCH (beta=1)"]["mean"])
        for ci, comp in enumerate(comps, start=2):
            check_val(checks, f"MS Table5b {ck} vs {comp}", cell_text(t5b.rows[ri].cells[ci]), J["p6_df"][ck]["pairwise_vs_key_comparators"][comp]["delta_cmch_minus_comp"])

    # 6. Manuscript Table 6 (Detector-Free vs External across 8 regimes, T06 after insertion!)
    t6 = ms.tables[6]
    syn_v3 = J["v3"]["synthetic_v3"]
    for row in t6.rows[1:]:
        r_lbl = cell_text(row.cells[0])
        matched_key = None
        for k in syn_v3:
            if k in r_lbl or r_lbl.split()[0] in k:
                matched_key = k
                break
        if matched_key:
            stats = syn_v3[matched_key]["methods"] if "methods" in syn_v3[matched_key] else syn_v3[matched_key]
            col_map = [
                (1, "Naive (sum z/sigma^2)"),
                (2, "Minimax (lambda=0)"),
                (3, "CMCH (Detector-Free)"),
                (4, "CMCH (beta=1)"),
                (5, "GradedGate"),
                (6, "MinConflict-BBA"),
            ]
            for ci, mk in col_map:
                if mk in stats and parse_first_float(cell_text(row.cells[ci])) is not None:
                    check_val(checks, f"MS Table6 {matched_key} {mk}", cell_text(row.cells[ci]), stats[mk]["mean"])

    esm_off = 1 if (len(esm.tables) > 0 and 'ESM Section' in cell_text(esm.tables[0].rows[0].cells[0])) else 0

    # 7. ESM Table S3 (Occupancy)
    ts3 = esm.tables[2 + esm_off]
    occ = J["v3"]["occupancy_timeblock_4sensors"]
    occ_cols = [
        (1, "natural", "symmetric_01"),
        (2, "natural", "asymmetric_cFP4"),
        (3, "injected_drift", "symmetric_01"),
        (4, "injected_drift", "asymmetric_cFP4"),
    ]
    occ_map = {
        "CMCH (β=1)": "CMCH (beta=1)",
        "CMCH (B={0.85,1.15})": "CMCH (B={0.85,1.15})",
        "Stage-1 Minimax": "Minimax (lambda=0)",
        "GradedGate": "GradedGate",
        "AbstainConflict": "AbstainConflict",
        "DS (Cluster)": "DS (Cluster)",
        "Cattaneo-2011": "Cattaneo-2011 (Cluster)",
        "Two-Level": "Two-Level (Cautious->DS)",
        "TV-Hull": "TV-Hull",
        "LogReg": "LogReg (ClusterFeat)",
        "Naive (sum": "Naive (sum z/sigma^2)",
    }
    for row in ts3.rows[1:]:
        m_lbl = cell_text(row.cells[0])
        for k_lbl, k_json in occ_map.items():
            if m_lbl.startswith(k_lbl):
                for ci, mode, loss in occ_cols:
                    if k_json in occ[mode][loss]:
                        check_val(checks, f"ESM TableS3 {k_lbl} {mode}/{loss}", cell_text(row.cells[ci]), occ[mode][loss][k_json]["mean"])
                break

    # 8. ESM Table S5b (NEW Task 4 Detector-Free Phase VI, esm.tables[5] after insertion!)
    ts5b = esm.tables[5 + esm_off]
    for ri, ck in enumerate(cost_keys, start=1):
        check_val(checks, f"ESM TableS5b CMCH {ck}", cell_text(ts5b.rows[ri].cells[1]), J["p6_df"][ck]["methods"]["CMCH (beta=1)"]["mean"])
        for ci, comp in enumerate(comps, start=2):
            check_val(checks, f"ESM TableS5b {ck} vs {comp}", cell_text(ts5b.rows[ri].cells[ci]), J["p6_df"][ck]["pairwise_vs_key_comparators"][comp]["delta_cmch_minus_comp"])

    # 9. ESM Table S6 (Collapse diagnostics, esm.tables[6] after S5b insertion!)
    ts6 = esm.tables[6 + esm_off]
    m10_rows = J["v3"]["m10_s3_collapse"]["rows"]
    for row in ts6.rows[1:]:
        n_val = int(float(cell_text(row.cells[0])))
        rho_t = parse_first_float(cell_text(row.cells[1]))
        matched = [r for r in m10_rows if r["n_val"] == n_val and abs(r["rho_true"] - rho_t) < 1e-6]
        if matched:
            mr = matched[0]
            check_val(checks, f"ESM TableS6 n={n_val} rho={rho_t} mean_rho_hat", cell_text(row.cells[2]), mr["mean_rho_hat"])
            check_val(checks, f"ESM TableS6 n={n_val} rho={rho_t} mean_rho_bar", cell_text(row.cells[3]), mr["mean_rho_bar"])
            check_val(checks, f"ESM TableS6 n={n_val} rho={rho_t} ucb_cov", cell_text(row.cells[4]), mr["ucb_coverage"] * 100.0 if "%" in cell_text(row.cells[4]) else mr["ucb_coverage"])
            check_val(checks, f"ESM TableS6 n={n_val} rho={rho_t} collapse", cell_text(row.cells[5]), mr["single_source_collapse_rate"] * 100.0 if "%" in cell_text(row.cells[5]) else mr["single_source_collapse_rate"])

    # 10. ESM Table S7 (Perturbation verification, esm.tables[7] after S5b insertion!)
    ts7 = esm.tables[7 + esm_off]
    for ri, pr in enumerate(J["pert_rt"]["perturbation_s7"]["rows"], start=1):
        check_val(checks, f"ESM TableS7 eps={pr['eps_sigma']} gamma_sq", cell_text(ts7.rows[ri].cells[1]), pr["gamma_sigma_sq"])
        check_val(checks, f"ESM TableS7 eps={pr['eps_sigma']} uninfl%", cell_text(ts7.rows[ri].cells[2]), pr["uninflated_violation_rate"] * 100.0)
        check_val(checks, f"ESM TableS7 eps={pr['eps_sigma']} infl%", cell_text(ts7.rows[ri].cells[3]), pr["inflated_violation_rate"] * 100.0)

    # 11. ESM Table S8 (LTT calibration, esm.tables[8] after S5b insertion!)
    ts8 = esm.tables[8 + esm_off]
    ltt = J["all"]["ltt_population"]
    for row in ts8.rows[1:]:
        reg_txt = cell_text(row.cells[0])
        reg_key = "R1_Binary_01" if "R1" in reg_txt else "R2_Asym_cFP4"
        ncal = int(float(cell_text(row.cells[1]).replace(",", "")))
        alpha = parse_first_float(cell_text(row.cells[2]))
        matched = [r for r in ltt["rows"] if r["regime"] == reg_key and r["n_cal"] == ncal and abs(r["alpha"] - alpha) < 1e-6]
        if matched:
            lr = matched[0]
            check_val(checks, f"ESM TableS8 {reg_key} n={ncal} a={alpha} non_empty", cell_text(row.cells[4]), lr["nonempty_rate"] * 100.0 if "%" in cell_text(row.cells[4]) else lr["nonempty_rate"], tol_override=0.15)
            if parse_first_float(cell_text(row.cells[5])) is not None:
                check_val(checks, f"ESM TableS8 {reg_key} n={ncal} a={alpha} cov", cell_text(row.cells[5]), lr["mean_pop_coverage"])
            if parse_first_float(cell_text(row.cells[6])) is not None:
                check_val(checks, f"ESM TableS8 {reg_key} n={ncal} a={alpha} risk", cell_text(row.cells[6]), lr["mean_pop_risk"])

    # 12. Runtimes in MS & ESM prose
    for n_str, t_info in J["pert_rt"]["runtime_kkt"]["timings"].items():
        val_str = f"{t_info['ms_per_query']:.3f}"
        checks.append((val_str in ms_full, f"MS Runtime n={n_str} ({val_str} ms)", f"Found {val_str} in MS accepted text"))
        checks.append((val_str in esm_full, f"ESM Runtime n={n_str} ({val_str} ms)", f"Found {val_str} in ESM accepted text"))

    # 13. 64-Cell Overlap Check (Task 5b)
    cells64 = J["all"]["regime_map_64"]["cells"]
    n_cmch_tost = sum(1 for c in cells64 if c["holm_p"] < 0.05 and c["delta_gate_minus_cmch"] > 0 and c["equivalent_at_0.005"])
    checks.append((f"{n_cmch_tost} of the 27 CMCH" in ms_full, "Task5b: 7 of 27 CMCH Holm wins TOST-equiv in MS", f"n_cmch_tost={n_cmch_tost}"))
    checks.append((f"{n_cmch_tost} of the 27 CMCH" in esm_full, "Task5b: 7 of 27 CMCH Holm wins TOST-equiv in ESM", f"n_cmch_tost={n_cmch_tost}"))

    # 14. Satimage Drift NB Holm Check (Task 2d full-cluster drift if present, else Task 5d)
    t2d_sat_file = REPO_ROOT / "results/task2d_satimage_drift_v3.json"
    if t2d_sat_file.exists():
        sat = json.loads(t2d_sat_file.read_text())["new_full_cluster_drift"]
        checks.append((f"{sat['LogReg (ClusterFeat)']['nb_holm_p']:.4f}" in ms_full, "Task2d: Satimage full-cluster LogReg NB Holm p=0.0006 in MS", f"json={sat['LogReg (ClusterFeat)']['nb_holm_p']:.4f}"))
        checks.append((f"{sat['Two-Level (Cautious->DS)']['nb_holm_p']:.4f}" in ms_full, "Task2d: Satimage full-cluster Two-Level NB Holm p=1.0000 in MS", f"json={sat['Two-Level (Cautious->DS)']['nb_holm_p']:.4f}"))
        for tbl in ms.tables:
            if len(tbl.rows) >= 4 and "Satimage K=6 Drift" in cell_text(tbl.rows[3].cells[0]):
                sat_cols = [
                    (1, "Naive (sum z/sigma^2)"),
                    (2, "Naive (mean)"),
                    (3, "Minimax (lambda=0)"),
                    (4, "CMCH (beta=1)"),
                    (5, "CMCH (B={0.85,1.15})"),
                    (6, "DS (Cluster)"),
                    (7, "LogReg (ClusterFeat)"),
                ]
                for ci, mk in sat_cols:
                    check_val(checks, f"MS Table7 Satimage Drift {mk}", cell_text(tbl.rows[3].cells[ci]), sat[mk]["mean"])
                break
    else:
        sat = J["v3"]["satimage_k6_drift_asym"]
        checks.append((f"{sat['LogReg (ClusterFeat)']['nb_holm_p']:.4f}" in ms_full, "Task5d: Satimage LogReg NB Holm p=0.0176 in MS", f"json={sat['LogReg (ClusterFeat)']['nb_holm_p']:.4f}"))
        checks.append((f"{sat['Two-Level (Cautious->DS)']['nb_holm_p']:.4f}" in ms_full, "Task5d: Satimage Two-Level NB Holm p=0.0157 in MS", f"json={sat['Two-Level (Cautious->DS)']['nb_holm_p']:.4f}"))

    # 15. VitaminC Held-Out Real-Data Stance Metrics
    ho_all = J["p5_ho"]["heldout_page_disjoint_all_real"]
    ho_bun = J["p5_ho"]["heldout_859_bundles_primary_pair"]
    for tok, desc in [
        (f"{ho_all['accuracy']*100:.1f}%", "VitaminC held-out accuracy (58.1%)"),
        (f"{ho_all['macro_f1']:.3f}", "VitaminC held-out macro-F1 (0.429)"),
        (f"{ho_all['auroc']:.3f}", "VitaminC held-out AUROC (0.555)"),
        (f"{ho_all['brier']:.3f}", "VitaminC held-out Brier (0.253)"),
        (f"{ho_bun['auroc']:.3f}", "VitaminC 859-bundle AUROC (0.544)"),
    ]:
        checks.append((tok in ms_full, f"MS {desc}", f"token={tok}"))
        checks.append((tok in esm_full, f"ESM {desc}", f"token={tok}"))
    checks.append(("not logged" not in ms_full.lower(), "MS no stale 'not logged' VitaminC caveat", "Checked full accepted prose"))

    # 16. Phase A Mechanical Checks
    # A.1 Table 5 caption precedes Table 5, and Table 5b caption precedes Table 5b
    body_children = list(ms.element.body)
    idx_t5_cap = next((i for i, el in enumerate(body_children) if el.tag == qn("w:p") and accepted_text(el).startswith("Table 5:")), None)
    idx_t5_tbl = next((i for i, el in enumerate(body_children) if el.tag == qn("w:tbl") and "C4 Safety-Critical (10:3)" in accepted_text(el) and "CMCH (β = 1) [ref]" in accepted_text(el)), None)
    idx_t5b_cap = next((i for i, el in enumerate(body_children) if el.tag == qn("w:p") and accepted_text(el).startswith("Table 5b:")), None)
    idx_t5b_tbl = next((i for i, el in enumerate(body_children) if el.tag == qn("w:tbl") and "vs. Cattaneo-2011" in accepted_text(el)), None)
    checks.append((
        idx_t5_cap is not None and idx_t5_tbl is not None and idx_t5_cap < idx_t5_tbl and (idx_t5_tbl - idx_t5_cap) <= 2,
        "Phase A.1: Table 5 caption placed directly above Table 5",
        f"cap_idx={idx_t5_cap}, tbl_idx={idx_t5_tbl}"
    ))
    checks.append((
        idx_t5b_cap is not None and idx_t5b_tbl is not None and idx_t5b_cap < idx_t5b_tbl and (idx_t5b_tbl - idx_t5b_cap) <= 2,
        "Phase A.1: Table 5b caption placed directly above Table 5b",
        f"cap_idx={idx_t5b_cap}, tbl_idx={idx_t5b_tbl}"
    ))

    # A.2 Abstract GradedGate C3 Holm p = 6.1e-6 (no stale 6.0e-6)
    c3_gg_holm = J["p6"]["C3_Clinical_5_2"]["methods"]["GradedGate"]["holm_p"]
    checks.append((
        "6.1 × 10⁻⁶" in ms_full and "6.0 × 10⁻⁶" not in ms_full,
        "Phase A.2: Abstract GradedGate Holm p matches JSON (6.1 × 10⁻⁶)",
        f"json={c3_gg_holm:.4e}"
    ))

    # A.3 ESM S1.2 Proposition 2 proof includes R_A(a) inside max
    checks.append((
        "max{R_A(a)" in esm_full,
        "Phase A.3: ESM S1.2 Prop 2 proof matches fusion_core.py R_B = max(R_A, max_m R_m)",
        "Found max{R_A(a) in ESM S1.2"
    ))

    # A.5 GitHub URL has no trailing hyphen
    checks.append((
        "https://github.com/beingaditya18/decoupling-evidence-fusion" in ms_full and "decoupling-evidence-fusion-" not in ms_full,
        "Phase A.5: GitHub URL trailing hyphen removed in MS",
        "Checked full accepted MS prose"
    ))

    # 17. Phase B.1 Prefactor 2H/(H-1) Sensitivity (ESM Table S9 = esm.tables[9])
    ts9 = esm.tables[10 + esm_off]
    for ri, (rk, rv) in enumerate(J["b1"].items(), start=1):
        check_val(checks, f"ESM TableS9 {rk} pref4", cell_text(ts9.rows[ri].cells[2]), rv["aurc_pref4_mean"])
        check_val(checks, f"ESM TableS9 {rk} pref2H", cell_text(ts9.rows[ri].cells[3]), rv["aurc_pref2H_mean"])
        check_val(checks, f"ESM TableS9 {rk} delta", cell_text(ts9.rows[ri].cells[4]), rv["delta_2H_minus_4"])
        check_val(checks, f"ESM TableS9 {rk} raw_p", cell_text(ts9.rows[ri].cells[5]), rv["raw_p"])
    checks.append(("2H/(H − 1)" in ms_full, "Phase B.1: 2H/(H-1) sensitivity reported in MS Section 4.2", "Found in MS"))

    # 18. Phase B.2 SoftGate & LearnedGate 64-Cell Control
    s_sg = J["b2"]["summary"]["vs_soft_gate"]
    s_lg = J["b2"]["summary"]["vs_learned_gate"]
    checks.append((
        f"{s_sg['total_cmch_holm_wins']}/64" in ms_full and f"{s_sg['total_base_holm_wins']}/64" in ms_full,
        "Phase B.2: SoftGate 64-cell tallies (CMCH 6/64 vs SoftGate 15/64) in MS",
        f"json=({s_sg['total_cmch_holm_wins']}/64, {s_sg['total_base_holm_wins']}/64)"
    ))
    checks.append((
        f"{s_lg['total_cmch_holm_wins']}/64" in ms_full and f"{s_lg['total_base_holm_wins']}/64" in ms_full,
        "Phase B.2: LearnedGate 64-cell tallies (CMCH 0/64 vs LearnedGate 64/64) in MS",
        f"json=({s_lg['total_cmch_holm_wins']}/64, {s_lg['total_base_holm_wins']}/64)"
    ))

    # 19. Phase B.3 Binary Credal Hedging Theory
    sp_r = f"{J['b3']['spearman_r_theory_vs_64cell_delta']:.4f}"
    checks.append((sp_r in ms_full, f"Phase B.3: Binary hedging Spearman r={sp_r} in MS", f"token={sp_r}"))
    checks.append((sp_r in esm_full and "Proposition S1" in esm_full, f"Phase B.3: Proposition S1 & Spearman r={sp_r} in ESM S1.5", f"token={sp_r}"))

    # 20. Phase B.4 NLI Compute Limitation
    checks.append(("CPU-only" in ms_full and "cross-encoder" in ms_full, "Phase B.4: CPU-only NLI cross-encoder compute limitation disclosed in MS", "Found in Section 11"))

    # 21. Phase B.5 Native Mass-Function E-kNN Benchmark (ESM Table S10 = esm.tables[10])
    ts10 = esm.tables[11 + esm_off]
    b5_keys = [
        ("breast_cancer_eknn", "symmetric_01", 1),
        ("breast_cancer_eknn", "asymmetric_cFP4", 2),
        ("wine_eknn", "symmetric_01", 3),
        ("wine_eknn", "asymmetric_cFP4", 4),
    ]
    for row in ts10.rows[1:]:
        mname = cell_text(row.cells[0])
        for ds_k, reg_k, col_i in b5_keys:
            if mname in J["b5"][ds_k][reg_k]:
                check_val(checks, f"ESM TableS10 {ds_k} {reg_k} {mname}", cell_text(row.cells[col_i]), J["b5"][ds_k][reg_k][mname]["mean"])

    # --- Task 2c/2d/3 JSON integrity & optional post-approval manuscript checks ---
    t2d_sat_p = REPO_ROOT / "results/task2d_satimage_drift_v3.json"
    t2d_k4_p = REPO_ROOT / "results/task2d_k4_and_grid.json"
    t3_p = REPO_ROOT / "results/task3_nonidentifiability.json"
    if t2d_sat_p.exists() and t2d_k4_p.exists():
        t2d_sat = json.loads(t2d_sat_p.read_text())
        t2d_k4 = json.loads(t2d_k4_p.read_text())
        sat_new = t2d_sat["new_full_cluster_drift"]
        checks.append((abs(sat_new["CMCH (beta=1)"]["mean"] - 0.0313) < 5e-4, "Task2d JSON Satimage full-cluster CMCH", f"{sat_new['CMCH (beta=1)']['mean']:.4f}"))
        checks.append((abs(sat_new["LogReg (ClusterFeat)"]["mean"] - 0.0201) < 5e-4, "Task2d JSON Satimage full-cluster LogReg", f"{sat_new['LogReg (ClusterFeat)']['mean']:.4f}"))
        k4_c3 = t2d_k4["k4_all_regimes"]["C3_Clinical_5_2"]["means"]
        checks.append((abs(k4_c3["oracle_mu"]["EpsContam PA"] - 0.2924) < 5e-4, "Task2d JSON K=4 C3 EpsContam PA (oracle)", f"{k4_c3['oracle_mu']['EpsContam PA']:.4f}"))
        checks.append((abs(k4_c3["est_mu_std_temp9"]["CMCH (beta=1)"] - 0.2960) < 5e-4, "Task2d JSON K=4 C3 CMCH (Std+T9)", f"{k4_c3['est_mu_std_temp9']['CMCH (beta=1)']:.4f}"))
        if t3_p.exists():
            t3_d = json.loads(t3_p.read_text())
            max_d = max(x["max_abs_density_diff_exact"] for x in t3_d["iso_contour_pairs"])
            checks.append((max_d < 1e-15, "Task3 JSON exact iso-contour density identity", f"max_diff={max_d:.1e}"))
        if args.check_task2d:
            for lbl, substr in [
                ("Task2d MS Table5/Sec8 EpsContam C3 (0.2924)", "0.2924"),
                ("Task2d MS Table5/Sec8 SoftGate C3 (0.2943)", "0.2943"),
                ("Task2d MS Table5/Sec8 Tempered Stage-1 C3 (0.3174)", "0.3174"),
                ("Task2d MS Sec8.4 Satimage full-cluster CMCH (0.0313)", "0.0313"),
                ("Task2d MS Sec8.4 Satimage full-cluster LogReg (0.0201)", "0.0201"),
            ]:
                checks.append((substr in ms_full, lbl, "found" if substr in ms_full else "MISSING"))

    # --- Tasks 1-5 Theory Integration Checks (MS 3.3, 8.1; ESM S8-S11, Tables S11-S12) ---
    t4_p = REPO_ROOT / "results/task4_ltt_selector.json"
    t5_p = REPO_ROOT / "results/task5_shapley_attribution.json"
    t2c_p = REPO_ROOT / "results/task2c_part1.json"
    t6h_p = REPO_ROOT / "results/task2c_item6_real_hull.json"
    if args.check_theory or (t4_p.exists() and t5_p.exists() and "3.3 Regime-Boundary" in ms_full):
        d2c = json.loads(t2c_p.read_text())
        d4 = json.loads(t4_p.read_text())
        d5 = json.loads(t5_p.read_text())
        d6 = json.loads(t6h_p.read_text())
        t1c_s = d2c["item4_task1c_binary_flip_no_jitter"]["summary"]
        for tok, lbl in [
            (f"{t1c_s['n_in_ci95']}/12", "Theory MS 3.3 Task1c 10/12 in 95% CI"),
            (f"{t1c_s['mae']:.4f}", "Theory MS 3.3 Task1c MAE=0.0041"),
            (f"{t1c_s['r2']:.4f}", "Theory MS 3.3 Task1c R2=0.9879"),
            ("2.8 × 10⁻¹⁷", "Theory MS 3.3 Task3 exact iso-contour max diff"),
            (f"{d6['cross_dataset_spearman']['viol_vs_contam_minus_cmch']['rho']:+.3f}", "Theory MS 3.3 Task2c real hull Spearman contam"),
            (f"{d4['regimes']['Beneficial (eps=0.00, selective)']['n_min_eb_theoretical']:,}", "Theory MS 3.3 Task4 n_min_EB"),
            (f"{d4['regimes']['Near-Null (eps=0.15, selective)']['by_ncal']['500']['Naive_ValMin']['harm_rate']:.3f}", "Theory MS 3.3 Task4 Naive near-null harm 0.505"),
            (f"{d5['regimes']['K4_C3_5to2_eps0.05']['shares']['share_1']*100:.1f}%", "Theory MS 8.1 Task5 K4 C3 phi1 share"),
            (f"{d5['regimes']['K4_C4_10to3_eps0.05']['shares']['share_3']*100:.1f}%", "Theory MS 8.1 Task5 K4 C4 phi3 share"),
            ("-0.0216", "Theory MS 8.1 Task5 DetectorFree marg2|s1=1 (-0.0216)"),
        ]:
            checks.append((tok in ms_full, lbl, f"token={tok}"))
        for tok, lbl in [
            ("S8. Prospective Phase-Boundary", "Theory ESM S8 present"),
            ("S9. Derived-", "Theory ESM S9 present"),
            ("S10. Proof and Numerical Verification of Theorem 4", "Theory ESM S10 present"),
            ("S11. Exact 3-Stage Shapley Attribution", "Theory ESM S11 present"),
        ]:
            checks.append((tok in esm_full, lbl, f"token={tok}"))
        # Audit ESM Table S12 (last table) against results/task5_shapley_attribution.json
        ts12 = esm.tables[-1]
        for row in ts12.rows[1:]:
            rk = cell_text(row.cells[0])
            if rk in d5["regimes"]:
                rv = d5["regimes"][rk]
                check_val(checks, f"ESM TableS12 {rk} gain", cell_text(row.cells[1]), rv["total_gain"]["mean"])
                check_val(checks, f"ESM TableS12 {rk} phi1", cell_text(row.cells[2]), rv["phi_1"]["mean"])
                check_val(checks, f"ESM TableS12 {rk} phi2", cell_text(row.cells[3]), rv["phi_2"]["mean"])
                check_val(checks, f"ESM TableS12 {rk} phi3", cell_text(row.cells[4]), rv["phi_3"]["mean"])
                check_val(checks, f"ESM TableS12 {rk} I12", cell_text(row.cells[5]), rv["I_12"]["mean"])
                check_val(checks, f"ESM TableS12 {rk} I23", cell_text(row.cells[6]), rv["I_23"]["mean"])
        # Audit ESM Table S11 (second-to-last table) against results/task4_ltt_selector.json
        ts11 = esm.tables[-2]
        for row in ts11.rows[1:]:
            r_lbl = cell_text(row.cells[0])
            nc = cell_text(row.cells[1])
            for rk, rv in d4["regimes"].items():
                if r_lbl.startswith(rk) and nc in rv["by_ncal"]:
                    b = rv["by_ncal"][nc]
                    check_val(checks, f"ESM TableS11 {rk} n={nc} EB_harm", cell_text(row.cells[4]), b["EB_LTT"]["harm_rate"])
                    check_val(checks, f"ESM TableS11 {rk} n={nc} Naive_harm", cell_text(row.cells[6]), b["Naive_ValMin"]["harm_rate"])
                    break

    # --- Strict-Reviewer Checks (Abstract <=250w, zero TODO, zero stale 0.0852, Refs [42]-[43], ESM Table S5 sync) ---
    abs_txt = next((accepted_text(p._p) for p in ms.paragraphs if "Multi-source evidence-fusion systems" in accepted_text(p._p)), "")
    abs_wc = len(abs_txt.split())
    checks.append((0 < abs_wc <= 250, "Strict: Abstract word count <= 250", f"words={abs_wc}"))
    checks.append(("[TODO" not in ms_full and "[TODO" not in esm_full, "Strict: Zero unresolved [TODO] markers in MS/ESM", "Checked full accepted prose"))
    checks.append(("0.0852" not in ms_full and "0.0852" not in esm_full, "Strict: Zero stale Satimage Cattaneo 0.0852 in MS/ESM", "Replaced by 0.0886"))
    checks.append(("[42] Maurer" in ms_full and "[43] Grabisch" in ms_full, "Strict: References [42] Maurer & Pontil and [43] Grabisch & Roubens present", "Checked MS References"))
    t5_2d_path = REPO_ROOT / "results/task2d_table5_cis.json"
    if t5_2d_path.exists():
        t5_2d = json.loads(t5_2d_path.read_text())
        esm_ts5 = esm.tables[4 + esm_off]
        for row in esm_ts5.rows[1:]:
            ml = cell_text(row.cells[0])
            if ml in t5_2d["C1_Symmetric_01"]:
                for ci, ck in enumerate(cost_keys, start=1):
                    check_val(checks, f"Strict ESM TableS5 sync {ml} {ck}", cell_text(row.cells[ci]), t5_2d[ck][ml]["mean"])

    # --- Revision 6 Polish Checks ---
    if args.check_rev6 or "Table 8:" in ms_full:
        checks.append(("Prepared for Information Fusion" not in ms_full, "Rev6: 'Prepared for Information Fusion' header line removed", "Checked MS"))
        checks.append(("left to future work" not in ms_full, "Rev6: Stale 2H/(H-1) 'left to future work' removed from Sec 4.2", "Checked MS"))
        checks.append(("Table 8:" in ms_full, "Rev6: Table 8 operational regime summary present in Sec 10", "Checked MS"))
        checks.append(("20/64" in ms_full and "36/64" in ms_full and "64/64" in ms_full, "Rev6: Raw 64-cell gate counts (20/64, 36/64, 64/64) present in Sec 8.3", "Checked MS"))
        checks.append(("none of Table 7's eight rows" in ms_full, "Rev6: Sec 8.4 explicitly notes 0/8 Table 7 rows for CMCH", "Checked MS"))
        checks.append(("Table S0:" in esm_full and "Table S8b:" in esm_full, "Rev6: ESM Table S0 index and Table S8b caption present", "Checked ESM"))
        # Verify ALL MS table captions (Tables 1, 2, 3, 4, 5, 5b, 6, 7, 8) sit ABOVE their tables
        b_ch = list(ms.element.body)
        tbl_els = [i for i, el in enumerate(b_ch) if el.tag == qn("w:tbl")]
        for t_idx, cap_p in zip(tbl_els, ["Table 1:", "Table 2:", "Table 3:", "Table 4:", "Table 5:", "Table 5b:", "Table 6:", "Table 7:", "Table 8:"]):
            c_idx = next((i for i, el in enumerate(b_ch) if el.tag == qn("w:p") and accepted_text(el).strip().startswith(cap_p)), None)
            checks.append((c_idx is not None and c_idx < t_idx and (t_idx - c_idx) <= 2, f"Rev6: {cap_p} caption directly above table", f"cap={c_idx}, tbl={t_idx}"))


    # --- Revision 7 Elsevier Standards, Figures, Booktabs Tables & Wording Checks ---
    if args.check_rev7:
        # 1. Abstract <= 250 words & EpsContam PA 5:2 significance wording
        checks.append(("0.0096" in abs_txt and "significantly beats CMCH at 5:2" in abs_txt,
                       "Rev7: Abstract explicitly states EpsContam PA significantly beats CMCH at 5:2 (Holm p = 0.0096)",
                       f"words={abs_wc}"))
        # 2. Zero raw e-0/e-1 scientific notation in MS body prose
        raw_e = re.findall(r"\b\d+\.?\d*e-\d+\b", ms_full)
        checks.append((len(raw_e) == 0, "Rev7: Zero raw e-notation in Manuscript prose (standardized to × 10⁻ⁿ)", f"found={raw_e}"))
        # 3. Elsevier figures: PDF + 600 dpi TIFF for Fig1-Fig4 and FigS1 + figures_alt_text.md
        from PIL import Image as _PILImg
        fig_root = REPO_ROOT / "figures"
        for fn in ["Fig1", "Fig2", "Fig3", "Fig4", "FigS1"]:
            pdf_f = fig_root / f"{fn}.pdf"
            tif_f = fig_root / f"{fn}.tif"
            checks.append((pdf_f.exists() and pdf_f.stat().st_size > 1000, f"Rev7: Vector PDF exists for {fn}", str(pdf_f.name)))
            dpi_ok = False
            dpi_val = None
            if tif_f.exists():
                with _PILImg.open(tif_f) as _im:
                    dpi_val = _im.info.get("dpi", (0, 0))
                    dpi_ok = dpi_val[0] >= 599 and dpi_val[1] >= 599
            checks.append((dpi_ok, f"Rev7: 600 dpi TIFF exists for {fn}", f"dpi={dpi_val}"))
        alt_ok = (REPO_ROOT / "figures_alt_text.md").exists() and (REPO_ROOT / "figures_alt_text.md").stat().st_size > 200
        checks.append((alt_ok, "Rev7: figures_alt_text.md exists", "Checked repo root"))
        # 4. Elsevier booktabs tables: zero cell shading, zero vertical borders, w:tblHeader on every MS & ESM table
        for d_lbl, d_obj in [("MS", ms), ("ESM", esm)]:
            n_shd = 0
            n_vb = 0
            n_no_hdr = 0
            for t in d_obj.tables:
                tbl_el = t._tbl
                # Check shading
                for shd in tbl_el.findall(".//" + qn("w:shd")):
                    fill = shd.get(qn("w:fill"), "")
                    if fill and fill.lower() not in ("auto", "ffffff", "clear"):
                        n_shd += 1
                # Check vertical borders
                for side in ("left", "right", "insideV"):
                    for b in tbl_el.findall(".//" + qn(f"w:{side}")):
                        if b.get(qn("w:val"), "none") not in ("none", "nil"):
                            n_vb += 1
                # Check repeat header
                first_tr = tbl_el.find(qn("w:tr"))
                if first_tr is None or first_tr.find("./" + qn("w:trPr") + "/" + qn("w:tblHeader")) is None:
                    n_no_hdr += 1
            checks.append((n_shd == 0, f"Rev7: Zero shaded cells across all {len(d_obj.tables)} {d_lbl} tables", f"shaded={n_shd}"))
            checks.append((n_vb == 0, f"Rev7: Zero vertical borders across all {len(d_obj.tables)} {d_lbl} tables", f"vertical_borders={n_vb}"))
            checks.append((n_no_hdr == 0, f"Rev7: Repeat header (w:tblHeader) on all {len(d_obj.tables)} {d_lbl} tables", f"missing_hdr={n_no_hdr}"))
        # 5. Table 8 conciseness (max cell <= 115 chars) & Fig4 full-cluster Satimage 0.0313 in caption
        t8_max = max(len(cell_text(c)) for r in ms.tables[8].rows for c in r.cells)
        checks.append((t8_max <= 115, "Rev7: Table 8 cells concise (<=115 chars)", f"max_chars={t8_max}"))
        checks.append(("0.0313" in ms_full and "Figure S1:" in esm_full, "Rev7: Fig 4 Satimage 0.0313 caption & ESM Figure S1 embedded", "Checked MS/ESM"))

    n_pass = sum(1 for ok, _, _ in checks if ok)
    n_fail = sum(1 for ok, _, _ in checks if not ok)

    report_lines = [
        "# Verification Report — Information Sciences",
        "",
        f"- **Manuscript audited**: `{ms_path.name}`",
        f"- **ESM audited**: `{esm_path.name}`",
        f"- **Total automated checks**: {len(checks)}",
        f"- **Passed**: {n_pass}",
        f"- **Failed**: {n_fail}",
        f"- **Gate-2 `tables_1_2_max_abs_diff`**: `{g2_diff}`",
        "",
        "## Check Breakdown",
        "",
        "| Status | Check | Detail |",
        "| :-: | :--- | :--- |",
    ]
    for ok, lbl, det in checks:
        report_lines.append(f"| {'PASS' if ok else 'FAIL'} | {lbl} | {det} |")

    if args.report:
        args.report.write_text("\n".join(report_lines) + "\n", encoding="utf-8")
        print(f"VERIFICATION SUMMARY: {n_pass}/{len(checks)} PASSED, {n_fail} FAILED -> {args.report}")
    else:
        print(f"VERIFICATION SUMMARY: {n_pass}/{len(checks)} PASSED, {n_fail} FAILED")
    if n_fail > 0:
        print("\nFAILURES:")
        for ok, lbl, det in checks:
            if not ok:
                print(f"  [FAIL] {lbl}: {det}")
        sys.exit(1)


if __name__ == "__main__":
    main()
