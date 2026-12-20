# When Does Dependence-Aware Evidence Fusion Help?

> **A Regime Analysis of Dependence Correction, Conflict Gating, and Credal Decision-Making** (*Information Sciences*, Elsevier — Code, Data & Figure Archive)

## Authors
- **Aditya Mandloi** *(First & Corresponding Author)* — School of Data Science and Forecasting, Devi Ahilya Vishwavidyalaya (DAVV), Indore, India
- **Ashok Kumar Gupta** — School of Data Science and Forecasting, Devi Ahilya Vishwavidyalaya (DAVV), Indore, India

## Overview & Key Empirical Findings
This repository archives the core evidence-fusion implementation, reproducible benchmark pipelines, unit and theory tests, canonical JSON outputs, and publication figures accompanying our *Information Sciences* submission.

- **Stage-1 dependence correction is the dominant driver under echo correlation**: Lowers controlled-binary AURC from `0.1636` (naive summation) to `0.0397` (`96.1%` of the naive-to-CMCH gain) and prevents asymmetric-loss collapse on VitaminC Wikipedia revision bundles (`1.4017` to `0.5920–0.6516`). Exact 3-stage Shapley attribution reveals strong Stage 1 × Stage 2 substitution (`I_12 ∈ [-0.3024, -0.0733]`).
- **Classical belief rules and scalar gates match or outperform CMCH under symmetric 0–1 loss and clean detectors**: CMCH achieves the lowest mean AURC in `0/16` clean-detector cells, `0/10` UCI tabular configurations, and `0/8` real-world asymmetric/symmetric summary benchmarks. Across the 64-cell noise map, CMCH's Holm wins drop from `27/64` (GradedGate) to `6/64` (SoftGate, which wins `15/64`) and `0/64` (LearnedGate, which wins `64/64`); raw gate mean AURC is at or below CMCH in `20/64` (GradedGate), `36/64` (SoftGate), and `64/64` (LearnedGate) cells.
- **High-asymmetry K = 4 gains require an external conflict signal and are matched or beaten by equal-budget alternatives**: Under `5:2` and `10:3` costs with a `5%`-error external signal, CMCH outperforms Cattaneo-2011 (`Holm p = 0.0067, 0.0043`), GradedGate (`6.1 × 10⁻⁶, 1.0 × 10⁻⁷`), DS, and Stage-1, yet equal 9-point budget Huber ε-contamination (`0.2924, 0.3768`) significantly beats CMCH (`0.2960, 0.3789`) at `5:2` (`Holm p = 0.0096`) and edges below it at `10:3` (`p = 0.4110`), SoftGate (`0.2943, 0.3778`) matches CMCH, and gains over Cattaneo-2011/DS/Stage-1 vanish without an external signal (`Holm p ≥ 0.72`; detector-free non-identifiability and bounded-loss LTT do-no-harm selection limits).

## Verification & Reproduction
```bash
pip install -r requirements.txt
pytest -v tests/
python3 src/verify_manuscript_numbers.py --check-archive
sha256sum -c SHA256SUMS.txt
```
- **Unit & theory tests**: `14/14` passed (`tests/test_fusion_core.py`, `tests/test_task1_phase_boundary.py`, `tests/test_task2_derived_lambda.py`, `tests/test_task2b_and_task3.py`).
- **Archive integrity check**: Verifies canonical JSON outputs, `tabular_manifest.json`, `figures/Fig1`–`Fig4` & `FigS1` (`.pdf`, 600 dpi `.tif`, `.png`), and `figures_alt_text.md`.
- **Figures & public datasets**: Regenerate all publication figures via `python3 src/generate_publication_figures.py`, and fetch/SHA-256-verify public UCI/Occupancy `.npz` bundles via `python3 scripts/fetch_tabular_data.py` (see [REPRODUCIBILITY.md](REPRODUCIBILITY.md)).

## Repository Layout
- `src/`: Core fusion library (`fusion_core.py`), canonical experiment runners (`run_*.py`), publication figure generator (`generate_publication_figures.py`), and archive verification utility (`verify_manuscript_numbers.py`).
- `scripts/`: Public dataset downloader and SHA-256 verifier (`fetch_tabular_data.py`).
- `results/`: Canonical JSON outputs (`results/original_canonical/` plus all Phase B and Tasks 1–5 JSON files).
- `tests/`: Core and theory unit tests (`14/14` tests).
- `figures/`: Elsevier-compliant figures (`Fig1`–`Fig4`, `FigS1` as vector `.pdf`, 600 dpi `.tif`, and `.png`; alt text in `figures_alt_text.md`).
- `.zenodo.json`, `CITATION.cff`, `SHA256SUMS.txt`: Zenodo archival metadata, citation manifest, and SHA-256 checksums.

## License & Citation
- **License**: Code is released under the [MIT License](LICENSE); benchmark results and publication figures are released under CC BY 4.0.
- **Citation**: If you use this software, benchmark suite, or canonical outputs, please cite using [CITATION.cff](CITATION.cff) (or the corresponding Zenodo DOI upon archival release).
