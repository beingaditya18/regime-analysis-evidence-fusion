# Reproducibility Guide

1. **Environment**: Python 3.11+, dependencies listed in `requirements.txt` (`numpy==2.1.3`, `scipy==1.15.2`, `scikit-learn==1.9.1`, `matplotlib==3.10.1`, `python-docx==1.1.2`, `PyYAML==6.0`, `pillow>=10.0`, `pandas>=2.0`, `pytest>=8.0`).
2. **Run unit & theory tests** (`14/14` tests):
   ```bash
   pytest -v tests/
   ```
3. **Verify canonical JSONs, figures, and checksums**:
   ```bash
   python3 src/verify_manuscript_numbers.py --check-archive
   sha256sum -c SHA256SUMS.txt
   ```
   *(If auditing external Word `.docx` manuscript/ESM files locally, pass `--manuscript <path> --esm <path> --check-task2d --check-theory --check-rev6 --check-rev7`.)*
4. **Regenerate publication figures** (`figures/Fig1`–`Fig4`, `FigS1` in `.pdf`, 600 dpi `.tif`, `.png`, plus `figures_alt_text.md`):
   ```bash
   python3 src/generate_publication_figures.py
   ```
5. **Re-run tabular & real-text experiments**:
   - Download and SHA-256-verify the UCI / Occupancy datasets into `tabular_data/` before running `src/run_tabular_benchmark.py`, `src/run_v3_revision_experiments.py`, `src/run_task2c_item6_real_hull.py`, or `src/run_task2d_satimage_v3.py`:
     ```bash
     python3 scripts/fetch_tabular_data.py
     ```
   - For the VitaminC real-text benchmark and held-out stance diagnostics (requires `pyarrow` or `fastparquet` for parquet caching into `data_cache_vitaminc/`):
     ```bash
     python3 src/run_phase5_real_multidoc.py
     python3 src/run_phase5_heldout_stance_eval.py
     ```
6. **Canonical data paths**: Core canonical JSONs live in `results/original_canonical/`; extended ablation, sensitivity, and theoretical diagnostic JSONs live in `results/`. All scripts resolve paths relative to `REPO_ROOT` (`Path(__file__).resolve().parent.parent`).
