# DockSR

DockSR is a compact public repository for the paper *Selective Reliability Reveals Coverage Collapse and Risk Inflation in Protein-Ligand Docking under External Transfer*.

The repository is intentionally smaller than the original private workspace. It keeps the paper-facing code, compact archived inputs, and stable result tables needed to understand and reproduce the post-hoc selective reliability analyses without shipping the full 99 GB internal environment.

## Included scope

- `experiments/exp01_novelty_aware_risk_control`: core selective reliability analysis on archived docking outputs.
- `experiments/exp02_posex_failure_taxonomy`: compact archived external sample-level table used by downstream analyses.
- `experiments/exp03_verifier_reranker_baseline`: verifier baselines against raw docking and reliability-layer acceptance.
- `experiments/exp04_05_baselines_ablation`: stronger simple baselines, calibration ablations, and reviewer-facing threshold comparisons.
- `experiments/expF_stronger_shift_validation`: stronger-shift supporting analysis.
- `paper_assets/main_text_core`: compact manuscript-facing tables.
- `paper_assets/exp04_05`: compact paragraph and table assets for the exp04_05 manuscript package.

## Excluded scope

- raw PLINDER score shards and large benchmark caches
- nested upstream model repositories and checkpoints
- internal step-by-step orchestration artifacts
- chat logs, scratch files, backup scripts, and server-local reports
- manuscript PDFs and journal-specific submission wrappers

## Quick start

1. Create a Python environment and install the light public dependencies.
2. Run `python scripts/check_repo_closure.py` to verify that the public package is self-consistent.
3. Inspect the archived outputs first. Optional reruns can be launched experiment by experiment with the included scripts and configs.

Example commands:

```bash
pip install -r requirements.txt
python scripts/check_repo_closure.py
python experiments/exp01_novelty_aware_risk_control/scripts/run_experiment.py --config experiments/exp01_novelty_aware_risk_control/configs/default.yaml --output-dir experiments/exp01_novelty_aware_risk_control/outputs_rerun
python experiments/exp03_verifier_reranker_baseline/scripts/run_verifier_baselines.py --config experiments/exp03_verifier_reranker_baseline/configs/default.yaml
python experiments/exp04_05_baselines_ablation/scripts/run_exp04_05.py --config experiments/exp04_05_baselines_ablation/configs/default.yaml
python experiments/expF_stronger_shift_validation/scripts/run_expf.py --config experiments/expF_stronger_shift_validation/configs/default.yaml
```

## Claim boundaries

- Conclusions are model-dependent rather than universal.
- Novelty is proxy-based in the public package and should not be described as canonical novelty validation.
- The split-conformal-style baseline is a limited approximation and should not be described as a full conformal guarantee.
- The stronger-shift package is supporting evidence and not a second external benchmark.

More detailed manuscript mapping is provided in `docs/mapping_to_paper.md`.
EOF
cat > .gitignore << ' EOF ' 
__pycache__/
*.pyc
.pytest_cache/
.mypy_cache/
.ipynb_checkpoints/
.DS_Store
outputs_rerun/
outputs_recomputed/
*.log
*.tmp
EOF
cat > requirements.txt << ' EOF ' 
numpy>=1.24
pandas>=2.0
pyarrow>=14.0
PyYAML>=6.0
scikit-learn>=1.3
EOF
cat > docs/mapping_to_paper.md << ' EOF ' 
# Mapping to the Paper

## Main manuscript role

- `exp01_novelty_aware_risk_control`: post-hoc selective reliability layer on archived docking outputs.
- `exp04_05_baselines_ablation`: strongest reviewer-facing package for thresholding, naive `p_hat`, and limited split-conformal-style comparisons.

## Supplement or appendix role

- `exp03_verifier_reranker_baseline`: verifier baselines that clarify why simple verifier filtering does not remove the external transfer gap.
- `expF_stronger_shift_validation`: stronger-shift validation that supports the external transfer story without claiming a second external benchmark.
- `exp02_posex_failure_taxonomy`: archived external sample-level table used as an input layer for downstream supporting analyses.

## Main paper tables shipped here

- `paper_assets/main_text_core/table_thresholds.csv`
- `paper_assets/main_text_core/table_risk_control_plinder.csv`
- `paper_assets/main_text_core/table_risk_control_posex.csv`

## Compact writing assets shipped here

- `paper_assets/exp04_05/results_paragraph_en.md`
- `paper_assets/exp04_05/rebuttal_paragraph_en.md`
- `paper_assets/exp04_05/compact_main_table.md`
- `paper_assets/exp04_05/compact_main_table.tex`
EOF
cat > docs/reproducibility_scope.md << ' EOF ' 
# Public Reproducibility Scope

This repository is a curated public package built from a larger private workspace. It is designed to be understandable, lightweight, and manuscript-oriented.

Included assets are limited to:

- compact archived inputs needed by the selective reliability analyses
- stable result tables that support the current manuscript narrative
- the core experiment scripts that operate on those archived inputs
- paper-facing tables and concise writing assets for exp04_05

The public package intentionally excludes large raw datasets, private server logs, orchestration debris, and intermediate artifacts that do not improve manuscript-level reproducibility.
EOF
