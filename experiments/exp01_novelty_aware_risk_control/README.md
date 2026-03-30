# EXP01: Novelty-Aware Risk Control

This package contains the core post-hoc selective reliability analysis on archived docking outputs.

Public interpretation boundary:

- Treat novelty as a proxy signal rather than as canonical novelty validation.
- Use Vina and DiffDock as the primary interpretable model lines.
- Treat unimolv2 as a limited availability line in this public package.

Included outputs:

- `summary_main_metrics.csv`
- `summary_thresholds.csv`
- `summary_novelty_bin_metrics.csv`
- `method_comparison.csv`
- `local_plinder_novelty_proxy.csv`
- `external_novelty_proxy.csv`
