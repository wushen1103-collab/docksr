# Compact Main Table

**Caption.** Main-test comparison at $\alpha=0.10$ between exp01 and stronger simple baselines in the public exp04_05 package.

| model | exp01_method | exp01_coverage | exp01_accepted_success | strongest_simple_baseline | simple_coverage | simple_accepted_success | naive_p_hat_coverage | naive_p_hat_accepted_success | conformal_coverage | conformal_accepted_success |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| vina | novelty_bin_threshold | 0.1231 | 1.0000 | raw_score_threshold | 0.1231 | 1.0000 | 0.0923 | 1.0000 | 0.1897 | 0.7027 |
| diffdock | novelty_bin_threshold | 0.6051 | 0.8305 | PoseBusters_only_threshold | 0.3077 | 0.9167 | 0.1949 | 0.9211 | 0.4923 | 0.8438 |

**Note.** `coverage` is the accepted fraction at the target acceptance rule, and `accepted_success` is the top-1 success rate within the accepted subset. The split-conformal-style line is a limited calibration-quantile approximation rather than a full conformal selective guarantee. This table reports only the `main_test` split and should not be read as a complete external-transfer summary.
