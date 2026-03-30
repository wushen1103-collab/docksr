# Results Paragraph

## Version A

The stronger-baseline audit supported a model-dependent interpretation rather than a universal one. On Vina at $\alpha=0.10$ on the main test split, the novelty-bin threshold matched the best raw-score threshold at accepted success 1.0000 and coverage 0.1231, exceeded naive `p_hat` coverage at the same accepted success (0.1231 vs 0.0923), and outperformed the limited split-conformal-style baseline in accepted success (1.0000 vs 0.7027). On DiffDock, higher accepted success from simple baselines appeared only with strong coverage collapse, so the correct interpretation is a tradeoff rather than blanket superiority.

## Version B

The stronger-baseline audit supported a model-dependent interpretation rather than a universal one. On Vina at $\alpha=0.10$ on the main test split, the exp01 novelty-bin threshold matched the best raw-score threshold at accepted success 1.0000 and coverage 0.1231. Relative to naive `p_hat` thresholding, exp01 preserved the same accepted success while increasing coverage from 0.0923 to 0.1231. The limited split-conformal-style baseline achieved higher coverage (0.1897) but substantially lower accepted success (0.7027), so it should be interpreted as a different tradeoff rather than as an equivalent selective method. On DiffDock, simple baselines reached higher accepted success only with a large coverage drop, from 0.6051 under exp01 to 0.3077 for the strongest simple baseline.
