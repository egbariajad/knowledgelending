# Results for Sections 2.3 and 2.5

32 simulated panels (8 mechanisms, 4 seeds each) and 5 null panels. Each panel has 432 training rows (the old model's), 4,800 validation rows and 4,800 test rows. Gains are in test R² over the old model F1. The gain ratio divides a search's final gain by the full refit's final gain on the same dataset. Per-dataset values are in `data/panel_results.json`; the paper's Figs. 3 and 4 are drawn from them by `figures.py` at the repository root.

## Sec. 2.3: linear check

The raw form keeps 1 − ρ² of the full refit's gain in population R². Simulated with six standard normal inputs, 4,000 rows and 1,000 repetitions per ρ:

| ρ | 1 − ρ² | Simulated |
| --- | --- | --- |
| 0.0 | 1.000 | 1.000 |
| 0.1 | 0.990 | 0.990 |
| 0.2 | 0.960 | 0.960 |
| 0.3 | 0.910 | 0.910 |
| 0.4 | 0.840 | 0.840 |
| 0.5 | 0.750 | 0.750 |
| 0.6 | 0.640 | 0.640 |
| 0.7 | 0.510 | 0.509 |
| 0.8 | 0.360 | 0.359 |
| 0.9 | 0.190 | 0.188 |

## Setup (Sec. 2.4)

Old model terms: x1, x1^2, x2 in all 32 datasets. Mean test R²: old model 0.523, full refit 0.880. Overlap |corr(z, x1)| on the validation rows in the 8 datasets built with overlap: 0.33 to 0.45.

## Sec. 2.5.1: the form of lending (Fig. 3)

| Old model kept fixed, new variables added | Mean gain ratio | Datasets ≥ 0.95 |
| --- | --- | --- |
| Raw form | 0.917 | 22/32 |
| Raw form minus its training mean | 0.929 | 24/32 |
| Net form | 0.990 | 32/32 |

Spearman correlation between the training overlap |corr(z, x1)| and the raw form's shortfall 1 − ratio: 0.75. The datasets in which the raw form ends below 0.95:

| Dataset | Mechanism | Training overlap | Validation overlap | Raw | Net |
| --- | --- | --- | --- | --- | --- |
| v3m04 | lag_x1 | 0.53 | 0.43 | 0.596 | 0.999 |
| v3m06 | peer_x1 | 0.43 | 0.38 | 0.723 | 0.996 |
| v3m10 | ar_anchor | 0.38 | 0.03 | 0.477 | 0.977 |
| v3m12 | lag_x1 | 0.39 | 0.45 | 0.946 | 0.967 |
| v3m14 | peer_x1 | 0.34 | 0.36 | 0.920 | 0.971 |
| v3m18 | ar_anchor | 0.16 | 0.01 | 0.887 | 0.999 |
| v3m20 | lag_x1 | 0.48 | 0.35 | 0.777 | 0.996 |
| v3m22 | peer_x1 | 0.40 | 0.33 | 0.666 | 0.985 |
| v3p04 | lag_x1 | 0.46 | 0.44 | 0.626 | 0.954 |
| v3p06 | peer_x1 | 0.20 | 0.34 | 0.930 | 0.988 |

## Sec. 2.5.2: the search path (Fig. 4)

| Search | Mean gain, step 0 | Step 1 | Step 2 | Step 8 | Lowest gain, steps 1–8 | Mean steps to 95%¹ | Never reached |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Starting again | -0.538 | -0.222 | +0.011 | +0.355 | -0.370 | 5.19 | 1 |
| Lent model, raw form | +0.000 | +0.263 | +0.311 | +0.329 | +0.084 | 3.88 | 10 |
| Lent model, net form | +0.000 | +0.274 | +0.333 | +0.353 | +0.134 | 1.91 | 0 |
| Full refit | +0.000 | +0.277 | +0.336 | +0.357 | +0.129 | 1.94 | 0 |

¹ A search that does not reach 95% of the full refit's gain within eight steps counts as 9. Starting again is below the old model in 32, 31, 16, 0 of 32 datasets at steps 0, 1, 2 and 3.

## Sec. 2.5.3: limited new data (Table 1)

The true new feature z is supplied and the terms are fixed. Each value averages 30 draws of n new labelled rows. Starting again refits nine terms (x1, x2, x3, their squares, z, z², x1·z) on the new rows; the leaner refit refits the three old terms and z, z², x1·z; the net form keeps the old model fixed and fits the net z, its square and its product with x1, with the overlap estimated on the 432 old rows or on the n new rows.

| New rows | Net better than starting again: overlap from old rows | overlap from new rows only | Mean difference in test R² | Mean R²: starting again | leaner refit | net form | Net better than leaner refit |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 24 | 32 | 11 | +0.089 | 0.754 | 0.812 | 0.844 | 32 |
| 48 | 32 | 1 | +0.020 | 0.848 | 0.861 | 0.868 | 27 |
| 96 | 26 | 1 | +0.003 | 0.871 | 0.876 | 0.875 | 15 |
| 200 | 17 | 1 | -0.002 | 0.880 | 0.882 | 0.878 | 6 |
| 500 | 5 | 1 | -0.004 | 0.884 | 0.884 | 0.880 | 1 |
| 1500 | 0 | 1 | -0.005 | 0.885 | 0.886 | 0.881 | 0 |

The new feature is built from past outcomes in 8 datasets and from covariates only in 24.

## Sec. 2.5.4: identifying the revision

Ten candidate revisions, one correct. The residual score is how well a candidate's features predict the old model's training residuals (four contiguous folds); the reliance score ranks candidates by the old model's variable contributions. Chance mean rank: 5.5.

| Source of the hidden influence | Datasets | Mean rank, residual score | Mean rank, old model's reliance |
| --- | --- | --- | --- |
| x1 | 8 | 1.00 | 2.61 |
| x3 | 16 | 1.00 | 8.80 |
| Past outcomes | 8 | 1.00 | 5.50 |

x1 is the old model's largest contribution in 7 of the 8 x1-source datasets (reliance rank 2.2; 5.5 when x1 is second).

Ranking by the validation gain of each candidate fitted directly also puts the correct one first in 32/32 datasets. In the 5 null panels the largest validation gain is -0.0010, so no candidate reaches the 0.02 needed to be accepted.
