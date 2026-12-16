# Results for Section 2.6

Exploratory single-run pilots with gemma-4-31b-it through the Gemini API. Gains are in test R² over the old model F1. Intervals are 95% percentile bootstrap intervals over datasets; p-values are two-sided Wilcoxon signed-rank tests.

## Choosing a revision (Table 2)

32 structured and 5 null datasets. Rank of the correct candidate among ten (chance 5.5); Top-1 and Top-3: datasets in which it is first or among the first three. p_improve: the agent's probability that at least one candidate raises validation R² by 0.02; ROC AUC: how well it separates structured from null datasets.

| Shown | Mean rank | Top-1 | Top-3 | p_improve, structured | p_improve, null | ROC AUC |
| --- | --- | --- | --- | --- | --- | --- |
| none | 4.875 | 8/32 | 12/32 | 73.0 | 69.0 | 0.6781 |
| model | 5.344 | 7/32 | 12/32 | 67.8 | 56.0 | 0.7219 |
| errors | 3.344 | 9/32 | 21/32 | 64.5 | 16.0 | 0.9625 |
| both | 4.094 | 8/32 | 14/32 | 69.7 | 22.0 | 0.9969 |
| control | 5.062 | 8/32 | 13/32 | 65.8 | 65.0 | 0.5906 |

Planned comparisons of the mean rank (lower is better), Holm-adjusted across the five:

| Comparison | Mean difference [95% CI] | Wilcoxon p | Holm p | Better / equal / worse |
| --- | --- | --- | --- | --- |
| model − none | +0.47 [-0.06, +1.09] | 0.1611 | 0.3222 | 7 / 16 / 9 |
| errors − none | -1.53 [-2.59, -0.47] | 0.0126 | 0.0624 | 13 / 15 / 4 |
| both − none | -0.78 [-1.59, +0.03] | 0.0704 | 0.2111 | 13 / 15 / 4 |
| both − errors | +0.75 [+0.22, +1.28] | 0.0125 | 0.0624 | 3 / 17 / 12 |
| control − none | +0.19 [-0.09, +0.47] | 0.2217 | 0.3222 | 2 / 24 / 6 |

## Building in the correct family (Table 3, family supplied; Fig. 5a)

Arms: none (no record; starts from the intercept and refits everything), model_info (the written record of the old model, same start and operations as none; added after the other runs, so exploratory), model (the record, the fitted old model as the start, and the options to keep it fixed and add raw or net terms). Rounds below: rounds with a gain under −0.01 (in brackets: under 0), of 6 per dataset. auc: the mean share of the available gain reached over rounds 1–6, the originally specified outcome.

| Arm | Datasets | auc | Final gain | Rounds below | All old terms in round 1 |
| --- | --- | --- | --- | --- | --- |
| none | 8 | 0.418 | 0.168 | 3 (8) | 0 |
| model_info | 8 | 0.660 | 0.259 | 0 (6) | 8 |
| model | 8 | 0.669 | 0.271 | 0 (0) | 8 |

| Comparison | Metric | Mean difference [95% CI] | Wilcoxon p | Better / equal / worse |
| --- | --- | --- | --- | --- |
| model_info − none | auc | +0.241 [+0.094, +0.405] | 0.0156 | 7 / 0 / 1 |
| model_info − none | final_gain | +0.091 [+0.034, +0.162] | 0.0156 | 7 / 0 / 1 |
| model − model_info | final_gain | +0.012 [-0.014, +0.045] | 0.6002 | 3 / 2 / 3 |

## End to end: choosing a family, then building in it (Table 3, other rows; Fig. 5b)

8 structured datasets, one per mechanism. Policies (shown while choosing, shown while building): isolation (none, none), delayed (none, model), selective (errors, model), full (both, model), info_only (none, model_info). isolation, delayed and info_only share one blind choice. Fixed search: the net-form search of Sec. 2.5 in the correct family and in the chosen family.

| Policy | Correct family | Final gain | Rounds below (of 48) | Ends below, wrong family | Fixed search, correct family | Fixed search, chosen family |
| --- | --- | --- | --- | --- | --- | --- |
| isolation | 2/8 | 0.057 | 24 (32) | 3/6 | 0.370 | 0.118 |
| delayed | 2/8 | 0.115 | 0 (7) | 0/6 | 0.370 | 0.118 |
| selective | 3/8 | 0.157 | 0 (7) | 0/5 | 0.370 | 0.161 |
| full | 4/8 | 0.165 | 0 (6) | 0/4 | 0.370 | 0.207 |
| info_only | 2/8 | 0.117 | 1 (15) | 0/6 | 0.370 | 0.118 |

Comparisons of the final gain; the first three were planned and are Holm-adjusted across the three:

| Comparison | Mean difference [95% CI] | Wilcoxon p | Holm p | Better / equal / worse |
| --- | --- | --- | --- | --- |
| delayed − isolation | +0.057 [+0.024, +0.090] | 0.0078 | 0.0234 | 8 / 0 / 0 |
| selective − delayed | +0.042 [+0.000, +0.127] | 0.3173 | 0.6346 | 1 / 7 / 0 |
| selective − full | -0.008 [-0.025, +0.000] | 0.3173 | 0.6346 | 0 / 7 / 1 |
| info_only − isolation | +0.060 [+0.025, +0.094] | 0.0078 | — | 8 / 0 / 0 |
| delayed − info_only | -0.002 [-0.006, +0.000] | 0.4631 | — | 2 / 2 / 4 |
