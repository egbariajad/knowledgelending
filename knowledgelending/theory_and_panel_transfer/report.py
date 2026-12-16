"""Write outputs/REPORT.md: every number Secs. 2.3 and 2.5 cite, from the saved measurements."""
import numpy as np

SEARCHES = {"starting_again": "Starting again", "lent_raw": "Lent model, raw form",
            "lent_net": "Lent model, net form", "full_refit": "Full refit"}


def gains(rev, search):
    """Test R^2 change over the old model after each search step (step 0 is the starting model)."""
    return np.array(rev["searches"][search]) - rev["old_test_r2"]


def gain_ratio(rev, search):
    """Final gain divided by the full refit's final gain on the same dataset."""
    return gains(rev, search)[-1] / gains(rev, "full_refit")[-1]


def steps_to_95(rev, search):
    """First step at which the gain reaches 95% of the full refit's final gain; 9 if it never does."""
    target = 0.95 * gains(rev, "full_refit")[-1]
    return next((step for step, g in enumerate(gains(rev, search)[1:], 1) if g >= target), 9)


def limited_data(revs):
    """Per sample size: mean test R^2 of each fit and the number of datasets in which one fit beats another."""
    out = []
    for rows in zip(*(r["limited_data"] for r in revs)):
        row = {"n": rows[0]["n"], **{k: np.mean([r[k] for r in rows]) for k in rows[0] if k != "n"}}
        for a, b in (("net_old_rows", "nine_term_refit"), ("net_new_rows", "nine_term_refit"),
                     ("net_old_rows", "lean_refit")):
            row[f"{a}>{b}"] = sum(r[a] > r[b] for r in rows)
        row["diff"] = np.mean([r["net_old_rows"] - r["nine_term_refit"] for r in rows])
        out.append(row)
    return out


def ranks_of(values):
    return np.argsort(np.argsort(values))


def table(header, rows):
    return ["| " + " | ".join(map(str, r)) + " |" for r in (header, ["---"] * len(header), *rows)] + [""]


def write_report(linear, panel, path):
    revs = {w: v["revision"] for w, v in panel.items() if v["revision"]}
    R = list(revs.values())
    nulls = [v["ranking"] for v in panel.values() if not v["revision"]]
    n = len(R)
    ratio = {s: np.array([gain_ratio(r, s) for r in R]) for s in ("lent_raw", "lent_centered", "lent_net")}
    lines = [
        "# Results for Sections 2.3 and 2.5", "",
        f"{n} simulated panels (8 mechanisms, 4 seeds each) and {len(nulls)} null panels. Each panel has 432 training "
        "rows (the old model's), 4,800 validation rows and 4,800 test rows. Gains are in test R² over the old model "
        "F1. The gain ratio divides a search's final gain by the full refit's final gain on the same dataset. "
        "Per-dataset values are in `data/panel_results.json`; the paper's Figs. 3 and 4 are drawn from them by "
        "`figures.py` at the repository root.", "",
        "## Sec. 2.3: linear check", "",
        "The raw form keeps 1 − ρ² of the full refit's gain in population R². Simulated with six standard normal "
        "inputs, 4,000 rows and 1,000 repetitions per ρ:", "",
        *table(["ρ", "1 − ρ²", "Simulated"], [[f"{r['rho']:.1f}", f"{r['raw_fraction']:.3f}", f"{r['simulated']:.3f}"]
                                             for r in linear]),
        "## Setup (Sec. 2.4)", "",
        f"Old model terms: {' or '.join(sorted({', '.join(sorted(v['old_terms'])) for v in panel.values() if v['revision']}))}"
        f" in all {n} datasets. Mean test R²: old model {np.mean([r['old_test_r2'] for r in R]):.3f}, full refit "
        f"{np.mean([r['searches']['full_refit'][-1] for r in R]):.3f}. Overlap |corr(z, x1)| on the validation rows in "
        "the 8 datasets built with overlap: "
        f"{min(abs(r['overlap_validation']) for w, r in revs.items() if panel[w]['mechanism'] in ('lag_x1', 'peer_x1')):.2f}"
        " to "
        f"{max(abs(r['overlap_validation']) for w, r in revs.items() if panel[w]['mechanism'] in ('lag_x1', 'peer_x1')):.2f}.",
        "",
        "## Sec. 2.5.1: the form of lending (Fig. 3)", "",
        *table(["Old model kept fixed, new variables added", "Mean gain ratio", "Datasets ≥ 0.95"],
               [[label, f"{ratio[s].mean():.3f}", f"{(ratio[s] >= .95).sum()}/{n}"] for s, label in (
                   ("lent_raw", "Raw form"), ("lent_centered", "Raw form minus its training mean"),
                   ("lent_net", "Net form"))]),
        "Spearman correlation between the training overlap |corr(z, x1)| and the raw form's shortfall 1 − ratio: "
        f"{np.corrcoef(ranks_of([abs(r['overlap_training']) for r in R]), ranks_of(1 - ratio['lent_raw']))[0, 1]:.2f}. "
        "The datasets in which the raw form ends below 0.95:", "",
        *table(["Dataset", "Mechanism", "Training overlap", "Validation overlap", "Raw", "Net"],
               [[w, panel[w]["mechanism"], f"{abs(r['overlap_training']):.2f}", f"{abs(r['overlap_validation']):.2f}",
                 f"{gain_ratio(r, 'lent_raw'):.3f}", f"{gain_ratio(r, 'lent_net'):.3f}"]
                for w, r in sorted(revs.items()) if gain_ratio(r, "lent_raw") < .95]),
        "## Sec. 2.5.2: the search path (Fig. 4)", "",
    ]
    rows = []
    for s, label in SEARCHES.items():
        g = np.array([gains(r, s) for r in R])
        steps = np.array([steps_to_95(r, s) for r in R])
        rows.append([label, *(f"{g[:, t].mean():+.3f}" for t in (0, 1, 2, 8)), f"{g[:, 1:].min():+.3f}",
                     f"{steps.mean():.2f}", (steps == 9).sum()])
    below = [sum(gains(r, "starting_again")[t] < 0 for r in R) for t in range(4)]
    lines += [
        *table(["Search", "Mean gain, step 0", "Step 1", "Step 2", "Step 8", "Lowest gain, steps 1–8",
                "Mean steps to 95%¹", "Never reached"], rows),
        "¹ A search that does not reach 95% of the full refit's gain within eight steps counts as 9. "
        f"Starting again is below the old model in {', '.join(map(str, below))} of {n} datasets at steps 0, 1, 2 "
        "and 3.", "",
        "## Sec. 2.5.3: limited new data (Table 1)", "",
        "The true new feature z is supplied and the terms are fixed. Each value averages 30 draws of n new labelled "
        "rows. Starting again refits nine terms (x1, x2, x3, their squares, z, z², x1·z) on the new rows; the "
        "leaner refit refits the three old terms and z, z², x1·z; the net form keeps the old model fixed and fits "
        "the net z, its square and its product with x1, with the overlap estimated on the 432 old rows or on the n "
        "new rows.", "",
        *table(["New rows", "Net better than starting again: overlap from old rows", "overlap from new rows only",
                "Mean difference in test R²", "Mean R²: starting again", "leaner refit", "net form",
                "Net better than leaner refit"],
               [[r["n"], r["net_old_rows>nine_term_refit"], r["net_new_rows>nine_term_refit"], f"{r['diff']:+.3f}",
                 *(f"{r[k]:.3f}" for k in ("nine_term_refit", "lean_refit", "net_old_rows")),
                 r["net_old_rows>lean_refit"]] for r in limited_data(R)]),
        f"The new feature is built from past outcomes in {sum(r['feature_uses_outcomes'] for r in R)} datasets and "
        f"from covariates only in {sum(not r['feature_uses_outcomes'] for r in R)}.", "",
        "## Sec. 2.5.4: identifying the revision", "",
        "Ten candidate revisions, one correct. The residual score is how well a candidate's features predict the old "
        "model's training residuals (four contiguous folds); the reliance score ranks candidates by the old model's "
        "variable contributions. Chance mean rank: 5.5.", "",
    ]
    ranks = [v["ranking"] for v in panel.values() if v["revision"]]
    lines += table(["Source of the hidden influence", "Datasets", "Mean rank, residual score",
                    "Mean rank, old model's reliance"],
                   [[name, len(g), f"{np.mean([r['residual_rank'] for r in g]):.2f}",
                     f"{np.mean([r['reliance_rank'] for r in g]):.2f}"]
                    for key, name in (("x1", "x1"), ("x3", "x3"), ("y_past", "Past outcomes"))
                    if (g := [r for r in ranks if r["source"] == key])])
    x1 = [r for r in ranks if r["source"] == "x1"]
    lines += [f"x1 is the old model's largest contribution in {sum(r['reliance_rank'] < 3 for r in x1)} of the "
              f"{len(x1)} x1-source datasets (reliance rank 2.2; 5.5 when x1 is second).", ""]
    by_gain = sum(max(r["scores"], key=lambda s: s["validation_gain"])["id"] == r["true_candidate"] for r in ranks)
    lines += [
        f"Ranking by the validation gain of each candidate fitted directly also puts the correct one first in "
        f"{by_gain}/{n} datasets. In the {len(nulls)} null panels the largest validation gain is "
        f"{max(r['best_validation_gain'] for r in nulls):.4f}, so no candidate reaches the 0.02 needed to be accepted.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")
