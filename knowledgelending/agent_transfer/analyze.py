"""Every Sec. 2.6 number in the paper, from the saved runs: writes outputs/REPORT.md and outputs/building_curves.csv
(the curves of Fig. 5). The unit of analysis is the dataset; one run per dataset and condition."""
import csv
import json

import numpy as np
from scipy import stats

import config

OUT = config.OUTPUTS
STUDY = json.loads((config.STUDY / "outputs/data/panel_results.json").read_text())
STRUCTURED = {w for w, v in STUDY.items() if v["revision"]}


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def bootstrap_mean_ci(values):
    """Mean and 95% percentile bootstrap interval over datasets."""
    arr = np.asarray(values, dtype=float)
    idx = np.random.default_rng(config.BOOTSTRAP_SEED).integers(0, len(arr), size=(config.N_BOOTSTRAP, len(arr)))
    lo, hi = np.percentile(arr[idx].mean(axis=1), [2.5, 97.5])
    return float(np.mean(arr)), float(lo), float(hi)


def paired(a, b, higher_is_better=True):
    """a - b over the datasets both have: mean, bootstrap interval, two-sided Wilcoxon p, and better / equal / worse."""
    worlds = sorted(set(a) & set(b))
    d = np.array([a[w] - b[w] for w in worlds])
    mean, lo, hi = bootstrap_mean_ci(d)
    p = 1.0 if np.all(np.abs(d) <= 1e-12) else float(stats.wilcoxon(np.where(np.abs(d) <= 1e-12, 0.0, d)).pvalue)
    better, worse = (int(np.sum(d > 1e-12)), int(np.sum(d < -1e-12)))[::1 if higher_is_better else -1]
    return {"n": len(worlds), "mean": mean, "lo": lo, "hi": hi, "p": p, "better": better, "equal": len(d) - better - worse,
            "worse": worse}


def holm(ps):
    order, out, running = sorted(range(len(ps)), key=lambda i: ps[i]), [None] * len(ps), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(ps) - rank) * ps[i]))
        out[i] = running
    return out


def by_world(rows, key, name, field):
    return {r["world"]: float(r[field]) for r in rows if r[key] == name and r.get(field) is not None}


def fmt(c, digits=3):
    return f"{c['mean']:+.{digits}f} [{c['lo']:+.{digits}f}, {c['hi']:+.{digits}f}]"


def table(header, rows):
    return ["| " + " | ".join(map(str, r)) + " |" for r in (header, ["---"] * len(header), *rows)] + [""]


def ranking_section():
    rows = [r for r in read(OUT / "ranking/a1_runs.jsonl") if r["valid"]]
    nulls = {r["world"] for r in rows} - STRUCTURED
    lines = ["## Choosing a revision (Table 2)", "",
             f"{len(STRUCTURED)} structured and {len(nulls)} null datasets. Rank of the correct candidate among ten "
             "(chance 5.5); Top-1 and Top-3: datasets in which it is first or among the first three. p_improve: the "
             "agent's probability that at least one candidate raises validation R² by 0.02; ROC AUC: how well it "
             "separates structured from null datasets.", ""]
    out = []
    for arm in config.A_ARMS:
        rank = by_world(rows, "arm", arm, "rank_true")
        s, n = by_world(rows, "arm", arm, "p_improve"), {}
        n = {w: s.pop(w) for w in list(s) if w in nulls}
        sv, nv = [s[w] for w in sorted(s)], [n[w] for w in sorted(n)]
        auc = stats.mannwhitneyu(sv, nv).statistic / (len(sv) * len(nv))
        out.append([arm, f"{np.mean(list(rank.values())):.3f}",
                    *(f"{int(sum(by_world(rows, 'arm', arm, h).get(w, 0) for w in STRUCTURED))}/{len(STRUCTURED)}"
                      for h in ("hit1", "hit3")), f"{np.mean(sv):.1f}", f"{np.mean(nv):.1f}", f"{auc:.4f}"])
    lines += table(["Shown", "Mean rank", "Top-1", "Top-3", "p_improve, structured", "p_improve, null", "ROC AUC"], out)
    cs = [paired(by_world(rows, "arm", a, "rank_true"), by_world(rows, "arm", b, "rank_true"), higher_is_better=False)
          for a, b in config.A_CONTRASTS]
    lines += ["Planned comparisons of the mean rank (lower is better), Holm-adjusted across the five:", ""]
    lines += table(["Comparison", "Mean difference [95% CI]", "Wilcoxon p", "Holm p", "Better / equal / worse"],
                   [[f"{a} − {b}", fmt(c, 2), f"{c['p']:.4f}", f"{h:.4f}", f"{c['better']} / {c['equal']} / {c['worse']}"]
                    for (a, b), c, h in zip(config.A_CONTRASTS, cs, holm([c["p"] for c in cs]))])
    return lines


def span(world):
    """The gain available in the true family: the better final test R^2 of starting again and of the full refit,
    minus the old model's (as in context.gain_span)."""
    rev = STUDY[world]["revision"]
    return max(max(rev["searches"]["starting_again"][-1], rev["searches"]["full_refit"][-1]) - rev["old_test_r2"], 1e-6)


def building_section(curves):
    runs = read(OUT / "building/b_runs.jsonl") + read(OUT / "building_record_only/b_runs.jsonl")
    first = {(r["world"], r["arm"]): r for f in ("building", "building_record_only")
             for r in read(OUT / f / "b_rounds.jsonl") if r["round"] == 1}
    arms = ["none", "model_info", "model"]
    for r in runs:
        r["gains"] = [r[f"gc_{t}"] * span(r["world"]) for t in range(config.B_ROUNDS + 1)]
        r["final_gain"] = r["gains"][-1]
        rnd = first[(r["world"], r["arm"])]
        r["old_terms_in_round_1"] = rnd["valid"] and (rnd["mode"] == "keep_old_model"
                                                      or set(STUDY[r["world"]]["old_terms"]) <= set(rnd["terms"]))
    lines = ["## Building in the correct family (Table 3, family supplied; Fig. 5a)", "",
             "Arms: none (no record; starts from the intercept and refits everything), model_info (the written record "
             "of the old model, same start and operations as none; added after the other runs, so exploratory), model "
             "(the record, the fitted old model as the start, and the options to keep it fixed and add raw or net "
             f"terms). Rounds below: rounds with a gain under −{config.BELOW} (in brackets: under 0), of "
             f"{config.B_ROUNDS} per dataset. auc: the mean share of the available gain reached over rounds 1–6, the "
             "originally specified outcome.", ""]
    out = []
    for a in arms:
        mine = [r for r in runs if r["arm"] == a]
        curves += [["supplied", a, r["world"], *r["gains"]] for r in sorted(mine, key=lambda r: r["world"])]
        out.append([a, len(mine), f"{np.mean([r['auc'] for r in mine]):.3f}", f"{np.mean([r['final_gain'] for r in mine]):.3f}",
                    f"{sum(g < -config.BELOW for r in mine for g in r['gains'][1:])} "
                    f"({sum(g < 0 for r in mine for g in r['gains'][1:])})",
                    f"{sum(r['old_terms_in_round_1'] for r in mine)}"])
    lines += table(["Arm", "Datasets", "auc", "Final gain", "Rounds below", "All old terms in round 1"], out)
    lines += table(["Comparison", "Metric", "Mean difference [95% CI]", "Wilcoxon p", "Better / equal / worse"],
                   [[f"{a} − {b}", m, fmt(c), f"{c['p']:.4f}", f"{c['better']} / {c['equal']} / {c['worse']}"]
                    for a, b, m in (("model_info", "none", "auc"), ("model_info", "none", "final_gain"),
                                    ("model", "model_info", "final_gain"))
                    for c in [paired(by_world(runs, "arm", a, m), by_world(runs, "arm", b, m))]])
    return lines


def end_to_end_section(curves):
    rows = [r for r in read(OUT / "end_to_end/e2e_runs.jsonl") if r["valid"] and r["type"] != "null"]
    lines = ["## End to end: choosing a family, then building in it (Table 3, other rows; Fig. 5b)", "",
             f"{len({r['world'] for r in rows})} structured datasets, one per mechanism. Policies (shown while "
             "choosing, shown while building): " + ", ".join(f"{p} ({c}, {b})" for p, (c, b) in config.E2E_POLICIES.items()) + ". "
             "isolation, delayed and info_only share one blind choice. Fixed search: the net-form search of Sec. 2.5 "
             "in the correct family and in the chosen family.", ""]
    out = []
    for p in config.E2E_POLICIES:
        mine = [r for r in rows if r["policy"] == p]
        if p in ("isolation", "info_only", "delayed"):
            curves += [["chosen", p, r["world"], *r["gains"]] for r in sorted(mine, key=lambda r: r["world"])]
        wrong = [r for r in mine if not r["family_correct"]]
        out.append([p, f"{sum(r['family_correct'] for r in mine)}/{len(mine)}", f"{np.mean([r['final_gain'] for r in mine]):.3f}",
                    f"{sum(r['rounds_below_f1'] for r in mine)} ({sum(g < 0 for r in mine for g in r['gains'][1:])})",
                    f"{sum(r['final_gain'] < -config.BELOW for r in wrong)}/{len(wrong)}",
                    f"{np.mean([r['ideal_gain_true'] for r in mine]):.3f}", f"{np.mean([r['ideal_gain_pick'] for r in mine]):.3f}"])
    lines += table(["Policy", "Correct family", "Final gain", f"Rounds below (of {config.B_ROUNDS * len(mine)})",
                    "Ends below, wrong family", "Fixed search, correct family", "Fixed search, chosen family"], out)
    cs = [paired(by_world(rows, "policy", a, "final_gain"), by_world(rows, "policy", b, "final_gain"))
          for a, b in config.E2E_CONTRASTS + [["info_only", "isolation"], ["delayed", "info_only"]]]
    adjusted = holm([c["p"] for c in cs[:3]]) + [None, None]
    lines += ["Comparisons of the final gain; the first three were planned and are Holm-adjusted across the three:", ""]
    lines += table(["Comparison", "Mean difference [95% CI]", "Wilcoxon p", "Holm p", "Better / equal / worse"],
                   [[f"{a} − {b}", fmt(c), f"{c['p']:.4f}", "—" if h is None else f"{h:.4f}",
                     f"{c['better']} / {c['equal']} / {c['worse']}"]
                    for (a, b), c, h in zip(config.E2E_CONTRASTS + [["info_only", "isolation"], ["delayed", "info_only"]],
                                            cs, adjusted)])
    return lines


def main():
    curves = []
    lines = ["# Results for Section 2.6", "",
             f"Exploratory single-run pilots with {config.MODEL} through the Gemini API. Gains are in test R² over the "
             "old model F1. Intervals are 95% percentile bootstrap intervals over datasets; p-values are two-sided "
             "Wilcoxon signed-rank tests.", "",
             *ranking_section(), *building_section(curves), *end_to_end_section(curves)]
    (OUT / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    with open(OUT / "building_curves.csv", "w", newline="") as f:
        csv.writer(f, lineterminator="\n").writerows([["frame", "arm", "world", *(f"gain_{t}" for t in range(config.B_ROUNDS + 1))], *curves])


if __name__ == "__main__":
    main()
