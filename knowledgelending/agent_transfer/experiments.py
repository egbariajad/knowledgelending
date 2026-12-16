"""The three agent experiments of Sec. 2.6, one run per dataset and condition. Every model call goes through llm.ask.

  python experiments.py ranking      Table 2: rank ten candidate revisions (37 datasets, the five arms of config.A_ARMS)
  python experiments.py building     Table 3, family supplied: six building rounds in the correct family (8 datasets)
  python experiments.py end_to_end   Table 3, other rows: choose a family, then build in it (8 datasets and 1 null)"""
import argparse

import numpy as np

import config
import context
import llm
import prompts
from context import study

BUILDING_WORLDS = [w for w in study.PILOT_WORLDS if study.WORLDS[w][0] != "null"]     # one per mechanism
E2E_WORLDS = [f"v3m{i:02d}" for i in range(1, 9)] + ["v3m25"]                         # one per mechanism, one null


def rank(run_dir, world, arm):
    """One ranking call. rank_true is the position of the correct candidate in the agent's ranking."""
    ctx = context.get_context(world)
    meta = {"experiment": "A1", "world": world, "arm": arm, "round": 1}
    ans = llm.ask(run_dir, meta, [{"role": "user", "content": prompts.a1_prompt(ctx, arm)}], prompts.A1_SCHEMA,
                  prompts.check_a1)
    row = {"world": world, "arm": arm, "valid": ans["valid"], "invalid_reason": ans["invalid_reason"]}
    if ans["valid"]:
        letters = ans["parsed"]["ranking"]
        order = [prompts.cand_order(world)[prompts.LETTERS.index(ch)] for ch in letters]
        rank_true = None if ctx.true_idx is None else float(order.index(ctx.true_idx) + 1)
        row.update(rank_true=rank_true, hit1=float(rank_true is not None and rank_true <= 1),
                   hit3=float(rank_true is not None and rank_true <= 3), top1_id=study.CANDIDATES[order[0]]["id"],
                   top1_family=study.CANDIDATES[order[0]]["framework"], p_improve=ans["parsed"]["p_improve"],
                   ranking=letters)
    return row


def fit(f, old, mode, terms, net):
    """Fit one submission by least squares on the training rows; return its validation and test R^2."""
    if mode == "fit_all":
        pools, target, offsets = f.raw, f.ys[0], (0.0, 0.0)
    else:                                            # keep_old_model: fit the new terms to the old model's residuals
        pools, target, offsets = (f.net if net else f.raw), f.ys[0] - old["pred_tr"], (old["pred_va"], old["pred_te"])
    cols = [np.column_stack([d[t] for t in terms]) for d in pools]
    beta = study.ols_fit(cols[0], target)
    return tuple(float(study.r2(y, o + study.ols_pred(beta, c))) for y, o, c in zip(f.ys[1:], offsets, cols[1:]))


def build(run_dir, world, arm, family):
    """Six building rounds in `family`. The validation-best model so far is the one scored on the test rows."""
    ctx, f = context.get_context(world), context.family_context(world, family)
    old, with_mode = ctx.old, arm in prompts.WITH_MODE
    feats = [f.features[i] for i in prompts.feature_order(world, len(f.features))]
    best_round, best_val, best_test = (0, old["val_r2"], old["test_r2"]) if with_mode else (0, f.start_val, f.start_test)
    gcs = [context.gap_closed(world, best_test)]
    messages = [{"role": "user", "content": prompts.b_prompt(ctx, f, arm)}]
    rounds = []
    for t in range(1, config.B_ROUNDS + 1):
        meta = {"experiment": "B", "world": world, "arm": arm, "round": t}
        ans = llm.ask(run_dir, meta, messages, prompts.b_schema(arm),
                      lambda text: prompts.check_b(text, len(feats), with_mode))
        row, val = {"world": world, "arm": arm, "family": family, "round": t, "valid": ans["valid"],
                    "invalid_reason": ans["invalid_reason"]}, None
        if ans["valid"]:
            p = ans["parsed"]
            net = p["mode"] == "keep_old_model" and bool(p["net"])
            terms = [prompts.term_key(x, feats) for x in p["terms"]]
            val, test = fit(f, old, p["mode"], terms, net)
            if val > best_val + 1e-12:               # the earlier model wins ties
                best_round, best_val, best_test = t, val, test
            row.update(mode=p["mode"], net=net, terms=terms, val_r2=val, test_r2=test)
        gcs.append(context.gap_closed(world, best_test))
        rounds.append({**row, "best_round": best_round, "best_val": best_val, "best_test": best_test, "gc": gcs[-1]})
        if t < config.B_ROUNDS:
            if messages[-1]["role"] == "user":
                messages.append({"role": "assistant", "content": [{"text": ""}]})
            messages.append({"role": "user", "content": prompts.b_feedback(arm, t, val, best_round, best_val,
                                                                            config.B_ROUNDS)})
    run = {"world": world, "arm": arm, "family": family, **{f"gc_{t}": g for t, g in enumerate(gcs)},
           "auc": float(np.mean(gcs[1:])), "n_valid_rounds": sum(r["valid"] for r in rounds)}
    return rounds, run


def policy_row(world, policy, pick, built):
    """The gain over the old model after each building round, and what the fixed net-form search reaches in the true
    family and in the chosen family."""
    ctx = context.get_context(world)
    row = {"world": world, "policy": policy, "type": ctx.type, "valid": pick["valid"]}
    if not pick["valid"]:
        return row
    family, (rounds, _) = pick["top1_family"], built
    f1, f = ctx.old["test_r2"], context.family_context(world, family)
    start = f1 if config.E2E_POLICIES[policy][1] in prompts.WITH_MODE else f.start_test
    gains = [start - f1] + [r["best_test"] - f1 for r in sorted(rounds, key=lambda r: r["round"])]
    structured = ctx.type != "null"
    return {**row, "pick_family": family, "family_correct": family == ctx.true_family if structured else None,
            "p_improve": pick["p_improve"], "gains": gains, "final_gain": gains[-1],
            "rounds_below_f1": sum(g < -config.BELOW for g in gains[1:]), "ideal_gain_pick": f.ideal - f1,
            "ideal_gain_true": context.family_context(world, ctx.true_family).ideal - f1 if structured else None}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("experiment", choices=["ranking", "building", "end_to_end"])
    ap.add_argument("--run-name", help="folder under outputs/ (default: the experiment's name)")
    ap.add_argument("--arms", default="none,model,model_info", help="building arms, comma-separated")
    args = ap.parse_args()
    run_dir = config.OUTPUTS / (args.run_name or args.experiment)
    run_dir.mkdir(parents=True, exist_ok=True)
    if args.experiment == "ranking":
        jobs = [(w, a) for w in study.ALL_WORLDS for a in config.A_ARMS]
        llm.write_jsonl(run_dir / "a1_runs.jsonl", llm.run_parallel(lambda j: rank(run_dir, *j), jobs))
    elif args.experiment == "building":
        jobs = [(w, a) for w in BUILDING_WORLDS for a in args.arms.split(",")]
        results = llm.run_parallel(lambda j: build(run_dir, *j, context.get_context(j[0]).true_family), jobs)
        llm.write_jsonl(run_dir / "b_rounds.jsonl", [r for rounds, _ in results for r in rounds])
        llm.write_jsonl(run_dir / "b_runs.jsonl", [run for _, run in results])
    else:
        # Policies that show the agent the same thing in a phase share that phase's call, so comparisons are paired
        choose = sorted({(w, c) for w in E2E_WORLDS for c, _ in config.E2E_POLICIES.values()})
        picks = dict(zip(choose, llm.run_parallel(lambda j: rank(run_dir, *j), choose)))
        builds = sorted({(w, b, picks[(w, c)]["top1_family"]) for w in E2E_WORLDS
                         for c, b in config.E2E_POLICIES.values() if picks[(w, c)]["valid"]})
        built = dict(zip(builds, llm.run_parallel(lambda j: build(run_dir, *j), builds)))
        llm.write_jsonl(run_dir / "e2e_choose.jsonl", picks.values())
        llm.write_jsonl(run_dir / "e2e_build_rounds.jsonl", [r for rounds, _ in built.values() for r in rounds])
        llm.write_jsonl(run_dir / "e2e_runs.jsonl", [
            policy_row(w, p, picks[(w, c)], built.get((w, b, picks[(w, c)].get("top1_family"))))
            for w in E2E_WORLDS for p, (c, b) in config.E2E_POLICIES.items()])


if __name__ == "__main__":
    main()
