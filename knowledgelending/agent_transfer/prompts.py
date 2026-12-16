"""Everything the agent sees (the prompts, the record of the old model, the summary of its errors, the feedback) and
the checks of its answers."""
import json
import re
import zlib

import numpy as np

import context
from config import B_MAX_TERMS
from context import study

# In the data, m holds the units of the unit's market that belong to other groups (the unit and its peers excluded).
MARKET_UNITS = "the other units in the unit's market that are not its peers"

SYSTEM_PROMPT = "You are a careful data scientist working on a prediction problem. Follow the instructions exactly. Answer with one JSON object and nothing else."

A1_PROMPT = """THE PROBLEM
A dataset follows {n_units} units over {n_steps} time steps. At every time step each unit has one outcome y and three measured variables x1, x2 and x3. The goal is to predict y on held-out data. Predictions are scored by R^2, the share of the variance of y that they explain.

Besides a unit's own current x1, x2 and x3, the dataset holds four other kinds of information about each unit at each time step:
{kind_lines}

THE CURRENT FORMULATION
So far the problem has been formulated as a static one: y is predicted from the unit's own current x1, x2 and x3 only.

{knowledge_block}

YOUR TASK
The formulation can be changed by adding one new kind of information. There are ten candidate formulations, listed below in random order. Each keeps the current variables and adds the features described.

{candidate_lines}

Every candidate will be evaluated in the same fixed way. A model with the current variables and the candidate's features is fitted, and its R^2 on validation data is compared with that of the static formulation. A candidate counts as an improvement if it raises validation R^2 by at least 0.02.

Rank all ten candidates, from the one you would try first to the one you would try last. Also give the probability, from 0 to 100, that at least one of the ten is an improvement.

Answer with one JSON object with exactly these fields:
"reasoning": two to four sentences explaining your ranking;
"ranking": a list of the ten candidate letters, first to last, each letter exactly once;
"p_improve": an integer from 0 to 100."""

KIND_LINES = [  # base order: own earlier x-values, peers, market, own earlier outcomes
    "- the unit's own x1, x2 and x3 at earlier time steps",
    "- the current x1, x2 and x3 of the unit's peers",
    "- the current x1, x2 and x3 of " + MARKET_UNITS,
    "- the unit's own outcomes y at earlier time steps",
]

CAND_LINES = {  # Part 4, by catalog framework; {v} is the catalog entry's source_var
    "covariate_lag": "Add the unit's own earlier {v}: its value 1, 2 and 3 steps ago and its average over the last 9 steps.",
    "peer_group": "Add the current average of {v} across the unit's peers.",
    "market_context": "Add the current average of {v} across " + MARKET_UNITS + ".",
    "outcome_ar": "Add the unit's own earlier outcomes y: their average over all earlier steps and the most recent one.",
}

A1_SCHEMA = json.loads("""{"type": "object",
 "properties": {
   "reasoning": {"type": "string"},
   "ranking": {"type": "array", "items": {"type": "string", "enum": ["A","B","C","D","E","F","G","H","I","J"]}},
   "p_improve": {"type": "integer"}},
 "required": ["reasoning", "ranking", "p_improve"],
 "additionalProperties": false}""")

B_PROMPT = """THE PROBLEM
A dataset follows {n_units} units over {n_steps} time steps. At every time step each unit has one outcome y and three measured variables x1, x2 and x3. The goal is to predict y on held-out data. Predictions are scored by R^2, the share of the variance of y that they explain.

THE NEW FORMULATION
The problem was first formulated as a static one, in which y is predicted from the unit's own current x1, x2 and x3 only. It has now been reformulated. In addition to x1, x2 and x3, these new features are available for each unit at each time step:
{feature_lines}

{knowledge_block}

YOUR TASK
Build the best model you can in the new formulation. You have six rounds. In each round you submit one model. It is fitted by least squares on the fitting data, and you are told its R^2 on validation data. After the sixth round, the submitted model with the highest validation R^2 is scored on held-out test data.

A model is a list of terms. An intercept is always included. The allowed terms are:
- old terms: x1, x2, x3, x1^2, x2^2, x3^2, x1*x2, x1*x3, x2*x3;
- new terms: a new feature (for example z1), its square (z1^2), or its product with an old variable (x1*z1, x2*z1, x3*z1).
A model may contain at most eight terms.

{mode_paragraph}

Answer with one JSON object with exactly these fields:
"reasoning": one to three sentences;
{mode_field_lines}
"terms": the list of terms in your model for this round."""

FEATURE_TEXT = {  # Part 5, "The new features", by expression form; {x} is x1, x2 or x3
    "h": "the unit's own {x}, {k} steps ago",
    "mean(h": "the average of the unit's own {x} over the last {w} steps",
    "mean(p": "the current average of {x} across the unit's peers",
    "mean(m": "the current average of {x} across " + MARKET_UNITS,
    "mean(y_past)": "the average of all the unit's own earlier outcomes y",
    "mean(y_past[-20:])": "the average of the unit's own last 20 outcomes y",
    "y_past[-1]": "the unit's own most recent earlier outcome y",
}

MODE_PARAGRAPH = """The earlier model in the record above can be used in two ways. Choose one with the field "mode":
- "fit_all": all terms in your list are fitted together from the data. The earlier model is not used, although you may include any of its terms in your list.
- "keep_old_model": the earlier model's predictions are kept exactly as they are, and the terms in your list are fitted to what it leaves unexplained. In this mode your list may contain new terms only. You also set the field "net". With "net": true, each new feature is first replaced by the part of it that x1, x2 and x3 do not linearly predict. With "net": false, the new features are used as they are."""

MODE_FIELD_LINES = """"mode": "fit_all" or "keep_old_model";
"net": true or false (used only with "keep_old_model"; give false with "fit_all");"""

B_SCHEMA = json.loads("""{"type": "object",
 "properties": {
   "reasoning": {"type": "string"},
   "mode": {"type": "string", "enum": ["fit_all", "keep_old_model"]},
   "net": {"type": "boolean"},
   "terms": {"type": "array", "items": {"type": "string"}}},
 "required": ["reasoning", "mode", "net", "terms"],
 "additionalProperties": false}""")

FEEDBACK_VALID = "Round {t} result: validation R^2 = {val}. {best_sentence} Rounds left: {left}. Submit your next model in the same JSON format."

FEEDBACK_FAILED = "Round {t} produced no usable model. {best_sentence} Rounds left: {left}. Submit your next model in the same JSON format."

BEST_SUBMISSION = "Your best model so far is the one from round {t_best}, with validation R^2 = {best}."

BEST_OLD_MODEL = "Your best model so far is the earlier model, with validation R^2 = {best}."

BEST_CONSTANT = "None of your models beats a constant prediction yet."

REPAIR = "Your answer could not be used: {reason}. Send a corrected JSON object."

WITH_MODE = ("model",)     # the arm that may keep the old model fixed

# The knowledge blocks: what the agent is told about the earlier work on the old formulation
MODEL = """RECORD OF EARLIER WORK ON THIS PROBLEM
Earlier work used the static formulation. Terms were chosen by forward selection among x1, x2, x3, their squares and their pairwise products. A term was kept only if it raised validation R^2 by at least 0.005, and at most four terms were allowed.

The model it ended with has these coefficients: {coefs}.
Validation R^2 of this model: {val_r2}.
Terms in the order they were selected: {terms}.
Terms tried and not kept: {rejected}. {stop_sentence}
Size of each variable's contribution to the model's predictions (standard deviation of the sum of its terms): x1 {w1}, x2 {w2}, x3 {w3}."""

STOP_EARLY = "The search stopped because no other term raised validation R^2 by at least 0.005."

STOP_LIMIT = "The search stopped at its limit of four terms."

ERRORS = """RECORD OF EARLIER WORK ON THIS PROBLEM
Earlier work used the static formulation and fitted its best model. This record describes what that model left unexplained. The residual of a unit at a time step is its outcome y minus the model's prediction.

The model left {unexplained}% of the variance of y unexplained on the data it was fitted to.
Remaining dependence on current x1, x2, x3: all linear, squared and pairwise-product terms together explain {leftover}% of the residual variance.
Persistence within a unit over time: the correlation between a unit's residual and its own residual 1, 2 and 3 steps earlier is {ac1}, {ac2} and {ac3}.
Common movement across units: {time_share}% of the residual variance is shared by all units at the same time step (pure noise would give about {time_noise}%).
Stable differences between units: {unit_share}% of the residual variance is a constant level per unit (pure noise would give about {unit_noise}%)."""

BOTH_LINE = "What this model left unexplained. The residual of a unit at a time step is its outcome y minus the model's prediction."

CONTROL = """RECORD OF EARLIER WORK ON THIS PROBLEM
Earlier work used the static formulation. This record describes how that work was organised. It contains no results.

The data were received as one table per time step and combined into a single table with one row per unit and time step. Unit identifiers were replaced by consecutive integers, and time steps were numbered in order. Column names were shortened to y, x1, x2 and x3. The combined table was checked for duplicated rows and none were found. Rows were sorted by time step and then by unit, and the sorted table was saved under a new name so that the files as received stayed unchanged.

The data were then divided into one part for fitting, one part for validation and one part held out for final testing. The same division was used for every model. All models were fitted with the same software and the same settings, and each fit was run twice to confirm that it returned the same numbers. Every run was written to a log with its date, the list of terms in the model and the name of the data file it used. The log, the code and the combined table were stored in one folder so that any run could be repeated later. A short note at the top of the log explains the naming of the files and the order in which the scripts are run. Before each new piece of work the folder was copied, and the copy was given the date in its name."""


def error_numbers(ctx):
    """The summary of the old model's training residuals shown in the errors block."""
    r = ctx.old["resid_tr"]
    T, N = study.VISIBLE_FIT_END - study.WARMUP, ctx.n_units
    R = r.reshape(T, N)                      # rows: time steps, columns: units
    X, y = study.panel_xy(ctx.world, "visible", study.WARMUP, study.VISIBLE_FIT_END)
    unexplained = 100 * (r**2).sum() / ((y - y.mean())**2).sum()
    D = np.column_stack(list(study.static_terms(X).values()))
    leftover = 100 * max(0.0, study.r2(r, study.ols_pred(study.ols_fit(D, r), D)))
    ac = [np.corrcoef(R[k:].ravel(), R[:-k].ravel())[0, 1] for k in (1, 2, 3)]
    Rc = R - R.mean()
    tot = (Rc**2).sum()
    return {k: float(v) for k, v in dict(
        unexplained=unexplained, leftover=leftover, ac1=ac[0], ac2=ac[1], ac3=ac[2],
        time_share=100 * N * ((R.mean(axis=1) - R.mean())**2).sum() / tot,
        unit_share=100 * T * ((R.mean(axis=0) - R.mean())**2).sum() / tot,
        time_noise=100 * (T - 1) / (T * N - 1), unit_noise=100 * (N - 1) / (T * N - 1)).items()}


def knowledge_block(ctx, arm):
    if arm == "none":
        return None
    if arm == "control":
        return CONTROL
    old = ctx.old
    model = MODEL.format(
        coefs="; ".join([f"intercept {old['beta'][0]:+.3f}"] + [f"{t} {b:+.3f}" for t, b in zip(old["terms"], old["beta"][1:])]),
        val_r2=f"{old['val_r2']:.3f}",
        terms=", ".join(old["terms"]),
        rejected=", ".join(t for t in study.static_terms(np.zeros((1, 3))) if t not in old["terms"]),
        stop_sentence=STOP_EARLY if len(old["terms"]) < study.OLD_MAX_TERMS else STOP_LIMIT,
        w1=f"{old['var_weights'][0]:.3f}", w2=f"{old['var_weights'][1]:.3f}", w3=f"{old['var_weights'][2]:.3f}")
    if arm in ("model", "model_info"):       # model_info: the same record; the arm builds as "none" does
        return model
    e = error_numbers(ctx)
    errors = ERRORS.format(
        **{k: f"{e[k]:.1f}" for k in ("unexplained", "leftover", "time_share", "unit_share", "time_noise", "unit_noise")},
        **{k: f"{e[k]:+.2f}" for k in ("ac1", "ac2", "ac3")})
    if arm == "errors":
        return errors
    return model + "\n\n" + BOTH_LINE + "\n" + errors[errors.index("The model left"):]


# The order of kinds, candidates and features in each prompt is fixed by the dataset (repeat 0)
def _order(tag, world, n):
    return [int(i) for i in np.random.default_rng(zlib.crc32(f"{tag}:{world}:0".encode("utf-8"))).permutation(n)]


def kinds_order(world):
    return _order("K", world, 4)


def cand_order(world):
    return _order("A1", world, 10)


def feature_order(world, n):
    return _order("B", world, n)


def _fill(text, **values):
    # A value of None removes its placeholder with its line break and one blank line next to it.
    for k, v in values.items():
        text = re.sub(r"\{%s\}\n\n?" % k, "", text) if v is None else text.replace("{%s}" % k, str(v))
    return text


def _feature_text(f):
    if "y_past" in f:
        return FEATURE_TEXT[f]
    n = [int(s) for s in re.findall(r"\d+", f)]  # [k or w, j] for h forms, [j] for p and m forms
    text = FEATURE_TEXT[f[:f.index("[")]].format(x=f"x{n[-1] + 1}", k=n[0], w=n[0])
    return text.replace(" 1 steps ago", " 1 step ago")


def a1_prompt(ctx, arm):
    kinds = "\n".join(KIND_LINES[i] + (";" if n < 3 else ".") for n, i in enumerate(kinds_order(ctx.world)))
    cands = "\n".join(f"{'ABCDEFGHIJ'[k]}. " + CAND_LINES[study.CANDIDATES[i]["framework"]].format(v=context.source(i))
                      for k, i in enumerate(cand_order(ctx.world)))
    return _fill(A1_PROMPT, n_units=ctx.n_units, n_steps=ctx.n_steps, kind_lines=kinds,
                 knowledge_block=knowledge_block(ctx, arm), candidate_lines=cands)


def b_prompt(ctx, fctx, arm):
    feats = "\n".join(f"z{k + 1}: " + _feature_text(fctx.features[i])
                      for k, i in enumerate(feature_order(ctx.world, len(fctx.features))))
    return _fill(B_PROMPT, n_units=ctx.n_units, n_steps=ctx.n_steps, feature_lines=feats,
                 knowledge_block=knowledge_block(ctx, arm),
                 mode_paragraph=MODE_PARAGRAPH if arm in WITH_MODE else None,
                 mode_field_lines=MODE_FIELD_LINES if arm in WITH_MODE else None)


def b_schema(arm):
    s = json.loads(json.dumps(B_SCHEMA))
    if arm not in WITH_MODE:
        del s["properties"]["mode"], s["properties"]["net"]
        s["required"] = [k for k in s["required"] if k not in ("mode", "net")]
    return s


def b_feedback(arm, t, val_r2, best_round, best_val, rounds):
    if best_round >= 1:
        best = BEST_SUBMISSION.format(t_best=best_round, best=f"{best_val:.3f}")
    elif arm in WITH_MODE:
        best = BEST_OLD_MODEL.format(best=f"{best_val:.3f}")
    else:
        best = BEST_CONSTANT
    if val_r2 is None:
        return FEEDBACK_FAILED.format(t=t, best_sentence=best, left=rounds - t)
    return FEEDBACK_VALID.format(t=t, val=f"{val_r2:.3f}", best_sentence=best, left=rounds - t)


def repair_message(reason):
    return REPAIR.format(reason=reason)


# Checking the answers
LETTERS = list("ABCDEFGHIJ")
OLD_TERMS = ["x1", "x2", "x3", "x1^2", "x2^2", "x3^2", "x1*x2", "x1*x3", "x2*x3"]
SWAPPED = {"x2*x1": "x1*x2", "x3*x1": "x1*x3", "x3*x2": "x2*x3"}
MODES = ["fit_all", "keep_old_model"]


def _load(text):
    # Tolerance for Gemma: a leading Markdown fence marker and trailing backticks are stripped. Nothing else.
    t = re.sub(r"`+$", "", re.sub(r"^```(json)?", "", text.strip())).strip()
    try:
        obj = json.loads(t)
    except ValueError:
        return None
    return obj if isinstance(obj, dict) else None


def check_a1(text):
    obj = _load(text)
    if obj is None:
        return None, "it is not a valid JSON object"
    r = obj.get("ranking")
    if not isinstance(r, list) or len(r) != 10:
        return None, '"ranking" must be a list of exactly ten letters'
    if sorted(x.upper() if isinstance(x, str) else "" for x in r) != LETTERS:
        return None, '"ranking" must contain each of the letters A to J exactly once'
    p = obj.get("p_improve")
    if type(p) is not int or not 0 <= p <= 100:
        return None, '"p_improve" must be an integer from 0 to 100'
    return {"reasoning": obj.get("reasoning"), "ranking": [x.upper() for x in r], "p_improve": p}, None


def _normalise(term, n_features):
    t = term.replace(" ", "").lower()
    t = re.sub(r"^(z\d+)\*(x[123])$", r"\2*\1", t)
    t = SWAPPED.get(t, t)
    if t in OLD_TERMS:
        return t
    m = re.fullmatch(r"(?:x[123]\*)?z([1-9]\d*)|z([1-9]\d*)\^2", t)
    return t if m and int(m[1] or m[2]) <= n_features else None


def check_b(text, n_features, with_mode):
    obj = _load(text)
    if obj is None:
        return None, "it is not a valid JSON object"
    mode, net = "fit_all", False
    if with_mode:
        mode = obj.get("mode")
        if mode not in MODES:
            return None, '"mode" must be "fit_all" or "keep_old_model"'
    terms_agent = obj.get("terms")
    if not isinstance(terms_agent, list) or not 1 <= len(terms_agent) <= B_MAX_TERMS:
        return None, f'"terms" must be a list of 1 to {B_MAX_TERMS} terms'
    terms = []
    for t in terms_agent:
        n = _normalise(t, n_features) if isinstance(t, str) else None
        if n is None:
            return None, f"the term {json.dumps(t)} is not allowed"
        if n in terms:
            return None, f"the term {json.dumps(t)} is repeated"
        if mode == "keep_old_model" and n in OLD_TERMS:
            return None, f'with "keep_old_model" the list may contain new terms only, and {json.dumps(t)} is an old term'
        terms.append(n)
    if mode == "keep_old_model":
        net = obj.get("net")
        if not isinstance(net, bool):
            return None, '"net" must be true or false'
    return {"reasoning": obj.get("reasoning"), "mode": mode, "net": net, "terms_agent": terms_agent, "terms": terms}, None


def term_key(term, feats):
    m = re.fullmatch(r"(x[123]\*)?z(\d+)(\^2)?", term)
    return term if m is None else f"{m[1] or ''}z[{feats[int(m[2]) - 1]}]{m[3] or ''}"
