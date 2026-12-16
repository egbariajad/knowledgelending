# Knowledge lending across a change of formulation

Code and results for the report *Knowledge Lending Across Stages of Problem Reformulation*, Sections 2.3 and 2.5–2.7.

An old model predicts an outcome from three current measurements (formulation F1). The formulation is then revised by adding one family of new variables: the entity's past outcomes or past measurements, its peer group, or its market (F2). Fixed algorithms (Sec. 2.5) and an LLM agent (Sec. 2.6) test what the old model can lend to the new formulation.

## Layout

```
theory_and_panel_transfer/   Secs. 2.3 and 2.5
  panel_env/                 the simulator: 32 structured panels (8 mechanisms x 4 seeds) and 5 null panels
  panel_transfer.py          the old model, ranking candidate revisions, the four searches, limited data
  linear_theory.py           the Sec. 2.3 linear check
  report.py, run_all.py      write outputs/REPORT.md and outputs/data/*.json
agent_transfer/              Sec. 2.6: an LLM agent (gemma-4-31b-it through the Gemini API)
  prompts.py                 everything the agent sees, and the checks of its answers
  context.py                 the datasets, built with the Sec. 2.5 code
  experiments.py             the three experiments: ranking, building, end to end
  llm.py, config.py          the model call and the settings
  analyze.py                 writes outputs/REPORT.md and outputs/building_curves.csv
  outputs/<run>/             per run: the results (*.jsonl) and the settings (config.json)
figures.py                   draws the figures into report_figures/ (PNG, PDF and SVG)
```

## Where each result comes from

| Report | Results |
| --- | --- |
| Sec. 2.3 | [theory_and_panel_transfer/outputs/REPORT.md](theory_and_panel_transfer/outputs/REPORT.md), "Sec. 2.3" |
| Secs. 2.5.1-2.5.4, Table 1, Figs. 3-4, the limited-data figure | the same report, "Sec. 2.5.1" to "Sec. 2.5.4"; per dataset in `outputs/data/panel_results.json` |
| Sec. 2.6, Table 2 | [agent_transfer/outputs/REPORT.md](agent_transfer/outputs/REPORT.md), "Choosing a revision"; runs in `outputs/ranking/` |
| Table 3 (family supplied), Fig. 5a | the same report, "Building in the correct family"; runs in `outputs/building/` and `outputs/building_record_only/` |
| Table 3 (other rows), Fig. 5b | the same report, "End to end"; runs in `outputs/end_to_end/` |
| Sec. 2.7, Table 4 | the rows above |

In the agent code the building arms are `none` (no record), `model_info` (record only) and `model` (lent model). The end-to-end policies are `isolation`, `info_only` and `delayed` (blind choice with no record, record only, lent model), `selective` (errors shown) and `full` (errors and record shown). The agent runs are exploratory single-run pilots; `model_info` and `info_only` were added after the other runs.

## Reproduce

From the repository root, with Python 3.10:

```sh
python3 -m venv .venv && .venv/bin/python -m pip install -r requirements.txt
.venv/bin/python theory_and_panel_transfer/run_all.py     # about two minutes; --render-only rewrites REPORT.md only
.venv/bin/python agent_transfer/analyze.py                # the Sec. 2.6 report, from the saved runs
.venv/bin/python figures.py                               # Figs. 3, 4, 5a, 5b and the limited-data figure
```

Seeds and splits are fixed, so these reproduce the saved files exactly. The saved agent results were checked by replaying all 553 recorded model calls through this code, which reproduced every saved value; the response cache is not included. New agent runs call the model: set `GEMINI_API_KEY`, then run `agent_transfer/experiments.py` (see `--help`).
