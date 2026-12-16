"""Run the Sec. 2.3 and 2.5 experiments (about three minutes) and write outputs/data/*.json and outputs/REPORT.md.
With --render-only, rewrite REPORT.md from the saved measurements."""
import json
import sys
from pathlib import Path

from linear_theory import run_linear_check
from panel_transfer import run_study
from report import write_report

OUT = Path(__file__).resolve().parent / "outputs"


def main():
    data = OUT / "data"
    if "--render-only" in sys.argv:
        linear, panel = (json.loads((data / f).read_text()) for f in ("linear_results.json", "panel_results.json"))
    else:
        linear, panel = run_linear_check(), run_study()
        data.mkdir(parents=True, exist_ok=True)
        for name, results in (("linear_results.json", linear), ("panel_results.json", panel)):
            (data / name).write_text(json.dumps(results, indent=1) + "\n")
    write_report(linear, panel, OUT / "REPORT.md")


if __name__ == "__main__":
    main()
