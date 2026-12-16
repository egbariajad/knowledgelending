"""Settings of the agent experiments (Sec. 2.6)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUTPUTS = ROOT / "outputs"
STUDY = ROOT.parent / "theory_and_panel_transfer"      # the datasets are built with the Sec. 2.5 code

MODEL = "gemma-4-31b-it"                               # through the Gemini API (package google-genai)
PROMPT_VERSION = "v1"
MAX_TOKENS = 8000
MAX_RETRIES = 6
TIMEOUT_S = 300.0
PARALLEL_RUNS = 10
RPM, TPM = 30, 16000                                   # requests and tokens per minute allowed by the API

# Choosing a revision (Table 2): what the agent is shown about the old model. The five comparisons were planned.
A_ARMS = ["none", "model", "errors", "both", "control"]
A_CONTRASTS = [["model", "none"], ["errors", "none"], ["both", "none"], ["both", "errors"], ["control", "none"]]

# Building a model in a given family (Table 3, Fig. 5): six rounds of at most eight terms
B_ROUNDS = 6
B_MAX_TERMS = 8

# End to end (Table 3): (shown while choosing, shown while building). info_only is the post-hoc record-only ablation.
E2E_POLICIES = {"isolation": ("none", "none"), "delayed": ("none", "model"), "selective": ("errors", "model"),
                "full": ("both", "model"), "info_only": ("none", "model_info")}
E2E_CONTRASTS = [["delayed", "isolation"], ["selective", "delayed"], ["selective", "full"]]   # planned
BELOW = 0.01                                           # a round is below the old model when its gain is under -0.01

BOOTSTRAP_SEED = 20261208
N_BOOTSTRAP = 10000
