"""Project-wide paths and constants."""
import os
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]

# Raw data location: shipped inside the project, resolved relative to this file so the
# project runs on any machine. Override with the ASTERIA_DATA_DIR environment variable.
DATA_DIR = Path(os.environ.get(
    "ASTERIA_DATA_DIR", PROJECT_DIR / "data" / "processed" / "asteria_student_data"))
DEV_DIR = DATA_DIR / "development dataset"
EVAL_DIR = DATA_DIR / "evaluation dataset"
TEMPLATE_PATH = DATA_DIR / "prediction_template.csv"
DICTIONARY_PATH = DATA_DIR / "data_dictionary.csv"

PROCESSED_DIR = PROJECT_DIR / "data" / "processed"
OUTPUT_DIR = PROJECT_DIR / "outputs"
FIG_DIR = OUTPUT_DIR / "figures"
for _d in (PROCESSED_DIR, OUTPUT_DIR, FIG_DIR):
    _d.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
TARGET = "TARGET"
ID = "SK_ID_CURR"


# Production modelling configuration: FIXED here, not read back from notebook 04.
# Notebook 04 tests these choices, but a from-scratch run showed that paired-CV effects of about
# +/-0.001 flip sign when the baseline (selected features / tuned parameters) shifts slightly.
# Feeding notebook 04's verdicts back into notebook 03 therefore made the pipeline path-dependent.
# Each setting is instead justified by mechanism or data correctness:
PRODUCTION = {
    "early_stopping": 300,      # safeguard: never harmful in any run; prevents unstable early stops
    "dedup_previous": True,     # data correctness (documented duplicates); performance-neutral
    "use_recency": False,       # no consistent gain in any run -> keep the simpler model
    "n_seeds": 1,               # seed bagging: inconsistent (+0.0003 / +0.0012) -> not adopted
    "te_cols": None,            # target encoding: no gain in any run
}
