"""Every setting for Module 2 in one place. Shared definitions still come from src/common/definitions.py."""

import os

SEED = 7
CORES = max(1, min(8, os.cpu_count() or 1) - 2)   # leave two free: LightGBM crawls when it has to share a core
CORES = int(os.environ.get("SURGESIGHT_CORES", CORES))   # Colab runs nothing else, so the notebook may use every core
TARGETS = ("admissions", "occupancy")
QUANTILES = (0.1, 0.5, 0.9)                  # low, middle, high; the middle one is the forecast
COVERAGE_GOAL = QUANTILES[-1] - QUANTILES[0]  # the range should hold 80% of real values

# LightGBM settings. Bigger or slower models were tried on the validation rounds and gained under 0.5% of the error
# (docs/reports/m2_02_tuning.csv), so the smaller, faster setting stays.
LGBM = {
    "n_estimators": 250, "learning_rate": 0.05, "num_leaves": 63, "min_child_samples": 100,
    "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.7,
    "random_state": SEED, "n_jobs": CORES, "force_row_wise": True, "verbose": -1,
}
TUNING_GRID = {
    "current": {},
    "smaller trees": {"num_leaves": 31},
    "bigger trees": {"num_leaves": 127},
    "bigger trees, stronger leaves": {"num_leaves": 127, "min_child_samples": 400},
    "slower learning, more trees": {"learning_rate": 0.03, "n_estimators": 500},
}

# Clues a target must NOT use, and how much of the predicted change to believe. Found on the validation rounds
# (docs/reports/m2_02_design_choices.csv): two winters of history are too few to learn a season for COVID
# admissions. With the calendar clues the model expected the 2022 Omicron wave to come back every winter.
CALENDAR_CLUES = ("week_of_year", "month", "holiday_now", "holiday_h1", "holiday_h2", "holiday_h4")
NATIONAL_CLUES = ("national_admissions", "national_adm_change", "national_adm_growth",
                  "state_admissions", "state_adm_change")
LEFT_OUT = {("admissions", 1): CALENDAR_CLUES, ("admissions", 2): CALENDAR_CLUES,
            ("admissions", 4): CALENDAR_CLUES + NATIONAL_CLUES}
TRUST = {("admissions", 4): 0.6}             # everywhere else the full predicted change is used

# How the model describes a move (see gbm.py). Two averaged views beat any single one for admissions.
VIEWS = {"admissions": ("change from average", "growth"), "occupancy": ("change",)}

THRESHOLD_CHECKS = (0.80, 0.90)              # the plan's checks around PRESSURE_THRESHOLD
RELATIVE_QUANTILE = 0.90                     # "top 10% of the hospital's own history"
RELATIVE_MIN_WEEKS = 26                      # history needed before that rule means anything
FRESH_QUIET_WEEKS = 4                        # a fresh onset = pressure after this many weeks without it

BOOTSTRAP_ROUNDS = 500
