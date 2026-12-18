"""Which clues help? (Research question 1) Two views: SHAP, and what is lost when a family is taken away."""

import numpy as np
import pandas as pd

from src.models import gbm
from src.models.config import SEED
from src.models.dataset import CHANGES, COLUMN_FEATURES, RECOVERED_FEATURES, features_for
from src.models.metrics import wape

FAMILIES = {
    "This week's level": ["admissions", "bed_occupancy", "icu_occupancy", "occ_last", "adm_last"],
    "Recent history": ["adm_lag1", "adm_lag2", "adm_lag3", "adm_lag4", "occ_lag1", "occ_lag2", "occ_lag3", "occ_lag4",
                       "adm_roll2", "adm_roll4", "occ_roll4", "occ_roll12", "adm_change", "adm_accel",
                       "occ_std8", "occ_max8", "occ_min8", "occ_vs_normal", "pressure_weeks_12", "occ_known_max4"],
    "Patients and beds": ["covid_share", "covid_inpatients", "covid_inpatients_change", "flu_inpatients", "ed_visits",
                          "beds_available", "beds_change", *COLUMN_FEATURES, *CHANGES],
    "Recovered hidden values": RECOVERED_FEATURES,
    "State and country": ["state", "state_admissions", "state_adm_change", "national_admissions", "national_adm_change",
                          "state_occupancy", "state_occ_change", "state_adm_growth", "national_adm_growth"],
    "Season": ["week_of_year", "month", "occ_last_year_h1", "occ_last_year_h2", "occ_last_year_h4",
               "holiday_now", "holiday_h1", "holiday_h2", "holiday_h4"],
    "Hospital profile": ["size_band", "hospital_subtype", "is_metro_micro"],
    "Reporting quality": ["coverage_mean", "was_reported", "reported_last4", "admissions_hidden"],
}
FAMILY_OF = {feature: family for family, members in FAMILIES.items() for feature in members}


def shap_table(models, df, rows, features, sample=20000):
    """Each clue's share of all pushes on the forecast (exact TreeSHAP values, computed by LightGBM itself).
    Shares are worked out per view and then averaged, because the views use different scales."""
    picked = df.loc[rows, features]
    picked = picked.sample(min(sample, len(picked)), random_state=SEED)
    shares = []
    for model in models.values():
        push = np.abs(model.predict(picked, pred_contrib=True)[:, :-1]).mean(axis=0)     # last column = base value
        shares.append(100 * push / push.sum())
    out = pd.DataFrame({"feature": features, "family": [FAMILY_OF[f] for f in features],
                        "share_pct": np.mean(shares, axis=0)})
    return out.sort_values("share_pct", ascending=False, ignore_index=True)


def family_ablation(df, target, rounds, h=1, log=print):
    """Re-train without one family at a time. The rise in error is what that family really adds.
    It starts from the last known value either way, so the gain is measured on top of the simple guess."""
    everything, rows = features_for(target, h), []
    for left_out in [None, *dict.fromkeys(FAMILY_OF[f] for f in everything)]:
        features = [f for f in everything if FAMILY_OF[f] != left_out]
        actual, forecast = [], []
        for r, _, limit in rounds:
            train = r.train_mask(df["week"], h)
            block = r.test_mask(df["week"], h, limit) & df[f"y_{target}_h{h}"].notna()
            model = gbm.fit_forecaster(df, target, h, features, train)
            actual.append(df.loc[block, f"y_{target}_h{h}"])
            forecast.append(gbm.forecast(model, df, target, features, train, block))
        rows.append({"target": target, "left_out": left_out or "nothing (all clues)", "clues_used": len(features),
                     "wape": wape(np.concatenate(actual), np.concatenate(forecast))})
        log(f"{target} without {left_out or 'nothing'}: WAPE {rows[-1]['wape']:.2f}")
    table = pd.DataFrame(rows)
    table["error_added_points"] = table["wape"] - table["wape"].iloc[0]
    return table


def fit_for_shap(df, target, r, h=1):
    features, train = features_for(target, h), r.train_mask(df["week"], h)
    return gbm.fit_forecaster(df, target, h, features, train), features
