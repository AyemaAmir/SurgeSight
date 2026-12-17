"""Rolling-origin rounds: train on the past, score the next block of weeks, move forward, repeat.

Validation rounds end before TEST_START and are used for every choice (model settings, alert cut-offs).
Test rounds are only for reporting.
"""

from dataclasses import dataclass

import pandas as pd

from src.common.definitions import TEST_START

VALIDATION_ORIGINS = ["2022-07-03", "2022-10-02", "2023-01-01", "2023-04-02"]   # a full year, one per quarter
TEST_ORIGINS = [TEST_START, "2023-09-24", "2023-12-17"]


@dataclass(frozen=True)
class Round:
    name: str
    origin: pd.Timestamp         # first week that is forecast from
    end: pd.Timestamp            # first week after the block

    def train_mask(self, weeks, h):
        """Rows whose answer (h weeks later) was already known before the origin."""
        return weeks + pd.Timedelta(weeks=h) < self.origin

    def test_mask(self, weeks, h=0, limit=None):
        """Rows inside the block. With `limit`, the answer must also fall before that date."""
        inside = (weeks >= self.origin) & (weeks < self.end)
        return inside if limit is None else inside & (weeks + pd.Timedelta(weeks=h) < limit)


def make_rounds(origins, end, prefix):
    starts = [pd.Timestamp(o) for o in origins]
    return [Round(f"{prefix}{i}", start, stop) for i, (start, stop) in enumerate(zip(starts, starts[1:] + [end]), 1)]


def validation_rounds():
    return make_rounds(VALIDATION_ORIGINS, pd.Timestamp(TEST_START), "validation ")


def test_rounds(last_week):
    return make_rounds(TEST_ORIGINS, pd.Timestamp(last_week) + pd.Timedelta(weeks=1), "test ")


def split_table(df, rounds, targets, horizons):
    """How many rows each round trains on and scores. A row counts only if its answer is known."""
    rows = []
    for target in targets:
        for h in horizons:
            known = df[f"y_{target}_h{h}"].notna()
            for r, stage, limit in rounds:
                rows.append({"target": target, "h": h, "stage": stage, "round": r.name, "first_week": r.origin.date(),
                             "training_rows": int((r.train_mask(df["week"], h) & known).sum()),
                             "scored_rows": int((r.test_mask(df["week"], h, limit) & known).sum())})
    return pd.DataFrame(rows)
