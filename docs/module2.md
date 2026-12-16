# Module 2: forecasting and early warning

**In one paragraph.** We forecast next week's COVID-19 admissions and bed occupancy for about 5,000 US hospitals, 1, 2
and 4 weeks ahead, and raise an alert when a hospital is likely to reach 85% occupancy. On weeks the models never saw
(July 2023 to February 2024), LightGBM beat the simple guess "same as this week" in all 18 comparisons (2 targets,
3 horizons, 3 test rounds), by 9.5% to 20%. The alerts find hospitals that are not full yet better than a simple
"nearly full" rule does. Forecasts are good for large hospitals and weak for very small ones.

How to run it: [README](../README.md). Files for the app: [app_data.md](app_data.md).
Every number below comes from `docs/reports/m2_*.csv`.

## How we tested it
- **Rolling origin.** Train on the past, forecast the next block of weeks, move forward, repeat. A training row is used
  only if its answer was already known when the round starts.
- **Validation and test are separate.** Four validation rounds (July 2022 to June 2023) were used for every setting:
  clues, loss, trees and alert cut-offs. Three test rounds (from 2 July 2023) give the results below.
- **Same rows for everyone.** Every model is scored on the same hospital-weeks, including those where this week's value
  is blank.
- **WAPE** = total miss as a % of the total. Lower is better.
- **No leakage.** `tests/test_leakage.py` deletes the future, rebuilds every clue and checks that none changes.

## RQ2: how accurate are the forecasts?
| Test weeks | Same as this week | 4-week average | **LightGBM** | Better than "same as this week" by |
|---|---|---|---|---|
| Admissions, 1 week ahead | 46.1% | 46.3% | **40.1%** | 13.1% |
| Admissions, 2 weeks | 51.0% | 51.1% | **44.4%** | 13.0% |
| Admissions, 4 weeks | 59.1% | 58.6% | **51.9%** | 12.3% |
| Occupancy, 1 week ahead | 7.61% | 7.58% | **6.60%** | 13.2% |
| Occupancy, 2 weeks | 9.39% | 8.42% | **7.72%** | 17.8% |
| Occupancy, 4 weeks | 10.37% | 9.19% | **8.46%** | 18.4% |

![Model errors](figures/m2_01_model_errors.png)

**Is 40% bad?** Admissions are small counts, and small counts jump around by chance. If we knew every hospital's true
rate and only chance was left (a Poisson simulation around our forecasts), the error would still be about 28%. So the
possible gain over the simple guess is about 18 points, and we get 6 of them: a third. The 28% is an estimate.

**Ranges.** The low-to-high range should hold 80% of real values. It holds 80% to 83% on the test weeks, for both
targets and all horizons.

**Other models**, 1 week ahead:

| | Admissions | Occupancy | Note |
|---|---|---|---|
| LightGBM | 40.1% | 6.60% | 60 s and 32 s to train 3 rounds |
| Spark MLlib trees | 43.3% | 7.54% | 129 s and 120 s; 60 trees and blanks filled in, so a lighter set-up |
| ETS, one model per hospital | 45.9% | 7.09% | 10% of hospitals; LightGBM gets 40.4% and 6.50% on the same ones |

Spark still earns its place: it builds the table, and it runs the per-hospital models side by side, 3.3 times faster on
8 cores than on 1. It is not 8 times faster, because starting workers and moving data also take time.

## RQ1: which clues help?
We trained again without one family of clues at a time (two validation rounds, 1 week ahead).

- **Admissions:** what happens in the **state and the country** matters most (error rises by 2.0 points without it),
  then the hospital's **recent history** (0.6 points).
- **Occupancy:** **recent history** (0.06 points) and **season and holidays** (0.05 points) matter most. Each effect is
  small because the families overlap: without one, the others fill in.
- The other families change the error by 0.15 points or less for admissions and 0.03 for occupancy. We cannot claim
  that they help.

![Clues](figures/m2_06_clues.png)

## RQ3: where does it work, and where not?
**Size decides almost everything.** In a small decision tree on each hospital's average miss, the only factors chosen
were size and typical level, not region, hospital type or reporting quality.

| 1 week ahead | Admissions | Occupancy |
|---|---|---|
| Very large hospitals | 32% | 2.9% |
| Large | 48% | 5.3% |
| Medium | 72% | 10.2% |
| Small | 89% | 12.9% |
| Urban / rural | 38% / 84% | 5.7% / 12.7% |

The model beats the simple guess clearly (95% range above zero) in almost every group. The exceptions are admissions in
Hawaii, the Virgin Islands and 14 hospitals of unknown size, and occupancy in long-term hospitals.

![Error map](figures/m2_05_error_map.png)

## RQ4: can we warn in advance?
Most pressure weeks follow another pressure week, so a score over all hospitals looks great for any method: precision
89% and recall 88% for our alerts, against 87% and 87% for the simple rule. The real test is hospitals that are **not
under pressure yet**:

| Not under pressure now | Alerts that were right | New pressure caught | PR-AUC |
|---|---|---|---|
| Simple rule "nearly full", 1 week ahead | 32% | 54% | 0.32 |
| **Our alerts, 1 week ahead** | **44%** | **55%** | **0.48** |
| Simple rule, 4 weeks ahead | 35% | 49% | 0.33 |
| **Our alerts, 4 weeks ahead** | **46%** | **54%** | **0.49** |

**A list staff can use.** If a team can call 50 hospitals a week, 59% of those on our list reach 85% the next week.
Calling the 50 fullest gives 45%, and 50 at random gives 4%.

**Weeks of warning.** For 1,709 fresh onsets (pressure after at least 4 quiet weeks), an alert came 1, 2 or 4 weeks
before in 63% of cases, against 58% for the simple rule. Ours raises about 10% more alerts for quiet hospitals to do so
(388 against 352 a week, all horizons together). About 1 in 4 alerts for quiet hospitals is right.

![Alerts](figures/m2_03_alerts.png)

**Other pressure rules in the plan**, 1 week ahead, all hospitals:

| Rule | Precision | Recall |
|---|---|---|
| 80% of beds | 90% | 91% |
| 85% (main) | 89% | 88% |
| 90% | 86% | 86% |
| Pressure in both of the next 2 weeks | 88% | 88% |
| ICU at or above 85% | 82% | 84% |
| Top 10% of the hospital's own history | 51% | 58% |

## RQ5: does cleaning matter?
We changed one cleaning decision at a time, trained again, and scored against the same clean answers.

| Change | Admissions error | Occupancy error |
|---|---|---|
| Our cleaning | **40.1%** | **6.60%** |
| `-999999` left in as a real number | 1,682% | 8.10% |
| Hidden counts set to 0 | 45.6% | 6.60% |
| Hidden counts left blank | 43.4% | 6.60% |
| Occupancy above 100% kept | 40.1% | 6.60% |
| Without the reporting-quality clues | 40.1% | 6.60% |

The hidden code is what matters. We turn hidden counts (1 to 3 patients) into 2. Leaving them blank scores better on
visible counts only (33% against 37%), but nobody knows in advance which counts will be hidden. The rule for occupancy
above 100% and the reporting-quality clues make no measurable difference to the forecasts.

## What we changed from the plan, and why
| The plan said | What we found |
|---|---|
| Use season as a clue | For admissions it backfires. With two winters of history, the model expected the Omicron wave to return: 4 weeks ahead it was worse than the simple guess (69% against 57% on validation weeks). Removed for admissions, kept for occupancy |
| Poisson or Tweedie loss for counts | Worse than absolute error on validation weeks: 37.9% and 37.4% against 35.4% |
| One LightGBM model | For admissions, the average of two models that describe the change differently was slightly better |
| About 128 columns, an `is_corrected` field, staffing fields | The file has 94 columns and neither of the other two |

## Found along the way
- **Hidden averages can be recovered.** The file hides a 7-day average below 4, but often still shows the 7-day sum.
  Sum / days reported gives the average back, and agrees (within 0.1) in every row where both are visible. COVID
  inpatients go from 65% to 91% filled, beds in use from 91% to 99%. This gives more complete data, but it barely changes the
  forecast error.
- **Blank does not always mean unknown.** Module 1 blanks occupancy above 100%. Those hospitals are full, so here they
  count as full. Otherwise they would top the list of hospitals that are "not full yet".
- **The open question about hospital IDs is answered.** Of the 760 five-digit IDs, 759 match a hospital in the Sunday
  data once the lost leading zero is added. One does not.

## Limits
- **Totals come out too low.** Admissions forecasts add up to 9% less than what happened, because the model aims at
  the middle value and counts have a long upper tail. Use them per hospital, not for national totals.
- **Data as published later.** We use the final version of each week. A live system would see late and corrected reports.
- **The test weeks were not completely untouched.** Settings were chosen on validation weeks. But after seeing first
  test results we gave quiet hospitals their own cut-off and corrected how blank occupancy is treated.
- **One machine, one period, one country.** The 85% level is a common planning value, not a law. Forecasts support
  planning; they are not medical advice.

## Questions an examiner may ask
- **Why not only Spark?** The table has 0.9 million rows. LightGBM on one machine was faster and more accurate than
  MLlib. Spark is used where it helps: wide window calculations and thousands of independent small models.
- **Why WAPE and not accuracy or MAPE?** MAPE divides by the real value, and many weeks have 0 admissions.
- **How do you know it does not see the future?** A test deletes the future and rebuilds every clue. The same kind of test
  caught a real leak in our ETS benchmark, which we fixed.
- **Why is a small hospital's error so high?** If 2 patients are expected and 4 come, the error is 50%. That is largely
  chance.
- **Would you trust the alerts?** As a list of whom to call first, yes. Not as an automatic trigger: more than half of
  the alerts for hospitals that are not full yet are false alarms.
