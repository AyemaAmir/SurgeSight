"""Scores. Each takes plain arrays, so every model is judged by exactly the same code."""

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss


def mae(actual, forecast):
    return float(np.mean(np.abs(np.asarray(actual) - np.asarray(forecast))))


def wape(actual, forecast):
    """Total miss as a % of the total. Fair to compare between big and small hospitals."""
    actual, forecast = np.asarray(actual, dtype=float), np.asarray(forecast, dtype=float)
    total = np.abs(actual).sum()
    return float(100 * np.abs(actual - forecast).sum() / total) if total else float("nan")


def bias(actual, forecast):
    """Total forecast against total actual, in %. Above 0 = guesses too high overall."""
    total = np.asarray(actual, dtype=float).sum()
    return float(100 * (np.asarray(forecast, dtype=float).sum() - total) / total) if total else float("nan")


def pinball(actual, forecast, quantile):
    """Error for one edge of a range: missing on the unlikely side costs more."""
    miss = np.asarray(actual, dtype=float) - np.asarray(forecast, dtype=float)
    return float(np.mean(np.maximum(quantile * miss, (quantile - 1) * miss)))


def coverage(actual, low, high):
    """% of actual values that fell inside the range."""
    actual = np.asarray(actual)
    return float(100 * np.mean((actual >= np.asarray(low)) & (actual <= np.asarray(high))))


def alert_scores(actual, fired):
    """Precision (alerts that were right), recall (pressure weeks caught) and F1 (the balance of both)."""
    actual, fired = np.asarray(actual).astype(bool), np.asarray(fired).astype(bool)
    hits = int((actual & fired).sum())
    precision = hits / fired.sum() if fired.sum() else float("nan")
    recall = hits / actual.sum() if actual.sum() else float("nan")
    f1 = 2 * hits / (fired.sum() + actual.sum()) if fired.sum() + actual.sum() else float("nan")
    return {"alerts": int(fired.sum()), "pressure_weeks": int(actual.sum()), "hits": hits,
            "precision": float(precision), "recall": float(recall), "f1": float(f1)}


def ranking_scores(actual, probability):
    """PR-AUC: one score for rare events (higher is better). Brier: how far the chances are off (lower is better)."""
    return {"pr_auc": float(average_precision_score(actual, probability)),
            "brier": float(brier_score_loss(actual, probability))}
