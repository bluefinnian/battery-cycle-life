"""Elastic net models on log10(cycle life), and the error metrics."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import ElasticNet, enet_path
from sklearn.model_selection import RepeatedKFold
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from battery import SEED

ALPHAS = np.logspace(0, -4, 30)  # descending, so each fit warm-starts the next
L1_RATIOS = [0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]


def cv_error(x: np.ndarray, y: np.ndarray, repeats: int) -> np.ndarray:
    """Mean validation squared error for every (l1 ratio, alpha), by repeated 4-fold CV.

    The scaler is refitted on each fold's training part, so validation cells never
    influence it. Same result as a grid search, solved as one path per l1 ratio.
    """
    folds = RepeatedKFold(n_splits=4, n_repeats=repeats, random_state=SEED)
    total = np.zeros((len(L1_RATIOS), ALPHAS.size))
    for fit, val in folds.split(x):
        scaler = StandardScaler().fit(x[fit])
        xf, xv, mean = scaler.transform(x[fit]), scaler.transform(x[val]), y[fit].mean()
        for i, l1 in enumerate(L1_RATIOS):
            _, coefs, _ = enet_path(xf, y[fit] - mean, l1_ratio=l1, alphas=ALPHAS, max_iter=100_000)
            total[i] += ((xv @ coefs + mean - y[val][:, None]) ** 2).mean(axis=0)
    return total / folds.get_n_splits()


def fit_elastic_net(train: pd.DataFrame, features: list[str], repeats: int = 10) -> Pipeline:
    """Choose alpha and l1 ratio by CV on the training cells, then refit on all of them."""
    y = np.log10(train["cycle_life"].to_numpy())
    error = cv_error(train[features].to_numpy(), y, repeats)
    i, j = np.unravel_index(error.argmin(), error.shape)
    model = make_pipeline(
        StandardScaler(), ElasticNet(alpha=ALPHAS[j], l1_ratio=L1_RATIOS[i], max_iter=100_000)
    ).fit(train[features], y)
    model.cv_rmse_ = float(np.sqrt(error[i, j]))
    return model


def predict_life(model, frame: pd.DataFrame, features: list[str]) -> np.ndarray:
    return 10 ** model.predict(frame[features])


def percent_errors(actual, predicted) -> np.ndarray:
    """|predicted - observed| / observed x 100 for each cell (paper Methods, eq. 7)."""
    actual, predicted = np.asarray(actual, float), np.asarray(predicted, float)
    return np.abs(predicted - actual) / actual * 100


def bootstrap_ci(errors: np.ndarray, n: int = 10_000, level: float = 0.95) -> tuple[float, float]:
    """Percentile bootstrap interval for the mean, resampling cells."""
    rng = np.random.default_rng(SEED)
    means = errors[rng.integers(0, errors.size, (n, errors.size))].mean(axis=1)
    lo, hi = np.quantile(means, [(1 - level) / 2, (1 + level) / 2])
    return float(lo), float(hi)
