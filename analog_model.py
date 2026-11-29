"""Learned weighting of observed emissions changes for neighbouring starts."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import softmax


# An issue at t uses 192 hourly values from t-193 to t-2 inclusive.
HISTORY = 192
DAYS = np.arange(1, 8)
FEATURES = ("level", "recent_shape", "trend", "weekend_match", "age",
            "boundary_disagreement", "shape_by_delay", "disagreement_by_delay")


def clock_features(times):
    hour = 2 * np.pi * times.hour.to_numpy() / 24
    day = 2 * np.pi * times.dayofweek.to_numpy() / 7
    return np.column_stack((np.sin(hour), np.cos(hour), np.sin(day), np.cos(day)))


def analog_features(history, times):
    history = np.atleast_2d(np.asarray(history, dtype=float))
    times = pd.DatetimeIndex(times)
    if history.shape != (len(times), HISTORY) or not np.isfinite(history).all():
        raise ValueError("Expected one complete 192-hour history per issue time.")
    current = history[:, -24:]
    past_issues = 193 - 24 * DAYS
    past = history[:, past_issues[:, None] + np.arange(-25, -1)]
    paths = history[:, past_issues[:, None] + np.arange(8)]
    # A 2h, 1 kWh job drops the first hour and acquires a new final hour.
    values = 0.5 * (paths[:, :, :-2] - paths[:, :, 2:])
    scale = history.std(axis=1)
    scale = np.where(scale > 1.e-10, scale, 1.)[:, None]
    centered = current - current.mean(axis=1, keepdims=True)
    past_centered = past - past.mean(axis=2, keepdims=True)
    level = np.abs(current[:, -1, None] - past[:, :, -1]) / scale
    shape = np.abs(centered[:, None, -6:] - past_centered[:, :, -6:]).mean(axis=2) / scale
    trend = np.abs((current[:, -1] - current[:, -6])[:, None]
                   - (past[:, :, -1] - past[:, :, -6])) / scale
    weekday = times.dayofweek.to_numpy()[:, None]
    match = ((weekday >= 5) == ((weekday - DAYS) % 7 >= 5))
    disagreement = np.abs(values - np.median(values, axis=1, keepdims=True)) / scale[:, :, None]
    delay = np.arange(6) / 5
    features = np.stack(np.broadcast_arrays(
        -level[:, :, None], -shape[:, :, None], -trend[:, :, None], match[:, :, None],
        -DAYS[None, :, None]/7, -disagreement, -shape[:, :, None]*delay,
        -disagreement*delay), axis=-1)
    return features, values


def combine(features, values, parameters):
    scores = features @ parameters
    weights = softmax(scores, axis=1)
    steps = (weights * values).sum(axis=1)
    return weights, steps


class AnalogModel:
    def __init__(self, parameters=None):
        self.parameters = np.zeros(len(FEATURES)) if parameters is None else np.asarray(parameters)
        if self.parameters.shape != (len(FEATURES),):
            raise ValueError("Invalid number of model coefficients")

    def fit(self, history, times, actual_savings):
        features, values = analog_features(history, times)
        targets = np.asarray(actual_savings)[:, 1:]
        loss_scale = max(np.mean(targets ** 2), 1.e-12)

        def objective(parameters):
            weights, steps = combine(features, values, parameters)
            error = steps.cumsum(axis=1) - targets
            loss = (error ** 2).mean() / loss_scale
            step_grad = 2 * np.cumsum(error[:, ::-1], axis=1)[:, ::-1] / (error.size * loss_scale)
            score_grad = step_grad[:, None, :] * weights * (values - steps[:, None, :])
            gradient = np.einsum("ndh,ndhf->f", score_grad, features)
            penalty = 0.001
            return loss + penalty * (parameters @ parameters), gradient + 2 * penalty * parameters

        result = minimize(objective, np.zeros(len(FEATURES)), jac=True, method="L-BFGS-B",
                          options={"maxiter": 200, "ftol": 1.e-11})
        if not result.success:
            raise RuntimeError(result.message)
        self.parameters = result.x
        return self

    def predict(self, history, times):
        features, values = analog_features(history, times)
        _, steps = combine(features, values, self.parameters)
        return np.column_stack((np.zeros(len(steps)), steps.cumsum(axis=1)))

    def save(self, path):
        Path(path).write_text(json.dumps(dict(zip(FEATURES, self.parameters)), indent=2))

    @classmethod
    def load(cls, path):
        record = json.loads(Path(path).read_text())
        return cls([record[name] for name in FEATURES])
