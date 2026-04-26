"""Metric helpers for the learning notebooks."""

from __future__ import annotations

import numpy as np


def mean_squared_error(y_true, y_pred) -> float:
    """Return mean squared error for two array-like inputs."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    return float(np.mean((y_true - y_pred) ** 2))


def root_mean_squared_error(y_true, y_pred) -> float:
    """Return root mean squared error for two array-like inputs."""
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def accuracy(y_true, y_pred) -> float:
    """Return classification accuracy."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    return float(np.mean(y_true == y_pred))

