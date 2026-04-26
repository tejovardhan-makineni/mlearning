"""Plotting helpers for the learning notebooks."""

from __future__ import annotations

import numpy as np


def setup_plotting(plt):
    """Apply a readable default style to matplotlib."""
    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams["figure.figsize"] = (8, 5)
    plt.rcParams["axes.spines.top"] = False
    plt.rcParams["axes.spines.right"] = False


def plot_decision_boundary(ax, model, X, y, title="Decision boundary", step=0.02):
    """Plot a 2D classifier decision boundary on an existing axis."""
    X = np.asarray(X)
    y = np.asarray(y)
    x_min, x_max = X[:, 0].min() - 0.8, X[:, 0].max() + 0.8
    y_min, y_max = X[:, 1].min() - 0.8, X[:, 1].max() + 0.8
    xx, yy = np.meshgrid(
        np.arange(x_min, x_max, step),
        np.arange(y_min, y_max, step),
    )
    grid = np.c_[xx.ravel(), yy.ravel()]
    if hasattr(model, "predict_proba"):
        zz = model.predict_proba(grid)[:, 1]
    else:
        zz = model.predict(grid)
    zz = zz.reshape(xx.shape)
    ax.contourf(xx, yy, zz, alpha=0.25, levels=20, cmap="RdBu")
    ax.scatter(X[:, 0], X[:, 1], c=y, cmap="RdBu", edgecolor="white", s=35)
    ax.set_title(title)
    ax.set_xlabel("feature 1")
    ax.set_ylabel("feature 2")


def plot_training_curve(ax, history, title="Training curve"):
    """Plot a simple training metric history."""
    ax.plot(range(1, len(history) + 1), history)
    ax.set_title(title)
    ax.set_xlabel("step")
    ax.set_ylabel("value")

