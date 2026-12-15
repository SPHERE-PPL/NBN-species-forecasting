"""Swappable models behind one small interface.

A model has:
    fit(X: DataFrame, y: ndarray, meta: DataFrame, sample_weight: ndarray | None) -> self
    predict(X: DataFrame, meta: DataFrame) -> ndarray of P(recorded)

`meta` carries species / region / year / is_target for models that need them
(e.g. the prevalence baseline). To add a model, write a factory that takes
(params, seed) and returns such an object, and decorate it with @register("name").
"""
from __future__ import annotations

from typing import Callable

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

MODELS: dict[str, Callable] = {}


def register(name: str):
    def deco(factory):
        MODELS[name] = factory
        return factory
    return deco


def make_model(spec: dict, seed: int):
    name = spec["name"]
    if name not in MODELS:
        raise ValueError(f"Unknown model {name!r}; available: {sorted(MODELS)}")
    model = MODELS[name](dict(spec.get("params") or {}), seed)
    calibration = spec.get("calibration", "none") or "none"
    if calibration != "none":
        if not isinstance(model, SklearnModel):
            raise ValueError(f"calibration is only supported for sklearn models, not {name!r}")
        model.estimator = CalibratedClassifierCV(model.estimator, method=calibration, cv=3)
    return model


class SklearnModel:
    """Adapter for any sklearn-style classifier with predict_proba."""

    def __init__(self, estimator):
        self.estimator = estimator

    def fit(self, X, y, meta, sample_weight=None):
        if len(np.unique(y)) < 2:
            # Nothing to learn (e.g. a species with no records): predict the constant rate.
            self.constant = float(np.mean(y))
            return self
        self.constant = None
        kw = {}
        if sample_weight is not None:
            # Pipelines route weights to their last step; plain estimators take them directly.
            step = getattr(self.estimator, "steps", None)
            kw = {f"{step[-1][0]}__sample_weight": sample_weight} if step else {"sample_weight": sample_weight}
        self.estimator.fit(X, y, **kw)
        return self

    def predict(self, X, meta):
        if self.constant is not None:
            return np.full(len(X), self.constant)
        return self.estimator.predict_proba(X)[:, 1]

    def feature_importances(self):
        """Impurity importances if the estimator has them (tree models), else None."""
        if self.constant is not None:
            return None
        est = self.estimator.steps[-1][1] if hasattr(self.estimator, "steps") else self.estimator
        return getattr(est, "feature_importances_", None)


class Prevalence:
    """Baseline: every target cell gets the species' recent share of recorded target cells."""

    def __init__(self, window: int = 3):
        self.window = window

    def fit(self, X, y, meta, sample_weight=None):
        m = meta.assign(y=y)
        last = m["year"].max()
        recent = m[m["is_target"] & (m["year"] > last - self.window)]
        self.rate = recent.groupby("species", observed=True)["y"].mean().to_dict()
        self.default = float(recent["y"].mean()) if len(recent) else float(np.mean(y))
        return self

    def predict(self, X, meta):
        return meta["species"].astype(str).map(self.rate).fillna(self.default).to_numpy(float)


@register("prevalence")
def _prevalence(params, seed):
    return Prevalence(**params)


@register("logistic")
def _logistic(params, seed):
    params = {"C": 1.0, "max_iter": 2000, **params}
    return SklearnModel(make_pipeline(
        SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(random_state=seed, **params)
    ))


@register("hgb")
def _hgb(params, seed):
    params = {"max_iter": 300, "learning_rate": 0.05, "max_leaf_nodes": 31,
              "l2_regularization": 1.0, "early_stopping": False, **params}
    return SklearnModel(HistGradientBoostingClassifier(random_state=seed, **params))


@register("random_forest")
def _rf(params, seed):
    """Random forest tuned for calibrated probabilities on a large, absence-heavy panel.

    - min_samples_leaf: large leaves average many cells, so vote-share probabilities are
      smooth instead of hard 0/1, which binomial deviance punishes.
    - max_samples: each tree bootstraps a fraction of the ~2M rows (speed + decorrelation).
    - max_features: a fraction rather than sqrt, so strong history features compete with
      the many weak environment columns at most splits.
    - No class_weight: rebalancing would bias probabilities away from true rates.
    - Missing values are handled natively (sklearn >= 1.4), so no imputer.
    """
    params = {"n_estimators": 300, "min_samples_leaf": 50, "max_features": 0.3, "max_samples": 0.25,
              "n_jobs": -1, **params}
    return SklearnModel(RandomForestClassifier(random_state=seed, **params))


@register("lightgbm")
def _lightgbm(params, seed):
    import lightgbm as lgb

    params = {"n_estimators": 500, "learning_rate": 0.03, "num_leaves": 31, "min_child_samples": 50,
              "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.8, "reg_lambda": 1.0,
              "verbose": -1, **params}
    return SklearnModel(lgb.LGBMClassifier(random_state=seed, **params))
