"""Model factory and prediction tables.

Every prediction table carries ``time`` and ``asset`` (bug B3: v1 saved bare
probabilities and later guessed which row belonged to which asset by
re-sorting on time).
"""

from __future__ import annotations

import numpy as np
import polars as pl


ANCHOR = "relbook_depth_vs_line"      # log(depth / stress line); lower = closer to stress


class AnchoredXGB:
    """XGBoost that starts from the depth rule instead of from a constant.

    Trees give a constant score beyond their outermost split. Here a logistic
    regression on ``ANCHOR`` alone sets the starting score, which keeps rising as
    depth falls, and the trees learn corrections that may never fall with it."""

    def __init__(self, params: dict, feature_names: list[str], pos_weight: float = 1.0):
        if ANCHOR not in feature_names:
            raise ValueError(f"xgboost_anchored needs the input {ANCHOR} (feature_groups: book + relative)")
        self.k, self.pos_weight, self.params = feature_names.index(ANCHOR), pos_weight, params
        self.n_features = len(feature_names)

    def _margin(self, X: np.ndarray) -> np.ndarray:
        a = np.asarray(X[:, self.k], float)
        return self.intercept + self.slope * np.where(np.isfinite(a), a, self.typical)

    def fit(self, X: np.ndarray, y: np.ndarray):
        from sklearn.linear_model import LogisticRegression
        from xgboost import XGBClassifier
        a = np.asarray(X[:, self.k], float)
        ok = np.isfinite(a)
        if not ok.any():
            raise ValueError(f"{ANCHOR} has no values in the training rows")
        self.typical = float(np.median(a[ok]))
        w = np.where(y == 1, self.pos_weight, 1.0)
        lr = LogisticRegression(max_iter=1000).fit(a[ok, None], y[ok], sample_weight=w[ok])
        self.slope, self.intercept = float(lr.coef_[0, 0]), float(lr.intercept_[0])
        if self.slope > 0:                                 # the rule does not hold here: start from a constant
            self.slope, self.intercept = 0.0, float(np.log(w[y == 1].sum() / w[y == 0].sum()))
        mono = tuple(-1 if i == self.k else 0 for i in range(self.n_features))
        self.trees = XGBClassifier(**self.params, monotone_constraints=mono)
        self.trees.fit(X, y, base_margin=self._margin(X))
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        # margin + sigmoid in 64 bit: 32-bit probabilities tie at 1.0 in the extremes
        m = self.trees.predict(X, output_margin=True, base_margin=self._margin(X)).astype(float)
        p = 1.0 / (1.0 + np.exp(-m))
        return np.column_stack([1.0 - p, p])

    @property
    def feature_importances_(self) -> np.ndarray:
        return self.trees.feature_importances_


def make_model(name: str, params: dict | None = None, seed: int = 42, pos_weight: float = 1.0,
               feature_names: list[str] | None = None):
    params = dict(params or {})
    if name == "logreg":
        from sklearn.impute import SimpleImputer
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import QuantileTransformer
        lr = LogisticRegression(max_iter=params.pop("max_iter", 1000), class_weight="balanced",
                                random_state=seed, **params)
        # heavy-tailed inputs -> normal scores (fitted on training rows); missing -> 0 (the middle)
        return make_pipeline(QuantileTransformer(output_distribution="normal", n_quantiles=1000,
                                                 subsample=200_000, random_state=seed),
                             SimpleImputer(strategy="constant", fill_value=0.0), lr)
    if name in ("xgboost", "xgboost_anchored"):
        from xgboost import XGBClassifier
        defaults = dict(n_estimators=300, max_depth=6, learning_rate=0.05, tree_method="hist",
                        eval_metric="aucpr", scale_pos_weight=pos_weight)
        defaults.update(params)
        if name == "xgboost_anchored":
            return AnchoredXGB({"random_state": seed, **defaults}, list(feature_names or []), pos_weight)
        return XGBClassifier(random_state=seed, **defaults)
    raise ValueError(f"unknown model {name!r} (use 'logreg', 'xgboost' or 'xgboost_anchored')")


def prediction_table(index: pl.DataFrame, y_true: np.ndarray, prob: np.ndarray,
                     model_name: str, fold: int) -> pl.DataFrame:
    if index.height != len(prob) or len(prob) != len(y_true):
        raise ValueError("index, y_true and prob must have the same length")
    return index.select("time", "asset").with_columns(
        pl.Series("y_true", y_true).cast(pl.Int8),
        pl.Series("prob", prob.astype(float)),
        pl.lit(model_name).alias("model"),
        pl.lit(fold).alias("fold"),
    )
