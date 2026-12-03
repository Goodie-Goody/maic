"""Model factory and prediction tables.

Every prediction table carries ``time`` and ``asset`` (bug B3: v1 saved bare
probabilities and later guessed which row belonged to which asset by
re-sorting on time).
"""

from __future__ import annotations

import numpy as np
import polars as pl


def make_model(name: str, params: dict | None = None, seed: int = 42, pos_weight: float = 1.0):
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
    if name == "xgboost":
        from xgboost import XGBClassifier
        defaults = dict(n_estimators=300, max_depth=6, learning_rate=0.05, tree_method="hist",
                        eval_metric="aucpr", scale_pos_weight=pos_weight)
        defaults.update(params)
        return XGBClassifier(random_state=seed, **defaults)
    raise ValueError(f"unknown model {name!r} (use 'logreg' or 'xgboost')")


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
