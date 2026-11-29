"""MAIC v2 — forecasting liquidity stress onset from public trade data.

Package layout (one job per module):

    config      experiment settings loaded from YAML (bar size, horizon, folds...)
    io          read/write parquet locally or on GCS
    timegrid    time maths: bars <-> seconds, durations from timestamps
    features    trades -> bars -> microstructure features
    labels      HMM regime labels (v1, kept as a baseline) and causal stress events (v2)
    splits      walk-forward folds with an embargo measured in minutes
    baselines   persistence, threshold and base-rate baselines
    sequences   per-asset sliding windows for sequence models
    models      model factory (logistic regression, XGBoost)
    evaluate    classification + event metrics, lead times, block bootstrap
    validation  external validators (drawdown, cross-asset) joined on time
    experiment  run_experiment(config) -- one config file = one table in the paper
"""

__version__ = "2.0.0.dev0"
