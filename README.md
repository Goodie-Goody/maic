# MAIC v2 — Forecasting Liquidity Stress Onset from Public Trade Data

> **Status: rebuild in progress (branch `v2`).**
> The v1 code that produced the SSRN preprint and the ICAIF 2026 submission is frozen at tag
> [`v1-icaif`](../../tree/v1-icaif) and kept under `legacy/`. Several v1 headline numbers
> (lead times, persistence lift, global-vs-local kappa, episode durations) came from bugs that
> are documented and fixed below; they are being re-checked and should not be cited until then.
> The v1 README is at [`docs/v1_README.md`](docs/v1_README.md).

## The question v2 answers

> Using only trade data up to time *t*, can we forecast that a liquidity stress event will
> **start** within the next *h* minutes, better than simple causal baselines?

v1 asked a different question: "can a model reproduce an HMM's label at the same moment, from
the same features the HMM was built on?" That is detection, not early warning (see the ICAIF
reviews).

## How it fits together

```
trades ──► features ──► labels ──► walk-forward train ──► evaluate
          (maic.features) (maic.labels) (maic.experiment)   (maic.evaluate, maic.validation)
```

| Stage | Command | What it does |
|---|---|---|
| 1. Ingest | `legacy/v1_scripts/01_download.py`, `02_…`, `03_…` | Raw Binance trades → monthly parquet (unchanged from v1) |
| 2. Features | `python pipeline/02_build_features.py --config CFG --trades-root DIR` | Trades → regular bars → rolling microstructure features |
| 3. Labels | `python pipeline/03_make_labels.py --config CFG --method events` | Causal stress events + "onset within h" target. `hmm_filter` / `hmm_viterbi` reproduce v1-style labels as baselines |
| 4. Train + evaluate | `python pipeline/04_train.py --config CFG` | Every fold of one experiment: predictions (with `time`, `asset`), model vs baselines, event metrics |

**One config file = one table in the paper.** To run an experiment that is 75% like another,
copy its YAML and change the 25%. See `configs/v2_template.yaml` and `configs/v1_rerun.yaml`.

## Package map

```
maic/
  config.py       all settings; every duration is in seconds/minutes, never rows
  timegrid.py     bars <-> seconds, durations from timestamps, grid checks
  io.py           parquet on local disk or gs://
  features/       formulas.py (definitions) + build.py (vectorised) + fracdiff.py
  labels/         events.py (v2 target) + hmm.py (v1 labels as a baseline; viterbi vs causal filter)
  splits.py       walk-forward folds, train cut = test_start − horizon − embargo
  baselines.py    persistence (same asset), threshold rule, base rate
  sequences.py    per-asset windows for sequence models
  models.py       logreg / xgboost; prediction tables always carry time + asset
  evaluate/       PR-AUC etc., warnings, lead time, event metrics, block bootstrap
  validation.py   drawdown + cross-asset validators, joined on time
  experiment.py   run_experiment(config)
pipeline/         thin command-line wrappers
configs/          experiment YAMLs
tests/            pytest suite (synthetic data, runs in seconds)
legacy/           frozen v1 scripts
```

## Feature definitions (code and paper must match)

| Feature | Definition |
|---|---|
| OFI | (V_buy − V_sell) / (V_buy + V_sell) |
| TCI | trade **count** imbalance (N_buy − N_sell) / (N_buy + N_sell) |
| size_HHI | Herfindahl of trade sizes Σq²/(Σq)² |
| intensity | trades per second |
| RV | √Σ r², r = trade-to-trade log return (clipped ±0.5) |
| ILLIQ | Σ\|r\| / V (path illiquidity) |
| VWAP_dev | (close − VWAP) / VWAP |
| Kyle λ | OLS slope of bar log-return on bar signed volume |

Raw `VWAP_*` levels are computed but never used as model inputs (they are price levels).
Each row's timestamp is the **end** of its bar, so a row only contains trades before its time.

## v1 bugs fixed in v2 (each has a test)

| | Bug | Fix | Test |
|---|---|---|---|
| B1 | Rows are 10 s but treated as 300 s (embargo, warning continuity, drawdown look-back, episode durations ×30) | All durations in clock time | `test_timegrid.py`, `test_features.py`, `test_evaluation_validation.py` |
| B2 | Persistence baseline compared different assets | Shift by joining on (asset, time − lag) | `test_splits_baselines_sequences.py` |
| B3 | Lead time mixed assets; predictions saved without time/asset | Predictions carry time+asset; lead time per asset | `test_evaluation_validation.py` |
| B4 | Pooled LSTM/CNN windows mixed assets | Windows built per asset, gaps skipped | `test_splits_baselines_sequences.py` |
| B5 | Cross-asset validator contained the asset itself and global labels | Leave-one-out, same label variant | `test_evaluation_validation.py` |
| B6 | Validators aligned by truncating length | Inner join on (asset, time) | `test_evaluation_validation.py` |
| B7 | Paper vs code definitions; ADF on 11 days; price levels as inputs | One definition per feature; ADF on even sample of full history; VWAP levels excluded | `test_features.py` |

## Run the tests

```bash
pip install -r requirements.txt
python -m pytest -q
```

## Licence

Apache 2.0 — see `LICENSE`.
