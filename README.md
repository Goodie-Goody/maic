# MAIC v2 — Forecasting Liquidity Stress Onset from Public Trade Data

> **Status: rebuild in progress (branch `v2`).**
> The v1 code that produced the SSRN preprint and the ICAIF 2026 submission is frozen at tag
> [`v1-icaif`](../../tree/v1-icaif) and kept under `legacy/`. Several v1 headline numbers
> (lead times, persistence lift, global-vs-local kappa, episode durations) came from bugs that
> are documented and fixed below; they are being re-checked and should not be cited until then.
> The v1 README is at [`docs/v1_README.md`](docs/v1_README.md).

## The question v2 answers

> Can public trade flow forecast **order-book liquidity stress** before it starts, compared with
> the order book itself, and does it carry over to an exchange the model never saw?

* **Target:** depth within 10 bps of the mid price collapses (below its past-only 1st percentile
  for ≥ 2 minutes); the forecast is "a collapse **starts** in the next 30 minutes".
* **Inputs:** three sets compared head to head: trade-only, book-only, trades + book.
* **Data:** CryptoHFTData spot trades + L2 books, BTC/ETH/SOL-USDT, June 2025 → now.
  Binance + Bybit for training and testing; **OKX is held out** (lock box) until the end.
* **Positioning:** the VPIN early-warning debate (Easley, López de Prado & O'Hara; Andersen &
  Bondarenko) and Jeon (2026, arXiv:2607.09230).

v1 asked a different question: "can a model reproduce an HMM's label at the same moment, from
the same features the HMM was built on?" That is detection, not early warning (see the ICAIF
reviews).

## Run-book (main study)

```bash
# 0. once: put your free key in .env (git ignores it)
echo 'CRYPTOHFTDATA_API_KEY=...' >> .env

# 1. download raw hourly files (resumable; re-run the same command after a crash)
python pipeline/01_download.py --root gs://YOUR_BUCKET/maic_v2 --start 2026-10-01 --end 2026-10-14

# 1b. data-quality report -> reports/quality/summary.json
python pipeline/01b_quality_report.py --root gs://YOUR_BUCKET/maic_v2 \
    --start 2026-10-01 --end 2026-10-14 --out reports/quality

# 2. features (trade + book) for every series in the config
python pipeline/02_build_features.py --config configs/v2_base.yaml \
    --raw-root gs://YOUR_BUCKET/maic_v2 --start 2026-10-01 --end 2026-10-14

# 3. depth-collapse labels
python pipeline/03_make_labels.py --config configs/v2_base.yaml --method events

# 4. one experiment per config: {xgboost, logreg} x {trade, book, both}
python pipeline/04_train.py --config configs/v2_xgboost_both.yaml
```

Set `data_root` in `configs/v2_base.yaml` to your bucket first. Experiment configs only list
what differs from the base (`extends: v2_base.yaml`).

## How it fits together

```
trades ──► features ──► labels ──► walk-forward train ──► evaluate
          (maic.features) (maic.labels) (maic.experiment)   (maic.evaluate, maic.validation)
```

| Stage | Command | What it does |
|---|---|---|
| 1. Ingest | `python pipeline/01_download.py …` | CryptoHFTData hourly trades + L2 books → raw store (resumable). Legacy Binance downloader for the long-history study stays in `legacy/` |
| 1b. Quality | `python pipeline/01b_quality_report.py …` | Missing hours, sequence gaps, crossed books, duplicate trades |
| 2. Features | `python pipeline/02_build_features.py --config CFG --trades-root DIR` | Trades → regular bars → rolling microstructure features |
| 3. Labels | `python pipeline/03_make_labels.py --config CFG --method events` | Causal stress events + "onset within h" target. `hmm_filter` / `hmm_viterbi` reproduce v1-style labels as baselines |
| 4. Train + evaluate | `python pipeline/04_train.py --config CFG` | Every fold of one experiment: predictions (with `time`, `asset`), model vs baselines, event metrics |

**One config file = one table in the paper.** To run an experiment that is 75% like another,
copy its YAML and change the 25%. See `configs/v2_template.yaml` and `configs/v1_rerun.yaml`.

## Package map

```
src/maic/
  config.py       all settings; every duration is in seconds/minutes, never rows; `extends:` for configs
  data/           CryptoHFTData downloader, venue normalisation, quality checks, per-series builder
  timegrid.py     bars <-> seconds, durations from timestamps, grid checks
  io.py           parquet on local disk or gs://
  features/       formulas.py (definitions) + build.py (trade features) + book.py (L2 replay,
                  spread/depth/imbalance) + fracdiff.py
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

Book features (all `book_*`, per 60 s bar from 1 s photos of the reconstructed L2 book):
relative spread in bps (mean / max / last), depth in USDT within 5 / 10 / 25 bps of mid
(mean / min / last), bid–ask imbalance within 10 bps. A photo at time *t* uses only book messages
before *t*; after a sequence gap the book is marked invalid until the next snapshot.

Raw `VWAP_*` levels, `mid_last` and `qc_*` quality flags are computed but never used as model inputs.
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
