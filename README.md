# MAIC: forecasting liquidity stress in crypto order books

Order-book depth in BTC, ETH and SOL can vanish within a minute. **Can that be predicted 30 minutes ahead, and do
learned models add anything beyond simple rules?** This repository holds the code, the settings, the result tables
and the log of every decision behind the paper.

**In short:** yes, well beyond chance, and a gradient-boosted model is the only method that beats both simple rules.
But most of its edge is at scheduled times of day, most warnings are still false alarms, and acting on them does not
make trading cheaper.

| | |
|---|---|
| Paper | Goodness Kalu, Uchenna Ejike, Joseph Edet, Temitope E. Fagbuyi, Godfrey Kunde and Hannah Igboke, [SSRN 6761438](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=6761438). The August 2026 version there is v1; this code is for the revision |
| Data | Trades and level-2 books for BTC, ETH and SOL against USDT on Binance, Bybit and OKX spot, 28 June 2025 to 28 November 2026: 1.2 TB, from [CryptoHFTData](https://www.cryptohftdata.com) |
| Target | "Stress starts in the next 30 minutes": depth within 2 bps of the mid falls below its own past-week 1st percentile for at least 2 minutes |
| Status | Complete. Every setting was frozen on 4 December 2026, before any December data had been computed |

## Results

PR-AUC, higher is better; a random guess scores the base rate.

| Test | XGBoost | Base rate | What it shows |
|---|---|---|---|
| Binance and Bybit, 14 monthly tests | **0.147** | 0.023 | beats the time-of-day rule (0.088) and the depth rule (0.063) |
| OKX, locked away and opened once | **0.145** | 0.025 | the result carries to an exchange the model never saw ([results](docs/results/lockbox/RESULTS.md)) |
| Binance and Bybit, 1–13 December 2026, rules written beforehand | **0.232** | 0.031 | five of six claims hold, through the crash of 4 December ([design](docs/results/FRESH_DAYS_DESIGN.md)) |

Also found:

- **Off the scheduled times most of the advantage goes.** On Binance and Bybit it is a tie with the simple depth rule (+0.004, 95% interval -0.002 to +0.010); on OKX a small edge is left (+0.014, +0.003 to +0.023). When buyers vanish, models that read trades are ahead on every test set.
- **A daily peak at 17:44 New York time**, weekends included. A fifth of all events start between 17:00 and 18:00, and the peak follows New York through daylight saving ([explanations](docs/results/explain/README.md)).
- **No trading edge.** Reacting to the warnings did not beat plain slicing of an order, not even with perfect foresight, once the book takes a minute to refill ([first round](docs/results/money_sim/README.md), [second, exploratory round](docs/results/money_sim_r2/README_oracle.md)). With an instant refill, the best reaction would have saved 0.03 bps on orders that met an event.
- **A free public feed gives the same answer.** Six days recorded with [crypto-lob-stream](https://github.com/Goodie-Goody/crypto_lob_stream_pypi) reproduce the depth, the events and the warnings ([comparison](docs/results/source_check)).

**Limits:** 17 months, three exchanges and three coins; the fresh-days test has only 147 events; and in the crash of
10 October 2025 the simple rule warned more reliably than the model.

## How the study is kept honest

- **Nothing sees the future.** The threshold uses past data only, and every test month comes after its training data.
- **Strong, simple opponents.** Every model faces nine baselines on the same rows, with intervals that respect whole days.
- **Rules before results.** The [OKX test](docs/results/LOCKBOX_DESIGN.md) and the [fresh-days test](docs/results/FRESH_DAYS_DESIGN.md) were written down, with what would count as success, before their results were computed.
- **Everything is logged**, kept or not: [every model iteration](docs/results/ITERATIONS.md) and [every data problem and its treatment](docs/DATA_REPORT.md).

## Run it

```bash
# 0. once: put your free key in .env (git ignores it)
echo 'CRYPTOHFTDATA_API_KEY=...' >> .env

# 1. download raw hourly files (resumable; re-run the same command after a crash)
python pipeline/01_download.py --root gs://YOUR_BUCKET/maic_v2 --start 2025-06-28 --end 2026-11-28

# 1b. data-quality report -> reports/quality/summary.json
python pipeline/01b_quality_report.py --root gs://YOUR_BUCKET/maic_v2 \
    --start 2025-06-28 --end 2026-11-28 --out reports/quality

# 2. features (trade + book) for every series in the config
python pipeline/02_build_features.py --config configs/v2_base.yaml \
    --raw-root gs://YOUR_BUCKET/maic_v2 --start 2025-06-28 --end 2026-11-28

# 3. depth-collapse labels
python pipeline/03_make_labels.py --config configs/v2_base.yaml --method events

# 4. one experiment per config; these two are the paper's main model and the simple rules it must beat
python pipeline/04_train.py --config configs/v2_xgboost_both_rel.yaml
python pipeline/04_train.py --config configs/v2_baselines.yaml

# 5. every model against the baselines -> docs/results/report/
python pipeline/05_report.py --config configs/v2_base.yaml
```

**This is the whole study: 1.2 TB of raw files.** To try it out, give steps 1 to 3 two weeks instead. Steps 4 and 5
need every month, because each test month is trained on all the months before it.

Set `data_root` in `configs/v2_base.yaml` to your bucket first. Experiment configs only list
what differs from the base (`extends: v2_base.yaml`).

Each experiment is one small config file: copy the closest one and change what differs.

### Next: crash robustness and a live warning log

Designed, not yet run on market data: [design](docs/results/CRASH_ROBUST_DESIGN.md).

```bash
bash pipeline/20_crash_robust.sh                  # development runs; needs the feature store and v2's saved scores
python pipeline/04c_freeze.py --config configs/v3/xgboost_r3.yaml --train-end 2026-12-14 --out frozen/r3.joblib
python pipeline/19_live.py score --bundle frozen/r3.joblib --root data/live --out live      # then: resolve, compare
```

## Contributing

Start with [CONTRIBUTING.md](CONTRIBUTING.md): issues, branches, reviews, and the rules that keep the study honest.

## Tests

```bash
pip install -r requirements.txt
python -m pytest -q
```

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
  live.py         score new minutes with a frozen model; append-only warning log; outcomes later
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

Book features (`book_*`, per 60 s bar from one snapshot a second of the rebuilt L2 book): depth in USDT
within 1, 2 and 5 bps of the mid, spread in bps, and bid-ask depth imbalance. A snapshot at time *t* uses only
book messages before *t*; after a lost message the book is marked invalid for 10 minutes. Wider bands are
computed but not used, because Bybit's 50 levels don't reach them.

Models also get the New York time of day and day type, and relative inputs: the log of a quantity minus the
average of that log over the past week, the log of depth against its stress line, and the change in log depth over
5 and 15 minutes.

Raw `VWAP_*` levels, `mid_last` and `qc_*` quality flags are computed but never used as model inputs.
Each row's timestamp is the **end** of its bar, so a row only contains trades before its time.

## v1, and what was wrong with it

The code behind the first preprint and the ICAIF 2026 submission is frozen at tag [`v1-icaif`](../../tree/v1-icaif), with
its [old README](docs/v1_README.md). v1 asked whether a model can reproduce a label at the same moment, from the
inputs that label was built on. That is detection, not early warning. Several v1 headline numbers (lead times,
persistence lift, global-vs-local kappa, episode durations) came from the bugs below. **Please don't cite them.**

| | Bug | Fix | Test |
|---|---|---|---|
| B1 | Rows are 10 s but treated as 300 s (embargo, warning continuity, drawdown look-back, episode durations ×30) | All durations in clock time | `test_timegrid.py`, `test_features.py`, `test_evaluation_validation.py` |
| B2 | Persistence baseline compared different assets | Shift by joining on (asset, time − lag) | `test_splits_baselines_sequences.py` |
| B3 | Lead time mixed assets; predictions saved without time/asset | Predictions carry time+asset; lead time per asset | `test_evaluation_validation.py` |
| B4 | Pooled LSTM/CNN windows mixed assets | Windows built per asset, gaps skipped | `test_splits_baselines_sequences.py` |
| B5 | Cross-asset validator contained the asset itself and global labels | Leave-one-out, same label variant | `test_evaluation_validation.py` |
| B6 | Validators aligned by truncating length | Inner join on (asset, time) | `test_evaluation_validation.py` |
| B7 | Paper vs code definitions; ADF on 11 days; price levels as inputs | One definition per feature; ADF on even sample of full history; VWAP levels excluded | `test_features.py` |

## Use the features without this code

The [crypto-lob-stream](https://github.com/Goodie-Goody/crypto_lob_stream_pypi) package contains this feature pipeline
unchanged, and [Crypto LOB Features](https://huggingface.co/datasets/Goooddy/crypto-lob-stream-features) publishes
these features, and more, every day.

## Licence

Apache 2.0, see [`LICENSE`](LICENSE).
