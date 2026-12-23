"""Stage 3: features -> labels.

    --method events        v2 target with gap rules + sanity report in docs/labels/ (default)
    --method hmm_filter    v1-style HMM, walk-forward refit + forward filter (causal baseline)
    --method hmm_viterbi   v1 exactly: global fit + Viterbi (look-ahead; only for the Phase 2 rerun)

Example:
    python pipeline/03_make_labels.py --config configs/v2_base.yaml
"""

import argparse
import csv
import sys
import time
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import polars as pl  # noqa: E402

from maic import io  # noqa: E402
from maic.config import load_config  # noqa: E402
from maic.labels.events import stress_labels  # noqa: E402
from maic.labels.report import flags_md, monthly_summary, overlap, series_summary  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def usable_months(path: Path) -> dict[str, set[str]]:
    out: dict[str, set[str]] = {}
    with open(path) as fh:
        for r in csv.DictReader(fh):
            if r["book_usable"].strip().lower() == "true":
                out.setdefault(r["sid"], set()).add(r["ym"])
    return out


def read_features(cfg, asset: str, columns: list[str]) -> pl.DataFrame:
    files = io.list_parquet(io.join(cfg.data_root, cfg.features_dir, asset))
    if not files:
        raise FileNotFoundError(f"no feature files for {asset}")
    return pl.concat([io.read_parquet(f, columns=columns, only_existing=True) for f in files],
                     how="vertical_relaxed").sort("time")


def run_events(cfg, usable_csv: Path, out_dir: Path, variant: str | None = None) -> None:
    """Main target (variant None) or a robustness variant from cfg.label_variants."""
    usable = usable_months(usable_csv)
    ecfg, source, adjust = cfg.events, cfg.features_dir, None
    labels_dir, events_dir = cfg.labels_dir, cfg.events_dir
    if variant:
        spec = dict(cfg.label_variants[variant])
        source = spec.pop("source", cfg.features_dir)
        adjust = spec.pop("adjust", None)
        ecfg = replace(cfg.events, **spec)
        labels_dir, events_dir = f"{cfg.labels_dir}_{variant}", f"{cfg.events_dir}_{variant}"
        out_dir = out_dir / variant
        print(f"== variant {variant}: {spec} source={source} adjust={adjust}", flush=True)
    all_labels, all_events = [], []
    for asset in cfg.assets:
        t0 = time.time()
        cfg_src = replace(cfg, features_dir=source)
        feats = read_features(cfg_src, asset, ["time", ecfg.measure, "qc_book_valid_frac"])
        labels, events = stress_labels(feats, ecfg, cfg.features.bar_seconds,
                                       usable_months=usable.get(asset, set()), asset=asset,
                                       adjust=adjust)
        io.write_asset_table(labels, cfg.data_root, labels_dir, asset)
        io.write_parquet(events, io.join(cfg.data_root, events_dir, f"{asset}.parquet"))
        clean = int((~events["start_censored"]).sum()) if events.height else 0
        rate = labels["target"].cast(pl.Float64).mean()
        print(f"[ok] {asset}: {events.height} events ({clean} clean), known "
              f"{labels['known'].mean():.3f}, target rate {rate if rate is None else round(rate, 4)}, "
              f"{time.time() - t0:.0f}s", flush=True)
        all_labels.append(labels.select("time", "asset", "known", "in_event", "target"))
        all_events.append(events)
    labels = pl.concat(all_labels)
    events = pl.concat(all_events)
    monthly = monthly_summary(labels, events)
    ov = overlap(events)
    series = series_summary(monthly, ov)
    out_dir.mkdir(parents=True, exist_ok=True)
    monthly.write_csv(out_dir / "monthly.csv")
    series.write_csv(out_dir / "series.csv")
    ov.select("asset", "start", "end", "duration_s", "end_censored", "other_venue", "other_coin") \
        .sort("start").write_csv(out_dir / "clean_events.csv")
    md = flags_md(series, monthly)
    if variant:
        md = md.replace("# Stress target sanity report", f"# Stress target sanity report: variant {variant}", 1)
    (out_dir / "summary.md").write_text(md, encoding="utf-8")
    print(f"[ok] sanity report written to {out_dir}")
from maic.labels.hmm import decode, fit_hmm, walk_forward_filter  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--method", default="events", choices=["events", "hmm_filter", "hmm_viterbi"])
    ap.add_argument("--usable", default=str(ROOT / "docs/quality/usable.csv"))
    ap.add_argument("--report-dir", default=str(ROOT / "docs/labels"))
    ap.add_argument("--variants", nargs="*", default=None,
                    help="robustness targets from label_variants ('all' = every one); main target if omitted")
    args = ap.parse_args()
    cfg = load_config(args.config)
    if args.method == "events":
        if args.variants is None:
            run_events(cfg, Path(args.usable), Path(args.report_dir))
        else:
            names = list(cfg.label_variants) if args.variants in ([], ["all"]) else args.variants
            for v in names:
                run_events(cfg, Path(args.usable), Path(args.report_dir), v)
        return
    for asset in cfg.assets:
        feats = io.read_asset_table(cfg.data_root, cfg.features_dir, asset)
        if args.method == "hmm_filter":
            labels = walk_forward_filter(feats, cfg.split.folds)
            labels = labels.with_columns((pl.col("regime") == 2).cast(pl.Int8).alias("target"))
        else:
            labels = decode(fit_hmm(feats, robust=False), feats, "viterbi")
            labels = labels.with_columns((pl.col("regime") == 2).cast(pl.Int8).alias("target"))
        io.write_asset_table(labels, cfg.data_root, cfg.labels_dir, asset)


if __name__ == "__main__":
    main()
