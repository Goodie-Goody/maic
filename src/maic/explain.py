"""Explaining the findings (descriptive, no model fitting).

1. Which side thins first in a stress event, and what trades / prices did before it
   (event study around clean event starts).
2. Is a clock cluster tied to New York time or to UTC? The daylight-saving switch moves New
   York against UTC by one hour, so a New York-anchored cause stays at the same NY minute in
   winter (EST) and summer (EDT), while a UTC-anchored cause moves by one hour on the NY clock.
"""

from __future__ import annotations

import numpy as np
import polars as pl

from maic.calendar import NY


def day_relative(df: pl.DataFrame, cols: list[str], by: str = "asset") -> pl.DataFrame:
    """value / median of the same series on the same UTC day (descriptive scale-free level)."""
    d = df.with_columns(pl.col("time").dt.date().alias("_day"))
    return d.with_columns([(pl.col(c) / pl.col(c).median().over(by, "_day")).alias(f"{c}_rel") for c in cols]
                          ).drop("_day")


def regular_grid(df: pl.DataFrame, bar_seconds: int = 60) -> pl.DataFrame:
    f = df.sort("time").unique("time", keep="last", maintain_order=True)
    tu, tz = f.schema["time"].time_unit, f.schema["time"].time_zone
    g = pl.DataFrame({"time": pl.datetime_range(f["time"].min(), f["time"].max(), f"{bar_seconds}s",
                                                eager=True, time_unit=tu, time_zone=tz)})
    return g.join(f, on="time", how="left")


def event_windows(grid: pl.DataFrame, starts: pl.Series, cols: list[str], before: int = 30,
                  after: int = 30, bar_seconds: int = 60) -> pl.DataFrame:
    """Long table: event (0..n-1), k (bars from start, -before..after), and each column at start + k.
    ``grid`` must be a regular bar grid (see regular_grid)."""
    t0 = grid["time"][0]
    idx = ((starts.cast(grid.schema["time"]) - t0).dt.total_seconds() // bar_seconds).cast(pl.Int64).to_numpy()
    ks = np.arange(-before, after + 1)
    n, K = len(idx), len(ks)
    pos = idx[:, None] + ks[None, :]
    ok = (pos >= 0) & (pos < grid.height)
    out = {"event": np.repeat(np.arange(n), K), "k": np.tile(ks, n)}
    for c in cols:
        v = grid[c].cast(pl.Float64).fill_null(np.nan).to_numpy()
        out[c] = np.where(ok, v[np.clip(pos, 0, grid.height - 1)], np.nan).ravel()
    return pl.DataFrame(out)


def lead_side(win: pl.DataFrame, bid: str = "bid_rel", ask: str = "ask_rel", ks=(0, 1)) -> pl.DataFrame:
    """Per event: the side whose depth (relative to its own day) is lower at the start
    ('bid' = buyers' side thinned more, 'ask' = sellers' side). None if unknown or tied."""
    s = win.filter(pl.col("k").is_in(list(ks))).group_by("event").agg(
        pl.col(bid).min().alias("b"), pl.col(ask).min().alias("a"))
    lead = (pl.when(pl.col("b").is_nan() | pl.col("a").is_nan() | pl.col("b").is_null() | pl.col("a").is_null())
            .then(None).when(pl.col("b") < pl.col("a")).then(pl.lit("bid"))
            .when(pl.col("a") < pl.col("b")).then(pl.lit("ask")).otherwise(None))
    return s.with_columns(lead.alias("lead")).select("event", "lead", pl.col("b").alias("bid_rel_at_start"),
                                                     pl.col("a").alias("ask_rel_at_start")).sort("event")


def boot_ci(x: np.ndarray, n_boot: int = 1000, seed: int = 0) -> tuple[float, float, float]:
    x = x[np.isfinite(x)]
    if len(x) < 5:
        return (np.nan, np.nan, np.nan)
    rng = np.random.default_rng(seed)
    b = x[rng.integers(0, len(x), (n_boot, len(x)))].mean(axis=1)
    return float(x.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def boot_diff(x: np.ndarray, y: np.ndarray, n_boot: int = 1000, seed: int = 0) -> tuple[float, float, float]:
    x, y = x[np.isfinite(x)], y[np.isfinite(y)]
    if len(x) < 5 or len(y) < 5:
        return (np.nan, np.nan, np.nan)
    rng = np.random.default_rng(seed)
    b = (x[rng.integers(0, len(x), (n_boot, len(x)))].mean(1) - y[rng.integers(0, len(y), (n_boot, len(y)))].mean(1))
    return float(x.mean() - y.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


# ----------------------------------------------------------------------------- clock anchoring
def ny_clock(times: pl.Series) -> pl.DataFrame:
    """NY minute of day, UTC minute of day, regime (EDT summer / EST winter), weekend flag (NY)."""
    t = times if times.dtype.time_zone else times.dt.replace_time_zone("UTC")
    ny = t.dt.convert_time_zone(NY)
    utc = t.dt.convert_time_zone("UTC")
    off_h = ((ny.dt.replace_time_zone(None) - utc.dt.replace_time_zone(None)).dt.total_seconds() / 3600).round(0)
    return pl.DataFrame({"ny_min": (ny.dt.hour().cast(pl.Int32) * 60 + ny.dt.minute()),
                         "utc_min": (utc.dt.hour().cast(pl.Int32) * 60 + utc.dt.minute()),
                         "regime": pl.Series(np.where(off_h.to_numpy() == -4, "EDT (summer)", "EST (winter)")),
                         "weekend": ny.dt.weekday() >= 6})


def window_rate(starts: pl.DataFrame, known: pl.DataFrame, lo: int, hi: int, clock: str = "ny_min") -> pl.DataFrame:
    """Event starts per 1,000 known minutes with clock minute in [lo, hi), per regime.
    ``starts``/``known``: frames from ny_clock (known = one row per known minute)."""
    s = starts.filter(pl.col(clock).is_between(lo, hi - 1)).group_by("regime").len("starts")
    k = known.filter(pl.col(clock).is_between(lo, hi - 1)).group_by("regime").len("known_minutes")
    return k.join(s, on="regime", how="left").with_columns(pl.col("starts").fill_null(0)).with_columns(
        (pl.col("starts") / pl.col("known_minutes") * 1000).alias("per_1000_min")).sort("regime")


def anchor_test(starts: pl.DataFrame, known: pl.DataFrame, ny_center: int, width: int = 10) -> pl.DataFrame:
    """Event rate in a window around ``ny_center`` (NY minute; EST definition) under three readings:
    the same NY minute in both regimes (NY-anchored), and the NY minute one hour later / earlier in
    summer (the same UTC minute as in winter, i.e. UTC-anchored). Compared with the day's average rate."""
    lo = ny_center - width // 2
    rows = []
    base = window_rate(starts, known, 0, 1440)
    for name, shift in (("same NY time", 0), ("NY +1h (same UTC as winter)", 60), ("NY -1h", -60)):
        r = window_rate(starts, known, lo + shift, lo + shift + width)
        rows.append(r.with_columns(pl.lit(name).alias("reading")))
    out = pl.concat(rows).join(base.select("regime", pl.col("per_1000_min").alias("all_day")), on="regime")
    return out.with_columns((pl.col("per_1000_min") / pl.col("all_day")).round(2).alias("x_all_day"))
