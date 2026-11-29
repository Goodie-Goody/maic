"""Data-quality checks (Step 4) and source-vs-source comparison.

Everything returns plain tables so the report can be saved and read later.
"""

from __future__ import annotations

from datetime import date

import numpy as np
import polars as pl

from maic import io
from maic.data.cryptohftdata import VENUES, hours_between, local_path, venue_symbol
from maic.data.normalize import normalize_book, normalize_trades
from maic.features.book import BookState, replay


def missing_hours(root: str, venue: str, symbol: str, kind: str, start: date, end: date) -> list[str]:
    ex = VENUES.get(venue, venue)
    sym = venue_symbol(ex, symbol)
    return [f"{d} {h:02d}:00" for d, h in hours_between(start, end)
            if not io.exists(local_path(root, ex, kind, sym, d, h))]


def _out_of_order(raw: pl.DataFrame) -> int:
    tcol = next((c for c in ("trade_time", "event_time", "received_time") if c in raw.columns), None)
    return int((raw[tcol].cast(pl.Int64).diff() < 0).sum()) if tcol else 0


def trades_hour_quality(raw: pl.DataFrame) -> dict:
    t = normalize_trades(raw)
    if t.is_empty():
        return {"rows": 0}
    secs = t["time"].diff().dt.total_seconds().drop_nulls()
    return {
        "rows": t.height,
        "duplicate_trade_ids": int(t.height - t["trade_id"].n_unique()) if t["trade_id"].null_count() == 0 else None,
        "bad_price_or_qty": int(((t["price"] <= 0) | (t["qty"] <= 0)).sum()),
        "time_out_of_order": _out_of_order(raw),
        "max_gap_s": float(secs.max()) if secs.len() else 0.0,
        "buyer_maker_share": float(t["is_buyer_maker"].mean()),
    }


def book_hour_quality(raw: pl.DataFrame, state: BookState | None = None) -> tuple[dict, BookState]:
    b = normalize_book(raw)
    before = (state.n_gaps, state.n_snapshots) if state else (0, 0)
    photos, state = replay(b, 1.0, state=state)
    out = {"rows": b.height, "snapshots": state.n_snapshots - before[1], "seq_gaps": state.n_gaps - before[0]}
    if photos.is_empty():
        return out | {"valid_share": 0.0}, state
    valid = photos["valid"].fill_null(False)
    out["valid_share"] = float(valid.mean())
    if valid.any():
        v = photos.filter(pl.col("valid"))
        out["crossed_share"] = float(v["crossed"].mean())
        out["median_spread_bps"] = float(v["spread_bps"].median())
        out["median_depth10_usdt"] = float((v["bid_10"] + v["ask_10"]).median())
        out["median_levels"] = float(((v["n_bid_levels"] + v["n_ask_levels"]) / 2).median())
        out["reach_bps_p05"] = float(v["reach_bps"].quantile(0.05))
        out["reach_bps_median"] = float(v["reach_bps"].median())
        for k in (1, 2, 5, 10, 25):
            out[f"reach_ge_{k}bps_share"] = float((v["reach_bps"] >= k).mean())
    return out, state


def quality_report(root: str, venue: str, symbol: str, start: date, end: date) -> pl.DataFrame:
    """One row per hour: trade checks + book checks. Missing files show as missing."""
    ex = VENUES.get(venue, venue)
    sym = venue_symbol(ex, symbol)
    rows, state = [], BookState()
    for d, h in hours_between(start, end):
        row = {"venue": venue, "symbol": symbol, "date": d, "hour": h}
        tp = local_path(root, ex, "trades", sym, d, h)
        bp = local_path(root, ex, "orderbook", sym, d, h)
        row["trades_file"] = io.exists(tp)
        row["book_file"] = io.exists(bp)
        if row["trades_file"]:
            row |= {f"trades_{k}": v for k, v in trades_hour_quality(io.read_parquet(tp)).items()}
        if row["book_file"]:
            q, state = book_hour_quality(io.read_parquet(bp), state)
            row |= {f"book_{k}": v for k, v in q.items()}
        else:
            state.valid = False
        rows.append(row)
    return pl.DataFrame(rows, infer_schema_length=None)


def summarize(report: pl.DataFrame) -> dict:
    n = report.height
    s = {"hours": n,
         "missing_trade_hours": int((~report["trades_file"]).sum()),
         "missing_book_hours": int((~report["book_file"]).sum())}
    for c in ["trades_duplicate_trade_ids", "trades_bad_price_or_qty", "trades_time_out_of_order", "book_seq_gaps"]:
        if c in report.columns:
            s[c] = int(report[c].fill_null(0).sum())
    for c in ["book_valid_share", "book_crossed_share", "book_median_spread_bps", "book_median_depth10_usdt",
              "book_median_levels", "book_reach_bps_p05", "book_reach_bps_median",
              "book_reach_ge_1bps_share", "book_reach_ge_2bps_share", "book_reach_ge_5bps_share",
              "book_reach_ge_10bps_share", "book_reach_ge_25bps_share"]:
        if c in report.columns:
            s[c + "_median"] = float(report[c].median()) if report[c].drop_nulls().len() else float("nan")
    return s


def compare_sources(a: pl.DataFrame, b: pl.DataFrame, cols=("mid", "spread_bps")) -> dict:
    """Compare two per-second book photo tables (e.g. CryptoHFTData vs crypto-lob-stream)
    joined on time. Both need ``time``, ``valid`` and the compared columns."""
    j = a.filter(pl.col("valid")).select("time", *cols).join(
        b.filter(pl.col("valid")).select("time", *cols), on="time", how="inner", suffix="_b")
    out = {"matched_seconds": j.height,
           "match_share_of_a": j.height / max(a.height, 1)}
    if j.is_empty():
        return out
    if "mid" in cols:
        diff_bps = ((j["mid"] - j["mid_b"]).abs() / j["mid"] * 1e4).to_numpy()
        out["mid_absdiff_bps_median"] = float(np.median(diff_bps))
        out["mid_absdiff_bps_p99"] = float(np.quantile(diff_bps, 0.99))
    for c in cols:
        if c != "mid":
            x, y = j[c].to_numpy(), j[f"{c}_b"].to_numpy()
            out[f"{c}_corr"] = float(np.corrcoef(x, y)[0, 1]) if x.std() > 0 and y.std() > 0 else float("nan")
    return out
