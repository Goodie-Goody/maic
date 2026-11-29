"""Look at the raw data: one interactive HTML page per hour (or a few hours).

For each coin, the three exchanges are drawn on the same charts so you can
compare them directly:

    1. Mid price (every second, from the rebuilt order book)
    2. Spread in basis points
    3. Depth within 2 bps of mid (USDT) -- the stress target is built on this
    4. Trades per minute
    5. Order-flow imbalance per minute (buy volume - sell volume) / total

Hover any chart to read exact values; drag to zoom, double-click to reset.
Colours are fixed per exchange (Binance blue, Bybit orange, OKX aqua).
"""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone

import polars as pl

from maic import io
from maic.data.cryptohftdata import VENUES, local_path, venue_symbol
from maic.data.normalize import normalize_book, normalize_trades
from maic.features.book import BookState, replay

VENUE_COLORS = {"binance": "#257de0", "bybit": "#f47230", "okx": "#00b894"}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


def load_hour(root: str, venue: str, symbol: str, day: date, hours) -> tuple[pl.DataFrame, pl.DataFrame]:
    """(per-second book photos, raw trades) for the given hours. Empty frames if missing."""
    ex = VENUES.get(venue, venue)
    sym = venue_symbol(ex, symbol)
    photos, trades, state = [], [], BookState()
    for h in hours:
        start = datetime(day.year, day.month, day.day, h, tzinfo=timezone.utc)
        bp = local_path(root, ex, "orderbook", sym, day, h)
        if io.exists(bp):
            p, state = replay(normalize_book(io.read_parquet(bp)), 1.0, start=start + timedelta(seconds=1),
                              end=start + timedelta(hours=1, seconds=1), state=state)
            photos.append(p)
        else:
            state.valid = False
        tp = local_path(root, ex, "trades", sym, day, h)
        if io.exists(tp):
            trades.append(normalize_trades(io.read_parquet(tp)))
    ph = pl.concat(photos, how="diagonal_relaxed") if photos else pl.DataFrame()
    tr = pl.concat(trades) if trades else pl.DataFrame()
    return ph, tr


def per_minute_flow(trades: pl.DataFrame) -> pl.DataFrame:
    if trades.is_empty():
        return trades
    buy = ~pl.col("is_buyer_maker")
    return trades.sort("time").group_by_dynamic("time", every="1m").agg(
        pl.len().alias("trades"),
        ((pl.when(buy).then(pl.col("qty")).otherwise(0).sum() - pl.when(~buy).then(pl.col("qty")).otherwise(0).sum())
         / pl.col("qty").sum()).alias("ofi"),
    )


def summary_row(venue: str, ph: pl.DataFrame, tr: pl.DataFrame) -> dict:
    row = {"exchange": venue, "trades": tr.height}
    if not ph.is_empty() and "valid" in ph.columns:
        v = ph.filter(pl.col("valid"))
        row.update({
            "book valid %": round(100 * ph["valid"].mean(), 1),
            "median spread (bps)": round(float(v["spread_bps"].median()), 4) if v.height else None,
            "median depth 2 bps (USDT)": f"{float((v['bid_2'] + v['ask_2']).median()):,.0f}" if v.height else None,
            "levels per side": int(((v["n_bid_levels"] + v["n_ask_levels"]) / 2).median()) if v.height else None,
            "book reach, median (bps)": round(float(v["reach_bps"].median()), 1) if v.height else None,
        })
    return row


def build_report(root: str, day: date, hours, symbols, venues, out_html: str) -> str:
    import plotly.graph_objects as go

    sections = []
    first_fig = True
    for symbol in symbols:
        data = {v: load_hour(root, v, symbol, day, hours) for v in venues}
        charts = [
            ("Mid price (USDT)", "mid", "photos"),
            ("Spread (basis points)", "spread_bps", "photos"),
            ("Depth within 2 bps of mid (USDT, bid + ask)", "depth_2", "photos"),
            ("Trades per minute", "trades", "flow"),
            ("Order-flow imbalance per minute (−1 all sells … +1 all buys)", "ofi", "flow"),
        ]
        figs = []
        for title, col, src in charts:
            fig = go.Figure()
            for v in venues:
                ph, tr = data[v]
                if src == "photos":
                    if ph.is_empty():
                        continue
                    d = ph.with_columns((pl.col("bid_2") + pl.col("ask_2")).alias("depth_2")) \
                        if "bid_2" in ph.columns else ph
                    d = d.with_columns(pl.when(pl.col("valid")).then(pl.col(col)).alias(col))
                    x, y = d["time"].to_list(), d[col].to_list()
                else:
                    f = per_minute_flow(tr)
                    if f.is_empty():
                        continue
                    x, y = f["time"].to_list(), f[col].to_list()
                fig.add_trace(go.Scatter(x=x, y=y, name=v.capitalize(), mode="lines",
                                         line=dict(color=VENUE_COLORS.get(v), width=2),
                                         hovertemplate="%{y:,.4~f}<extra>" + v.capitalize() + "</extra>"))
            fig.update_layout(
                title=dict(text=f"{symbol}: {title}", font=dict(size=15, color=TEXT), x=0),
                height=300, margin=dict(l=60, r=20, t=50, b=40), hovermode="x unified",
                paper_bgcolor="#ffffff", plot_bgcolor="#ffffff", font=dict(color=TEXT2, size=12),
                legend=dict(orientation="h", y=1.02, x=1, xanchor="right", yanchor="bottom"),
                xaxis=dict(gridcolor=GRID, linecolor=GRID, title=None),
                yaxis=dict(gridcolor=GRID, linecolor=GRID, zerolinecolor=GRID, title=None),
            )
            figs.append(fig.to_html(full_html=False, include_plotlyjs=True if first_fig else False))
            first_fig = False
        rows = [summary_row(v, *data[v]) for v in venues]
        cols = list(dict.fromkeys(k for r in rows for k in r))
        table = "<table><tr>" + "".join(f"<th>{c}</th>" for c in cols) + "</tr>" + "".join(
            "<tr>" + "".join(f"<td>{r.get(c, '')}</td>" for c in cols) + "</tr>" for r in rows) + "</table>"
        sections.append(f"<h2>{symbol}</h2>{table}" + "".join(f"<div class='chart'>{f}</div>" for f in figs))

    hrs = f"{min(hours):02d}:00–{max(hours) + 1:02d}:00"
    html = f"""<!DOCTYPE html><html><head><meta charset="utf-8">
<title>MAIC data explorer {day} {hrs} UTC</title>
<style>
 body{{font-family:system-ui,-apple-system,Segoe UI,sans-serif;color:{TEXT};max-width:1200px;margin:24px auto;padding:0 16px}}
 h1{{font-size:22px;font-weight:600}} h2{{font-size:18px;margin-top:40px;border-top:1px solid {GRID};padding-top:16px}}
 p{{color:{TEXT2}}} table{{border-collapse:collapse;margin:8px 0 16px;font-size:13px}}
 th,td{{padding:4px 12px;border-bottom:1px solid {GRID};text-align:right}} th:first-child,td:first-child{{text-align:left}}
 .chart{{margin-bottom:8px}}
</style></head><body>
<h1>Data explorer: {day}, {hrs} UTC</h1>
<p>Spot markets, rebuilt order books sampled every second. Gaps in a line = book invalid or not covered.
Hover to read values · drag to zoom · double-click to reset.</p>
{''.join(sections)}
</body></html>"""
    with open(out_html, "w", encoding="utf-8") as f:
        f.write(html)
    return out_html
