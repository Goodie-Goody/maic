"""Pretty, read-only view of a running (or finished) download.

Reads logs/download_status.json (written by pipeline/01_download.py every 100
files). Per-series counts come from that file; for a run started before they
were recorded, pass bucket=True to count the stored files in the bucket.
"""

from __future__ import annotations

import re
from collections import defaultdict
from datetime import datetime, timezone

from rich.console import Group
from rich.panel import Panel
from rich.progress_bar import ProgressBar
from rich.table import Table
from rich.text import Text

from maic import watchdog as wd

VENUE_ORDER = ["binance", "bybit", "okx"]
EXCHANGE_TO_VENUE = {"binance_spot": "binance", "bybit_spot": "bybit", "okx_spot": "okx"}
PATH_RE = re.compile(r"/raw/(?P<ex>[^/]+)/(?P<kind>trades|orderbook)/(?P<sym>[^/]+)/\d{4}-\d{2}-\d{2}/\d{2}\.parquet$")


def series_from_paths(paths, expected_per_series: int | None = None) -> dict:
    """Count stored files per 'venue SYMBOL kind' from bucket paths."""
    out: dict = defaultdict(lambda: {"expected": expected_per_series or 0, "ok": 0, "exists": 0,
                                     "missing": 0, "error": 0})
    for p in paths:
        m = PATH_RE.search(p)
        if not m:
            continue
        venue = EXCHANGE_TO_VENUE.get(m["ex"], m["ex"])
        sym = m["sym"].replace("-", "")           # OKX stores BTC-USDT
        out[f"{venue} {sym} {m['kind']}"]["exists"] += 1
    return dict(out)


def _age(ts: str) -> str:
    mins = (datetime.now(timezone.utc) - datetime.fromisoformat(ts)).total_seconds() / 60
    return f"{mins:.0f} min ago" if mins >= 1 else "just now"


def render(status: dict | None, alive: bool, series: dict | None = None):
    if status is None:
        return Panel("No status file yet — has the download started?", title="MAIC download", border_style="yellow")
    s = status
    total = max(s.get("total", 1), 1)
    stored = s.get("ok", 0) + s.get("exists", 0)
    state = ("[bold green]FINISHED" if s.get("finished") else
             "[bold green]RUNNING" if alive else "[bold red]NOT RUNNING")
    head = Text.from_markup(
        f"{state}[/]   processed [bold]{s.get('done', 0):,}[/] / {total:,} {s.get('unit', 'files')}   "
        f"stored [bold]{stored:,}[/]   missing [yellow]{s.get('missing', 0):,}[/]   "
        f"errors [{'red' if s.get('error') else 'green'}]{s.get('error', 0):,}[/]")
    bar = Table.grid(expand=True, padding=(0, 1))
    bar.add_column(ratio=1); bar.add_column(justify="right")
    bar.add_row(ProgressBar(total=total, completed=s.get("done", 0)),
                Text(f"{100 * s.get('done', 0) / total:.0f}%", style="bold"))
    eta = s.get("eta_h")
    info = Text.from_markup(
        f"speed [bold]{s.get('rate_text') or str(s.get('files_per_s', 0)) + ' ' + s.get('unit', 'files') + '/s'}[/] · "
        f"about [bold]{eta if eta is not None else '?'}[/] h left · "
        f"download memory [bold]{(s.get('rss_mb') or 0) / 1024:.1f} GB[/] · "
        f"last update {_age(s['updated'])}")
    machine = Text(wd.machine_report().replace("\n", " · "), style="dim")

    series = series or s.get("series") or {}
    rows: dict = defaultdict(dict)
    kinds: list[str] = []
    for key, c in series.items():
        venue, sym, kind = key.split()
        rows[(venue, sym)][kind] = c
        if kind not in kinds:
            kinds.append(kind)
    kinds.sort(key=lambda k: (k != "trades", k))
    names = {"orderbook": "order book"}
    table = Table(expand=True, header_style="bold", box=None, pad_edge=False)
    for col, just in [("venue", "left"), ("coin", "left")] + [(names.get(k, k), "right") for k in kinds] + \
                     [("missing", "right"), ("errors", "right")]:
        table.add_column(col, justify=just)
    for venue, sym in sorted(rows, key=lambda r: (VENUE_ORDER.index(r[0]) if r[0] in VENUE_ORDER else 9, r[1])):
        cells = []
        miss = err = 0
        for kind in kinds:
            c = rows[(venue, sym)].get(kind, {})
            have, exp = c.get("ok", 0) + c.get("exists", 0), c.get("expected", 0)
            pct = f" [dim]{100 * have / exp:.0f}%[/]" if exp else ""
            colour = "green" if exp and have >= exp - c.get("missing", 0) else "white"
            gap = f" [yellow]({c.get('missing', 0)} missing)[/]" if c.get("missing") else ""
            cells.append(f"[{colour}]{have:,}[/]{pct}{gap}")
            miss += c.get("missing", 0); err += c.get("error", 0)
        table.add_row(venue, sym.replace("USDT", ""), *cells,
                      f"[yellow]{miss}[/]" if miss else "0", f"[red]{err}[/]" if err else "0")

    parts = [head, bar, info, machine]
    if series:
        parts += [Text(""), table]
    else:
        parts += [Text("(per-coin counts appear after the next restart, or run with --bucket)", style="dim")]
    if s.get("recent_errors"):
        parts += [Text(""), Text("Recent errors:", style="bold red")] + [Text(f"  {e}", style="red") for e in s["recent_errors"]]
    return Panel(Group(*parts), title=f"[bold]MAIC {s.get('name', 'download')}", subtitle=f"started {s.get('started')} UTC",
                 border_style="green" if alive or s.get("finished") else "red")
