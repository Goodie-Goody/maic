"""Exact sizes of every data layer, for the data report.

Storage: number of files and bytes per layer (raw by venue and kind; other
layers by series), straight from the bucket listing.
Rows:
  raw          rows per series and kind (sum of the checkpoint-1 hour checks)
  photos       per-second rows per series (parquet footers only, no download)
  features     1-minute bars per series
  labels       minutes, known minutes, labelled minutes, positive minutes
  events       events and clean events per series (main target)

Output: docs/quality/sizes.csv (storage), docs/quality/rows.csv, docs/quality/sizes.md

Example:
    python pipeline/07_sizes.py --config configs/v2_base.yaml
"""

import argparse
import struct
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import io as _bio  # noqa: E402

import polars as pl  # noqa: E402

from maic import io  # noqa: E402
from maic.config import load_config  # noqa: E402


def list_with_sizes(prefix: str) -> list[tuple[str, int]]:
    if io._is_gcs(prefix):
        bucket, blob = io._split_gcs(prefix)
        return [(f"gs://{bucket}/{b.name}", int(b.size or 0))
                for b in io._gcs().list_blobs(bucket, prefix=blob.rstrip("/") + "/")]
    p = Path(prefix)
    return [(str(f), f.stat().st_size) for f in p.rglob("*") if f.is_file()] if p.exists() else []


def parquet_rows(path: str, size: int) -> int:
    """Row count from the parquet footer only (two small range reads on GCS):
    the footer alone, wrapped in the parquet magic bytes, is a valid empty-data
    file whose metadata carries the row count."""
    if not io._is_gcs(path):
        return pl.scan_parquet(path).select(pl.len()).collect().item()
    bucket, name = io._split_gcs(path)
    blob = io._gcs().bucket(bucket).blob(name)
    tail = blob.download_as_bytes(start=size - 8, end=size - 1)
    flen = struct.unpack("<I", tail[:4])[0]
    footer = blob.download_as_bytes(start=size - 8 - flen, end=size - 9)
    return pl.scan_parquet(_bio.BytesIO(b"PAR1" + footer + tail)).select(pl.len()).collect().item()


def human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024:
            return f"{n:,.1f} {unit}"
        n /= 1024
    return f"{n:,.1f} PB"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--threads", type=int, default=32)
    args = ap.parse_args()
    cfg = load_config(args.config)
    root = cfg.data_root.rstrip("/")

    files = list_with_sizes(root)
    print(f"[ok] listed {len(files):,} files", flush=True)
    store = defaultdict(lambda: [0, 0])
    by_layer = defaultdict(list)
    for path, size in files:
        rel = path[len(root) + 1:].split("/")
        layer = rel[0]
        key = (layer, rel[1] if len(rel) > 2 else "", rel[2] if layer == "raw" and len(rel) > 3 else "")
        store[key][0] += 1
        store[key][1] += size
        by_layer[layer].append((path, size, rel))
    sizes = pl.DataFrame([{"layer": k[0], "part": k[1], "kind": k[2], "files": v[0], "bytes": v[1]}
                          for k, v in sorted(store.items())])
    out = ROOT / "docs" / "quality"
    out.mkdir(parents=True, exist_ok=True)
    sizes.write_csv(out / "sizes.csv")

    rows = []
    # raw rows from the checkpoint-1 hour checks
    for path, size, rel in by_layer.get("quality", []):
        if len(rel) >= 3 and rel[1] == "raw_hours" and path.endswith(".parquet"):
            h = io.read_parquet(path)
            for kind, n in h.group_by("kind").agg(pl.col("rows").sum()).iter_rows():
                rows.append({"series": rel[2], "layer": "raw", "kind": kind, "rows": int(n)})
    print("[ok] raw rows", flush=True)
    # photos and features: footers only
    for layer in ("photos", "features", "side_bars"):
        items = [(p, s, r) for p, s, r in by_layer.get(layer, []) if p.endswith(".parquet")]
        with ThreadPoolExecutor(args.threads) as ex:
            counts = list(ex.map(lambda t: parquet_rows(t[0], t[1]), items))
        agg = defaultdict(int)
        for (p, s, r), n in zip(items, counts):
            agg[r[1]] += n
        rows += [{"series": k, "layer": layer, "kind": "", "rows": v} for k, v in agg.items()]
        print(f"[ok] {layer} rows ({len(items):,} files)", flush=True)
    # labels and events (main target)
    for asset in cfg.assets:
        lab = pl.concat([io.read_parquet(f, columns=["known", "target"], only_existing=True)
                         for f in io.list_parquet(io.join(root, cfg.labels_dir, asset))])
        rows += [{"series": asset, "layer": "labels", "kind": "minutes", "rows": lab.height},
                 {"series": asset, "layer": "labels", "kind": "known", "rows": int(lab["known"].sum())},
                 {"series": asset, "layer": "labels", "kind": "labelled", "rows": int(lab["target"].is_not_null().sum())},
                 {"series": asset, "layer": "labels", "kind": "positive", "rows": int(lab["target"].sum())}]
        ev = io.read_parquet(io.join(root, cfg.events_dir, f"{asset}.parquet"))
        rows += [{"series": asset, "layer": "events", "kind": "all", "rows": ev.height},
                 {"series": asset, "layer": "events", "kind": "clean", "rows": int((~ev["start_censored"]).sum())}]
    rows = pl.DataFrame(rows).group_by("series", "layer", "kind").agg(pl.col("rows").sum()).sort("layer", "kind", "series")
    rows.write_csv(out / "rows.csv")
    write_md(root, files_count=len(files), total_bytes=sum(s for _, s in files), sizes=sizes, rows=rows, out=out)


def write_md(root, files_count, total_bytes, sizes, rows, out):
    rows = rows.group_by("series", "layer", "kind").agg(pl.col("rows").sum())     # one row per month file -> per series

    lines = ["# Data sizes (auto-generated by pipeline/07_sizes.py)", "",
             f"Bucket prefix `{root}`: {files_count:,} files, {human(total_bytes)}.", "",
             "## Storage by layer", "", "| layer | files | size |", "|---|---|---|"]
    for layer, nfiles, nbytes in sizes.group_by("layer").agg(pl.col("files").sum(), pl.col("bytes").sum()).sort("layer").iter_rows():
        lines.append(f"| {layer} | {nfiles:,} | {human(nbytes)} |")
    raw = sizes.filter(pl.col("layer") == "raw").group_by("part", "kind").agg(pl.col("files").sum(), pl.col("bytes").sum()).sort("part", "kind")
    lines += ["", "## Raw files by venue and kind", "", "| venue | kind | files | size |", "|---|---|---|---|"]
    lines += [f"| {p} | {k} | {f:,} | {human(b)} |" for p, k, f, b in raw.iter_rows()]
    rows = rows.with_columns(pl.col("kind").fill_null(""))
    piv = rows.with_columns((pl.col("layer") + pl.when(pl.col("kind") != "").then(":" + pl.col("kind")).otherwise(pl.lit(""))).alias("what")) \
        .pivot(on="what", index="series", values="rows").sort("series")
    lines += ["", "## Rows per series", "", "| " + " | ".join(piv.columns) + " |", "|" + "---|" * len(piv.columns)]
    lines += ["| " + " | ".join(f"{v:,}" if isinstance(v, int) else str(v) for v in r) + " |" for r in piv.iter_rows()]
    tot = rows.group_by("layer", "kind").agg(pl.col("rows").sum()).sort("layer", "kind")
    lines += ["", "## Totals", "", "| layer | kind | rows |", "|---|---|---|"]
    lines += [f"| {l} | {k} | {n:,} |" for l, k, n in tot.iter_rows()]
    (out / "sizes.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def md_from_csv():
    """Rebuild sizes.md from the two CSVs (no bucket access)."""
    out = ROOT / "docs" / "quality"
    sizes = pl.read_csv(out / "sizes.csv", schema_overrides={"part": pl.String, "kind": pl.String}).with_columns(
        pl.col("part", "kind").fill_null(""))
    rows = pl.read_csv(out / "rows.csv", schema_overrides={"kind": pl.String})
    write_md("(see config data_root)", int(sizes["files"].sum()), int(sizes["bytes"].sum()), sizes, rows, out)


if __name__ == "__main__":
    if "--from-csv" in sys.argv:
        md_from_csv()
    else:
        main()
