"""Parquet I/O for local folders or Google Cloud Storage.

Paths beginning with ``gs://`` go to GCS (``google-cloud-storage`` is
imported only when needed, so tests and local runs do not require it).
Layout of the store:

    {root}/{kind}/{asset}/{YYYY-MM}.parquet       kind = features | labels | ...
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import polars as pl


def _is_gcs(path: str) -> bool:
    return str(path).startswith("gs://")


def _split_gcs(path: str) -> tuple[str, str]:
    bucket, _, blob = str(path)[5:].partition("/")
    return bucket, blob


def join(*parts: str) -> str:
    head, *rest = [str(p) for p in parts]
    if _is_gcs(head):
        return "/".join([head.rstrip("/")] + [p.strip("/") for p in rest])
    return str(Path(head, *rest))


def exists(path: str) -> bool:
    if _is_gcs(path):
        from google.cloud import storage  # noqa: WPS433
        bucket, blob = _split_gcs(path)
        return storage.Client().bucket(bucket).blob(blob).exists()
    return Path(path).exists()


def read_parquet(path: str, columns: list[str] | None = None) -> pl.DataFrame:
    if _is_gcs(path):
        from google.cloud import storage
        bucket, blob = _split_gcs(path)
        with tempfile.NamedTemporaryFile(suffix=".parquet", delete=False) as tmp:
            storage.Client().bucket(bucket).blob(blob).download_to_filename(tmp.name)
        try:
            return pl.read_parquet(tmp.name, columns=columns)
        finally:
            os.remove(tmp.name)
    return pl.read_parquet(path, columns=columns)


def write_parquet(df: pl.DataFrame, path: str) -> None:
    if _is_gcs(path):
        from google.cloud import storage
        bucket, blob = _split_gcs(path)
        with tempfile.NamedTemporaryFile(suffix=".parquet", delete=False) as tmp:
            df.write_parquet(tmp.name, compression="snappy")
        try:
            storage.Client().bucket(bucket).blob(blob).upload_from_filename(tmp.name)
        finally:
            os.remove(tmp.name)
        return
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(path, compression="snappy")


def list_parquet(prefix: str) -> list[str]:
    if _is_gcs(prefix):
        from google.cloud import storage
        bucket, blob = _split_gcs(prefix)
        return sorted(
            f"gs://{bucket}/{b.name}"
            for b in storage.Client().list_blobs(bucket, prefix=blob.rstrip("/") + "/")
            if b.name.endswith(".parquet")
        )
    p = Path(prefix)
    return sorted(str(f) for f in p.glob("*.parquet")) if p.exists() else []


def read_asset_table(root: str, kind: str, asset: str) -> pl.DataFrame:
    """All monthly files for one asset, concatenated, sorted by time, with an ``asset`` column."""
    files = list_parquet(join(root, kind, asset))
    if not files:
        raise FileNotFoundError(f"no {kind} files for {asset} under {root}")
    df = pl.concat([read_parquet(f) for f in files], how="vertical_relaxed").sort("time")
    if "asset" not in df.columns:
        df = df.with_columns(pl.lit(asset).alias("asset"))
    return df


def write_asset_table(df: pl.DataFrame, root: str, kind: str, asset: str) -> list[str]:
    """Write one parquet per calendar month for one asset."""
    paths = []
    d = df.with_columns(pl.col("time").dt.strftime("%Y-%m").alias("_ym"))
    for (ym,), part in d.group_by("_ym", maintain_order=True):
        path = join(root, kind, asset, f"{ym}.parquet")
        write_parquet(part.drop("_ym").sort("time"), path)
        paths.append(path)
    return paths
