"""B1 + B7: regular grid, causal features, code matches written definitions."""

from datetime import timedelta

import numpy as np
import polars as pl

from maic.features import formulas as F
from maic.features.build import build_features, model_feature_columns, trades_to_bars
from maic.timegrid import assert_regular_grid
from tests.conftest import make_trades


def test_grid_is_regular_and_bar_size_matches(features):
    assert_regular_grid(features, 10)


def test_bar_timestamp_is_bar_end(trades):
    tr = trades["BTCUSDT"]
    bars = trades_to_bars(tr, 10)
    first = bars.row(0, named=True)
    in_bar = tr.filter(pl.col("time") < first["time"])
    # every trade counted in the first bar happened strictly before its timestamp
    assert first["n_buy"] + first["n_sell"] == in_bar.height


def test_features_are_causal():
    """Changing trades AFTER time t must not change any feature at or before t."""
    a = make_trades(hours=2, seed=1)
    cut = a["time"][a.height // 2]
    b = a.with_columns(pl.when(pl.col("time") > cut).then(pl.col("price") * 1.5)
                       .otherwise(pl.col("price")).alias("price"))
    fa = build_features(a, "X").filter(pl.col("time") <= cut)
    fb = build_features(b, "X").filter(pl.col("time") <= cut)
    cols = [c for c in fa.columns if c not in ("time", "asset")]
    for c in cols:
        x, y = fa[c].to_numpy(), fb[c].to_numpy()
        assert np.allclose(x, y, equal_nan=True), c


def test_vectorised_features_match_formulas(trades):
    """Parity: polars columns == formulas.py for one 300 s window (definitions in one place)."""
    tr = trades["ETHUSDT"]
    feats = build_features(tr, "ETHUSDT")
    row = feats.filter(pl.col("RV_300s").is_not_null()).row(500, named=True)
    t_end = row["time"]
    win = tr.filter((pl.col("time") >= t_end - timedelta(seconds=300)) & (pl.col("time") < t_end))
    # log returns are trade-to-trade over the whole series, so take them from the full set
    full = tr.with_columns(pl.col("price").log().diff().fill_null(0).clip(-0.5, 0.5).alias("r"))
    r = full.filter((pl.col("time") >= t_end - timedelta(seconds=300)) & (pl.col("time") < t_end))["r"].to_numpy()
    buy = ~win["is_buyer_maker"].to_numpy()
    q = win["qty"].to_numpy()
    assert np.isclose(row["OFI_300s"], F.ofi(q[buy].sum(), q[~buy].sum()))
    assert np.isclose(row["TCI_300s"], F.tci(buy.sum(), (~buy).sum()))
    assert np.isclose(row["intensity_300s"], F.intensity(len(q), 300))
    assert np.isclose(row["RV_300s"], F.realized_volatility((r ** 2).sum()))
    assert np.isclose(row["ILLIQ_300s"], F.illiq(np.abs(r).sum(), q.sum()))
    assert np.isclose(row["size_HHI_300s"], F.size_hhi((q ** 2).sum(), q.sum()))
    bars = feats.filter((pl.col("time") > t_end - timedelta(seconds=300)) & (pl.col("time") <= t_end))
    lam = F.kyle_lambda(bars["ret_bar"].to_numpy(), bars["sv_bar"].to_numpy())
    assert np.isclose(row["Kyle_lambda_300s"], lam, rtol=1e-4, atol=1e-10)


def test_tci_is_count_imbalance_not_herfindahl():
    assert np.isclose(F.tci(3, 1), 0.5)  # (3-1)/(3+1)
    assert np.isclose(F.size_hhi(2.0, 2.0), 0.5)   # two equal trades of size 1


def test_price_levels_are_not_model_inputs(features):
    cols = model_feature_columns(features)
    assert not [c for c in cols if c.startswith("VWAP_") and not c.startswith("VWAP_dev")]
    assert "VWAP_dev_300s" in cols
    assert "close" not in cols
