"""Optional fresh-input audit. Check every test window against the dated source rows."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from windows import GAPS, ROOT, load_windows


def main(root):
    meta, histories, targets = load_windows(root)
    raw = root / "data"
    panel = pd.read_csv(raw / "etf_panel.csv", parse_dates=["date"])
    for (dataset, series), sub in meta.groupby(["dataset", "series"]):
        rows = meta.index.get_indexer(sub.index)
        if dataset == "ETF":
            data = panel.loc[panel.symbol.eq(series)].sort_values("date").set_index("date")
            values = data.adj_close
            start = values.index.get_indexer(pd.to_datetime(sub.origin)) + 1
            assert (start > 0).all()
            assert (
                values.index[start - 1].to_period("W-FRI")
                != values.index[start].to_period("W-FRI")
            ).all()
            assert (values.index[start - 1].year >= 2017).all() and (
                values.index[start + 63].year <= 2025
            ).all()
        else:
            values = pd.read_csv(raw / f"{dataset}.csv", index_col="date", parse_dates=True)[
                series
            ]
            start = values.index.get_indexer(pd.to_datetime(sub.origin))
            np.testing.assert_array_equal(start, np.arange(11520, 14400 - 64, 24))
            assert (
                values.index[start + 15] - values.index[start - 1] == pd.Timedelta(hours=16)
            ).all()
            assert (
                values.index[start + 31] - values.index[start - 1] == pd.Timedelta(hours=32)
            ).all()
        assert values.index.is_monotonic_increasing and values.index.is_unique
        assert (start >= 256).all() and (start + 63 < len(values)).all()
        idx = start[:, None] + np.arange(-256, 64)
        window = values.to_numpy()[idx]
        if dataset == "ETF":
            window = 100 * window / window[:, 255:256]
        np.testing.assert_array_equal(window[:, :256].astype("float32"), histories[rows])
        np.testing.assert_array_equal(window[:, 256:].astype("float32"), targets[rows])
        np.testing.assert_allclose(
            abs(np.diff(window[:, :256])).mean(axis=1), sub.scale, rtol=1e-12
        )
        for h in (16, 32):
            gaps = (8,) if h == 16 else GAPS
            for g in gaps:
                np.testing.assert_array_equal(idx[:, 255 + h], (start + g) + (h - g) - 1)
    print("Verified 4,388 histories, scales, dates and targets")
    for name in ["etf_panel.csv", "ETTh1.csv", "ETTh2.csv", "windows.csv", "windows.npz"]:
        print(hashlib.sha256((raw / name).read_bytes()).hexdigest(), name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=ROOT)
    main(parser.parse_args().root)
