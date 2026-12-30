"""Load the study windows and save paired forecasts without the underlying prices."""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SAVED = ROOT / "followup" / "results"
FRESH = ROOT / "results" / "followup"
GAPS = (1, 4, 8, 12, 15, 16, 17, 20, 24)
COUNTS = {"ETF": 2736, "ETTh1": 826, "ETTh2": 826}
GZIP = {"method": "gzip", "mtime": 0}


def load_windows(root, split="test"):
    """Keep the full data index so each forecast can be matched to its source row."""
    data = root / "data"
    metadata = pd.read_csv(data / "windows.csv")
    keep = metadata.scope.eq(split)
    cases = metadata.loc[keep, ["dataset", "series", "origin", "scale"]].copy()
    cases.index.name = "row"
    if split == "test":
        assert cases.dataset.value_counts().to_dict() == COUNTS
        assert not cases.duplicated(["dataset", "series", "origin"]).any()
        for dataset, group in cases.groupby("dataset"):
            dates = 456 if dataset == "ETF" else 118
            assert group.origin.nunique() == dates
            assert group.groupby("series").size().eq(dates).all()

    with np.load(data / "windows.npz") as archive:
        history = archive["context"][keep]
        targets = archive["target"][keep]
    assert history.shape == (len(cases), 256) and np.isfinite(history).all()
    assert np.isfinite(targets[:, [15, 31]]).all() and (cases.scale > 0).all()
    return cases, history, targets


def delayed(history, gap):
    """Append missing slots without dropping any observed values."""
    return np.pad(history, [(0, 0), (0, gap)], constant_values=np.nan)


def save_errors(model, horizon, gap, cases, targets, original, later):
    """Both requests predict the same target, indexed from the last observation."""
    assert original.shape == later.shape == (len(cases), 3)
    assert np.isfinite(original).all() and np.isfinite(later).all()
    target = targets[:, horizon - 1, None]
    scale = cases.scale.to_numpy()[:, None]
    errors = cases.drop(columns="scale").copy()
    for prefix, forecast in [("a", original), ("n", later)]:
        columns = [prefix + str(q) for q in (10, 50, 90)]
        errors[columns] = (forecast.astype(float) - target) / scale

    FRESH.mkdir(parents=True, exist_ok=True)
    errors.to_csv(FRESH / f"{model}_H{horizon}_g{gap}.csv.gz", compression=GZIP)


def summary_dir(fresh):
    return ROOT / "output" / ("followup-fresh" if fresh else "followup")
