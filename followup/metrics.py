"""Recover drift, loss and interval coverage from paired, scaled forecast errors."""

import sys

import numpy as np
import pandas as pd
from windows import COUNTS, ROOT

sys.path.insert(0, str(ROOT / "src"))
from analyze_gaps import block_indices
from pause_summary import split_by_drift


def add_scores(cases, prefix):
    """The saved error is forecast minus observation, so positive errors are overshoots."""
    errors = cases[[prefix + q for q in ("10", "50", "90")]].to_numpy()
    assert np.isfinite(errors).all()
    cases[prefix] = np.maximum(-errors * [0.1, 0.5, 0.9], errors * [0.9, 0.5, 0.1]).mean(axis=1)
    cases[prefix + "_covered"] = (errors[:, 0] <= 0) & (errors[:, 2] >= 0)
    cases[prefix + "_crossed"] = (np.diff(errors, axis=1) < 0).any(axis=1)


def score_cases(cases):
    """Compare matching quantile labels, even when a median crosses an outer quantile."""
    if not cases.index.is_unique or cases.isna().any().any():
        raise ValueError("Missing values or repeated forecast rows")
    cases = cases.copy()
    add_scores(cases, "a")
    add_scores(cases, "n")
    width = cases.a90 - cases.a10
    if (width <= 0).any() or (cases.n90 < cases.n10).any():
        raise ValueError("Invalid interval width")
    movement = sum(abs(cases["n" + q] - cases["a" + q]) for q in ("10", "50", "90"))
    cases["width"] = width
    cases["drift"] = 100 * movement / (3 * width)
    return cases


def dataset_summary(cases, dataset, model, horizon, gap):
    """Give each date equal weight and resample the two requests together."""
    assert len(cases) == COUNTS[dataset]
    grouped = cases.groupby("origin", sort=True)
    assert grouped.size().eq(6 if dataset == "ETF" else 7).all()
    daily = grouped[["a", "n"]].mean()
    original, later = daily.to_numpy().T
    draws = block_indices(len(daily), 8 if dataset == "ETF" else 7)
    sampled = 100 * (later[draws].mean(1) / original[draws].mean(1) - 1)
    low, high = np.percentile(sampled, [2.5, 97.5])
    peak = cases.loc[cases.drift.idxmax()]
    total = cases.drift.sum()

    return {
        "model": model,
        "dataset": dataset,
        "peak_series": peak.series,
        "peak_origin": peak.origin,
        "peak_share": peak.drift / total if total else 0.0,
        "peak_width_scaled": peak.width,
        "h": horizon,
        "g": gap,
        "n": len(cases),
        "dates": len(daily),
        "mean_D": cases.drift.mean(),
        "median_D": cases.drift.median(),
        "max_D": cases.drift.max(),
        "loss_A": original.mean(),
        "loss_N": later.mean(),
        "pct": 100 * (later.mean() / original.mean() - 1),
        "low": low,
        "high": high,
        "cover_A": cases.a_covered.mean(),
        "cover_N": cases.n_covered.mean(),
        "crossed_A": cases.a_crossed.sum(),
        "crossed_N": cases.n_crossed.sum(),
        "max_NL": cases.max_NL.max() if "max_NL" in cases else None,
    }


def scores(results, model, horizon, gap):
    path = results / f"{model}_H{horizon}_g{gap}.csv.gz"
    cases = score_cases(pd.read_csv(path, index_col="row"))
    if model in {"toto", "toto-mask", "timesfm"}:
        checks = pd.read_csv(results / f"{model}_checks.csv.gz", index_col="row")
        assert checks.index.equals(cases.index)
        assert checks.before.eq(256).all()
        assert checks.after.eq(256 if model == "toto-mask" else 264).all()
        assert np.isfinite(checks.max_NL).all()
        cases["max_NL"] = checks.max_NL

    for dataset, group in cases.groupby("dataset"):
        yield dataset_summary(group, dataset, model, horizon, gap)


def directions(data):
    """Use Table 8's within-series split to separate gains from costs in Table 11."""
    assert data.max_request_diff.max() == 0
    cases = split_by_drift(data[data.model.str.startswith("Chronos")])
    for (model, dataset, large), group in cases.groupby(["model", "dataset", "larger"]):
        change = group.loss_change
        assert 2 * len(change) == COUNTS[dataset]
        gains = -change[change < 0]
        costs = change[change > 0]
        yield {
            "model": model,
            "dataset": dataset,
            "large": large,
            "n": len(change),
            "better": len(gains),
            "worse": len(costs),
            "tied": int((change == 0).sum()),
            "gain": gains.mean(),
            "cost": costs.mean(),
            "absolute": change.abs().mean(),
            "net": change.mean(),
        }
