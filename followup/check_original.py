"""Compare fresh predictions from RERUN.md with cells in the original 16 tables."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from check import bootstrap
from windows import ROOT, load_windows

MODELS = {
    "chronos-2": "Chronos-2",
    "chronos-bolt-small": "Chronos-Bolt",
    "moirai-1.1-R-base": "Moirai-1.1",
    "moirai-2.0-R-small": "GluonTS",
}


def table_row(table, *keys):
    prefix = " & ".join(keys) + " & "
    path = ROOT / "output" / "tables" / f"{table}.tex"
    if not path.exists():
        raise FileNotFoundError(f"Run reproduce.py first to generate {path.name}.")
    line = next(line for line in path.read_text().splitlines() if line.startswith(prefix))
    return line.removeprefix(prefix).rstrip(" \\").split(" & ")


def predictions(path, rows, *keys):
    with np.load(path) as archive:
        np.testing.assert_array_equal(archive["rows"], rows)
        return [archive[key] for key in keys]


def loss(forecast, target, scale):
    error = target[:, None].astype(float) - forecast
    pinball = np.where(error >= 0, error * [0.1, 0.5, 0.9], -error * [0.9, 0.5, 0.1])
    return pinball.mean(axis=1) / scale


def interval(cases, before, after):
    daily = cases.groupby("origin")[[before, after]].mean()
    block = 8 if cases.dataset.iloc[0] == "ETF" else 7
    return bootstrap(daily[before].to_numpy(), daily[after].to_numpy(), block)


def check_dataset(label, dataset, cases):
    original = cases.original.mean()
    later = cases.later.mean()
    low, high = interval(cases, "original", "later")
    table = "moirai2" if label == "GluonTS" else "primary"
    assert table_row(table, label, dataset)[:3] == [
        f"{cases.drift.mean():.1f}",
        f"{100 * (later / original - 1):+.1f}",
        f"[{low:+.1f}, {high:+.1f}]",
    ], (label, dataset)
    if label == "GluonTS":
        return

    controls = table_row("controls", label, dataset)
    assert controls[:2] == [f"{original:.3f}", f"{later:.3f}"]
    assert controls[-1] == f"{cases.fresh.mean():.3f}"
    assert table_row("alerts", label, dataset)[-1] == f"{100 * cases.flip.mean():.1f}"
    if label == "Moirai-1.1":
        change = (cases.last_value - cases.later).groupby(cases.series).mean()
        assert (change > 0).sum() == (4 if dataset == "ETTh1" else 0)
        # The table reports a reduction, so negate and reverse the change interval.
        low, high = -interval(cases, "later", "last_value")[::-1]
        reduction = 100 * (1 - cases.last_value.mean() / later)
        assert table_row("encoding", dataset)[-1] == f"{reduction:.1f} [{low:.1f}, {high:.1f}]"


def audit(root):
    cases, _, targets = load_windows(root)
    results = root / "results"
    metadata = pd.read_csv(root / "data" / "windows.csv")
    threshold = metadata.loc[cases.index, "threshold"].to_numpy()
    scale = cases.scale.to_numpy()

    def decisions(forecast):
        return np.where(
            cases.dataset.eq("ETF"), forecast[:, 0] <= threshold, forecast[:, 2] >= threshold
        )

    for name, label in MODELS.items():
        filename = (
            "replication_moirai2.npz" if label == "GluonTS" else f"gap_{name}_test_full.npz"
        )
        anchor, paused = predictions(results / filename, cases.index, "0", "8")
        differences, drift = predictions(
            results / f"pause_controls_{name}.npz", cases.index, "request_abs_diff", "native"
        )
        assert differences.shape == (len(cases), 8, 3) and not differences.any()
        original, later = anchor[:, 15], paused[:, 7]
        width = original[:, 2] - original[:, 0]
        movement = np.mean(abs(original.astype(float) - later), axis=1)
        scored = cases.copy()
        scored["drift"] = 100 * movement / width
        assert np.isfinite(scored.drift).all()
        np.testing.assert_allclose(scored.drift, 100 * drift, rtol=2e-5, atol=2e-5)
        scored["original"] = loss(original, targets[:, 15], scale)
        scored["later"] = loss(later, targets[:, 15], scale)
        scored["flip"] = decisions(original) != decisions(later)

        if label == "GluonTS":
            path = results / "moirai2_corrected_array_test.npz"
            (corrected,) = predictions(path, cases.index, "quantiles")
            np.testing.assert_array_equal(paused, corrected)
        else:
            path = results / f"control_{name}_fresh.npz"
            (fresh,) = predictions(path, cases.index, "quantiles")
            scored["fresh"] = loss(fresh[:, 7], targets[:, 15], scale)
        if label == "Moirai-1.1":
            path = results / f"control_{name}_masked_forward_fill.npz"
            (filled,) = predictions(path, cases.index, "quantiles")
            scored["last_value"] = loss(filled[:, 7], targets[:, 15], scale)

        for dataset, group in scored.groupby("dataset"):
            check_dataset(label, dataset, group)
        print(name, "checked targets, revisions, paired loss and intervals")
    print("All four longer requests match on all eight shared steps.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Use Python without -O so all checks are enabled.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    audit(parser.parse_args().root)
