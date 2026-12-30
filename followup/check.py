"""Independent release checks. Run after summarize.py, without raw observations."""

import argparse
import json
from math import exp, pi, sqrt

import numpy as np
import pandas as pd
from scipy.integrate import quad
from windows import COUNTS, FRESH, ROOT, SAVED, summary_dir

CACHED = ROOT / "cached"
REFERENCE = ROOT / "followup" / "summary"
LEVELS = (0.1, 0.5, 0.9)


def bootstrap(before, later, width):
    """Independently draw blocks of dates, keeping the two forecasts paired."""
    n = len(before)
    rng = np.random.default_rng(20261118)
    changes = []
    for _ in range(2000):
        starts = rng.integers(0, n, size=(n + width - 1) // width)
        ids = np.concatenate([np.arange(k, k + width) for k in starts])[:n] % n
        changes.append(100 * (later[ids].sum() / before[ids].sum() - 1))
    return np.quantile(changes, [0.025, 0.975])


def independent_scores(row, cases):
    def loss_and_cover(key):
        errors = cases[[key + "10", key + "50", key + "90"]].to_numpy()
        # Errors are forecast minus outcome, already in units of the history scale.
        scores = np.where(errors > 0, errors * [0.9, 0.5, 0.1], -errors * [0.1, 0.5, 0.9])
        coverage = ((errors[:, 0] <= 0) & (errors[:, 2] >= 0)).mean()
        return errors, scores.mean(1), coverage

    original, loss_a, cover_a = loss_and_cover("a")
    later, loss_n, cover_n = loss_and_cover("n")
    drift = np.abs(original - later).mean(axis=1) * 100 / (original[:, 2] - original[:, 0])
    np.testing.assert_allclose(
        [
            drift.mean(),
            np.median(drift),
            drift.max(),
            loss_a.mean(),
            loss_n.mean(),
            100 * (loss_n.sum() / loss_a.sum() - 1),
            cover_a,
            cover_n,
        ],
        [
            row.mean_D,
            row.median_D,
            row.max_D,
            row.loss_A,
            row.loss_N,
            row.pct,
            row.cover_A,
            row.cover_N,
        ],
        atol=2e-10,
        rtol=1e-10,
    )
    # Independently resample every model, dataset and pause length.
    day = cases.assign(before=loss_a, later=loss_n).pivot(
        index="origin", columns="series", values=["before", "later"]
    )
    ci = bootstrap(
        day.before.mean(axis=1).values,
        day.later.mean(axis=1).values,
        8 if row.dataset == "ETF" else 7,
    )
    np.testing.assert_allclose(ci, [row.low, row.high], atol=1e-10, rtol=1e-10)


def compare_fresh_runs():
    """Check individual errors and diagnostics before comparing the aggregate results."""
    for saved in sorted(SAVED.glob("*.csv.gz")):
        pd.testing.assert_frame_equal(
            pd.read_csv(FRESH / saved.name),
            pd.read_csv(saved),
            rtol=1e-10,
            atol=1e-10,
            obj=saved.name,
        )
    for saved in sorted(SAVED.glob("*_pilot.json")):
        actual = json.loads((FRESH / saved.name).read_text())
        expected = json.loads(saved.read_text())
        for key in ("row", "split", "indices", "observed_counts"):
            assert actual[key] == expected[key], (saved.name, key)
        for key in ("losses", "drift", "max_NL"):
            np.testing.assert_allclose(actual[key], expected[key], rtol=1e-10, atol=1e-10)
    print("Fresh scores, fit records and input diagnostics match the published files")


def check_saved_summary(output, name):
    """Compare numeric results before rounding, then compare the typeset cells."""
    actual = pd.read_csv(output / f"{name}.csv")
    saved = pd.read_csv(REFERENCE / f"{name}.csv")
    pd.testing.assert_frame_equal(actual, saved, atol=1e-10, rtol=1e-10)
    if (output / f"{name}.tex").read_text() != (REFERENCE / f"{name}.tex").read_text():
        raise ValueError(f"Table differs from the published version: {name}")
    return actual


def check_tables(results, output):
    sweep = check_saved_summary(output, "sweep")
    comparison = check_saved_summary(output, "followup")
    assert len(sweep) == 54 and len(comparison) == 15
    assert comparison.max_NL.dropna().eq(0).sum() == 9

    # Tie every new score file back to the same ordered cases used in the paper.
    labels = ["dataset", "series", "origin"]
    baseline = pd.read_csv(CACHED / "pause_scores.csv.gz")
    expected = baseline.loc[baseline.model == "Chronos-2", labels].reset_index(drop=True)
    expected_rows = None
    for (model, horizon, gap), rows in pd.concat([sweep, comparison]).groupby(
        ["model", "h", "g"]
    ):
        cases = pd.read_csv(results / f"{model}_H{horizon}_g{gap}.csv.gz")
        assert cases.row.is_unique
        pd.testing.assert_frame_equal(cases[labels], expected)
        if expected_rows is None:
            expected_rows = cases.row
        pd.testing.assert_series_equal(cases.row, expected_rows)
        for row in rows.itertuples():
            subset = cases[cases.dataset == row.dataset]
            assert row.n == len(subset) == COUNTS[row.dataset]
            independent_scores(row, subset)

    for _, series in sweep.groupby(["model", "dataset"]):
        gaps = series.set_index("g")
        for metric in ["mean_D", "median_D"]:
            assert gaps.loc[16, metric] < min(gaps.loc[15, metric], gaps.loc[17, metric])
        assert gaps.loc[16, "low"] < 0 < gaps.loc[16, "high"]

    for _, fits in pd.read_csv(results / "fits.csv.gz").groupby("model"):
        np.testing.assert_array_equal(fits.row, expected_rows)
        assert fits.warnings.isna().all() and fits.max_error.max() <= 1e-8
    print("Checked 69 rows, 69 independently resampled intervals and six pause comparisons")


def check_directions(output):
    source = pd.read_csv(CACHED / "pause_reference.csv").set_index(["model", "dataset"])
    data = check_saved_summary(output, "directions")
    for row in data.itertuples():
        ref = source.loc[row.model, row.dataset]
        half = "large" if row.large else "small"
        assert row.better + row.worse + row.tied == row.n and not row.tied
        gain = row.gain * row.better / row.n
        cost = row.cost * row.worse / row.n
        np.testing.assert_allclose(
            [cost - gain, cost + gain, row.worse / row.n],
            [ref[half + "_net"], ref[half + "_absolute"], ref[half + "_worse"]],
            atol=1e-10,
        )
    print(
        "12 conditional gain/loss decompositions agree with the original signed and absolute means"
    )


def check_gaussian():
    # Integrate the two pieces of pinball loss independently of the published formula.
    # Truncating a standard Gaussian at 12 standard deviations has negligible tail error.
    def integrate(q, tau):
        def weighted(z):
            error = 100 + 4 * z - q
            pinball = tau * error if error >= 0 else (tau - 1) * error
            return pinball * exp(-z * z / 2) / sqrt(2 * pi)

        knot = np.clip((q - 100) / 4, -12, 12)
        return quad(weighted, -12, knot)[0] + quad(weighted, knot, 12)[0]

    def score(quantiles):
        return np.array(
            [
                np.mean([integrate(float(q), tau) for q, tau in zip(row, LEVELS)])
                for row in quantiles
            ]
        )

    for path in sorted(CACHED.glob("oracle_*.npz")):
        ref = json.loads((CACHED / "reported" / (path.stem + ".json")).read_text())
        rng = np.random.default_rng(2026111801)
        w = rng.normal(size=(512, 256)).cumsum(1)
        with np.load(path) as forecasts:
            histories = (100 + (w - w[:, -1:])).astype(np.float32)
            np.testing.assert_array_equal(histories, forecasts["context"])
            a = score(forecasts["original"])
            n = score(forecasts["native"])
        draws = rng.integers(0, 512, size=(2000, 512))
        ci = np.percentile((n - a)[draws].mean(1), [2.5, 97.5])
        np.testing.assert_allclose(
            [a.mean(), n.mean(), *ci],
            [ref["anchor_expected_pinball"], ref["native_expected_pinball"], *ref["ci95"]],
            atol=2e-6,
            rtol=1e-6,
        )
        print(path.stem, round(a.mean(), 6), round(n.mean(), 6), ci.round(6))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Use Python without -O so all checks are enabled.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fresh", action="store_true", help="Compare fresh runs to the paper")
    args = parser.parse_args()
    if args.fresh:
        compare_fresh_runs()
    output = summary_dir(args.fresh)
    check_tables(FRESH if args.fresh else SAVED, output)
    check_directions(output)
    check_gaussian()
