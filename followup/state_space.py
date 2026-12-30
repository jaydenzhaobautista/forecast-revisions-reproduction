"""Compare a 16-step forecast with eight steps of waiting followed by eight of prediction."""

import argparse
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm
from statsmodels.tsa.statespace.exponential_smoothing import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX
from windows import FRESH, GZIP, ROOT, load_windows, save_errors

Z = norm.ppf([0.1, 0.5, 0.9])
TOLERANCE = 1e-8  # absolute difference in the original measurement units


def propagate(filtered):
    """Advance the fitted state without observations. The noise matrices include scale."""
    transition = filtered.transition[..., 0]
    design = filtered.design[..., 0]
    selection = filtered.selection[..., 0]
    process_noise = selection @ filtered.state_cov[..., 0] @ selection.T
    state = filtered.filtered_state[:, -1]
    covariance = filtered.filtered_state_cov[:, :, -1]

    quantiles = []
    for step in range(1, 17):
        state = transition @ state + filtered.state_intercept[..., 0]
        covariance = transition @ covariance @ transition.T + process_noise
        if step > 8:
            mean = (design @ state + filtered.obs_intercept[..., 0]).item()
            variance = (design @ covariance @ design.T + filtered.obs_cov[..., 0]).item()
            quantiles.append(mean + np.sqrt(variance) * Z)
    return np.asarray(quantiles)


def fit_model(name, history):
    if name == "arima":
        model = SARIMAX(history, order=(1, 1, 0), trend="n", concentrate_scale=True)
    else:
        model = ExponentialSmoothing(
            history,
            trend=False,
            seasonal=None,
            initialization_method="concentrated",
            concentrate_scale=True,
        )
    model.ssm.tolerance = 0  # Disable the steady-state covariance approximation.
    return model.fit(disp=False, method="powell", maxiter=150, xtol=1e-8, ftol=1e-10)


def fit_case(job):
    name, row, history = job
    history = history.astype(float)
    center, scale = history.mean(), history.std()
    record = {"model": name, "row": row, "converged": False, "included": False}
    if scale == 0:
        return dict(record, reason="constant"), None

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = fit_model(name, (history - center) / scale)
    record["warnings"] = ",".join(sorted({w.category.__name__ for w in caught}))
    if not result.mle_retvals["converged"]:
        return dict(record, reason="nonconvergence"), None
    record.update(converged=True, coefficient=result.params[0])

    # Score the endpoint, but check the two paths at every shared step.
    direct = result.get_forecast(steps=16)
    original = direct.predicted_mean[8:, None] + np.sqrt(direct.var_pred_mean[8:, None]) * Z
    original = center + scale * original
    later = center + scale * propagate(result.filter_results)
    if not np.isfinite([original, later]).all() or original[-1, 2] <= original[-1, 0]:
        return dict(record, reason="nonfinite or zero width"), None

    difference = float(abs(original - later).max())
    record.update(
        included=True, reason="", max_error=difference, within_tol=difference <= TOLERANCE
    )
    return record, (original[-1], later[-1])


def main(root, jobs):
    cases, histories, targets = load_windows(root)
    diagnostics = []
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for name in ("arima", "ets"):
            indices, pairs = [], []
            rows = ((name, int(row), history) for row, history in zip(cases.index, histories))
            for i, (info, pair) in enumerate(pool.map(fit_case, rows, chunksize=32)):
                diagnostics.append(info)
                if pair is not None:
                    indices.append(i)
                    pairs.append(pair)
            if not pairs:
                raise ValueError(f"No usable fits for {name}")
            original, later = np.asarray(pairs).transpose(1, 0, 2)
            save_errors(name, 16, 8, cases.iloc[indices], targets[indices], original, later)
            print(name, len(indices), "included, terminal max", abs(later - original).max())

    pd.DataFrame(diagnostics).to_csv(FRESH / "fits.csv.gz", index=False, compression=GZIP)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--jobs", type=int, default=3)
    args = parser.parse_args()
    main(args.root, args.jobs)
