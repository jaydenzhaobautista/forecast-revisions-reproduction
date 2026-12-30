"""Hold the target at step 32 and vary the number of missing observations."""

import argparse
import sys
from pathlib import Path

import numpy as np
from windows import GAPS, ROOT, delayed, load_windows, save_errors

sys.path.insert(0, str(ROOT / "src"))
from predictor import Predictor

HORIZON = 32


def compare_previous(path, rows, original, later):
    """The original robustness run also tested a 16-step gap."""
    with np.load(path) as previous:
        np.testing.assert_array_equal(previous["rows"], rows)
        for key, current in [("anchor", original), ("native", later)]:
            difference = np.abs(previous[key][:, -1] - current).max()
            print(key, "max difference from earlier run:", difference)


def sweep(root, model_root):
    cases, history, targets = load_windows(root)
    for model in ("chronos-2", "chronos-bolt-small"):
        predictor = Predictor(model, model_root=model_root)
        original = predictor.predict(history, HORIZON)[:, -1]
        assert (original[:, 2] > original[:, 0]).all()

        previous = root / "results" / f"overnight_config_{model}_L256_H32_g16.npz"
        for gap in GAPS:
            paused = delayed(history, gap)
            later = predictor.predict(paused, HORIZON - gap)[:, -1]
            assert (later[:, 2] >= later[:, 0]).all()
            if gap == 16 and previous.is_file():
                compare_previous(previous, cases.index, original, later)
            save_errors(model, HORIZON, gap, cases, targets, original, later)
            print(model, "gap", gap, "pairs", len(cases), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--models", type=Path, default=ROOT / "models")
    args = parser.parse_args()
    sweep(args.root, args.models)
