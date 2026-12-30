"""Small examples for the timing and scoring conventions used in the appendix."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from metrics import score_cases
from windows import GAPS, delayed, save_errors


class ForecastTests(unittest.TestCase):
    def test_same_terminal_target(self):
        history = np.arange(256, dtype=float)[None, :]
        targets = np.arange(1.0, 65.0)[None, :]
        cases = pd.DataFrame({"scale": [2.0]}, index=pd.Index([12], name="row"))
        original = np.array([[30.0, 32.0, 34.0]])
        later = original + 2
        with tempfile.TemporaryDirectory() as tmp, patch("windows.FRESH", Path(tmp)):
            for gap in GAPS:
                paused = delayed(history, gap)
                np.testing.assert_array_equal(paused[:, :-gap], history)
                self.assertTrue(np.isnan(paused[:, -gap:]).all())
                save_errors("example", 32, gap, cases, targets, original, later)
                path = Path(tmp) / f"example_H32_g{gap}.csv.gz"
                errors = pd.read_csv(path, index_col="row")
                np.testing.assert_array_equal(errors.loc[12], [-1, 0, 1, 0, 1, 2])

    def test_loss_and_coverage(self):
        errors = pd.DataFrame([{"a10": -1, "a50": 0, "a90": 1, "n10": 1, "n50": 2, "n90": 3}])
        case = score_cases(errors).iloc[0]
        self.assertAlmostEqual(case.a, (0.1 + 0 + 0.1) / 3)
        self.assertAlmostEqual(case.n, (0.9 + 1 + 0.3) / 3)
        self.assertTrue(case.a_covered)
        self.assertFalse(case.n_covered)
        self.assertEqual(case.drift, 100)

    def test_crossed_median_keeps_its_label(self):
        errors = pd.DataFrame([{"a10": -1, "a50": 0, "a90": 1, "n10": -1, "n50": 2, "n90": 1}])
        case = score_cases(errors).iloc[0]
        self.assertTrue(case.n_crossed)
        self.assertAlmostEqual(case.n, (0.1 + 1 + 0.1) / 3)
        self.assertAlmostEqual(case.drift, 100 / 3)

    def test_zero_original_width(self):
        errors = pd.DataFrame([{"a10": 1, "a50": 1, "a90": 1, "n10": 0, "n50": 1, "n90": 2}])
        with self.assertRaisesRegex(ValueError, "interval width"):
            score_cases(errors)


if __name__ == "__main__":
    unittest.main()
