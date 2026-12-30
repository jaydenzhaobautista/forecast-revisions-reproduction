"""Probe actual preprocessing and run the three fixed-target requests on held-out windows."""

import argparse
import json
import os
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from assets import DEFAULT_ASSETS, source_path
from windows import FRESH, GZIP, ROOT, delayed, load_windows, save_errors

BATCH = 32
LEVELS = [0.1, 0.5, 0.9]


class Toto:
    """Trace the input mask and optionally restore it after Toto prepares the history."""

    def __init__(self, path, restore):
        from toto2 import Toto2Model

        self.model = Toto2Model.from_pretrained(str(path)).cpu().eval()
        self.restore = restore
        self.indices = [self.model.output_head.knots.index(q) for q in LEVELS]
        assert self.indices == [0, 4, 8] and self.model.config.patch_size == 32

    def __call__(self, history, h):
        # Left-pad to a whole patch. Use the last value as the payload in all
        # eight missing slots, whether or not the caller's mask is respected.
        gap = history.shape[1] - 256
        left = (-history.shape[1]) % 32
        observed = np.isfinite(history)
        values = np.where(observed, history, history[:, 255:256])
        target = torch.from_numpy(np.pad(values, [(0, 0), (left, 0)]))[:, None]
        mask = torch.from_numpy(np.pad(observed, [(0, 0), (left, 0)]))[:, None]
        inputs = {
            "target": target,
            "target_mask": mask,
            "series_ids": torch.zeros(len(history), 1, dtype=torch.long),
        }
        assert (mask.sum(-1) == 256).all()
        prepare = self.model._prepare_forecast_inputs
        seen = []

        def inspect(inputs, count):
            full, flags, ids, dim = prepare(inputs, count)
            end = target.shape[-1]
            # The stock helper replaces the final 32 context flags with True.
            assert flags[..., end - 32 : end].all() and not flags[..., end:].any()
            if self.restore:
                flags[..., :end] = mask
            expected = mask.clone()
            if not self.restore:
                expected[..., -32:] = True
            assert torch.equal(flags[..., :end], expected)
            assert torch.equal(full[..., :end], target)
            seen.append(int(flags[0, 0, :end].sum()))
            return full, flags, ids, dim

        with patch.object(self.model, "_prepare_forecast_inputs", inspect):
            q = self.model.forecast(
                inputs, horizon=h, decode_block_size=None, has_missing_values=True
            )
        assert seen == [256 if self.restore else 256 + gap]
        return q[self.indices, :, 0].permute(1, 2, 0).numpy(), seen[0]


class TimesFM:
    """Check which observations reach the decoder after interpolation and padding."""

    def __init__(self, path):
        from timesfm import ForecastConfig, TimesFM_2p5_200M_torch

        self.model = TimesFM_2p5_200M_torch(torch_compile=False)
        self.model.load_checkpoint(str(path))
        self.model.model.eval()
        self.model.compile(
            ForecastConfig(
                max_context=288,
                max_horizon=128,
                per_core_batch_size=BATCH,
                normalize_inputs=False,
                use_continuous_quantile_head=False,
                force_flip_invariance=True,
                infer_is_positive=True,
                fix_quantile_crossing=True,
            )
        )
        self.indices = [1 + self.model.model.config.quantiles.index(q) for q in LEVELS]
        assert self.indices == [1, 5, 9]

    def __call__(self, history, h):
        real, width = history.shape
        expected = np.where(np.isfinite(history), history, history[:, 255:256])
        decode = self.model.compiled_decode
        seen = []

        def checked_decode(steps, values, masks):
            # Check the actual values and padding immediately before decoding,
            # excluding the dummy series used to complete a partial batch.
            batch = np.asarray(values)[:real]
            pads = np.asarray(masks)[:real]
            assert batch.shape == (real, 288)
            np.testing.assert_array_equal(batch[:, -width:], expected)
            assert pads[:, :-width].all() and not pads[:, -width:].any()
            seen.append(width)
            return decode(steps, values, masks)

        with patch.object(self.model, "compiled_decode", checked_decode):
            point, q = self.model.forecast(horizon=h, inputs=list(history))
        assert seen == [width]
        np.testing.assert_array_equal(q[:, :, 5], point)
        return q[:, :, self.indices], seen[0]


def load_model(name, assets):
    torch.backends.mkldnn.enabled = False  # Match the CPU runs on Apple Silicon.
    torch.set_num_threads(4)
    torch.manual_seed(20261118)
    os.environ["HF_HUB_OFFLINE"] = "1"
    source = source_path(assets, name)
    if not source.is_dir():
        raise FileNotFoundError(f"Missing {source}. Run followup/assets.py first.")
    sys.path.insert(0, str(source))
    models = assets / "models"
    if name == "timesfm":
        return TimesFM(models / "timesfm")
    return Toto(models / "toto", restore=name == "toto-mask")


@torch.inference_mode()
def run(model, histories):
    """Compare the same endpoint and check all eight shared outputs of the longer request."""
    pairs, diagnostics = [], []
    for start in range(0, len(histories), BATCH):
        history = histories[start : start + BATCH]
        paused = delayed(history, 8)
        original, before = model(history, 16)
        later, after = model(paused, 8)
        longer, count = model(paused, 16)
        assert before == 256 and count == after
        assert original.shape == longer.shape == (len(history), 16, 3)
        assert later.shape == (len(history), 8, 3)
        assert all(np.isfinite(v).all() for v in [original, later, longer])

        differences = np.abs(later - longer[:, :8]).max(axis=(1, 2))
        diagnostics.extend((before, after, diff) for diff in differences)
        pairs.append(np.stack([original[:, -1], later[:, -1]], axis=1))
        if start % 1024 == 0:
            print("completed", start + len(history), "/", len(histories), flush=True)
    return np.concatenate(pairs), diagnostics


def save_pilot(name, indices, cases, targets, pair, diagnostic):
    """Record a single development case before evaluating the test set."""
    original, later = pair
    residual = (targets[0, 15] - pair.astype(float)) / cases.scale.iloc[0]
    losses = np.maximum(residual * LEVELS, residual * (np.array(LEVELS) - 1)).mean(axis=1)
    assert np.isfinite(losses).all()
    check = {
        "row": int(cases.index[0]),
        "split": "dev",
        "indices": indices,
        "drift": float(np.mean(abs(later - original)) / (original[2] - original[0])),
        "losses": losses.tolist(),
        "observed_counts": list(diagnostic[:2]),
        "max_NL": float(diagnostic[2]),
    }
    print(check)
    (FRESH / f"{name}_pilot.json").write_text(json.dumps(check, indent=2) + "\n")


def main(args):
    model = load_model(args.model, args.assets)
    cases, histories, targets = load_windows(args.root, "test" if args.full else "dev")
    if not args.full:
        cases, histories, targets = cases.iloc[:1], histories[:1], targets[:1]

    pairs, diagnostics = run(model, histories)
    assert (pairs[:, 0, 2] > pairs[:, 0, 0]).all()
    FRESH.mkdir(parents=True, exist_ok=True)
    if not args.full:
        save_pilot(args.model, model.indices, cases, targets, pairs[0], diagnostics[0])
        return

    original, later = pairs.transpose(1, 0, 2)
    save_errors(args.model, 16, 8, cases, targets, original, later)
    checks = pd.DataFrame(diagnostics, index=cases.index, columns=["before", "after", "max_NL"])
    checks.to_csv(FRESH / f"{args.model}_checks.csv.gz", compression=GZIP)
    print(args.model, "max difference on shared steps:", checks.max_NL.max())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=["toto", "toto-mask", "timesfm"])
    parser.add_argument(
        "--full", action="store_true", help="Run the test set instead of the pilot"
    )
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--assets", type=Path, default=DEFAULT_ASSETS)
    main(parser.parse_args())
