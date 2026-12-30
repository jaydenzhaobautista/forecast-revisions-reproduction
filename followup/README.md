# Camera-ready experiments

The [main replay](../README.md#reproducing-the-experiments) includes these results.
To work on just the appendix, run the following commands from the repository root
after setting up the analysis environment.

```bash
.venv-analysis/bin/python followup/summarize.py
.venv-analysis/bin/python followup/check.py
```

The first command writes to `output/followup/`. The second compares those
tables with the [published copies](summary/), recomputes the scores and
intervals independently and checks the Gaussian loss calculation by integration.

| Paper | Question | Results |
| --- | --- | --- |
| Table 11 | When a forecast changes, how often does the loss fall? | [Gains and costs](summary/directions.csv) |
| Table 18 | Do the fitted models and neural interfaces change their forecasts? | [Loss, drift and coverage](summary/followup.csv) |
| Table 19 and Figure 4 | Does the length of the pause matter for a fixed target? | [Nine pause lengths](summary/sweep.csv) and [plot](summary/alignment.pdf) |

## Reading the files

Each of the 23 paired comparisons uses the same 4,388 windows. Each row in
[results](results/) identifies a dataset, series and forecast origin. The
`row` column points to the corresponding row of `data/windows.csv`.

The six error columns store forecast minus observation divided by the mean
absolute change in the history. For example, `a50` is the original median
error and `n50` is the median error after the pause. The suffixes `10` and
`90` identify the two outer quantiles. These errors suffice to recompute loss,
coverage and revision size without sharing the underlying prices.

- **Table 11.** Within each series, rank cases by revision size, breaking ties
  by date. Use the same halves as Table 8. A gain is the average loss reduction
  among improvements. A cost is the average increase among deteriorations.
  Weighting these by their frequencies recovers the net change. The inputs are
  the [original paired losses](../cached/pause_scores.csv.gz).
- **Table 18.** The `_checks.csv.gz` files give the observed counts before
  and after the pause. `max_NL` is the largest difference between an eight-step
  forecast and the first eight steps of a longer request on the same input.
  [Fit diagnostics](results/fits.csv.gz) record convergence, warnings,
  inclusion and the maximum difference over the eight shared steps.
- **Table 19 and Figure 4.** For a pause of length `g`, append `g` missing slots
  to all 256 readings. Compare step `32 - g` of the later request with step 32
  of the original forecast. At 16 steps, a whole patch is missing. At 17,
  the final patch is still missing and the preceding one contains a blank.

For each draw we resample dates in blocks, keeping all series and both requests
together. Dates have six funds or seven electricity channels. The 2,000 paired
draws use eight-week blocks for funds and seven-day blocks for electricity,
with seed 20261118. We compute the percentage change in mean loss for each
draw and report the 2.5th and 97.5th percentiles.

## Fresh inference

Only run this section to generate new predictions. These CPU runs require
several GB of downloads and can take considerable time. They write to
`results/followup/`, leaving the published scores in `followup/results/` intact.
We used Python 3.12 on Apple Silicon. All commands start at the repository root.

### Data and Chronos

Skip data preparation if you already ran [the original models](../RERUN.md).
The [input hashes](inputs.txt) identify the study snapshot. To use your
own copy of the November 13, 2026 price panel, put it at `data/etf_panel.csv`
and skip `download_etf.py`. A new vendor download may contain revised prices.

```bash
python3.12 -m venv .venv-chronos
.venv-chronos/bin/python -m pip install -r requirements-chronos.lock
.venv-chronos/bin/python src/download_data.py
.venv-chronos/bin/python src/download_etf.py
.venv-analysis/bin/python src/prepare.py
.venv-analysis/bin/python followup/verify_windows.py
.venv-chronos/bin/python src/download_models.py --model chronos-2 --model chronos-bolt-small
.venv-chronos/bin/python followup/sweep.py
```

The verifier compares every history, scale and target with the local data.
Chronos uses the [original checkpoints](../asset_manifest.json), float32
batches of 64 and no cross-learning.

### ARIMA and ETS

```bash
python3.12 -m venv .venv-states
.venv-states/bin/python -m pip install -r followup/states.lock
.venv-states/bin/python followup/state_space.py --jobs 3
```

[The fitted models](state_space.py) are driftless ARIMA(1,1,0) and
level-only ETS(A,N,N). We standardize each history and fit once using
Powell optimization. One path forecasts 16 steps directly. The other
advances the same filtered state and covariance through eight missing
steps, then forecasts eight more. Both use the fitted noise scales.
We compare every shared quantile in original units with a tolerance
of 1e-8. All 4,388 cases per model were included.

### Toto and TimesFM

```bash
python3.12 -m venv .venv-extra
.venv-extra/bin/python -m pip install -r followup/neural.lock
.venv-extra/bin/python followup/assets.py
.venv-extra/bin/python followup/assets.py --verify-only
for model in toto toto-mask timesfm; do
  .venv-extra/bin/python followup/neural.py "$model" || exit 1
done
for model in toto toto-mask timesfm; do
  .venv-extra/bin/python followup/neural.py "$model" --full || exit 1
done
```

[The downloader](assets.py) checks the pinned source archives and model files
against [their hashes](assets.sha256). The runner loads both code and weights
from `assets/`. The first loop tests one development case per interface.
The second uses the test windows in batches of 32.

- [Toto 2.0, 22M](https://huggingface.co/Datadog/Toto-2.0-22m/tree/685e4ae3e2be8d8998025e53dd98e7fdcb296a89)
  receives the last reading in each missing slot with observation flags set
  to false. [Its input routine](https://github.com/DataDog/toto/blob/1d3e1c97ccf615016d38fe910602c905ae31fbb7/toto2/toto2/model.py#L1092-L1151)
  marks the last patch as observed. The `toto-mask` diagnostic restores
  the supplied flags after that step. Both paths read quantile indices 0, 4 and 8.
- [TimesFM 2.5, 200M](https://huggingface.co/google/timesfm-2.5-200m-pytorch/tree/1d952420fba87f3c6dee4f240de0f1a0fbc790e3)
  [fills the trailing blanks](https://github.com/google-research/timesfm/blob/ea457bd17a31c7df4d392ceef30bcb170ae1272a/src/timesfm/timesfm_2p5/timesfm_2p5_base.py#L157-L200)
  with the last reading. The runner checks inputs and padding before decoding.
  A 288-slot context retains the full history. We use the direct quantile
  head and read indices 1, 5 and 9.

## Compare with the paper

After the three runs above, compare their outputs with the published files.
The second command checks individual errors, diagnostics, summary values
and the rounded table cells. Different data or numerical libraries can
cause differences. Fresh summaries are in `output/followup-fresh/`.

```bash
.venv-analysis/bin/python followup/summarize.py --fresh
.venv-analysis/bin/python followup/check.py --fresh
```

Table 11 uses the original paired losses by default. If you also ran
[the four original models](../RERUN.md), first run `reproduce.py` to
regenerate the reference tables, then check the new forecasts and
recalculate Table 11 from them.

```bash
.venv-analysis/bin/python followup/check_original.py
.venv-analysis/bin/python src/pause_summary.py --study . --export output/new_pause_scores.csv.gz
.venv-analysis/bin/python followup/summarize.py --fresh --pause-scores output/new_pause_scores.csv.gz
.venv-analysis/bin/python followup/check.py --fresh
```
