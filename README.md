# When Forecasts Change Without New Data: An Audit of Time Series Foundation Models

Jayden Bautista and Jeffrey Zhou · California Institute of Technology

[AAAI 2027 Workshop on AI for Time Series Analysis (AI4TS)](https://uconn-dsis.github.io/ai4ts-aaai2027/) · Oral presentation

## Research Overview

If a sensor stops reporting for eight hours, should a model change its
forecast for the same time tomorrow? We compare two requests that contain
exactly the same observations. The second one ends with eight missing readings.

We tested Chronos-2, Chronos-Bolt, Moirai-1.1 and Moirai-2 on 44 time series
from financial markets, electricity transformers and air quality. The
[appendix experiments](followup/README.md) also test two fitted statistical
models and the input processing in Toto and TimesFM.

## Forecast Revisions in Practice

A transformer sensor sends its last reading at 23:00. We ask Moirai-2 to
forecast the oil temperature at 15:00 the next day. To simulate a maintenance
break, we withhold the next eight readings. At 07:00 we ask again, with eight
blanks at the end of the same history.

In the December 1 example below, the predicted median went from **4.38 to 6.69**
without a single new measurement. The recorded value at 15:00 was **4.15**.

![Two Moirai-2 forecasts on the ETTh1 dataset. The original and revised predictions diverge more on December 1 than on October 24.](docs/paired_examples.png)

The dots mark the predicted medians at 15:00. The shaded bands show 80%
prediction intervals. We ranked 118 days by how much the forecast moved
relative to the original interval width. The left panel shows a typical
change and the right one is near the 90th percentile.

The comparison always holds the target time fixed. Here, 15:00 is step 16
in the first request and step 8 in the second. When the pause itself tells
you nothing new, you can keep the original forecast for that time.

## Key Findings

- In the primary experiment, Chronos-2, Chronos-Bolt and Moirai-1.1 each
  changed at least one forecast quantile in all 4,388 cases. Median revisions
  ranged from 6.8% to 104.5% of the original prediction interval width.
- In Moirai-1.1, a number stored in a missing slot can still affect the
  forecast. Replacing zeros with the last reading while keeping the missing
  flags reduced mean loss by 23.9% to 73.1% across the three datasets.
- Correcting the input time axis made two Moirai-2 interfaces agree exactly
  on all 4,388 cases. Both still changed their forecasts after the pause.
- For Chronos, moving the pause from 15 to 16 steps reduced revisions.
  They grew again at 17 steps. At 16 steps the original readings retain
  their grouping, but the forecast step changes too.

## Reproducing the Experiments

From the repository root, use Python 3.12.

```bash
python3.12 -m venv .venv-analysis
.venv-analysis/bin/python -m pip install -r requirements-analysis.txt
.venv-analysis/bin/python reproduce.py
```

The last command runs offline on the saved scores. It verifies checksums,
recomputes 408 comparisons, rebuilds all 19 tables and four paper figures,
and independently checks 69 bootstrap intervals. It needs no model weights
or raw price data.

| Where to look | Contents |
| --- | --- |
| `output/tables/` and `output/figures/` | Original tables and plots, including the example above |
| `output/followup/` | Tables 11, 18 and 19, Figure 4 and the underlying summaries |
| [Published appendix results](followup/summary/) | Reference CSVs, LaTeX tables and the alignment plot |
| `results/replay_verification.json` | Checks performed and number of cases verified |

For a quick test of timing and scoring, run both commands.

```bash
.venv-analysis/bin/python -m unittest discover -s src
.venv-analysis/bin/python -m unittest discover -s followup
```

The paper cites [8c446b5](https://github.com/jaydenzhaobautista/forecast-revisions-reproduction/tree/8c446b5c8b8903bece24ff38ecc24b6f51c1b141)
for the original experiments. This version includes the camera-ready additions.
[MANIFEST.json](MANIFEST.json) covers code, dependencies, provenance, scores and
reference outputs. Documentation can change independently.

## Implementation Guide

| Question | Code |
| --- | --- |
| How do the target times line up? | [Generate the requests](src/run_pauses.py) and [score the shared targets](src/analyze_gaps.py) |
| Does the requested forecast length matter? | [Vary the length and the placement of the blanks](src/pause_controls.py) |
| Can a number marked as missing still affect the forecast? | [Change only the stored values](src/controls.py) and [compare the results](src/placeholder_summary.py) |
| Why did the two Moirai-2 interfaces disagree? | [Inspect the input shapes](minimal_moirai2_reproducer.py) or [check the correction](src/moirai2_repair.py) |
| When do ETF alerts change? | [Compare prices with changes from the last price](src/etf_reference.py) |
| When do larger revisions help or hurt? | [Separate gains and costs](followup/metrics.py) |
| Do the original input groups matter? | [Vary pause length at a fixed target](followup/sweep.py) |
| What does the model see after preprocessing? | [Inspect Toto and TimesFM inputs](followup/neural.py) |
| Should a forecast change while waiting? | [Compare two paths through ARIMA and ETS](followup/state_space.py) |

[Experiment notes](EXPERIMENTS.md) give the data splits, metrics, seeds and
exploratory checks. To generate fresh predictions, follow the
[model setup and inference instructions](RERUN.md).

## Datasets and Provenance

The repository includes scores and selected predictions. The raw datasets
and model weights are downloaded separately.

- [ETT](https://github.com/zhouhaoyi/ETDataset) provides 14 hourly electricity series across ETTh1 and ETTh2. [CC BY-ND 4.0](provenance/ETT_LICENSE.txt)
- [Beijing Multi-Site Air Quality](https://doi.org/10.24432/C5RK5G) provides 24 pollution series from 12 stations. Chen, S. (2017), UCI. CC BY 4.0.
- The six ETF series use adjusted closing prices from Yahoo Finance. Historical prices can change. The [source manifest](provenance/etf_source_manifest.json) identifies the November 13, 2026 snapshot used in the paper.
