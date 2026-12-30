"""Build Tables 11, 18 and 19 and Figure 4 from saved or freshly computed errors."""

import argparse
from pathlib import Path

import pandas as pd
from metrics import directions, scores
from windows import COUNTS, FRESH, GAPS, ROOT, SAVED, summary_dir

MODELS = {
    "arima": "ARIMA",
    "ets": "ETS",
    "toto": "Toto",
    "toto-mask": "Toto (mask)",
    "timesfm": "TimesFM",
}
CHRONOS = {"chronos-2": "Chronos-2", "chronos-bolt-small": "Chronos-Bolt"}


def write_table(output, name, header, rows):
    lines = [header, *rows, r"\bottomrule", r"\end{tabular}"]
    (output / f"{name}.tex").write_text("\n".join(lines) + "\n")


def row(*fields):
    return " & ".join(map(str, fields)) + r" \\"


def interval(result):
    def signed(v):
        return f"{v:+.1f}" if abs(v) >= 0.05 else "0.0"

    return f"{signed(result.pct)} [{signed(result.low)}, {signed(result.high)}]"


def model_table(summary, output):
    rows = []
    for r in summary.itertuples():
        if r.dataset == "ETF" and rows:
            rows.append(r"\midrule")
        rows.append(
            row(
                MODELS[r.model],
                r.dataset,
                f"{r.mean_D:.1f}",
                f"{r.median_D:.1f}",
                f"{r.loss_A:.3f}",
                f"{r.loss_N:.3f}",
                interval(r),
                f"{r.cover_A:.3f}",
                f"{r.cover_N:.3f}",
            )
        )
    write_table(
        output,
        "followup",
        r"""\begin{tabular}{llrrrrrrr}
\toprule
 & & \multicolumn{2}{c}{Drift (\%)} & \multicolumn{2}{c}{Loss} & Change (\%) & \multicolumn{2}{c}{Coverage} \\
\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){8-9}
Model & Data & Mean & Median & A & N & Estimate [95\% CI] & A & N \\
\midrule""",
        rows,
    )


def sweep_table(summary, output):
    rows = []
    for (model, g), part in summary.groupby(["model", "g"], sort=False):
        if g == 1 and rows:
            rows.append(r"\midrule")
        assert list(part.dataset) == list(COUNTS)
        label = CHRONOS[model] if g == 1 else ""
        rows.append(row(label, g, *(interval(r) for r in part.itertuples())))
    write_table(
        output,
        "sweep",
        r"""\begin{tabular}{lrrrr}
\toprule
Model & Pause $g$ & ETF & ETTh1 & ETTh2 \\
\midrule""",
        rows,
    )


def direction_table(summary, output):
    rows = []
    assert summary.tied.sum() == 0
    for (model, ds), pair in summary.groupby(["model", "dataset"]):
        cells = [model, ds]
        for r in pair.sort_values("large").itertuples():
            cells.extend([f"{100 * r.better / r.n:.1f}", f"{r.gain:.3f}", f"{r.cost:.3f}"])
        rows.append(row(*cells))
    write_table(
        output,
        "directions",
        r"""\begin{tabular}{llrrrrrr}
\toprule
 & & \multicolumn{3}{c}{Smaller revisions} & \multicolumn{3}{c}{Larger revisions} \\
\cmidrule(lr){3-5}\cmidrule(lr){6-8}
Model & Data & Better (\%) & Gain & Cost & Better (\%) & Gain & Cost \\
\midrule""",
        rows,
    )


def plot_sweep(summary, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "pdf.fonttype": 42,
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.65,
        }
    )
    fig, axes = plt.subplots(2, 3, figsize=(7.05, 3.55), sharex=True, sharey=True)
    for i, (model, label) in enumerate(CHRONOS.items()):
        for j, ds in enumerate(COUNTS):
            ax = axes[i, j]
            curve = summary[(summary.model == model) & (summary.dataset == ds)].sort_values("g")
            ax.axvline(16, color="#888888", ls=":", lw=1, zorder=0)
            ax.grid(axis="y", lw=0.45, color="#dedede")
            ax.plot(curve.g, curve.mean_D, "o-", ms=3.6, color="#075985", lw=1.35, label="Mean")
            ax.plot(
                curve.g, curve.median_D, "s--", ms=3.0, color="#a54312", lw=1.15, label="Median"
            )
            ax.set(
                xticks=[1, 4, 8, 12, 16, 20, 24],
                yticks=[0, 5, 10, 15, 20],
                ylim=(0, 20.5),
                xlim=(0, 25),
            )
            ax.tick_params(length=2, labelsize=8, pad=2)
            if not i:
                ax.set_title(ds, fontsize=10)
            if not j:
                ax.set_ylabel(label + "\nDrift (%)", fontsize=9)
    fig.subplots_adjust(
        left=0.112, right=0.99, bottom=0.197, top=0.915, hspace=0.18, wspace=0.13
    )
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="lower right",
        ncol=2,
        frameon=False,
        borderaxespad=0.1,
        bbox_to_anchor=(0.96, 0.003),
    )
    fig.text(0.17, 0.036, "Pause length (steps)", fontsize=9)
    fig.savefig(output / "alignment.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def check_fits(results):
    fits = pd.read_csv(results / "fits.csv.gz")
    assert fits.groupby("model").size().to_dict() == {"arima": 4388, "ets": 4388}
    assert fits.included.all() and fits.within_tol.all() and fits.converged.all()
    print(
        "Largest difference across shared steps:",
        fits.groupby("model").max_error.max().to_dict(),
    )


def main():
    if not __debug__:
        raise RuntimeError("Use Python without -O so all checks are enabled.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fresh", action="store_true", help="Read new runs from results/followup"
    )
    parser.add_argument(
        "--pause-scores",
        type=Path,
        help="Use a new export from src/pause_summary.py for Table 11",
    )
    args = parser.parse_args()
    if args.pause_scores and not args.fresh:
        parser.error("--pause-scores requires --fresh")
    results = FRESH if args.fresh else SAVED
    output = summary_dir(args.fresh)
    output.mkdir(parents=True, exist_ok=True)
    check_fits(results)

    pause_scores = pd.read_csv(args.pause_scores or ROOT / "cached" / "pause_scores.csv.gz")
    changes = pd.DataFrame(directions(pause_scores))
    changes.to_csv(output / "directions.csv", index=False)
    direction_table(changes, output)

    comparison = pd.DataFrame(row for model in MODELS for row in scores(results, model, 16, 8))
    comparison.to_csv(output / "followup.csv", index=False)
    model_table(comparison, output)

    sweep = pd.DataFrame(
        row for model in CHRONOS for gap in GAPS for row in scores(results, model, 32, gap)
    )
    sweep.to_csv(output / "sweep.csv", index=False)
    sweep_table(sweep, output)
    plot_sweep(sweep, output)
    print("Wrote Tables 11, 18 and 19 and Figure 4 to", output.relative_to(ROOT))


if __name__ == "__main__":
    main()
