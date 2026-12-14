"""Plot the archived DDQN run. Use --notebook FILE to re-extract printed rows."""

import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

RESULTS = Path(__file__).resolve().parents[1] / "results" / "ddqn"
CSV = RESULTS / "training.csv"
FIELDS = (
    "episode",
    "reward",
    "loss",
    "updates",
    "memory",
    "gh_min_robust",
    "gh_last_robust",
    "gh_min_fast",
    "gh_last_fast",
)
ROW = re.compile(
    r"Ep\s+(\d+) \| R:\s+(-?\d+\.\d+) \| Loss: (\d+\.\d+|inf|nan) "
    r"\| upd:\s+(\d+) \| mem:\s+(\d+) "
    r"\| robust\[min/last\]=(\d+\.\d+)/(\d+\.\d+) "
    r"\| fast\[min/last\]=(\d+\.\d+)/(\d+\.\d+)"
)


def extract(path):
    """Read only printed episode metrics. Preserve all digits, inf and nan."""
    notebook = json.loads(path.read_text(encoding="utf-8"))
    rows = []
    for cell in notebook["cells"]:
        stream = "".join(
            "".join(output["text"])
            for output in cell.get("outputs", [])
            if output.get("name") == "stdout"
        )
        for line in stream.splitlines():
            if line.startswith("Ep "):
                match = ROW.fullmatch(line.strip())
                if not match:
                    raise ValueError(
                        f"Unrecognized episode line at row {len(rows) + 1}"
                    )
                rows.append(match.groups())
    if [int(row[0]) for row in rows] != list(range(5, 10001, 5)):
        raise ValueError("Expected every fifth episode from 5 through 10,000.")
    RESULTS.mkdir(parents=True, exist_ok=True)
    with CSV.open("w", encoding="utf-8", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(FIELDS)
        writer.writerows(rows)


def plot(data):
    step = data["episode"].astype(int)
    ratio, reward, loss = data["gh_min_robust"], data["reward"], data["loss"]
    low = ratio == ratio.min()
    inf = np.isinf(loss)
    first_nan = step[np.isnan(loss)][0]
    # Summarize the long constant tail below the plot to keep early changes visible.
    flat = (ratio == ratio[-1]) & (reward == reward[-1]) & np.isnan(loss)
    start = np.flatnonzero(~flat)[-1] + 1
    end = 2250
    if step[start] > end or not np.all(np.isnan(loss[step >= first_nan])):
        raise ValueError("Check the plot window and NaN interval for this run.")

    ink, gray, teal = "#173347", "#465e70", "#00665f"
    orange, red = "#af4b00", "#a02d42"
    fig = Figure(figsize=(10.5, 8.1), dpi=170, facecolor="white")
    fig.text(
        0.034,
        0.942,
        f"DDQN training on one 50D basis over {step[-1]:,} episodes",
        fontsize=18,
        weight="bold",
        color=ink,
    )
    fig.text(
        0.035,
        0.898,
        f"SVP Challenge, seed 0   ·   {step.size:,} records at 5-episode intervals"
        f"   ·   First {end:,} episodes shown",
        fontsize=12,
        color=gray,
    )
    top, middle, bottom = fig.subplots(3, 1, sharex=True)
    fig.subplots_adjust(left=0.095, right=0.965, bottom=0.193, top=0.805, hspace=0.55)

    def panel(ax, title, note, color=gray):
        ax.set_title(title, loc="left", color=ink, weight="bold", fontsize=13, pad=10)
        ax.set_title(note, loc="right", color=color, fontsize=11.5, pad=10)
        ax.set_xlim(0, end)
        ax.axvspan(first_nan, end, facecolor="#fff1ef", zorder=0)
        ax.axvline(first_nan, lw=1.2, ls="--", color=red)
        ax.grid(axis="y", color="#dce5e9", lw=0.9)
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, colors=gray, labelsize=11, pad=8)

    panel(
        top,
        "Minimum sampled ‖b₁‖ / GH",
        f"◆  {ratio.min():.6f} in {low.sum()} records, first at episode {step[low][0]:,}",
        teal,
    )
    top.set(ylim=(1.01, 1.69), yticks=[1.1, 1.3, 1.5])
    top.scatter(step, ratio, s=12, color=teal, alpha=0.55, linewidths=0)
    top.scatter(
        step[low], ratio[low], s=48, color=teal, marker="D", edgecolor="white", lw=0.8
    )

    panel(
        middle,
        "Total reward per episode",
        f"First recorded NaN loss at episode {first_nan:,}",
        red,
    )
    middle.set(ylim=(-1, 13), yticks=[0, 4, 8, 12])
    middle.scatter(step, reward, s=12, color="#275f9a", alpha=0.61, linewidths=0)

    panel(
        bottom,
        "Mean replay loss  ·  log scale",
        f"{inf.sum()} infinite losses, first recorded at episode {step[inf][0]:,}",
        orange,
    )
    bottom.set_yscale("log")
    bottom.set(ylim=(0.025, 2e9), yticks=[0.1, 100, 1e5, 1e8])
    positive = (loss > 0) & np.isfinite(loss)
    bottom.scatter(
        step[positive], loss[positive], s=12, color=ink, alpha=0.6, linewidths=0
    )
    # Infinity is categorical. Draw a rug at the top, outside the finite samples.
    bottom.scatter(
        step[inf],
        np.full(inf.sum(), 0.94),
        marker="|",
        s=70,
        transform=bottom.get_xaxis_transform(),
        color=orange,
        linewidths=1,
    )
    bottom.text(
        (first_nan + end) / 2,
        1e4,
        "NaN",
        ha="center",
        va="center",
        fontsize=12,
        color=red,
        weight="bold",
    )
    bottom.set_xticks(np.arange(0, end + 1, 250))
    bottom.xaxis.set_major_formatter("{x:,.0f}")
    bottom.set_xlabel("Episode", fontsize=12, color=ink, labelpad=6)
    fig.add_artist(Line2D([0.035, 0.965], [0.100, 0.100], color="#dce5e9", lw=1))
    last_reward = f"{reward[-1]:.3f}".replace("-", "−")
    fig.text(
        0.035,
        0.060,
        f"Episodes {step[start]:,}–{step[-1]:,}   ·   All {len(step) - start:,} records "
        f"show a ratio of {ratio[-1]:.6f}, a reward of {last_reward} and NaN loss.",
        color=ink,
        fontsize=11.5,
    )
    fig.text(
        0.035,
        0.026,
        "GH denotes the Gaussian heuristic. The loss plot omits two zeros before replay began.",
        color=gray,
        fontsize=10.6,
    )
    fig.savefig(RESULTS / "training.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--notebook", type=Path, help="Original notebook with saved outputs"
    )
    args = parser.parse_args()
    if args.notebook:
        extract(args.notebook)
    plot(np.genfromtxt(CSV, names=True, delimiter=","))
