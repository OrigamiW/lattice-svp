"""Rebuild the one-episode CPU trace figure with python tools/plot_blocks.py."""

import itertools
import json
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

RESULTS = Path(__file__).resolve().parents[1] / "results" / "ddqn"


def plot(data, config):
    dimension = config["dimension"]
    step = data["step"].astype(int)
    start = data["start_row"].astype(int)
    width = data["width"].astype(int)
    ratio = np.r_[config["initial_ratio"], data["ratio"]]
    if np.unique(data["episode"]).size != 1 or not np.array_equal(
        step, np.arange(1, 26)
    ):
        raise ValueError("Expected one 25-step episode.")
    if np.any((start < 0) | (width <= 0) | (start + width > dimension)):
        raise ValueError("Invalid block bounds.")
    if not np.isfinite(ratio).all():
        raise ValueError("Expected a measured ratio at every step.")
    updates = step[data["optimizer_steps"] > 0]
    if not updates.size or updates[0] != config["batch_size"]:
        raise ValueError("First update does not match the replay warm-up.")
    first_update = updates[0]

    ink, gray, teal = "#173347", "#465e70", "#00665f"
    blue, pale, orange = "#245c9f", "#eaf2f5", "#a84608"
    fig = Figure(figsize=(10.5, 4.9), dpi=170, facecolor="white")
    fig.text(
        0.027,
        0.911,
        "One DDQN episode from a fresh network",
        color=ink,
        size=17,
        weight="bold",
    )
    fig.text(
        0.972,
        0.912,
        f"{dimension} dimensions   ·   seed {config['seed']}   ·   {config['device'].upper()}",
        ha="right",
        color=gray,
        size=11.5,
    )

    def panel(bottom, height):
        ax = fig.add_axes([0.095, bottom, 0.88, height])
        ax.set_xlim(-0.5, step[-1] + 0.5)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, colors=gray, labelsize=10.5, pad=7)
        ax.set_xticks([])
        ax.set_yticks([])
        return ax

    # Each bar runs from the leading edge of the first row to the trailing
    # edge of the last row. The two lines underneath give the exact action.
    blocks = panel(0.51, 0.292)
    blocks.set_title(
        "Selected basis rows", loc="left", color=ink, weight="bold", fontsize=12
    )
    blocks.set_title(
        "Teal marks the rows reduced after global LLL",
        loc="right",
        color=gray,
        fontsize=11,
    )
    blocks.set_ylim(dimension - 0.5, -0.5)
    blocks.set_yticks([*range(0, dimension, 10), dimension - 1])
    blocks.bar(step, dimension, bottom=-0.5, width=0.89, color=pale)
    blocks.bar(step, width, bottom=start - 0.5, width=0.89, color=teal)
    blocks.text(
        0, (dimension - 1) / 2, "–", color=gray, ha="center", va="center", fontsize=12
    )
    numbers = panel(0.387, 0.108)
    numbers.set_ylim(-0.5, 1.5)
    numbers.set_yticks([1, 0], ["Start", "Width"])
    for y, values in [(1, start), (0, width)]:
        for x, value in enumerate(["–", *values]):
            numbers.text(
                x,
                y,
                str(value),
                fontsize=10.5,
                color=teal if x else gray,
                ha="center",
                va="center",
            )

    series = panel(0.093, 0.192)
    series.set_title(
        "First-vector ratio ‖b₁‖ / GH",
        loc="left",
        color=ink,
        weight="bold",
        fontsize=12,
    )
    series.set_title("Step 0 follows initial LLL", loc="right", color=gray, fontsize=11)
    series.set_ylim(1.17, 1.79)
    series.set_yticks([1.2, 1.4, 1.6])
    x = np.arange(len(ratio))
    series.set_xticks(x)
    series.annotate(
        "Step",
        (0, 0),
        xycoords="axes fraction",
        xytext=(-7, -7),
        textcoords="offset points",
        ha="right",
        va="top",
        color=gray,
        fontsize=10.5,
    )
    series.grid(axis="y", color=pale, lw=0.9)
    # Action t is chosen before the optimizer processes transition t.
    boundary = first_update + 0.5
    blocks.axvline(boundary, color=orange, lw=1.3, ls="--")
    series.axvline(boundary, color=orange, lw=1.3, ls="--")
    series.text(
        boundary + 0.3,
        1.65,
        f"First network update after step {first_update}",
        color=orange,
        va="center",
        weight="bold",
        fontsize=10.5,
    )
    series.step(x, ratio, where="post", color=blue, lw=2)
    series.scatter(x, ratio, s=26, facecolor=blue, edgecolor="white", lw=0.7, zorder=3)
    boundaries = np.r_[0, np.flatnonzero(np.diff(ratio)) + 1, len(ratio)]
    for left, right in itertools.pairwise(boundaries):
        series.annotate(
            f"{ratio[left]:.6f}",
            ((left + right - 1) / 2, ratio[left]),
            xytext=(0, 6),
            textcoords="offset points",
            color=blue,
            ha="center",
            fontsize=10.5,
            weight="bold",
        )
    fig.savefig(RESULTS / "blocks.png")


if __name__ == "__main__":
    plot(
        np.genfromtxt(RESULTS / "steps.csv", names=True, delimiter=","),
        json.loads((RESULTS / "config.json").read_text(encoding="utf-8")),
    )
