"""Matplotlib figures for the notebook. Each function takes data and returns a figure.

Returns and VaR come in as decimals and are drawn in percent.
"""

from __future__ import annotations

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

from var_reality_check.backtest import GREEN_MAX, YELLOW_MAX

# A colourblind-safe order. Colour follows the method, so keep this mapping fixed.
BLUE, ORANGE = "#257de0", "#f47230"
METHOD_COLOURS = {
    "Historical simulation": BLUE,
    "Parametric (normal)": ORANGE,
}
NEUTRAL = "#9c9c9c"  # daily returns: the backdrop the VaR lines are judged against
REFERENCE = "#6b6b6b"  # dashed reference lines and their labels
TEXT = "#333333"
GRID = "#e6e6e6"

plt.rcParams.update(
    {
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "font.family": "sans-serif",
        "font.size": 10,
        "text.color": TEXT,
        "axes.labelcolor": TEXT,
        "xtick.color": TEXT,
        "ytick.color": TEXT,
    }
)


def _style(ax: plt.Axes) -> None:
    """Light horizontal gridlines, no box around the plot."""
    ax.grid(axis="y", color=GRID, linewidth=1)
    ax.grid(axis="x", visible=False)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(length=0)


def returns_with_var(
    returns: pd.Series, var_by_method: dict[str, pd.Series], confidence: float = 0.99
) -> plt.Figure:
    """Daily returns with each method's VaR line, one panel per method.

    The VaR is drawn as a negative return (the loss line). A dot marks every
    day whose return fell below it.
    """
    fig, axes = plt.subplots(
        len(var_by_method), 1, figsize=(11, 3.4 * len(var_by_method)), sharex=True, sharey=True
    )
    for ax, (method, var) in zip(axes, var_by_method.items()):
        var = var.dropna()
        tested = returns.loc[var.index]
        breach_days = tested[tested < -var]
        colour = METHOD_COLOURS[method]

        ax.plot(tested.index, tested * 100, color=NEUTRAL, linewidth=0.6, label="Daily return")
        ax.plot(var.index, -var * 100, color=colour, linewidth=2, label=f"{confidence:.0%} VaR")
        ax.scatter(
            breach_days.index,
            breach_days * 100,
            s=34,
            color=colour,
            edgecolor="white",
            linewidth=1,
            zorder=3,
            label="Breach",
        )
        expected = len(tested) * (1 - confidence)
        ax.set_title(
            f"{method}: {len(breach_days)} breaches in {len(tested):,} days "
            f"({expected:.1f} expected)",
            loc="left",
            fontsize=11,
        )
        ax.set_ylabel("Daily return (%)")
        ax.legend(loc="lower left", ncol=3, frameon=False)
        _style(ax)
    fig.tight_layout()
    return fig


def breaches_by_year(
    counts: pd.DataFrame, expected_per_year: float = 2.5, label_years: tuple[int, ...] = (2020, 2022)
) -> plt.Figure:
    """Breaches per calendar year for each method, against the expected count.

    `counts` has one row per year and one column per method. Dashed lines mark
    the expected count and where the Basel yellow and red zones start. Only the
    years in `label_years`, red-zone bars and zeros carry a number.
    """
    fig, ax = plt.subplots(figsize=(11, 4.6))
    years = list(counts.index)
    width = 0.3
    gap = 0.03  # a sliver of white between the two bars of a year
    offsets = [-(width + gap) / 2, (width + gap) / 2]

    for offset, method in zip(offsets, counts.columns):
        positions = [i + offset for i in range(len(years))]
        ax.bar(positions, counts[method], width=width, color=METHOD_COLOURS[method], label=method)
        for position, year, count in zip(positions, years, counts[method]):
            if year in label_years or count > YELLOW_MAX or count == 0:
                ax.text(position, count + 0.25, f"{count:.0f}", ha="center", va="bottom", fontsize=9)

    right_edge = len(years) - 0.45
    reference_lines = [
        (expected_per_year, f"Expected: {expected_per_year:g}"),
        (GREEN_MAX + 1, f"Basel yellow zone: {GREEN_MAX + 1}+"),
        (YELLOW_MAX + 1, f"Basel red zone: {YELLOW_MAX + 1}+"),
    ]
    for level, text in reference_lines:
        ax.axhline(level, color=REFERENCE, linewidth=1.5, linestyle=(0, (4, 3)), zorder=1)
        ax.text(right_edge, level, " " + text, ha="left", va="center", fontsize=9, color=REFERENCE)

    ax.set_xticks(range(len(years)), [str(year) for year in years])
    ax.set_xlim(-0.6, right_edge)
    top = max(counts.max().max(), YELLOW_MAX + 1) * 1.12
    ax.set_ylim(0, top)
    ax.set_yticks(range(0, int(top) + 1, 5))  # breaches are whole numbers
    ax.set_ylabel("Breaches of the 99% VaR in the year")
    ax.legend(loc="upper left", ncol=2, frameon=False)
    _style(ax)
    fig.tight_layout()
    fig.subplots_adjust(right=0.84)  # room for the reference-line labels
    return fig


def stress_years(
    returns: pd.Series, var_by_method: dict[str, pd.Series], years: tuple[int, ...] = (2020, 2022)
) -> plt.Figure:
    """A close-up of single years: daily returns as bars, both VaR lines on top.

    Each panel has its own vertical scale, because a 2020-sized axis would
    flatten every other year.
    """
    fig, axes = plt.subplots(len(years), 1, figsize=(11, 3.6 * len(years)))
    for ax, year in zip(axes, years):
        in_year = returns.loc[str(year)]
        ax.vlines(in_year.index, 0, in_year * 100, color=NEUTRAL, linewidth=1.2, label="Daily return")

        lowest_var = pd.Series(float("inf"), index=in_year.index)
        counts = []
        for method, var in var_by_method.items():
            var_in_year = var.loc[str(year)]
            ax.plot(
                var_in_year.index,
                -var_in_year * 100,
                color=METHOD_COLOURS[method],
                linewidth=2,
                label=f"{method} VaR",
            )
            counts.append(f"{int((in_year < -var_in_year).sum())} {method.lower()}")
            lowest_var = lowest_var.combine(var_in_year, min)

        # A day counts here if it fell below at least one of the VaR lines.
        breach_days = in_year[in_year < -lowest_var]
        ax.scatter(
            breach_days.index,
            breach_days * 100,
            s=34,
            color=TEXT,
            edgecolor="white",
            linewidth=1,
            zorder=3,
            label="Loss beyond at least one VaR line",
        )
        ax.set_title(f"{year} breaches: " + ", ".join(counts), loc="left", fontsize=11)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
        ax.set_ylabel("Daily return (%)")
        _style(ax)
    axes[0].legend(loc="upper right", ncol=2, frameon=False)
    fig.tight_layout()
    return fig
