"""Report figures. Pure functions: DataFrames in, PNG files out.

Every figure follows one fixed spec: solid hairline gridlines, >=8px markers with a
2px surface-coloured ring, bars at most 24px thick with a rounded data end and a
square baseline end, a 2px gap between touching bars, text in neutral inks only,
and one colour per entity everywhere (non-smoker = blue, smoker = orange).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import BoxStyle, FancyBboxPatch, Rectangle
from matplotlib.ticker import FuncFormatter

DPI = 200
PX = DPI / 96  # device pixels per CSS pixel; the mark spec is written in CSS pixels
PT = 0.75  # points per CSS pixel

SURFACE = "#ffffff"
INK = "#191919"
INK_SECONDARY = "#666666"
GRID = "#e7e7e7"
BASELINE = "#c2c2c2"
DEEMPHASIS = "#d0d0d0"
BLUE = "#257de0"  # categorical slot 1
ORANGE = "#f47230"  # categorical slot 2
NON_SMOKER, SMOKER = BLUE, ORANGE

STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "text.color": INK,
    "axes.labelcolor": INK_SECONDARY,
    "axes.labelsize": 9,
    "xtick.color": INK_SECONDARY,
    "ytick.color": INK_SECONDARY,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.5,
    "legend.frameon": False,
    "legend.labelcolor": INK_SECONDARY,
}

FEATURE_LABELS = {
    "age": "Age",
    "sex": "Sex",
    "bmi": "BMI",
    "children": "Children",
    "smoker": "Smoker",
    "region": "Region",
}


# --------------------------------------------------------------------------- helpers


def _figure(width_in: float, height_in: float) -> tuple[Figure, Axes]:
    fig = Figure(figsize=(width_in, height_in), dpi=DPI, facecolor=SURFACE)
    FigureCanvasAgg(fig)
    ax = fig.add_subplot()
    ax.set_facecolor(SURFACE)
    return fig, ax


def _decorate(
    ax: Axes,
    title: str,
    subtitle: str,
    *,
    grid: str | None = "y",
    xlabel: str | None = None,
    ylabel: str | None = None,
) -> None:
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(BASELINE)
    ax.spines["bottom"].set_linewidth(PT)
    if grid:
        ax.grid(axis=grid, color=GRID, linewidth=PT, linestyle="-")
    ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=6)
    if xlabel:
        ax.set_xlabel(xlabel, labelpad=8)
    if ylabel:
        ax.set_ylabel(ylabel, labelpad=8)
    ax.set_title(title, loc="left", fontsize=12.5, fontweight="semibold", color=INK, pad=30)
    note = ax.annotate(
        subtitle,
        xy=(0, 1),
        xycoords="axes fraction",
        xytext=(0, 12),
        textcoords="offset points",
        ha="left",
        va="bottom",
        fontsize=9,
        color=INK_SECONDARY,
    )
    # The title already reserves the vertical space; a long subtitle must not squeeze the plot.
    note.set_in_layout(False)


def _usd(value: float, _pos: int | None = None) -> str:
    return f"${value / 1000:,.0f}K" if abs(value) >= 1000 else f"${value:,.0f}"


def _px_per_unit(ax: Axes) -> tuple[float, float]:
    """Device pixels per data unit along x and y (valid once limits and layout are final)."""
    (x0, y0), (x1, y1) = ax.transData.transform([(0.0, 0.0), (1.0, 1.0)])
    return abs(x1 - x0), abs(y1 - y0)


def _thickness(ax: Axes, slot_fraction: float, *, horizontal: bool = False) -> float:
    """Bar thickness in data units: a fraction of the category slot, capped at 24px."""
    ux, uy = _px_per_unit(ax)
    across = uy if horizontal else ux
    return min(slot_fraction, 24 * PX / across)


def _bar(
    ax: Axes,
    center: float,
    value: float,
    thickness: float,
    color: str,
    *,
    horizontal: bool = False,
    radius_px: float = 4.0,
) -> None:
    """One bar from 0 to ``value``: rounded at the data end, square at the baseline."""
    if not np.isfinite(value) or value == 0:
        return
    ux, uy = _px_per_unit(ax)
    along, across = (ux, uy) if horizontal else (uy, ux)
    radius = min(radius_px * PX, abs(value) * along / 2, thickness * across / 2)
    low = min(0.0, value)
    if horizontal:
        xy, width, height = (low, center - thickness / 2), abs(value), thickness
    else:
        xy, width, height = (center - thickness / 2, low), thickness, abs(value)
    style = {"facecolor": color, "edgecolor": "none", "linewidth": 0}
    if radius < 1:
        ax.add_patch(Rectangle(xy, width, height, **style))
        return
    rx, ry = radius / ux, radius / uy
    ax.add_patch(
        FancyBboxPatch(
            xy,
            width,
            height,
            boxstyle=BoxStyle.Round(pad=0, rounding_size=rx),
            mutation_aspect=ry / rx,
            **style,
        )
    )
    # Cover the two baseline corners so the bar grows from a square base.
    if horizontal:
        ax.add_patch(Rectangle((0.0 if value > 0 else -rx, xy[1]), rx, height, **style))
    else:
        ax.add_patch(Rectangle((xy[0], 0.0 if value > 0 else -ry), width, ry, **style))


def _cap_label(ax: Axes, x: float, y: float, text: str) -> None:
    ax.annotate(
        text,
        xy=(x, y),
        xytext=(0, 4),
        textcoords="offset points",
        ha="center",
        va="bottom",
        fontsize=8.5,
        color=INK,
    )


def _smoker_legend(ax: Axes, *, marker: str = "o", loc: str = "upper left") -> None:
    handles = [
        Line2D(
            [],
            [],
            linestyle="none",
            marker=marker,
            markersize=7,
            markerfacecolor=color,
            markeredgecolor=SURFACE,
            markeredgewidth=1.0,
            label=label,
        )
        for label, color in (("Non-smoker", NON_SMOKER), ("Smoker", SMOKER))
    ]
    ax.legend(handles=handles, loc=loc, handletextpad=0.3, borderaxespad=0.3)


def _scatter_by_smoker(ax: Axes, df: pd.DataFrame, x: str, y: str) -> None:
    for is_smoker, color in ((False, NON_SMOKER), (True, SMOKER)):
        part = df[df["smoker"].astype(bool) == is_smoker]
        ax.scatter(
            part[x],
            part[y],
            s=48,
            color=color,
            edgecolors=SURFACE,
            linewidths=2 * PT,
            alpha=0.9,
            zorder=3,
        )


def _save(fig: Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor=SURFACE)
    return path


# --------------------------------------------------------------------------- figures


def plot_charges_vs(
    people: pd.DataFrame,
    feature: str,
    path: Path,
    *,
    title: str,
    subtitle: str,
    xlabel: str,
    reference: tuple[float, str] | None = None,
) -> Path:
    """Scatter of charges against one feature, coloured by smoking status."""
    with matplotlib.rc_context(STYLE):
        fig, ax = _figure(8, 5)
        _scatter_by_smoker(ax, people, feature, "charges")
        ax.set_ylim(0, float(people["charges"].max()) * 1.08)
        ax.yaxis.set_major_formatter(FuncFormatter(_usd))
        if reference:
            x, label = reference
            ax.axvline(x, color=INK_SECONDARY, linewidth=PT, zorder=2)
            ax.annotate(
                label,
                xy=(x, 1),
                xycoords=("data", "axes fraction"),
                xytext=(5, -2),
                textcoords="offset points",
                ha="left",
                va="top",
                fontsize=8.5,
                color=INK_SECONDARY,
            )
        _decorate(ax, title, subtitle, xlabel=xlabel, ylabel="Medical charges")
        _smoker_legend(ax)
        fig.tight_layout()
        return _save(fig, path)


def plot_bmi_smoker_means(table: pd.DataFrame, path: Path) -> Path:
    """Grouped columns of mean charges per BMI class, smokers next to non-smokers."""
    categories = [str(c) for c in table["bmi_category"]]
    non_smoker = table["non_smoker_mean"].astype(float).to_numpy()
    smoker = table["smoker_mean"].astype(float).to_numpy()
    counts = (table["non_smokers"] + table["smokers"]).astype(int).to_numpy()
    n = len(categories)
    with matplotlib.rc_context(STYLE):
        fig, ax = _figure(8, 4.8)
        ax.set_xlim(-0.6, n - 0.4)
        ax.set_ylim(0, float(np.nanmax(np.r_[non_smoker, smoker])) * 1.18)
        ax.yaxis.set_major_formatter(FuncFormatter(_usd))
        ax.set_xticks(
            range(n),
            [f"{c.capitalize()}\n{k:,} people" for c, k in zip(categories, counts, strict=True)],
        )
        _decorate(
            ax,
            "Mean charges by BMI class and smoking status",
            "WHO adult BMI classes; obese means BMI 30 or more",
            ylabel="Mean charges",
        )
        _smoker_legend(ax, marker="s")
        fig.tight_layout()

        thickness = _thickness(ax, 0.34)
        gap = 2 * PX / _px_per_unit(ax)[0]
        offset = (thickness + gap) / 2
        for i in range(n):
            _bar(ax, i - offset, non_smoker[i], thickness, NON_SMOKER)
            _bar(ax, i + offset, smoker[i], thickness, SMOKER)
        # Label only the pair with the widest gap: the story, not every bar.
        widest = int(np.nanargmax(smoker - non_smoker))
        for value, sign in ((non_smoker[widest], -1), (smoker[widest], 1)):
            _cap_label(ax, widest + sign * offset, value, f"${value / 1000:,.1f}K")
        return _save(fig, path)


def plot_cost_concentration(table: pd.DataFrame, path: Path) -> Path:
    """Share of total charges per cost decile, highlighting the most expensive decile."""
    deciles = table["cost_decile"].astype(int).tolist()
    shares = table["pct_of_total"].astype(float).to_numpy()
    n = len(deciles)
    with matplotlib.rc_context(STYLE):
        fig, ax = _figure(8, 4.6)
        ax.set_xlim(-0.6, n - 0.4)
        ax.set_ylim(0, float(shares.max()) * 1.2)
        ax.set_xticks(range(n), [f"D{d}" for d in deciles])
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _pos: f"{v:.0f}%"))
        _decorate(
            ax,
            "Share of total charges by cost decile",
            "Policyholders ranked by charges; D1 is the most expensive 10%",
            ylabel="Share of total charges",
        )
        fig.tight_layout()

        thickness = _thickness(ax, 0.6)
        for i, share in enumerate(shares):
            _bar(ax, i, share, thickness, BLUE if i == 0 else DEEMPHASIS)
        for i in (0, n - 1):
            _cap_label(ax, i, shares[i], f"{shares[i]:.1f}%")
        return _save(fig, path)


def plot_predicted_vs_actual(predictions: pd.DataFrame, model_name: str, path: Path) -> Path:
    """Test-split predictions against actual charges, coloured by smoking status."""
    df = predictions.astype({"charges": float, "predicted_charges": float})
    limit = float(max(df["charges"].max(), df["predicted_charges"].max())) * 1.06
    with matplotlib.rc_context(STYLE):
        fig, ax = _figure(6.8, 6.4)
        ax.plot([0, limit], [0, limit], color=INK_SECONDARY, linewidth=PT, zorder=2)
        # The top ~6% of the plot is empty by construction (limit = max * 1.06): label there.
        ax.annotate(
            "Perfect prediction",
            xy=(limit * 0.97, limit * 0.97),
            xytext=(-8, 0),
            textcoords="offset points",
            ha="right",
            va="center",
            fontsize=8.5,
            color=INK_SECONDARY,
        )
        _scatter_by_smoker(ax, df, "charges", "predicted_charges")
        ax.set_xlim(0, limit)
        ax.set_ylim(0, limit)
        ax.set_aspect("equal")
        ax.xaxis.set_major_formatter(FuncFormatter(_usd))
        ax.yaxis.set_major_formatter(FuncFormatter(_usd))
        _decorate(
            ax,
            "Predicted vs actual charges",
            f"Held-out test split, {model_name}. Points below the line are under-predicted.",
            grid="both",
            xlabel="Actual charges",
            ylabel="Predicted charges",
        )
        _smoker_legend(ax)
        fig.tight_layout()
        return _save(fig, path)


def plot_feature_importance(importance: pd.DataFrame, path: Path) -> Path:
    """Horizontal bars of permutation importance, largest at the top."""
    data = importance.sort_values("importance", ignore_index=True)
    values = data["importance"].astype(float).to_numpy()
    n = len(values)
    low, high = min(0.0, float(values.min())), float(values.max())
    with matplotlib.rc_context(STYLE):
        fig, ax = _figure(8, 1.7 + 0.42 * n)
        ax.set_ylim(-0.6, n - 0.4)
        ax.set_xlim(low * 1.5, high * 1.16)
        ax.set_yticks(range(n), [FEATURE_LABELS.get(f, f) for f in data["feature"]])
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _pos: f"{v:.1f}"))
        _decorate(
            ax,
            "What the selected model relies on",
            "Permutation importance on the test split: drop in R² when one feature is shuffled",
            grid="x",
        )
        ax.spines["bottom"].set_visible(False)
        ax.axvline(0, color=BASELINE, linewidth=PT, zorder=2)
        fig.tight_layout()

        thickness = _thickness(ax, 0.55, horizontal=True)
        for i, value in enumerate(values):
            _bar(ax, i, value, thickness, BLUE, horizontal=True)
            ax.annotate(
                f"{value:.3f}" if abs(value) >= 0.0005 else "0.000",
                xy=(max(value, 0.0), i),
                xytext=(5, 0),
                textcoords="offset points",
                ha="left",
                va="center",
                fontsize=8.5,
                color=INK,
            )
        return _save(fig, path)
