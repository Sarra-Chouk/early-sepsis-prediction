"""Scoped, accessible exploratory and presentation plotting defaults."""
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
import re
from uuid import uuid4
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns


@contextmanager
def plot_style(mode="exploratory", grayscale=False):
    """Temporarily apply readable Matplotlib settings for one plotting session.

    Exploratory mode uses compact labels; presentation mode increases type size.
    Colorblind-friendly colors are paired with markers and dashes so meaning is
    not carried by color alone. Grayscale uses the same redundant encodings.
    Usage: with plot_style("presentation"): create and export your figure.
    Original settings are restored when the with block ends.
    """
    if mode not in ("exploratory", "presentation"):
        raise ValueError("Unknown plotting mode")
    size = 10 if mode == "exploratory" else 12
    colors = sns.color_palette("colorblind", 8)
    if grayscale:
        colors = []
        for value in np.linspace(0.15, 0.75, 8):
            colors.append(str(value))
    # Marker and dash redundancy makes lines interpretable without color.
    cycle = (mpl.cycler(color=colors) + mpl.cycler(marker=["o", "s", "^", "D", "v", "P", "X", "<"])
             + mpl.cycler(linestyle=["-", "--", "-.", ":", "-", "--", "-.", ":"]))
    with mpl.rc_context({"font.family": "DejaVu Sans", "font.size": size,
                         "axes.titlesize": size + 2, "axes.labelsize": size,
                         "figure.figsize": (7, 4.5), "figure.constrained_layout.use": True,
                         "lines.linewidth": 1.8, "lines.markersize": 4,
                         "axes.prop_cycle": cycle, "image.cmap": "gray" if grayscale else "viridis",
                         "axes.spines.top": False, "axes.spines.right": False,
                         "savefig.dpi": 300}):
        yield


def color_scale(kind="sequential", midpoint=None, grayscale=False):
    """Choose a palette that matches the meaning of the variable being shown.

    Sequential palettes show ordered magnitudes; categorical palettes separate
    unordered groups. Diverging scales require a meaningful midpoint and must
    be paired with a centered normalization by the caller. Viridis is the default
    because its lightness changes consistently with value.
    """
    if kind == "diverging":
        if midpoint is None or not np.isfinite(midpoint):
            raise ValueError("A meaningful finite midpoint is required")
        return "BrBG" if not grayscale else "gray"
    if kind == "categorical":
        return sns.color_palette("colorblind") if not grayscale else sns.color_palette("gray", 8)
    if kind != "sequential":
        raise ValueError("Unknown scale kind")
    return "gray" if grayscale else "viridis"


def labeled_plot(x, y, *, title, xlabel, ylabel, kind="line", annotation=None, ax=None):
    """Create a labeled line or bar comparison and return the figure and axes.

    Supply a question-driven title and labels that state units and denominators.
    Lines sort x coordinates chronologically; use numeric hours or datetime
    objects for time. Nonnegative bars start at zero to preserve length-based
    comparisons. Pass an existing axes or override annotations as needed.
    """
    for label in (title, xlabel, ylabel):
        if not isinstance(label, str) or not label.strip():
            raise ValueError("Question-driven title and axis labels are required")
    if len(x) != len(y) or not len(x):
        raise ValueError("Supply matching nonempty coordinates")
    if kind not in ("line", "bar"):
        raise ValueError("Supported comparisons are line and bar")
    if ax is None:
        _, ax = plt.subplots()
    if kind == "line":
        order = np.argsort(x, kind="stable")
        ax.plot(np.asarray(x)[order], np.asarray(y)[order])
    else:
        ax.bar(x, y, hatch="//", edgecolor="black", linewidth=0.6)
        if min(y) >= 0:
            ax.set_ylim(bottom=0)
        else:
            ax.axhline(0, color="black", linewidth=0.8)
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
    if annotation:
        ax.annotate(annotation, (0.02, 0.98), xycoords="axes fraction", va="top")
    return ax.figure, ax


def export_figure(fig, directory, description, close=True):
    """Export a figure as a 300-DPI PNG and vector SVG, returning both paths.

    A descriptive slug, UTC timestamp and random suffix avoid filename clashes.
    Figures close by default, even if export fails, to prevent memory buildup
    during repeated experiments. If close=False, the caller must close the figure.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    slug = re.sub(r"[^a-z0-9]+", "-", description.lower()).strip("-")
    if not slug:
        raise ValueError("A descriptive filename is required")
    stem = f"{slug}-{datetime.now(timezone.utc):%Y%m%dT%H%M%S%fZ}-{uuid4().hex[:8]}"
    paths = []
    for extension in ("png", "svg"):
        paths.append(directory / f"{stem}.{extension}")
    try:
        for path in paths:
            fig.savefig(path, dpi=300, bbox_inches="tight")
    finally:
        if close:
            plt.close(fig)
    return paths
