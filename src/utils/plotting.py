
from pathlib import Path

import matplotlib.pyplot as plt
import seaborn as sns


# ============================================================
# Color Palettes
# ============================================================

# Muted blue shades for general project visualizations.
BLUE_PALETTE = [
    "#24476B",  # Deep blue
    "#426C91",  # Steel blue
    "#668EAD",  # Muted blue
    "#91B2CC",  # Soft blue
    "#BED3E3",  # Light blue
]

# Contrasting colors for comparing two distinct categories.
CATEGORICAL_PALETTE = [
    "#426C91",  # Blue
    "#e8745d",  # Coral
]


# ============================================================
# Plot Style
# ============================================================

def set_plot_style():
    """Apply the project theme to Matplotlib and Seaborn defaults."""
    # Set the overall Seaborn theme and default color palette.
    sns.set_theme(
        style="white",
        palette=BLUE_PALETTE,
        font="DejaVu Sans"
    )

    # Configure the default Matplotlib figure appearance.
    plt.rcParams.update({
        "figure.figsize": (9, 5),
        "figure.dpi": 100,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.titlesize": 15,
        "axes.titleweight": "bold",
        "axes.titlelocation": "center",
        "axes.labelsize": 12,
        "axes.labelweight": "medium",
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 10,
        "legend.frameon": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#C3CBD6",
        "axes.labelcolor": "#34465A",
        "text.color": "#17263B",
        "xtick.color": "#607086",
        "ytick.color": "#607086",
        "grid.color": "#E8EDF3",
        "grid.linewidth": 0.8,
        "grid.alpha": 1.0,
        "lines.linewidth": 2.5,
        "savefig.facecolor": "white",
    })


# ============================================================
# Plot Formatting
# ============================================================

def format_plot(ax, title, xlabel, ylabel, legend=True, grid=True):
    """Apply project formatting and center the title above the axes.

    Args:
        ax (matplotlib.axes.Axes): Matplotlib axes to format in place.
        title (str): Text displayed above the axes.
        xlabel (str): Text for the horizontal axis label.
        ylabel (str): Text for the vertical axis label.
        legend (bool): Whether to show a legend when the plot has labelled elements.
        grid (bool): Whether to display horizontal gridlines.

    Returns:
        matplotlib.axes.Axes: The same axes after formatting.
    """
    # Set the plot title and align it to the left.
    ax.set_title(title, loc="center", pad=14)

    # Set the x-axis and y-axis labels.
    ax.set_xlabel(xlabel, labelpad=10)
    ax.set_ylabel(ylabel, labelpad=10)

    # Display subtle horizontal gridlines if requested.
    if grid:
        ax.grid(axis="y", visible=True)
        ax.set_axisbelow(True)
    else:
        ax.grid(visible=False)

    # Display the legend only if the plot contains labeled elements.
    handles, labels = ax.get_legend_handles_labels()

    if legend and handles:
        ax.legend(handles, labels, frameon=False)
    else:
        existing_legend = ax.get_legend()

        if existing_legend is not None:
            existing_legend.remove()

    # Remove the top and right axis borders.
    sns.despine(ax=ax)

    return ax


# ============================================================
# Save Plot
# ============================================================

def save_plot(fig, file_path, dpi=300):
    """Export a figure with the project's standard image settings.

    Args:
        fig (matplotlib.figure.Figure): Matplotlib figure to save.
        file_path (str | Path): Destination path. Parent directories are created as
            needed.
        dpi (int): Export resolution in dots per inch.
    """
    # Convert the provided path into a Path object.
    file_path = Path(file_path)

    # Create the destination directory if it does not exist.
    file_path.parent.mkdir(parents=True, exist_ok=True)

    # Save the figure with minimal unnecessary whitespace.
    fig.savefig(
        file_path,
        dpi=dpi,
        bbox_inches="tight",
        facecolor="white"
    )
