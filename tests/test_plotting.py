"""Synthetic-only tests for plotting behavior."""
import matplotlib.pyplot as plt
import pytest
from PIL import Image
from src.utils.plotting import plot_style, labeled_plot, export_figure, color_scale


@pytest.mark.parametrize("mode,gray", [("exploratory", False), ("presentation", False), ("presentation", True)])
def test_figure_export(tmp_path, mode, gray):
    """Check chronological lines, PNG resolution, SVG export and figure cleanup."""
    original = plt.rcParams["font.size"]
    with plot_style(mode, gray):
        fig, ax = labeled_plot([3, 1, 2], [5, 2, 4], title="Synthetic: how does value change?",
                               xlabel="Elapsed time (hours)", ylabel="Synthetic value (a.u.)")
        assert ax.lines[0].get_xdata().tolist() == [1, 2, 3]
        paths = export_figure(fig, tmp_path, "synthetic-time-example")
        for path in paths:
            assert path.stat().st_size > 0
        with Image.open(paths[0]) as picture:
            assert picture.info["dpi"][0] == pytest.approx(300, abs=0.1)
        assert not plt.fignum_exists(fig.number)
    assert plt.rcParams["font.size"] == original


def test_bar_baseline_and_scales(tmp_path):
    """Check zero-based bar comparisons, unique export names and meaningful color scales."""
    with plot_style():
        fig, ax = labeled_plot(["A", "B"], [2, 5], kind="bar", title="Synthetic counts by group",
                               xlabel="Group", ylabel="Count (synthetic observations)")
        assert ax.get_ylim()[0] == 0
        first = export_figure(fig, tmp_path, "synthetic-bars", close=False)
        second = export_figure(fig, tmp_path, "synthetic-bars")
        assert first != second
    assert color_scale() == "viridis"
    with pytest.raises(ValueError):
        color_scale("diverging")
