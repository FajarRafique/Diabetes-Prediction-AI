"""
plotting.py - one place for chart style, so every figure in Results/ looks the same.

Colours: blue = "no diabetes / negative", orange = "diabetes / positive"; no pink or red tones.
"""
import matplotlib

matplotlib.use("Agg")                      # draw to files, never open a window
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

BLUE = "#257de0"
ORANGE = "#f47230"
AQUA = "#00b894"
YELLOW = "#f2a600"
VIOLET = "#6a4ce2"
GREEN = "#008a17"
GREY = "#8a8f98"
INK = "#191919"
SERIES = [BLUE, ORANGE, AQUA, YELLOW, VIOLET, GREEN]

# diverging map (negative = blue, neutral = light grey, positive = orange) for heatmaps and SHAP dots
DIVERGING = LinearSegmentedColormap.from_list("blue_grey_orange", [BLUE, "#eef0f2", ORANGE])


def setup():
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 160, "savefig.bbox": "tight",
        "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#b5b9c0", "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": INK, "ytick.color": INK,
        "axes.grid": True, "grid.color": "#e3e6ea", "grid.linewidth": 0.7, "axes.axisbelow": True,
    })


def save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path
