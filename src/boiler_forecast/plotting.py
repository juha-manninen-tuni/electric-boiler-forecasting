"""Shared plot style: recessive axes and grid, dates in Finnish time.

The colours are Paul Tol's high-contrast scheme, copied from
tol_colors.py version 2022.10, tol_cset('high-contrast')
(https://sronpersonalpages.nl/~pault/). The scheme stays readable for
colour-blind readers and in greyscale print: blue prints dark, red medium and
yellow light. Black is for observed values.
"""

import matplotlib.pyplot as plt

BLACK, BLUE, RED, YELLOW = "#000000", "#004488", "#bb5566", "#ddaa33"

# Figure width: 15 cm, the thesis text width, so a figure is inserted at 100 %.
WIDTH_INCHES = 15 / 2.54

# Model families as they are written in the thesis.
FAMILIES = {"lightgbm": "LightGBM", "lasso": "LASSO", "mlp": "MLP", "ols": "OLS"}


def label(name: str) -> str:
    """The thesis name of an experiment or benchmark, for legends and axes:
    `lightgbm_with_prices` is "LightGBM with prices",
    `lightgbm_with_prices_frozen` is "LightGBM with prices, frozen" and
    `price_rank_benchmark` is "Price rank benchmark"."""
    family, _, rest = name.partition("_")
    if family not in FAMILIES:
        return name.replace("_", " ").capitalize()
    for prices in ("without_prices", "with_prices"):
        if rest == prices or rest.startswith(prices + "_"):
            variant = rest.removeprefix(prices).strip("_").replace("_", " ")
            text = f"{FAMILIES[family]} {prices.replace('_', ' ')}"
            return f"{text}, {variant}" if variant else text
    return f"{FAMILIES[family]} {rest.replace('_', ' ')}"


def apply_style() -> None:
    """Set the matplotlib defaults used by every plot in the project."""
    plt.rcParams.update(
        {
            "timezone": "Europe/Helsinki",  # date axes in Finnish time
            "font.family": "Arial",  # same as the thesis body text
            "font.size": 11,
            "axes.titlesize": 11,
            "axes.titlelocation": "left",
            "figure.figsize": (WIDTH_INCHES, 3.5),
            "savefig.format": "svg",  # vector image that Word inserts sharply
            # Keep text as text in SVG files (in Arial), so that labels can be
            # edited in Word or Inkscape; the default draws it as shapes.
            "svg.fonttype": "none",
            # Series differ by line style as well as colour, for greyscale print.
            "axes.prop_cycle": plt.cycler(
                color=[BLUE, RED, YELLOW], linestyle=["-", "--", ":"]
            ),
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.grid.axis": "y",
            "grid.color": "#e5e5e5",
        }
    )
