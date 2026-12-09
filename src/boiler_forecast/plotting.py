"""Shared plot style: recessive axes and grid, dates in Finnish time.

The colours are Paul Tol's high-contrast scheme, copied from
tol_colors.py version 2022.10, tol_cset('high-contrast')
(https://sronpersonalpages.nl/~pault/). The scheme stays readable for
colour-blind readers and in greyscale print: blue prints dark, red medium and
yellow light. Black is for observed values.
"""

import matplotlib.pyplot as plt

BLACK, BLUE, RED, YELLOW = "#000000", "#004488", "#bb5566", "#ddaa33"


def apply_style() -> None:
    """Set the matplotlib defaults used by every plot in the project."""
    plt.rcParams.update(
        {
            "timezone": "Europe/Helsinki",  # date axes in Finnish time
            "font.family": "Arial",  # same as the thesis body text
            "font.size": 11,
            "axes.titlesize": 11,
            "axes.titlelocation": "left",
            "figure.figsize": (5.9, 3.5),  # 16 cm text width; insert at 100 %
            "savefig.format": "svg",  # vector image that Word inserts sharply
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
