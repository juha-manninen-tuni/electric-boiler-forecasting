"""Shared plot style: recessive axes and grid, dates in Finnish time."""

import matplotlib.pyplot as plt

# Categorical colours in a fixed order, checked for colour vision deficiency.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"


def apply_style() -> None:
    """Set the matplotlib defaults used by every plot in the project."""
    plt.rcParams.update(
        {
            "timezone": "Europe/Helsinki",  # date axes in Finnish time
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.grid.axis": "y",
            "grid.color": "#e5e5e5",
            "axes.titlesize": 11,
            "axes.titlelocation": "left",
        }
    )
