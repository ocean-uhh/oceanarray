"""The section panel: one discrete-colour pressure × time field and its colorbar.

The shared mesh-and-colorbar core of the grid, grid-cat and instrument section
figures. It maps the field through a :class:`~matplotlib.colors.BoundaryNorm`
over given *bounds* (256 colours, *extend* baked in) and gives the colorbar round
ticks. The figure function owns the layout, the pressure axis, the title and the
colorbar label; this draws only the field and the bar. Kept free of oceanographic
naming and of page modules (the ``section_panels`` import-linter contract).
"""

from __future__ import annotations

from typing import Any

import matplotlib.colors as mcolors
import numpy as np

from .ticks import nice_ticks


def plot_section(
    ax: Any,
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    *,
    cmap: Any,
    bounds: np.ndarray,
    extend: str = "neither",
    cax: Any = None,
    colorbar: bool = True,
    ticks: np.ndarray | None = None,
    shading: str = "nearest",
    pad: float = 0.02,
) -> tuple[Any, Any]:
    """Draw *z* as a discrete-colour mesh on *ax* with its colorbar; return ``(pc, cb)``.

    The norm always has 256 colours, so this is not for a cyclic or few-colour map
    (a direction panel's resampled ``twilight`` needs ``ncolors = len(bounds) - 1``);
    draw those with a hand-made mesh.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Target axes.
    x, y : numpy.ndarray
        Horizontal (time) and vertical (pressure) coordinates, or the cell edges
        for ``shading="flat"``.
    z : numpy.ndarray
        The field, shaped to *x* and *y*.
    cmap : str or matplotlib.colors.Colormap
        Colormap or its name.
    bounds : numpy.ndarray
        Discrete colour boundaries (from
        :func:`~oceanarray.plotters.colorbars.nice_colorbar_bounds`); the colorbar
        ticks are the round values within them.
    extend : {"neither", "min", "max", "both"}, optional
        Colorbar ends for values beyond *bounds*; baked into the norm so the mesh
        clips exactly where the bar shows an arrow.
    cax : matplotlib.axes.Axes, optional
        Pre-placed colorbar axes; without one the bar is drawn beside *ax*.
    colorbar : bool, optional
        Draw the colorbar; ``False`` returns ``(pc, None)`` for a panel that
        shares one bar with others (the velocity components).
    ticks : numpy.ndarray, optional
        Colorbar tick positions; default the round values within *bounds*.
    shading : str, optional
        ``pcolormesh`` shading: ``"flat"`` with edge coordinates, else ``"nearest"``.
    pad : float, optional
        Gap to an *ax*-placed colorbar (ignored when *cax* is given).

    Returns
    -------
    pc : matplotlib.collections.QuadMesh
        The mesh artist.
    cb : matplotlib.colorbar.Colorbar
        Its colorbar.
    """
    norm = mcolors.BoundaryNorm(bounds, ncolors=256, extend=extend)
    pc = ax.pcolormesh(x, y, z, shading=shading, cmap=cmap, norm=norm)
    if not colorbar:
        return pc, None
    if ticks is None:
        ticks = nice_ticks(float(bounds[0]), float(bounds[-1]))
    if cax is not None:
        cb = ax.figure.colorbar(pc, cax=cax, ticks=ticks, extend=extend)
    else:
        cb = ax.figure.colorbar(pc, ax=ax, pad=pad, ticks=ticks, extend=extend)
    return pc, cb
