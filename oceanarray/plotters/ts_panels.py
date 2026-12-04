"""T-S panels and elements: dots, counts, profiles and medians on salinity × temperature axes.

A ``plot_ts_*`` function fills one panel and returns its colorbar's mappable or
None; a ``draw_ts_*`` function adds one element and returns what it added.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any

import matplotlib
import numpy as np
from matplotlib import colors as mcolors

from oceanarray.config.unit_tables import unit_label
from oceanarray.plotters.colorbars import (
    nice_colorbar_bounds,
    nice_colorbar_ticks,
    unit_colorbar,
)
from oceanarray.reports._vendored import design_tokens as report_tokens

if TYPE_CHECKING:
    import matplotlib.pyplot as plt

#: A contour label centred closer than this share of the axis range to a frame
#: edge is removed (it would be cut).
SIGMA_LABEL_EDGE: float = 0.01
#: Contour labels placed along each contour, at even steps of its in-frame part; a
#: contour shorter in the frame than SIGMA_LABEL_SPACING (axis fractions) gets one.
SIGMA_LABELS_PER_CONTOUR: int = 2
SIGMA_LABEL_SPACING: float = 0.6

#: Round contour intervals for σ on a T-S diagram (kg m⁻³).
_SIGMA_INTERVALS: tuple[float, ...] = (0.05, 0.1, 0.2, 0.25, 0.5, 1.0, 2.0)

#: The unit above a heat map's colorbar.
_COUNT_UNIT = r"$\log_{10}$(count)"


def sigma_contour_levels(lo: float, hi: float) -> tuple[float, np.ndarray]:
    """Return a round contour interval and its levels between *lo* and *hi*.

    Parameters
    ----------
    lo, hi : float
        σ range (kg m⁻³).

    Returns
    -------
    tuple of (float, numpy.ndarray)
        The smallest round interval giving at most ten levels, and the levels.
    """
    span = max(hi - lo, 1e-6)
    interval = next(
        (d for d in _SIGMA_INTERVALS if span / d <= 10), _SIGMA_INTERVALS[-1]
    )
    first = np.ceil(lo / interval - 1e-9) * interval
    levels = np.arange(first, hi + 1e-9, interval)
    return interval, np.round(levels, 6)


def _values(v: Any, data: Any) -> np.ndarray:
    """Return *v* as an array, read from *data* when it is a name."""
    return np.asarray(data[v] if isinstance(v, str) else v)


def _unit_text(v: Any, data: Any, unit: str | None) -> str:
    """Return the unit of *v* spelled: *unit*, else the data's, else ``""``."""
    named = isinstance(v, str) and data is not None
    attrs = getattr(data[v], "attrs", {}) if named else {}
    unit = unit if unit is not None else attrs.get("units")
    return unit_label(unit, attrs.get("standard_name")) if unit else ""


def _axis_text(v: Any, data: Any, unit: str | None) -> str:
    """Return the name of *v* with its unit in brackets."""
    name, spelled = (v if isinstance(v, str) else ""), _unit_text(v, data, unit)
    return f"{name} ({spelled})" if name and spelled else name or spelled


def _finish(
    ax: plt.Axes,
    cax: plt.Axes | None,
    mappable: Any,
    labels: tuple[str, str],
    cunit: str,
) -> None:
    """Set the axis labels and draw *mappable*'s colorbar in *cax*."""
    if labels[0]:
        ax.set_xlabel(labels[0])
    if labels[1]:
        ax.set_ylabel(labels[1])
    if cax is not None and mappable is not None:
        norm = mappable.norm
        ticks = nice_colorbar_ticks(norm.vmin, norm.vmax)
        unit_colorbar(cax, mappable, unit=cunit, ticks=ticks)


def _labels(
    x: Any,
    y: Any,
    data: Any,
    given: tuple[str | None, str | None],
    units: tuple[str | None, str | None],
) -> tuple[str, str]:
    """Return the x and y labels: those given, else each name with its unit."""
    return (
        _axis_text(x, data, units[0]) if given[0] is None else given[0],
        _axis_text(y, data, units[1]) if given[1] is None else given[1],
    )


def plot_ts_scatter(
    ax: plt.Axes,
    x: Any,
    y: Any,
    *,
    c: Any = None,
    data: Any = None,
    cax: plt.Axes | None = None,
    cmap: Any = None,
    norm: mcolors.Normalize | None = None,
    size: float = 4.0,
    alpha: float = 0.6,
    marker: str | None = None,
    zorder: float | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
    xunit: str | None = None,
    yunit: str | None = None,
    cunit: str | None = None,
) -> Any:
    """Draw T-S dots in one color, a color each, or colored by values.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        T-S axes.
    x, y : array-like or str
        Salinity and temperature, or names in *data*.
    c : array-like, str or None, optional
        Values, colors, or a name in *data*.
    data : xarray.Dataset or mapping, optional
        Where names are read.
    cax : matplotlib.axes.Axes, optional
        Colorbar axes.
    cmap, norm : optional
        Colormap and norm of the values.
    size, alpha : float, optional
        Dot area (points²) and opacity.
    marker : str, optional
        Marker.
    zorder : float, optional
        Drawing order.
    xlabel, ylabel : str, optional
        Axis labels; default name and unit.
    xunit, yunit, cunit : str, optional
        Units; default the data's.

    Returns
    -------
    matplotlib.collections.PathCollection or None
        The dots when colored by values.
    """
    values = _values(c, data) if isinstance(c, str) else c
    dots = ax.scatter(
        _values(x, data),
        _values(y, data),
        c=values,
        cmap=cmap,
        norm=norm,
        s=size,
        linewidths=0,
        alpha=alpha,
        marker=marker,
        zorder=zorder,
        rasterized=True,
    )
    mappable = dots if cmap is not None or norm is not None else None
    labels = _labels(x, y, data, (xlabel, ylabel), (xunit, yunit))
    _finish(ax, cax, mappable, labels, _unit_text(c, data, cunit))
    return mappable


def plot_ts_heatmap(
    ax: plt.Axes,
    x: Any,
    y: Any,
    *,
    data: Any = None,
    bins: int = 80,
    cax: plt.Axes | None = None,
    cmap: str = "YlOrRd",
    xlabel: str | None = None,
    ylabel: str | None = None,
    xunit: str | None = None,
    yunit: str | None = None,
) -> Any:
    """Draw log₁₀ of the T-S points per bin over the axes limits, empty bins white.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        T-S axes; unset limits come from the points.
    x, y : array-like or str
        Salinity and temperature, or names in *data*.
    data : xarray.Dataset or mapping, optional
        Where names are read.
    bins : int, optional
        Bins per axis.
    cax : matplotlib.axes.Axes, optional
        Colorbar axes.
    cmap : str, optional
        Colormap.
    xlabel, ylabel : str, optional
        Axis labels; default name and unit.
    xunit, yunit : str, optional
        Units; default the data's.

    Returns
    -------
    matplotlib.collections.QuadMesh
        The counts.
    """
    xv, yv = _values(x, data), _values(y, data)
    if ax.get_autoscalex_on():
        ax.set_xlim(np.nanmin(xv), np.nanmax(xv))
    if ax.get_autoscaley_on():
        ax.set_ylim(np.nanmin(yv), np.nanmax(yv))
    x_edges = np.linspace(*ax.get_xlim(), bins + 1)
    y_edges = np.linspace(*ax.get_ylim(), bins + 1)
    counts, _, _ = np.histogram2d(xv, yv, bins=[x_edges, y_edges])
    log_counts = np.ma.masked_where(counts.T == 0, np.log10(counts.T + 1))
    colormap = matplotlib.colormaps[cmap].copy()
    colormap.set_bad("white")
    lo, hi = float(np.nanmin(log_counts)), float(np.nanmax(log_counts))
    mesh = ax.pcolormesh(
        x_edges,
        y_edges,
        log_counts,
        cmap=colormap,
        norm=mcolors.BoundaryNorm(nice_colorbar_bounds(lo, hi), ncolors=256),
        shading="flat",
    )
    _finish(
        ax,
        cax,
        mesh,
        _labels(x, y, data, (xlabel, ylabel), (xunit, yunit)),
        _COUNT_UNIT,
    )
    return mesh


def plot_ts_profiles(
    ax: plt.Axes,
    x: Any,
    y: Any,
    *,
    c: Sequence[Any] | None = None,
    data: Any = None,
    linestyles: Sequence[Any] | None = None,
    labels: Sequence[str] | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
    xunit: str | None = None,
    yunit: str | None = None,
    **style: Any,
) -> None:
    """Draw a T-S line per profile through its finite levels.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        T-S axes.
    x, y : array-like or str
        Salinity and temperature, ``(profile, level)``, or names in *data*.
    c, linestyles, labels : sequence, optional
        Color, line style and legend label per profile.
    data : xarray.Dataset or mapping, optional
        Where names are read.
    xlabel, ylabel : str, optional
        Axis labels; default name and unit.
    xunit, yunit : str, optional
        Units; default the data's.
    **style
        Passed to ``Axes.plot``.

    Returns
    -------
    None
        Draws on *ax*.
    """
    xv = np.atleast_2d(_values(x, data))
    yv = np.atleast_2d(_values(y, data))
    ok = np.isfinite(xv) & np.isfinite(yv)
    for k in np.flatnonzero(ok.any(axis=1)):
        own = {
            key: v[k]
            for key, v in (("color", c), ("ls", linestyles), ("label", labels))
            if v is not None
        }
        ax.plot(
            np.where(ok[k], xv[k], np.nan),
            np.where(ok[k], yv[k], np.nan),
            **own,
            **style,
        )
    _finish(ax, None, None, _labels(x, y, data, (xlabel, ylabel), (xunit, yunit)), "")


def plot_ts_medians(
    ax: plt.Axes,
    x: Any,
    y: Any,
    *,
    data: Any = None,
    color: Any = None,
    marker: str = "o",
    size: float = 5.0,
    zorder: float | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
    xunit: str | None = None,
    yunit: str | None = None,
) -> None:
    """Draw T-S medians, with interquartile whiskers when given quartiles.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        T-S axes.
    x, y : array-like or str
        Medians, ``(point, 3)`` quartiles, or names in *data*.
    data : xarray.Dataset or mapping, optional
        Where names are read.
    color : color, optional
        Marker and whisker color.
    marker : str, optional
        Marker.
    size : float, optional
        Marker size (points).
    zorder : float, optional
        Drawing order.
    xlabel, ylabel : str, optional
        Axis labels; default name and unit.
    xunit, yunit : str, optional
        Units; default the data's.

    Returns
    -------
    None
        Draws on *ax*.
    """
    xv, yv = _values(x, data), _values(y, data)
    edge = {"markeredgecolor": "black", "markeredgewidth": 0.4, "zorder": zorder}
    if xv.ndim == 1:
        ax.plot(xv, yv, ls="none", marker=marker, color=color, ms=size, **edge)
    else:
        _whiskers(ax, xv, yv, fmt=marker, color=color, markersize=size, **edge)
    _finish(ax, None, None, _labels(x, y, data, (xlabel, ylabel), (xunit, yunit)), "")


def _whiskers(ax: plt.Axes, sq: np.ndarray, tq: np.ndarray, **style: Any) -> None:
    """Draw each median of the quartile rows with interquartile whiskers."""
    for s, t in zip(sq, tq, strict=True):
        ax.errorbar(
            s[1],
            t[1],
            xerr=[[s[1] - s[0]], [s[2] - s[1]]],
            yerr=[[t[1] - t[0]], [t[2] - t[1]]],
            ecolor=style["color"],
            elinewidth=1.0,
            **style,
        )


def _outline_level(H: np.ndarray, fraction: float) -> float:
    """Return the histogram value whose higher bins hold *fraction* of the counts."""
    flat = np.sort(H.ravel())[::-1]
    cumulative = np.cumsum(flat) / flat.sum()
    return float(flat[min(np.searchsorted(cumulative, fraction), flat.size - 1)])


def _smooth3(H: np.ndarray) -> np.ndarray:
    """Return *H* averaged over each bin's 3 × 3 neighbourhood."""
    from numpy.lib.stride_tricks import sliding_window_view

    return sliding_window_view(np.pad(H, 1), (3, 3)).mean(axis=(-1, -2))


def draw_ts_outlines(
    ax: plt.Axes,
    xs: Sequence[np.ndarray],
    ys: Sequence[np.ndarray],
    *,
    colors: Sequence[Any],
    linestyles: Sequence[Any],
    fraction: float = 0.5,
    bins: tuple[int, int] = (140, 135),
) -> list:
    """Outline the densest region holding *fraction* of each set of T-S points.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        T-S axes, limits set.
    xs, ys : sequence of numpy.ndarray
        Salinity and temperature per set.
    colors, linestyles : sequence
        Color and line style per set.
    fraction : float, optional
        Share of points inside each outline.
    bins : tuple of int, optional
        Bins along salinity and temperature (counts smoothed over 3 × 3).

    Returns
    -------
    list of matplotlib.contour.QuadContourSet
        One per set with points in view.
    """
    x_edges = np.linspace(*ax.get_xlim(), bins[0] + 1)
    y_edges = np.linspace(*ax.get_ylim(), bins[1] + 1)
    x_mid, y_mid = (x_edges[:-1] + x_edges[1:]) / 2, (y_edges[:-1] + y_edges[1:]) / 2
    drawn = []
    for x, y, color, ls in zip(xs, ys, colors, linestyles, strict=True):
        H = _smooth3(np.histogram2d(x, y, bins=[x_edges, y_edges])[0])
        if H.sum() > 0:
            drawn.append(
                ax.contour(
                    x_mid,
                    y_mid,
                    H.T,
                    levels=[_outline_level(H, fraction)],
                    colors=[color],
                    linestyles=[ls],
                    linewidths=0.9,
                    zorder=3,
                )
            )
    return drawn


def _label_along(
    ax: plt.Axes, cs: Any, extent: np.ndarray, fmt: str, fontsize: Any
) -> None:
    """Label each contour of *cs* at even steps along its part inside *extent*."""
    (x_lo, x_hi), (y_lo, y_hi) = extent
    dx, dy = SIGMA_LABEL_EDGE * (x_hi - x_lo), SIGMA_LABEL_EDGE * (y_hi - y_lo)

    def inside(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return (x_lo + dx <= x) & (x <= x_hi - dx) & (y_lo + dy <= y) & (y <= y_hi - dy)

    at = []
    for segments in cs.allsegs:
        line = [seg[inside(seg[:, 0], seg[:, 1])] for seg in segments if len(seg)]
        line = np.concatenate(line) if line else np.empty((0, 2))
        if len(line) < 2:
            continue
        # Distance along the contour, in axis fractions; a short one gets one label.
        step = np.hypot(
            np.diff(line[:, 0]) / (x_hi - x_lo), np.diff(line[:, 1]) / (y_hi - y_lo)
        )
        along = np.concatenate([[0.0], np.cumsum(step)])
        n = SIGMA_LABELS_PER_CONTOUR if along[-1] >= SIGMA_LABEL_SPACING else 1
        for frac in np.arange(1, n + 1) / (n + 1):
            at.append(tuple(line[np.searchsorted(along, frac * along[-1])]))
    placed = ax.clabel(cs, fmt=fmt, fontsize=fontsize, inline=True, manual=at or False)
    for label in placed:
        if not inside(*(np.array(v) for v in label.get_position())):
            label.remove()


def draw_ts_contours(
    ax: plt.Axes,
    f: Callable[[tuple[float, float], tuple[float, float]], tuple],
    *,
    levels: Sequence[float] | None = None,
    label: str | None = None,
    color: Any = "0.35",
    linestyle: Any = "--",
    fontsize: Any = None,
    zorder: float = 1,
) -> float | None:
    """Draw one labelled contour set (σ0, σ2, …) over the axes limits, once they are set.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        T-S axes, limits set.
    f : callable
        ``f(xlim, ylim) -> (x, y, value)`` on a grid.
    levels : sequence of float, optional
        Levels; default a round interval.
    label : str, optional
        Prefix of each label; default the level alone, along each contour.
    color, linestyle : optional
        Line color and style.
    fontsize : optional
        Label size.
    zorder : float, optional
        Drawing order.

    Returns
    -------
    float or None
        The interval chosen when *levels* is not given.
    """
    x, y, value = f(ax.get_xlim(), ax.get_ylim())
    if not np.isfinite(value).any():
        return None
    interval = None
    if levels is None:
        interval, levels = sigma_contour_levels(
            float(np.nanmin(value)), float(np.nanmax(value))
        )
    cs = ax.contour(
        x,
        y,
        value,
        levels=levels,
        colors=color,
        linewidths=0.6,
        linestyles=linestyle,
        zorder=zorder,
    )
    fontsize = report_tokens.CLABEL_FS if fontsize is None else fontsize
    if label is not None:
        ax.clabel(cs, fontsize=fontsize, fmt=lambda v: f"{label} {v:g}")
        return interval
    fmt = "%g"
    if interval is not None:
        digits = max(0, -int(np.floor(np.log10(interval) + 1e-9)))
        if abs(interval * 10**digits - round(interval * 10**digits)) > 1e-6:
            digits += 1
        fmt = f"%.{digits}f"
    extent = np.array([[np.min(x), np.max(x)], [np.min(y), np.max(y)]], dtype=float)
    _label_along(ax, cs, extent, fmt, fontsize)
    return interval
