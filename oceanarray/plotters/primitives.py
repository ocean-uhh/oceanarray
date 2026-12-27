"""Tier-1 data-agnostic plotting primitives.

These functions accept pre-processed arrays (not xarray Datasets) and have no
knowledge of oceanographic variable naming conventions.  They are the lowest
layer in the three-tier plotters architecture:

  Tier 1: primitives.py    — generic, array-in / Figure-out
  Tier 2: _current.py etc. — domain wrappers (xr.Dataset-in / Figure-out)
  Tier 3: report/_plots.py — thin wrappers (path-in / base64-out)

Post-OdB: add plot_vector_heatmap, plot_section, plot_spectrum,
plot_polar_histogram, plot_timeseries.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import matplotlib.colors as mcolors
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
from matplotlib.collections import LineCollection, PolyCollection

from oceanarray import _deprecated
from oceanarray.reports._vendored import design_tokens as report_tokens

from ..config import labels
from . import colorbars
from .helpers import DEPLOYMENT_BOUNDARY, grid_despine
from .section_panels import plot_section
from .ticks import nice_locator, nice_ticks


def plot_title(ax: Any, text: str, *, loc: str = "left", **kwargs: Any) -> Any:
    """Set a panel title, left-aligned by default: the one switch for panel-title alignment.

    Figure titles over several panels use :func:`figure_title`; colorbar unit labels are
    not panel titles.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axes to title.
    text : str
        Title text.
    loc : str, optional
        Alignment passed to ``set_title``.
    **kwargs : Any
        Forwarded to ``Axes.set_title``.

    Returns
    -------
    matplotlib.text.Text
    """
    return ax.set_title(text, loc=loc, **kwargs)


def pcolormesh_panel(
    fig: Any,
    ax: Any,
    values: np.ndarray | None = None,
    time: np.ndarray | None = None,
    pressure: np.ndarray | None = None,
    title: str | None = None,
    units: str = "",
    cmap: str = "RdYlBu_r",
    style: str = "pcolormesh",
    vmin: float | None = None,
    vmax: float | None = None,
    n: int = 20,
    cb_label: str | None = None,
    title_loc: str = "left",
    date_fmt: bool = True,
    edges: tuple[np.ndarray, np.ndarray] | None = None,
    cax: Any = None,
    extend: str = "neither",
    *,
    data: np.ndarray | None = None,
) -> Any:
    """Draw a section panel (deprecated in 0.8.0, removed in 0.10.0); use :func:`~oceanarray.plotters.section_panels.plot_section` with :func:`~oceanarray.plotters.colorbars.label_colorbar`."""
    _deprecated.warn("oceanarray.plotters.primitives.pcolormesh_panel")
    values = _deprecated.resolve_keyword(
        "oceanarray.plotters.primitives.pcolormesh_panel(data=)",
        values,
        data,
        required="values",
    )
    if time is None or pressure is None or title is None:
        raise TypeError(
            "pcolormesh_panel() missing required argument: time, pressure or title"
        )
    bounds, _ = colorbars.colorbar_norm(values, vmin=vmin, vmax=vmax, n=n)
    if style == "contourf":
        pc = ax.contourf(
            time, pressure, values, levels=bounds, cmap=cmap, extend="both"
        )
        ticks = nice_ticks(float(bounds[0]), float(bounds[-1]))
        if cax is not None:
            cb = fig.colorbar(pc, cax=cax, ticks=ticks, extend=extend)
        else:
            cb = fig.colorbar(pc, ax=ax, pad=0.02, ticks=ticks, extend=extend)
    else:
        x, y = edges if edges is not None else (time, pressure)
        pc, cb = plot_section(
            ax,
            x,
            y,
            values,
            cmap=cmap,
            bounds=bounds,
            extend=extend,
            cax=cax,
            shading="flat" if edges is not None else "nearest",
        )
    colorbars.label_colorbar(cb, units=units, cb_label=cb_label, title=title)
    pressure_axis(ax)
    ax.grid(False, axis="y")
    if date_fmt:
        date_axis(ax)
    plot_title(ax, title, loc=title_loc)
    return pc


def figure_title(fig: Any, text: str, **kwargs: Any) -> Any:
    """Set a figure title (``suptitle``), centred over all panels.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Figure to title.
    text : str
        Title text.
    **kwargs : Any
        Forwarded to ``Figure.suptitle``.

    Returns
    -------
    matplotlib.text.Text
    """
    return fig.suptitle(text, **kwargs)


# ---------------------------------------------------------------------------
# Deterministic square-axes-plus-colorbar layout (mirrors the
# inch-based cruise-map layout in ctdcast plots.py::_map_layout).
# ---------------------------------------------------------------------------
# Fixed inch reservations, independent of figure width.  The lesson from the
# maps work: matplotlib's auto-layout tools (`set_aspect`, `make_axes_locatable`,
# `tight_layout`) fight each other and strand the colorbar (the recurring
# "colorbar too tall" bug) — instead, size every square panel in inches and place
# the axes and its colorbar by hand so the colorbar shares the panel's exact
# pixel height by construction.
_SQ_LABEL_IN: float = 0.62  # y-tick labels + rotated y-axis label
_SQ_XTICK_IN: float = 0.52  # x-tick labels + x-axis label
_SQ_TITLE_IN: float = 0.30  # per-panel title row
_SQ_WGAP_IN: float = 0.78  # horizontal gap between columns (room for y-labels)
_SQ_HGAP_IN: float = 0.72  # vertical gap between rows (title + x-labels)
_SQ_CBAR_GAP_IN: float = 0.14  # gap between grid and shared colorbar
_SQ_CBAR_W_IN: float = 0.16  # colorbar bar width
_SQ_CBAR_TXT_IN: float = 0.52  # colorbar tick text + unit title width
# Per-panel colorbars carry only short tick numbers (the unit is a title on top),
# so they need far less text width than the shared bar — this keeps the squares
# big.  The inter-cell gap is also tighter (each cell already reserves its own
# left y-label + right colorbar).
_SQ_CBAR_TXT_PP_IN: float = 0.30
_SQ_WGAP_PP_IN: float = 0.34
# Extra left-margin inches per y-tick-label character beyond the ~4 that the base
# _SQ_LABEL_IN reserve already fits.  Sizes the adaptive left reserve for wide
# labels (large trajectory displacements) so the rotated axis label stays
# on-canvas without shrinking the square when labels are short.
_SQ_PER_CHAR_IN: float = 0.10


def ytick_reserve_in(y: np.ndarray | float) -> float:
    """Return the left margin (inches) for the widest y-tick label plus the y-axis label.

    The base reserve fits labels of up to 4 characters; each extra character adds
    ``_SQ_PER_CHAR_IN``. For ``left_in`` of :func:`square_axes_grid`.

    Parameters
    ----------
    y : numpy.ndarray or float
        The y values, or the largest absolute y-limit.

    Returns
    -------
    float
        At least ``_SQ_LABEL_IN``.
    """
    arr = np.asarray(y, dtype=float).ravel()
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return _SQ_LABEL_IN
    n_digits = len(str(int(round(float(np.max(np.abs(finite)))))))
    n_chars = n_digits + (1 if np.any(finite < 0) else 0)
    return _SQ_LABEL_IN + max(0, n_chars - 4) * _SQ_PER_CHAR_IN


def square_axes_grid(
    fig_w: float,
    nrows: int,
    ncols: int,
    *,
    colorbar: bool = True,
    per_panel_colorbar: bool = False,
    top_pad_in: float = 0.0,
    bottom_pad_in: float = 0.0,
    wgap_in: float | None = None,
    cbar_txt_in: float | None = None,
    left_in: float | None = None,
    right_in: float | None = None,
) -> tuple[plt.Figure, np.ndarray, Any]:
    """Lay out an ``nrows × ncols`` grid of square axes, placed in inches.

    Each panel is an exact square, so an equal-aspect plot fills it and a colorbar matches
    its height. Sets ``fig._manual_layout`` so the encoder skips ``tight_layout``. Do not
    call ``set_aspect("equal", adjustable="box")`` on the axes: use symmetric limits or
    ``adjustable="datalim"``.

    Parameters
    ----------
    fig_w : float
        Figure width (inches), equal to the display slot.
    nrows, ncols : int
        Grid shape (≥ 1).
    colorbar : bool, optional
        Reserve one shared colorbar axes on the right (ignored with *per_panel_colorbar*).
    per_panel_colorbar : bool, optional
        One height-matched colorbar axes right of each panel.
    top_pad_in : float, optional
        Extra inches above the title strip (e.g. for a suptitle).
    bottom_pad_in : float, optional
        Extra inches below the x-tick strip.
    wgap_in : float, optional
        Column gap (inches); smaller for panels sharing a y-axis.
    cbar_txt_in : float, optional
        Width (inches) reserved for colorbar labels.
    left_in : float, optional
        Left margin (inches) for y labels; see :func:`ytick_reserve_in`.
    right_in : float, optional
        Right margin (inches) without a colorbar; default as *left_in*'s.

    Returns
    -------
    tuple of (matplotlib.figure.Figure, numpy.ndarray, object)
        The figure, an ``(nrows, ncols)`` array of axes, and the colorbar axes (one, None,
        or an ``(nrows, ncols)`` array with *per_panel_colorbar*).
    """
    # Optional overrides: a caller with a shared y-axis (right panel hides its
    # y-labels) can pass a smaller *wgap_in*; a long shared-colorbar label needs a
    # wider *cbar_txt_in* reserve so it stays on-canvas.
    _cbar_txt = cbar_txt_in if cbar_txt_in is not None else _SQ_CBAR_TXT_IN
    _cbar_reserve = _SQ_CBAR_GAP_IN + _SQ_CBAR_W_IN + _cbar_txt
    _left = left_in if left_in is not None else _SQ_LABEL_IN
    if per_panel_colorbar:
        # Each cell = y-labels + square panel + its own (tight) colorbar.
        per_cell_fixed = (
            _SQ_LABEL_IN
            + _SQ_CBAR_GAP_IN
            + _SQ_CBAR_W_IN
            + (cbar_txt_in if cbar_txt_in is not None else _SQ_CBAR_TXT_PP_IN)
        )
        _wgap = wgap_in if wgap_in is not None else _SQ_WGAP_PP_IN
        avail_w = fig_w - ncols * per_cell_fixed - (ncols - 1) * _wgap
    else:
        _wgap = wgap_in if wgap_in is not None else _SQ_WGAP_IN
        _right = _SQ_LABEL_IN if right_in is None else right_in
        avail_w = fig_w - _left - (_cbar_reserve if colorbar else _right)
        avail_w -= (ncols - 1) * _wgap
    side = max(avail_w / ncols, 0.5)  # square panel side (inches)
    grid_h = nrows * side + (nrows - 1) * _SQ_HGAP_IN
    bottom_in = _SQ_XTICK_IN + bottom_pad_in
    fig_h = _SQ_TITLE_IN + grid_h + bottom_in + top_pad_in

    fig = plt.figure(figsize=(fig_w, fig_h))
    fig._manual_layout = True
    axes = np.empty((nrows, ncols), dtype=object)
    caxes = np.empty((nrows, ncols), dtype=object) if per_panel_colorbar else None
    for r in range(nrows):
        for c in range(ncols):
            if per_panel_colorbar:
                x0 = c * (side + per_cell_fixed + _wgap) + _SQ_LABEL_IN
            else:
                x0 = _left + c * (side + _wgap)
            # Row 0 at the top; y measured from the figure bottom.
            y0 = bottom_in + (nrows - 1 - r) * (side + _SQ_HGAP_IN)
            axes[r, c] = fig.add_axes(
                [x0 / fig_w, y0 / fig_h, side / fig_w, side / fig_h]
            )
            if per_panel_colorbar:
                # Colorbar height == this panel's side (matched by construction).
                _pcx0 = x0 + side + _SQ_CBAR_GAP_IN
                caxes[r, c] = fig.add_axes(
                    [_pcx0 / fig_w, y0 / fig_h, _SQ_CBAR_W_IN / fig_w, side / fig_h]
                )

    if per_panel_colorbar:
        return fig, axes, caxes

    cax = None
    if colorbar:
        cx0 = _SQ_LABEL_IN + ncols * side + (ncols - 1) * _wgap + _SQ_CBAR_GAP_IN
        # If the panels were floored to 0.5" (a too-small fig_w), cx0 can run past
        # the figure edge — clamp so the colorbar stays on-canvas rather than
        # rendering clipped/invisible.
        cx0 = min(cx0, fig_w - _SQ_CBAR_W_IN - _cbar_txt)
        cax = fig.add_axes(
            [cx0 / fig_w, bottom_in / fig_h, _SQ_CBAR_W_IN / fig_w, grid_h / fig_h]
        )
    return fig, axes, cax


def square_limits(
    x: np.ndarray,
    y: np.ndarray,
    *,
    pad_frac: float = 0.05,
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Return ``(xlim, ylim)`` of equal extent framing *x*, *y*, each centred on its data.

    Non-finite values are ignored; zero extent gives a unit square.

    Parameters
    ----------
    x, y : numpy.ndarray
        Data coordinates (any shape).
    pad_frac : float, optional
        Padding as a fraction of the half-extent.

    Returns
    -------
    tuple of (tuple of float, tuple of float)
    """
    xf = np.asarray(x)[np.isfinite(x)]
    yf = np.asarray(y)[np.isfinite(y)]
    if xf.size == 0 or yf.size == 0:
        return (-1.0, 1.0), (-1.0, 1.0)
    xmid = 0.5 * (float(xf.min()) + float(xf.max()))
    ymid = 0.5 * (float(yf.min()) + float(yf.max()))
    half = 0.5 * max(float(xf.max() - xf.min()), float(yf.max() - yf.min()))
    half = half * (1.0 + pad_frac)
    if half <= 0:
        half = 1.0
    return (xmid - half, xmid + half), (ymid - half, ymid + half)


def draw_trajectory(
    x: np.ndarray,
    y: np.ndarray,
    color_data: np.ndarray | None = None,
    cmap: str = "coolwarm",
    xlabel: str = "East displacement (m)",
    ylabel: str = "North displacement (m)",
    colorbar_label: str = "",
    colorbar_unit: str = "",
    title: str = "",
    *,
    width_in: float = report_tokens.W_HALF,
) -> plt.Figure:
    """Plot a 2D trajectory, optionally coloured per-segment by a scalar field.

    When *color_data* is provided, segments are drawn as a LineCollection with
    colours mapped through *cmap* and a height-matched colorbar (unit as a title
    on top).  When omitted, a plain line is drawn.  Start and end are marked with
    green and red markers.  The axes are laid out as an exact square via
    :func:`square_axes_grid` with :func:`square_limits`, so the colorbar height
    always matches the plotted square.

    Parameters
    ----------
    x, y : ndarray
        Trajectory coordinates (same length).
    color_data : ndarray, optional
        Scalar values to map onto the line (same length as x/y).
    cmap : str
        Matplotlib colormap name used when color_data is provided.
    xlabel, ylabel : str
        Axis labels.
    colorbar_label : str
        Fallback colorbar label placed on top when *colorbar_unit* is empty.
    colorbar_unit : str
        Unit string placed above the colorbar (units-only on top, saves width).
    title : str
        Figure title.
    width_in : float, optional
        Figure width (inches), the report slot; default the full content width.

    Returns
    -------
    matplotlib.figure.Figure

    """
    # Reserve left margin for wide y-tick labels (thousands-of-km displacements)
    # so the rotated y-axis label is not clipped; short labels keep the full
    # square (see ytick_reserve_in).
    fig, axes, cax = square_axes_grid(
        width_in, 1, 1, colorbar=color_data is not None, left_in=ytick_reserve_in(y)
    )
    ax = axes[0, 0]

    if color_data is not None:
        points = np.array([x, y]).T.reshape(-1, 1, 2)
        segments = np.concatenate([points[:-1], points[1:]], axis=1)
        bounds, norm = colorbars.colorbar_norm(
            vmin=float(np.nanmin(color_data)), vmax=float(np.nanmax(color_data))
        )
        lc = LineCollection(segments, cmap=cmap, norm=norm, linewidth=1.5)
        lc.set_array(color_data[:-1])
        ax.add_collection(lc)
        colorbars.unit_colorbar(
            cax, lc, unit=colorbar_unit or colorbar_label, ticks=bounds[::2]
        )
    else:
        ax.plot(x, y, color="steelblue", linewidth=1.5)

    xlim, ylim = square_limits(x, y)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)

    # Start/end markers
    ax.plot(x[0], y[0], "o", color="green", markersize=8, label="Start", zorder=5)
    ax.plot(x[-1], y[-1], "s", color="red", markersize=8, label="End", zorder=5)
    ax.legend()

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if title:
        plot_title(ax, title)
    ax.axhline(0, color="k", linewidth=0.5, linestyle="--", alpha=0.4)
    ax.axvline(0, color="k", linewidth=0.5, linestyle="--", alpha=0.4)
    # datalim keeps the square box (from square_axes_grid) authoritative so the
    # colorbar's matched height is never invalidated.
    ax.set_aspect("equal", adjustable="datalim")
    grid_despine(ax)
    return fig


def hodograph_panel(
    ax: Any,
    e_v: np.ndarray,
    n_v: np.ndarray,
    t_frac: np.ndarray,
    title: str,
    units: str,
) -> Any:
    """Draw a single velocity hodograph on a pre-squared *ax*; return its mappable.

    Renders a time-coloured ``LineCollection`` trajectory (downsampled to
    <= 2 000 segments for performance) with start/end markers, symmetric
    ``-lim..lim`` limits, and a subtle grid.  The panel does NOT draw its own
    colorbar — the caller owns one shared colorbar (all panels use the same 0->1
    plasma time mapping); pass the returned ``ScalarMappable`` to
    :func:`.colorbars.unit_colorbar` on a shared ``cax`` from :func:`square_axes_grid`.

    *e_v*, *n_v*, and *t_frac* must already be filtered to the same finite-valid
    indices (no NaN, same length).  *ax* is expected to be an exact square from
    :func:`square_axes_grid`; equal aspect is enforced with
    ``adjustable='datalim'`` so the box is never resized (which would strand the
    shared colorbar).

    Parameters
    ----------
    ax : matplotlib Axes
        Pre-squared target axes to draw on.
    e_v, n_v : np.ndarray
        East and north velocity (finite values only, same length).
    t_frac : np.ndarray
        Fractional deployment time 0 -> 1, same length as *e_v*.
    title : str
        Axes title.
    units : str
        Velocity unit appended to the axis labels, e.g. ``"m/s"``; ``""`` for none.

    Returns
    -------
    matplotlib.cm.ScalarMappable
        The 0->1 plasma time mapping, for a shared colorbar.

    """
    lim = max(float(np.nanmax(np.abs(e_v))), float(np.nanmax(np.abs(n_v))), 1e-9) * 1.1
    step = max(1, len(e_v) // 2000)
    pts = np.array([e_v[::step], n_v[::step]]).T.reshape(-1, 1, 2)
    segs = np.concatenate([pts[:-1], pts[1:]], axis=1)
    _bounds_lc, norm_lc = colorbars.colorbar_norm(vmin=0.0, vmax=1.0, n=10)
    lc = LineCollection(segs, cmap="plasma", norm=norm_lc, lw=0.9, alpha=0.85)
    lc.set_array(t_frac[::step][:-1])
    ax.add_collection(lc)

    sm = plt.cm.ScalarMappable(cmap="plasma", norm=norm_lc)
    sm.set_array([])

    ax.scatter(
        e_v[0],
        n_v[0],
        s=50,
        c="lime",
        marker="o",
        edgecolors="black",
        linewidths=0.7,
        zorder=5,
    )
    ax.scatter(
        e_v[-1],
        n_v[-1],
        s=55,
        c="red",
        marker="s",
        edgecolors="black",
        linewidths=0.7,
        zorder=5,
    )
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    # datalim (not the default 'box'): keep the square box authoritative so the
    # shared colorbar's matched height is never invalidated by an aspect resize.
    ax.set_aspect("equal", adjustable="datalim")
    ax.axhline(0, color="#888", lw=0.7)
    ax.axvline(0, color="#888", lw=0.7)
    unit = f" ({units})" if units else ""
    ax.set_xlabel(f"East{unit}")
    ax.set_ylabel(f"North{unit}")
    plot_title(ax, title)
    grid_despine(ax)
    return sm


def date_offset_left(ax: Any) -> None:
    """Move the x-axis date offset label (e.g. ``2026-Jul``) to the bottom-left.

    matplotlib's ``ConciseDateFormatter`` draws the year/month offset at the
    bottom-right.  Only the offset's vertical position is updated on each draw, so
    the left x-position set here persists.  Call after setting the date formatter.
    """
    offset = ax.xaxis.get_offset_text()
    offset.set_horizontalalignment("left")
    offset.set_position((0.0, 0.0))


def date_axis(ax: Any) -> None:
    """Apply a concise auto-scaled date formatter to *ax*'s x-axis (offset left)."""
    locator = mdates.AutoDateLocator()
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    date_offset_left(ax)


def pressure_axis(ax: Any) -> None:
    """Configure *ax* as a standard pressure Y-axis: inverted, labelled, gridded."""
    ax.invert_yaxis()
    ax.set_ylabel(labels.registry_label("pressure"))
    grid_despine(ax)


def period_axis_ticks(
    p_min_days: float, p_max_days: float
) -> tuple[list[float], list[str]]:
    """Return human-readable period tick values and labels for a log-period axis.

    Canonical tick list covers 1 min through 1 yr.  Only ticks within
    ``[p_min_days, p_max_days]`` are returned.  Intended for spectral and
    wavelet period axes (both x and y) so that all figures share the same tick
    positions.

    Parameters
    ----------
    p_min_days:
        Minimum visible period in days (Nyquist end of the axis).
    p_max_days:
        Maximum visible period in days (long-period end of the axis).

    Returns
    -------
    tuple[list[float], list[str]]
        Pair of (values_in_days, labels) filtered to the visible range.

    """
    _candidates: list[tuple[float, str]] = [
        (1.0 / 1440, "1min"),
        (2.0 / 1440, "2min"),
        (5.0 / 1440, "5min"),
        (10.0 / 1440, "10min"),
        (30.0 / 1440, "30min"),
        (1.0 / 24, "1h"),
        (2.0 / 24, "2h"),
        (6.0 / 24, "6h"),
        (12.0 / 24, "12h"),
        (1.0, "1d"),
        (2.0, "2d"),
        (4.0, "4d"),
        (7.0, "7d"),
        (14.0, "14d"),
        (20.0, "20d"),
        (30.0, "30d"),
        (90.0, "90d"),
        (180.0, "180d"),
        (365.0, "1yr"),
    ]
    filtered = [(v, lbl) for v, lbl in _candidates if p_min_days <= v <= p_max_days]
    if not filtered:
        return [], []
    return [v for v, _ in filtered], [lbl for _, lbl in filtered]


# ---------------------------------------------------------------------------
# Pressure sections at one vertical scale.  Every section and profile of a grid
# page is drawn at the dbar-per-inch of the hydrography panels, so a pressure
# interval spans the same height in every figure; the axes are placed by hand in
# inches (as in :func:`square_axes_grid`) because an automatic layout would
# change each panel's height.
# ---------------------------------------------------------------------------

#: Height (inches) of one hydrography section panel; sets the page's vertical scale.
SECTION_AXES_IN: float = 1.9
#: Shortest panel (inches) a cropped section or profile is drawn at.
SECTION_MIN_AXES_IN: float = 0.5
_SEC_LEFT_IN: float = 0.72  # y-tick labels + rotated pressure label
_SEC_TITLE_IN: float = 0.27  # panel title row
_SEC_GAP_IN: float = 0.08  # between a panel and the next one's title
_SEC_XTICK_IN: float = 0.46  # date ticks + offset label under the last panel
_SEC_MARK_IN: float = 0.16  # room right of the panel for the instrument triangles
_SEC_CBAR_W_IN: float = 0.15
_SEC_CBAR_TXT_IN: float = 0.55


@dataclass(frozen=True)
class _SectionScale:
    """The vertical scale of a page's pressure sections.

    Attributes
    ----------
    dbar_per_in : float
        Pressure interval (dbar) per inch of panel height.
    tick_step : float
        Pressure tick spacing (dbar), the same on every panel.
    """

    dbar_per_in: float
    tick_step: float

    def height_in(self, extent: tuple[float, float]) -> float:
        """Return the panel height (inches) for a pressure *extent* (top, bottom)."""
        return max(abs(extent[1] - extent[0]) / self.dbar_per_in, SECTION_MIN_AXES_IN)


def pressure_extent(
    pressure: np.ndarray, fields: Sequence[np.ndarray]
) -> tuple[float, float] | None:
    """Return the pressure span (top, bottom) of the levels with any value.

    Parameters
    ----------
    pressure : numpy.ndarray
        The grid levels (dbar), increasing.
    fields : sequence of numpy.ndarray
        Fields on ``(time, level)``; a level counts when any of them has a finite
        value there.

    Returns
    -------
    tuple of float or None
        From half a level above the shallowest such level to half a level below
        the deepest (the cells' edges); None when no level has a value.
    """
    pressure = np.asarray(pressure, dtype=float)
    has = np.zeros(len(pressure), dtype=bool)
    for f in fields:
        has |= np.isfinite(np.asarray(f, dtype=float)).any(axis=0)
    if not has.any():
        return None
    half = float(np.median(np.diff(pressure))) / 2.0 if len(pressure) > 1 else 5.0
    k = np.flatnonzero(has)
    return float(pressure[k[0]] - half), float(pressure[k[-1]] + half)


def section_scale(
    pressure: np.ndarray,
    fields: Sequence[np.ndarray],
    axes_in: float = SECTION_AXES_IN,
) -> _SectionScale | None:
    """Return the scale at which *fields* fill a panel *axes_in* inches high.

    Parameters
    ----------
    pressure : numpy.ndarray
        The grid levels (dbar).
    fields : sequence of numpy.ndarray
        The hydrography fields on ``(time, level)`` that set the scale.
    axes_in : float, optional
        Panel height in inches (default :data:`SECTION_AXES_IN`).

    Returns
    -------
    _SectionScale or None
        None when the fields have no value.
    """
    extent = pressure_extent(pressure, fields)
    if extent is None:
        return None
    span = max(extent[1] - extent[0], 1.0)
    values = nice_locator(5).tick_values(extent[0], extent[1])
    step = float(values[1] - values[0]) if len(values) > 1 else span
    return _SectionScale(dbar_per_in=span / axes_in, tick_step=step)


def section_layout(
    width_in: float,
    heights_in: Sequence[float],
    *,
    colorbar: str | None = "each",
    titles: bool = True,
    xticks: bool = True,
    right_in: float | None = None,
) -> tuple[plt.Figure, list, Any]:
    """Stack panels of given heights (inches) in a figure *width_in* wide.

    Parameters
    ----------
    width_in : float
        Figure width (the display slot).
    heights_in : sequence of float
        Height of each panel's axes, top to bottom.
    colorbar : {"each", "shared", None}, optional
        One colorbar axes beside each panel, one spanning all panels, or none.
    titles : bool, optional
        Reserve a title row above each panel (default True).
    xticks : bool, optional
        Reserve room for the time ticks under the last panel (default True).
    right_in : float, optional
        Room right of the panels; default: the instrument triangles plus the
        colorbar (or the triangles alone without a colorbar).

    Returns
    -------
    fig : matplotlib.figure.Figure
    axes : list of matplotlib Axes
        Top to bottom.
    cax : list of Axes, Axes or None
        Per panel (``"each"``), one (``"shared"``) or None.
    """
    title_in = _SEC_TITLE_IN if titles else 0.04
    bottom_in = _SEC_XTICK_IN if xticks else 0.12
    if right_in is None:
        right_in = _SEC_MARK_IN + (
            _SEC_CBAR_W_IN + _SEC_CBAR_TXT_IN if colorbar else 0.1
        )
    heights = [float(h) for h in heights_in]
    fig_h = bottom_in + sum(heights) + len(heights) * title_in
    fig_h += (len(heights) - 1) * _SEC_GAP_IN
    fig = plt.figure(figsize=(width_in, fig_h))
    fig._manual_layout = True
    ax_w = width_in - _SEC_LEFT_IN - right_in
    cx0 = _SEC_LEFT_IN + ax_w + _SEC_MARK_IN
    axes, caxes = [], []
    top = fig_h
    for h in heights:
        top -= title_in
        y0 = top - h
        ax = fig.add_axes(
            [_SEC_LEFT_IN / width_in, y0 / fig_h, ax_w / width_in, h / fig_h]
        )
        axes.append(ax)
        if colorbar == "each":
            caxes.append(
                fig.add_axes(
                    [cx0 / width_in, y0 / fig_h, _SEC_CBAR_W_IN / width_in, h / fig_h]
                )
            )
        top = y0 - _SEC_GAP_IN
    if colorbar == "shared":
        y_bot = axes[-1].get_position().y0
        y_top = axes[0].get_position().y1
        return (
            fig,
            axes,
            fig.add_axes(
                [cx0 / width_in, y_bot, _SEC_CBAR_W_IN / width_in, y_top - y_bot]
            ),
        )
    return fig, axes, (caxes if colorbar == "each" else None)


def apply_section_scale(
    ax: Any, extent: tuple[float, float], scale: _SectionScale | None
) -> None:
    """Set *ax*'s pressure limits to *extent* (surface up) and the shared tick step."""
    ax.set_ylim(extent[1], extent[0])
    if scale is not None:
        ax.yaxis.set_major_locator(mticker.MultipleLocator(scale.tick_step))


def instrument_marks(ax: Any, pressures: Sequence[float], color: str = "0.15") -> None:
    """Mark instrument pressures with inward-pointing triangles at *ax*'s right edge.

    Parameters
    ----------
    ax : matplotlib Axes
        A pressure-section or profile axes (pressure on y).
    pressures : sequence of float
        The instruments' pressures (dbar); those outside the y-limits are skipped.
    color : str, optional
        Marker colour.
    """
    from matplotlib.transforms import ScaledTranslation, blended_transform_factory

    lo, hi = sorted(ax.get_ylim())
    ps = [float(p) for p in pressures if np.isfinite(p) and lo <= float(p) <= hi]
    if not ps:
        return
    # Centred just outside the frame so the tip touches the right edge.
    shift = ScaledTranslation(4.0 / 72.0, 0.0, ax.figure.dpi_scale_trans)
    trans = blended_transform_factory(ax.transAxes, ax.transData) + shift
    ax.plot(
        np.ones(len(ps)),
        ps,
        linestyle="none",
        marker="<",
        markersize=6,
        color=color,
        transform=trans,
        clip_on=False,
        zorder=6,
    )


def draw_deployments(
    axes: list, deployments: list[tuple[np.datetime64, np.datetime64, str]]
) -> None:
    """Shade the gaps between deployments, line each boundary, name each on top.

    A ▼ sits just above the top axes at each boundary, on the strip carrying the
    deployment names; the names and ▼ stay out of the layout, so a name centred
    beyond a cropped time axis cannot collapse it.

    Parameters
    ----------
    axes : list of matplotlib.axes.Axes
        The stacked panels sharing the time axis; the top one carries the names.
    deployments : list of (numpy.datetime64, numpy.datetime64, str)
        ``(start, end, name)`` per deployment, in any order.
    """
    import matplotlib.dates as mdates
    import matplotlib.transforms as mtransforms

    spans = sorted(deployments, key=lambda d: d[0])
    for ax in axes:
        for (_s0, e0, _n0), (s1, _e1, _n1) in zip(spans, spans[1:], strict=False):
            if s1 > e0:
                ax.axvspan(e0, s1, color="0.85", alpha=0.7, lw=0, zorder=0)
            ax.axvline(s1, **DEPLOYMENT_BOUNDARY, zorder=1)
    top = axes[0]
    trans = mtransforms.blended_transform_factory(top.transData, top.transAxes)
    # The triangle's tip touches the top of the axes: its center sits half a
    # marker above.
    above = mtransforms.offset_copy(trans, fig=top.figure, y=2.5, units="points")
    for start, _end, _label in spans[1:]:
        top.plot(
            mdates.date2num(start),
            1.0,
            marker="v",
            ms=5,
            color=DEPLOYMENT_BOUNDARY["color"],
            transform=above,
            clip_on=False,
            zorder=5,
        )[0].set_in_layout(False)
    for start, end, label in spans:
        mid = mdates.date2num(start + (end - start) / 2)
        top.text(
            mid,
            1.02,
            label,
            transform=trans,
            ha="center",
            va="bottom",
            fontsize="small",
            in_layout=False,
        )


def label_line_ends(
    ax: plt.Axes, ends: Mapping[str, float], colors: Mapping[str, object]
) -> None:
    """Write each label just right of the axes at its line's last value, spread apart.

    Labels closer than about one line of text are pushed apart vertically, in
    order, so none overlaps another; each keeps its line's colour.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        The panel whose right edge the labels sit against.
    ends : Mapping of str to float
        Each label's data y-value (its line's last value).
    colors : Mapping of str to object
        Each label's colour, keyed as *ends*.
    """
    fig = ax.figure
    fig.canvas.draw()
    to_px = ax.transData.transform
    height = ax.bbox.height
    gap = 9.0 * fig.dpi / 72.0  # one small label's height, in pixels
    ys = sorted(
        (
            (ax.transAxes.inverted().transform(to_px((0, v)))[1], s)
            for s, v in ends.items()
        ),
        key=lambda p: p[0],
    )
    placed: list[tuple[float, str]] = []
    for frac, serial in ys:
        y = min(max(frac, 0.0), 1.0) * height
        if placed and y - placed[-1][0] < gap:
            y = placed[-1][0] + gap
        placed.append((y, serial))
    overflow = placed[-1][0] - height if placed else 0.0
    if overflow > 0:  # shift down, keeping the spacing, so the top label stays in
        placed = [(y - overflow, s) for y, s in placed]
    for y, serial in placed:
        ax.annotate(
            serial,
            xy=(1.0, y / height),
            xycoords="axes fraction",
            xytext=(3, 0),
            textcoords="offset points",
            va="center",
            ha="left",
            fontsize="small",
            color=colors[serial],
            annotation_clip=False,
        )


def draw_quantile_band(
    ax: plt.Axes,
    y: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    *,
    color: str,
    alpha: float,
    median: np.ndarray | None = None,
    edge_linestyle: str | None = None,
    label: str | None = None,
    median_label: str | None = None,
) -> PolyCollection:
    """Shade a profile's range between two quantiles, with its median and edges as lines.

    The band runs from *lower* to *upper* along *y* (the vertical axis); the median
    is drawn 1.5 points wide and each edge 0.6 points wide, all in *color*.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        The panel to draw on.
    y : numpy.ndarray
        Vertical positions, such as pressure or depth, shape ``(n,)``.
    lower, upper : numpy.ndarray
        The band's edges at each *y*, shape ``(n,)``.
    color : str
        Color of the band and its lines.
    alpha : float
        Opacity of the band.
    median : numpy.ndarray or None, optional
        The median at each *y*; no median line when None.
    edge_linestyle : str or None, optional
        Line style of the edges, such as ``":"``; no edge lines when None.
    label, median_label : str or None, optional
        Legend labels of the band and of the median line.

    Returns
    -------
    matplotlib.collections.PolyCollection
        The band.
    """
    band = ax.fill_betweenx(y, lower, upper, color=color, alpha=alpha, label=label)
    if median is not None:
        ax.plot(median, y, color=color, linewidth=1.5, label=median_label)
    if edge_linestyle is not None:
        for edge in (lower, upper):
            ax.plot(edge, y, color=color, linewidth=0.6, linestyle=edge_linestyle)
    return band


def _colorbar_norm(
    data: np.ndarray | None = None, **kwargs: Any
) -> tuple[np.ndarray, mcolors.BoundaryNorm]:
    """Return :func:`.colorbars.colorbar_norm` of *data*, as 0.6.2's ``colorbar_norm`` took it."""
    return colorbars.colorbar_norm(data, **kwargs)


#: Released names now private or moved to :mod:`.colorbars` and :mod:`.ticks`: each still imports, warning, until 0.8.0.
__getattr__ = _deprecated.moved_names(
    __name__,
    {
        "SectionScale": lambda: _SectionScale,
        "nice_colorbar_ticks": lambda: nice_ticks,
        "colorbar_norm": lambda: _colorbar_norm,
    },
    moved=dict.fromkeys(("nice_colorbar_bounds", "unit_colorbar"), colorbars),
)
