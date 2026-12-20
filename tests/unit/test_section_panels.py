"""plot_section: the shared mesh-and-colorbar core of the section figures.

A pure primitive (arrays in, a mesh and its colorbar out), so these run on a
synthetic field rather than a fixture.
"""

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np

from oceanarray.plotters.section_panels import plot_section

_X = np.arange(6.0)
_Y = np.arange(4.0)
_Z = np.outer(_Y, _X)  # (pressure, time)
_BOUNDS = np.linspace(0.0, 15.0, 16)


def test_draws_the_field_with_a_discrete_norm_over_the_given_bounds():
    """The mesh maps through a 256-colour BoundaryNorm on exactly the bounds passed."""
    fig, ax = plt.subplots()
    try:
        pc, cb = plot_section(ax, _X, _Y, _Z, cmap="viridis", bounds=_BOUNDS)
        assert pc in ax.collections
        assert isinstance(pc.norm, mcolors.BoundaryNorm)
        assert np.array_equal(pc.norm.boundaries, _BOUNDS)
        assert pc.norm.Ncmap == 256
        assert cb.mappable is pc
    finally:
        plt.close(fig)


def test_extend_is_baked_into_the_norm_so_mesh_and_bar_agree():
    """``extend`` reaches both the norm (mesh clipping) and the colorbar (its arrows)."""
    fig, ax = plt.subplots()
    try:
        pc, cb = plot_section(
            ax, _X, _Y, _Z, cmap="viridis", bounds=_BOUNDS, extend="both"
        )
        assert pc.norm.extend == "both"
        assert cb.extend == "both"
    finally:
        plt.close(fig)


def test_colorbar_ticks_are_round_values_inside_the_bounds():
    """The colorbar ticks are nice round numbers within [bounds[0], bounds[-1]]."""
    fig, ax = plt.subplots()
    try:
        _, cb = plot_section(ax, _X, _Y, _Z, cmap="viridis", bounds=_BOUNDS)
        ticks = cb.get_ticks()
        assert ticks.size
        assert ticks.min() >= _BOUNDS[0] and ticks.max() <= _BOUNDS[-1]
    finally:
        plt.close(fig)


def test_uses_a_given_colorbar_axes():
    """With *cax*, the colorbar is drawn in that pre-placed axes, not beside the panel."""
    fig, ax = plt.subplots()
    cax = fig.add_axes((0.92, 0.1, 0.02, 0.8))
    try:
        _, cb = plot_section(ax, _X, _Y, _Z, cmap="viridis", bounds=_BOUNDS, cax=cax)
        assert cb.ax is cax
    finally:
        plt.close(fig)


def test_leaves_the_axis_title_and_label_to_the_caller():
    """It draws only the field and the bar: no inverted axis, no title, no y-label."""
    fig, ax = plt.subplots()
    try:
        plot_section(ax, _X, _Y, _Z, cmap="viridis", bounds=_BOUNDS)
        assert not ax.yaxis_inverted()
        assert ax.get_title() == ""
        assert ax.get_ylabel() == ""
    finally:
        plt.close(fig)


def test_renders_an_all_nan_field_without_crashing():
    """An all-NaN field draws (every cell masked) rather than raising."""
    fig, ax = plt.subplots()
    try:
        pc, _ = plot_section(
            ax, _X, _Y, np.full_like(_Z, np.nan), cmap="viridis", bounds=_BOUNDS
        )
        assert pc in ax.collections
    finally:
        plt.close(fig)


def test_returns_no_colorbar_when_asked_for_mesh_only():
    """``colorbar=False`` draws the mesh and returns ``(pc, None)`` for a shared bar."""
    fig, ax = plt.subplots()
    try:
        pc, cb = plot_section(
            ax, _X, _Y, _Z, cmap="viridis", bounds=_BOUNDS, colorbar=False
        )
        assert pc in ax.collections
        assert cb is None
    finally:
        plt.close(fig)
