"""Velocity sections: one colormap, one percentile limit, arrows only where the range is cut."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest
import xarray as xr

from oceanarray.config import parameters as params
from oceanarray.plotters import draw_adcp_velocity
from oceanarray.plotters.colorbars import colorbar_extend
from oceanarray.plotters.helpers import VELOCITY_CMAP, symmetric_limit
from oceanarray.plotters.timeseries import draw_grid_velocity_stacked

_FIX = Path(__file__).parent.parent / "fixtures"
_ADCP = _FIX / "adcp" / "dsG2_adcp_stage3_knockdown.nc"
_GRID = _FIX / "proc" / "dune2_1_2026" / "dune2_1_2026_grid.nc"


def _velocity_meshes(fig):
    """The velocity panels' meshes, not the colorbars' own."""
    return [
        c
        for ax in fig.axes
        if not hasattr(ax, "_colorbar")
        for c in ax.collections
        if c.cmap.name == VELOCITY_CMAP
    ]


def test_symmetric_limit_takes_the_2nd_and_98th_percentiles():
    with xr.open_dataset(_GRID) as ds:
        east = ds["east_velocity"].values
    lo, hi = np.nanpercentile(east, params.VELOCITY_PERCENTILES)
    assert params.VELOCITY_PERCENTILES == (2.0, 98.0)
    assert symmetric_limit(east) == pytest.approx(max(abs(lo), abs(hi)))


def test_adcp_velocity_arrows_mark_only_the_cut_ends():
    fig = draw_adcp_velocity(str(_ADCP))
    meshes = _velocity_meshes(fig)
    assert meshes and VELOCITY_CMAP == "RdBu_r"
    for mesh in meshes:
        b = mesh.norm.boundaries
        assert b[0] == pytest.approx(-b[-1])
        assert mesh.colorbar.extend == colorbar_extend(mesh.get_array(), b[0], b[-1])
    plt.close(fig)


def test_grid_velocity_shares_one_cut_colorbar():
    with xr.open_dataset(_GRID) as ds:
        ds = ds.load()
    fig = draw_grid_velocity_stacked(ds)
    meshes = _velocity_meshes(fig)
    assert len(meshes) == 3
    values = np.concatenate([np.ravel(m.get_array()) for m in meshes])
    b = meshes[0].norm.boundaries
    assert b[-1] >= symmetric_limit(values) and b[0] == pytest.approx(-b[-1])
    assert meshes[-1].colorbar.extend == colorbar_extend(values, b[0], b[-1])
    plt.close(fig)
