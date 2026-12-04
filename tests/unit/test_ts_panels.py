"""T-S panels label their axes themselves when the caller gives no label."""

from pathlib import Path

import matplotlib.pyplot as plt
import xarray as xr

from oceanarray.plotters.ts_panels import plot_ts_scatter

_MICROCAT = (
    Path(__file__).parents[1]
    / "fixtures"
    / "proc"
    / "dune2_1_2026"
    / "microcat"
    / "dune2_1_2026_2941_stage3.nc"
)


def test_a_panel_labels_each_axis_with_the_name_and_the_datas_unit():
    """dune2 MicroCAT by name: salinity in ``1`` reads PSU, the colorbar its unit alone."""
    ds = xr.load_dataset(_MICROCAT)
    fig, ax = plt.subplots()
    cax = fig.add_axes((0.92, 0.1, 0.02, 0.8))
    try:
        plot_ts_scatter(
            ax,
            "salinity",
            "temperature",
            c="pressure",
            data=ds,
            cax=cax,
            cmap="viridis",
        )
        assert ax.get_xlabel() == "salinity (PSU)"
        assert ax.get_ylabel() == "temperature (°C)"
        assert cax.get_title() == "dbar"
    finally:
        plt.close(fig)
