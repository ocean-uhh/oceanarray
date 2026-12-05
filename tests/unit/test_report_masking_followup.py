"""The instrument tables' pressure range follows the mooring's mask flags."""

import logging
import shutil
from pathlib import Path

import numpy as np
import xarray as xr
import yaml

from oceanarray import mask_flags
from oceanarray.reports._mooring import MooringReport
from oceanarray.reports._read import _read_instrument_info, _report_mask_flags

FIXTURE = (
    Path(__file__).parents[1]
    / "fixtures"
    / "proc"
    / "egM2_concat"
    / "egM2_2018"
    / "microcat"
    / "egM2_2018_13220_stage3.nc"
)

DUNE2 = Path(__file__).parents[1] / "fixtures" / "proc" / "dune2_1_2026"


def test_pressure_range_leaves_out_what_the_mooring_rule_hides(tmp_path):
    """With the deepest pressure flagged suspect, a rule hiding 3 leaves it out."""
    folder = tmp_path / "microcat"
    folder.mkdir()
    with xr.open_dataset(FIXTURE) as opened:
        ds = opened.load()
    p = ds["pressure"].values.astype(float)
    deepest = int(np.nanargmax(p))
    flags = ds["pressure_qc"].values.copy()
    flags[deepest] = 3
    ds["pressure_qc"].values = flags
    ds.to_netcdf(folder / FIXTURE.name)

    default = _read_instrument_info(tmp_path, "microcat", "egM2_2018", "13220")
    strict = _read_instrument_info(
        tmp_path,
        "microcat",
        "egM2_2018",
        "13220",
        rule=mask_flags.resolve_mask_flags([3, 4]),
    )
    kept = np.isfinite(p) & (p > 0) & ~np.isin(flags, (3, 4))
    assert default["p_max"] == float(p[deepest])
    assert strict["p_max"] == float(p[kept].max())
    assert strict["p_max"] < default["p_max"]


def test_mooring_report_survives_malformed_stack_mask_flags(tmp_path, caplog):
    """An invalid stack: mask_flags (validation skipped) warns; each file's own are used."""
    proc = tmp_path / "dune2_1_2026"
    shutil.copytree(DUNE2, proc)
    mooring_path = proc / "dune2_1_2026.mooring.yaml"
    cfg = yaml.safe_load(mooring_path.read_text())
    cfg["stack"] = {**(cfg.get("stack") or {}), "mask_flags": {"velocty": [3]}}
    mooring_path.write_text(yaml.safe_dump(cfg))

    assert _report_mask_flags(cfg) is None
    with caplog.at_level(logging.WARNING, logger="oceanarray"):
        ctx = MooringReport(proc_dir=str(tmp_path))._build_context(
            "dune2_1_2026", cfg, proc, mooring_path
        )
    assert ctx["instruments"]
    assert "'velocty' is not a variable" in caplog.text
