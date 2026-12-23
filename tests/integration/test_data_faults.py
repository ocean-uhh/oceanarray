"""Data faults found on 0.7.0: one small reproduction each, on the dune2_1_2026 fixture.

Declination applied twice, pointing_down ignored for native XYZ, pressure interpolated from a
source after it stopped or stuck, filled and quiet pressure flagged bad by the flat-line test,
range flags lost above 1 Hz, a missing declination model, and salinity left from a
replaced pressure. The ``test_keeps_*`` tests guard what already worked.
"""

from __future__ import annotations

import shutil
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import gsw
import numpy as np
import pytest
import xarray as xr
import yaml

import oceanarray as oa
from oceanarray.config import parameters
from oceanarray.pipeline.coordinate import apply_declination_to_enu
from oceanarray.pipeline.qc import apply_qc_tests

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
NAME = "dune2_1_2026"
T0 = np.datetime64("2026-01-01", "ns")
GROSS = {"pressure": {"fail_span": [-5, 7000], "suspect_span": [0, 6000]}}


class Case:
    """A private copy of the dune2 fixture that can be edited and processed."""

    def __init__(self, root: Path) -> None:
        self.root = root
        (root / "proc" / NAME).mkdir(parents=True)
        shutil.copytree(FIXTURES / "raw" / NAME, root / "raw" / NAME)
        self.yaml = root / "proc" / NAME / f"{NAME}.mooring.yaml"
        self.config = yaml.safe_load(
            (FIXTURES / "proc" / NAME / self.yaml.name).read_text()
        )

    def run(self, **kwargs: Any) -> None:
        """Write the YAML and process the mooring."""
        self.yaml.write_text(yaml.safe_dump(self.config, sort_keys=False))
        paths = oa.Paths(proc_dir=self.root / "proc", raw_dir=self.root / "raw")
        oa.run(self.yaml, paths, **kwargs)

    def path(self, serial: int, stage: int) -> Path:
        """Return one instrument's stage file."""
        return next((self.root / "proc" / NAME).glob(f"*/*_{serial}_stage{stage}.nc"))

    def load(self, serial: int, stage: int) -> xr.Dataset:
        """Load one instrument's stage file."""
        return xr.load_dataset(self.path(serial, stage), engine="netcdf4")

    def add_upper_source(
        self, change: Callable[[list[list[str]]], list[list[str]]]
    ) -> None:
        """Add Aquadopp 9921, a copy of 9920 placed 399 m higher, with *change* applied."""
        entry = dict(self.config["clamp"][1])
        entry.update(
            serial=9921,
            hab=625,
            filename="9921_recovery.dat",
            header="9921_recovery.hdr",
        )
        self.config["clamp"].append(entry)
        folder = self.root / "raw" / NAME / "aquadopp"
        shutil.copy(folder / "9920_recovery.hdr", folder / "9921_recovery.hdr")
        text = (folder / "9920_recovery.dat").read_text(encoding="latin1")
        rows = [line.split() for line in text.splitlines()]
        for row in rows:
            row[20] = f"{float(row[20]) - 399:.3f}"
        lines = [" ".join(row) for row in change(rows)]
        (folder / "9921_recovery.dat").write_text("\n".join(lines) + "\n")


@pytest.fixture
def case(tmp_path: Path) -> Case:
    """Return an unprocessed copy of the fixture."""
    return Case(tmp_path)


def seconds(n: int, dt_ms: int) -> np.ndarray:
    """Return *n* times spaced *dt_ms* milliseconds."""
    return T0 + np.arange(n) * np.timedelta64(dt_ms, "ms")


def pressure_dataset(
    values: np.ndarray, dt_ms: int, flag: int | None = None
) -> xr.Dataset:
    """Return a pressure record, with a uniform ``pressure_qc`` if *flag* is given."""
    ds = xr.Dataset(
        {"pressure": ("time", values, {"units": "dbar"})},
        coords={"time": seconds(len(values), dt_ms)},
    )
    if flag is not None:
        ds["pressure_qc"] = ("time", np.full(len(values), flag, dtype=np.int8))
    return ds


def run_flat_line(ds: xr.Dataset) -> np.ndarray:
    """Return ``pressure_qc`` after the default pressure tests."""
    out = apply_qc_tests(
        ds, GROSS, parameters.QC_SPIKE, flat_line=parameters.QC_FLAT_LINE
    )
    return out["pressure_qc"].values


def test_declination_set_in_instrument_is_not_applied_again() -> None:
    """DS2_27_2025: EB -14.96 in the ADCP, then -14.85 more in stage 3."""
    ds = xr.Dataset(
        {
            "east_velocity": ("time", np.zeros(3), {"units": "m s-1"}),
            "north_velocity": ("time", np.ones(3), {"units": "m s-1"}),
        },
        coords={"time": seconds(3, 1000)},
        attrs={"coordinate_system": "ENU", "instrument_magnetic_variation_deg": -14.96},
    )
    out = apply_declination_to_enu(ds, 66.118, -27.295)
    np.testing.assert_allclose(out["east_velocity"], 0.0, atol=1e-6)


def test_instrument_declination_is_recorded_and_checked(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The instrument's value is recorded, the model's beside it, and a 5° gap warns."""
    ds = xr.Dataset(
        {
            "east_velocity": ("time", np.zeros(3), {"units": "m s-1"}),
            "north_velocity": ("time", np.ones(3), {"units": "m s-1"}),
        },
        coords={"time": seconds(3, 1000)},
        attrs={"coordinate_system": "ENU", "instrument_magnetic_variation_deg": -9.85},
    )
    with caplog.at_level("WARNING"):
        out = apply_declination_to_enu(ds, 66.118, -27.295)
    assert out.attrs["magnetic_declination"] == pytest.approx(-9.85)
    assert out.attrs["magnetic_declination_model_deg"] == pytest.approx(-14.85, abs=0.1)
    assert "differs from the model value" in caplog.text
    again = apply_declination_to_enu(out, 66.118, -27.295)
    np.testing.assert_allclose(again["east_velocity"], 0.0, atol=1e-6)


def test_keeps_declination_when_instrument_has_none() -> None:
    """An instrument set to 0 still needs the rotation."""
    ds = xr.Dataset(
        {
            "east_velocity": ("time", np.zeros(3), {"units": "m s-1"}),
            "north_velocity": ("time", np.ones(3), {"units": "m s-1"}),
        },
        coords={"time": seconds(3, 1000)},
        attrs={"coordinate_system": "ENU", "instrument_magnetic_variation_deg": 0.0},
    )
    out = apply_declination_to_enu(ds, 66.118, -27.295)
    # D = -14.8 (west): magnetic north is true 345 degrees, so the flow gains a west part.
    assert out["east_velocity"].values[0] == pytest.approx(
        np.sin(np.radians(-14.85)), abs=0.01
    )


def test_pressure_is_not_held_after_source_ends(case: Case) -> None:
    """dsG2: microcat 7511 stopped 60 days early and its last value was used on.

    Two sources are needed: with one, the held value is constant and the flat-line test
    happens to flag it. So fix this before (or with) fault 3.
    """
    case.add_upper_source(lambda rows: rows[:4000])
    case.run()
    end = case.load(9921, 2)["time"].values[-1]
    target = case.load(2941, 3)
    after = target["time"].values > end + np.timedelta64(10, "m")
    assert after.sum() > 1000
    used = np.isfinite(target["pressure"].values[after]) & np.isin(
        target["pressure_qc"].values[after], [1, 2, 8]
    )
    if used.any():  # allowed only if the value now comes from the source still running
        reference = case.load(9920, 3)
        t = lambda ds: ds["time"].values.astype(float)  # noqa: E731
        below = np.interp(t(target), t(reference), reference["pressure"].values)
        rise = (below - target["pressure"].values)[after][used]
        assert np.abs(rise - 199).max() < 5  # 425 m - 226 m above the seabed


def test_filled_pressure_between_equal_source_samples_is_not_bad() -> None:
    """dune2 240250: 1 Hz record filled from a source with 2-min bursts, 0.183 dbar steps."""
    source_t = np.arange(0, 7200, 120.0)
    source_p = 700 + 0.183 * np.round(3 * np.sin(source_t / 2000.0) / 0.183)
    filled = np.interp(np.arange(7200.0), source_t, source_p)
    flags = run_flat_line(pressure_dataset(filled, 1000, flag=8))
    assert not np.isin(flags, [3, 4]).any()


def test_quiet_record_at_sensor_resolution_is_not_bad() -> None:
    """dune2 3026: measured, 60 s, steps of 0.125 dbar, still for 10 minutes at slack water."""
    t = np.arange(0, 86400, 60.0)
    p = 700 + 0.125 * np.round(1.0 * np.sin(2 * np.pi * t / 44712.0) / 0.125)
    assert not (run_flat_line(pressure_dataset(p, 60000)) == 4).any()


def test_keeps_flagging_a_stuck_sensor() -> None:
    """dsK3 4959: 0 dbar for the whole record is bad."""
    flags = run_flat_line(pressure_dataset(np.zeros(1440), 60000))
    assert (flags[20:] == 4).all()


def test_stuck_source_pressure_is_not_interpolated_onto_other_instruments(
    case: Case,
) -> None:
    """A source stuck at 0 is flagged bad itself, but the values interpolated from it were flagged 8 (good)."""

    def stick(rows: list[list[str]]) -> list[list[str]]:
        for row in rows[4000:]:
            row[20] = "0.000"
        return rows

    case.add_upper_source(stick)
    case.run()
    target, below = case.load(2941, 3), case.load(9920, 3)
    t = lambda ds: ds["time"].values.astype(float)  # noqa: E731
    rise = (
        np.interp(t(target), t(below), below["pressure"].values)
        - target["pressure"].values
    )
    wrong = np.abs(rise - 199) > 50  # 425 m - 226 m above the seabed
    assert not (wrong & np.isin(target["pressure_qc"].values, [1, 2, 8])).any()


def test_pointing_down_is_used_for_native_xyz(tmp_path: Path) -> None:
    """The same record stored as BEAM or as XYZ must give the same east velocity."""
    matrix = np.array([[0.7356, -0.3677, -0.3677], [0, -0.6370, 0.6370], [0.7888] * 3])
    east = {}
    for system in ("BEAM", "XYZ"):
        one = Case(tmp_path / system)
        one.config["clamp"][1]["pointing_down"] = True
        if system == "XYZ":
            folder = one.root / "raw" / NAME / "aquadopp"
            hdr, dat = folder / "9920_recovery.hdr", folder / "9920_recovery.dat"
            text = hdr.read_text(encoding="latin1")
            old = "Coordinate system                     BEAM"
            assert old in text
            hdr.write_text(
                text.replace(old, old.replace("BEAM", "XYZ")), encoding="latin1"
            )
            rows = [r.split() for r in dat.read_text(encoding="latin1").splitlines()]
            for row in rows:
                row[8:11] = [
                    f"{x:.4f}" for x in matrix @ np.array(row[8:11], dtype=float)
                ]
            dat.write_text(
                "\n".join(" ".join(r) for r in rows) + "\n", encoding="latin1"
            )
        one.run(stages=(1, 2, 3))
        east[system] = one.load(9920, 3)["east_velocity"].values
    rms = np.sqrt(np.nanmean((east["BEAM"] - east["XYZ"]) ** 2))
    assert rms < 0.01


def test_range_test_is_kept_above_1_hz() -> None:
    """At 2 Hz the flat-line test is skipped and takes the other flags with it."""
    p = 500 + np.sin(np.arange(2000) / 50.0)
    p[100] = 99999.0
    ds = pressure_dataset(p, 500)
    out = apply_qc_tests(
        ds, GROSS, parameters.QC_SPIKE, flat_line=parameters.QC_FLAT_LINE
    )
    assert "pressure_qc" in out
    assert out["pressure_qc"].values[100] == 4


def test_missing_declination_library_is_not_zero(
    case: Case, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without ppigrf the velocities stay magnetic; the file must say so, or the run stop."""
    monkeypatch.setitem(sys.modules, "ppigrf", None)
    try:
        case.run(stages=(1, 2, 3))
    except (oa.MooringError, ImportError):
        return
    assert case.load(9920, 3).attrs.get("magnetic_declination") == "UNK"


def test_salinity_follows_a_replaced_pressure(case: Case) -> None:
    """Stage 3 replaces a stuck pressure after salinity was computed from it."""
    case.run()
    path = case.path(2941, 2)
    ds = xr.load_dataset(path, engine="netcdf4")
    ds["pressure"] = ("time", np.zeros(ds.sizes["time"]), {"units": "dbar"})
    ds.to_netcdf(path, engine="netcdf4")
    paths = oa.Paths(proc_dir=case.root / "proc", raw_dir=case.root / "raw")
    oa.process(case.yaml, paths, stages=(3,), force=True)
    out = case.load(2941, 3)
    assert float(out["pressure"].median()) > 100  # it was replaced
    expected = gsw.SP_from_C(out["conductivity"], out["temperature"], out["pressure"])
    assert float(np.abs(out["salinity"] - expected).max()) < 2e-3


def test_keeps_sparse_varying_pressure_good() -> None:
    """Samples 3 h apart that all differ are not a flat line, whatever the window."""
    ds = pressure_dataset(100 + np.arange(50.0), 3 * 3600 * 1000)
    assert (run_flat_line(ds) == 1).all()


def test_keeps_a_stuck_run_before_a_gap_unflagged_when_short() -> None:
    """Ten equal minutes then a ten-day gap: the gap does not lengthen the run."""
    times = T0 + np.r_[np.arange(10) * 60, 10 * 86400].astype("timedelta64[s]")
    ds = xr.Dataset(
        {"pressure": ("time", np.r_[np.full(10, 100.0), 105.0], {"units": "dbar"})},
        coords={"time": times},
    )
    assert (run_flat_line(ds) == 1).all()


def test_old_flat_line_counts_do_not_mix_with_seconds() -> None:
    """A YAML ``fail_n`` replaces the default seconds window, not half of it."""
    from oceanarray.pipeline.qc import load_qc_config

    *_, fl = load_qc_config({"qc_flat_line": {"pressure": {"fail_n": 20}}}, {})
    assert "suspect_seconds" not in fl["pressure"]
    assert "fail_seconds" not in fl["pressure"]
    *_, fl = load_qc_config(
        {"qc_flat_line": {"pressure": {"fail_n": 20}}},
        {"qc_flat_line": {"pressure": {"fail_seconds": 7200}}},
    )
    assert fl["pressure"]["fail_seconds"] == 7200
    assert "fail_n" not in fl["pressure"]


def test_unknown_position_skips_the_model_comparison() -> None:
    """No position: the instrument's declination is kept, no (0°N, 0°E) model value."""
    ds = xr.Dataset(
        {
            "east_velocity": ("time", np.zeros(3), {"units": "m s-1"}),
            "north_velocity": ("time", np.ones(3), {"units": "m s-1"}),
        },
        coords={"time": seconds(3, 1000)},
        attrs={"coordinate_system": "ENU", "instrument_magnetic_variation_deg": -12.0},
    )
    out = apply_declination_to_enu(ds, 0.0, 0.0, latlon_source="unknown")
    assert out.attrs["magnetic_declination"] == -12.0
    assert "magnetic_declination_model_deg" not in out.attrs


def test_keeps_lending_a_source_edge_to_a_slower_target() -> None:
    """An hourly target starting 5 min before a 10 s source still gets its first value."""
    from oceanarray.pipeline.pressure import interp_pressure

    source = T0 + np.arange(0, 86400, 10).astype("timedelta64[s]")
    target = T0 - np.timedelta64(300, "s") + np.arange(24).astype("timedelta64[h]")
    out = interp_pressure(source, np.full(len(source), 100.0), target)
    assert np.isfinite(out).all()


def test_flat_line_on_a_2d_variable_is_skipped() -> None:
    """A flat-line setting on an ADCP (time, bin) variable warns, it does not stop stage 3."""
    ds = xr.Dataset(
        {"east_velocity": (("time", "N_BINS"), np.zeros((5, 3)))},
        coords={"time": seconds(5, 1000)},
    )
    cfg = {"east_velocity": {"suspect_seconds": 1, "fail_seconds": 2, "tolerance": 0.1}}
    apply_qc_tests(ds, {}, {}, flat_line=cfg)


def test_sparse_valid_source_is_not_extended_past_its_last_value() -> None:
    """A source with few usable values keeps its own sampling step for the edge reach."""
    from oceanarray.pipeline.pressure import interp_pressure

    source = T0 + np.arange(0, 86400, 600).astype("timedelta64[s]")
    pressure = np.full(len(source), np.nan)
    pressure[: len(source) // 2 : 36] = 100.0
    target = T0 + np.arange(24).astype("timedelta64[h]")
    out = interp_pressure(source, pressure, target)
    assert np.isnan(out[-6:]).all()


def test_flat_line_ignores_missing_times() -> None:
    """A NaT time does not turn into a huge duration that flags the record."""
    times = T0 + np.arange(20).astype("timedelta64[m]")
    times[5] = np.datetime64("NaT")
    ds = xr.Dataset(
        {"pressure": ("time", 100 + np.arange(20.0), {"units": "dbar"})},
        coords={"time": times},
    )
    assert (run_flat_line(ds) == 1).all()
