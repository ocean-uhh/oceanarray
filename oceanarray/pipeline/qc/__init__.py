"""Quality control: QARTOD tests, flag merging and CTD derivations for stage 3."""

from __future__ import annotations

import copy
import logging
from typing import Any

import numpy as np
import xarray as xr

from oceanarray import _deprecated, physics
from oceanarray.config import parameters as params
from oceanarray.config.unit_tables import UnitsError

log = logging.getLogger(__name__)

#: ``qc_ranges`` keys not run as gross-range tests: tilt QC is geometric only.
TILT_KEYS = ("tilt", "pitch", "roll")


# Velocity variable names in both beam and ENU coordinate systems.
_VELOCITY_VARS = (
    "velocity_beam1",
    "velocity_beam2",
    "velocity_beam3",
    "east_velocity",
    "north_velocity",
    "up_velocity",
)


def _merge_flags(*flag_arrays: np.ndarray) -> np.ndarray:
    """Merge int8 flag arrays element-wise, keeping the highest-priority (worst)."""
    # priority[flag] for flags 0-9, from the shared single-source LUT.
    _priority = params.QC_MERGE_PRIORITY_LUT
    result = np.asarray(flag_arrays[0], dtype=np.int8).copy()
    for fa in flag_arrays[1:]:
        fa = np.asarray(fa, dtype=np.int8)
        replace = _priority[fa.clip(0, 9)] > _priority[result.clip(0, 9)]
        result = np.where(replace, fa, result).astype(np.int8)
    return result


def _qartod_flags(result: Any) -> np.ndarray:
    """Normalize one ioos_qc test result onto the OceanSITES flag table."""
    # ioos_qc returns a masked array or a plain ndarray, depending on version;
    # missing entries become 9 either way.
    if hasattr(result, "filled"):
        flags = result.filled(9)
    else:
        arr = np.asarray(result, dtype=float)
        flags = np.where(np.isnan(arr), 9, arr)
    flags = np.asarray(flags).astype(np.int8)
    # QARTOD UNKNOWN(2) means "could not evaluate" (e.g. spike_test at a record edge
    # or beside a gap): remap to OceanSITES unknown(0) before merging, so such a
    # point never asserts probably_good_data(2).
    # np.where over an int8 array and an int8 scalar is already int8.
    return np.where(flags == 2, np.int8(0), flags)


def set_qc_attrs(
    ds: xr.Dataset, var: str, extra: dict[str, Any] | None = None
) -> xr.Dataset:
    """Attach the OceanSITES flag attributes to ``{var}_qc`` in place.

    The one owner of QC-flag metadata: the full flag table from :mod:`oceanarray.config.parameters`, always.

    The status-flag ``standard_name`` is added only when the parent has one.

    Parameters
    ----------
    ds : xarray.Dataset
        Dataset with ``var`` and ``{var}_qc``.
    var : str
        The data variable.
    extra : dict of str to Any, optional
        Further attributes (e.g. thresholds).

    Returns
    -------
    xarray.Dataset
        *ds*, modified in place.
    """
    attrs: dict[str, Any] = {
        "flag_values": params.QC_FLAG_VALUES_I8,
        "flag_meanings": params.QC_FLAG_MEANINGS,
        "conventions": params.QC_CONVENTION,
    }
    std = ds[var].attrs.get("standard_name") if var in ds.variables else None
    if std:
        attrs["standard_name"] = f"{std} status_flag"
    if extra:
        attrs.update(extra)
    qc = ds[f"{var}_qc"]
    qc.attrs.update(attrs)
    # Preserve an author-supplied long_name (e.g. a standalone diagnostic flag
    # like seabed_qc); only fill it when absent.
    qc.attrs.setdefault("long_name", f"quality flag for {var}")
    return ds


def _deep_merge(base: dict, override: dict) -> dict:
    """Merge two nested dicts; override values win at the variable level."""
    merged = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and k in merged and isinstance(merged[k], dict):
            merged[k] = {**merged[k], **v}
        else:
            merged[k] = copy.deepcopy(v)
    return merged


def _tilt_from_span(qc_ranges: dict[str, Any]) -> dict[str, float]:
    """Extract tilt thresholds from a qc_ranges block if 'tilt' is present."""
    # Spans are symmetric like every other variable's, but tilt is non-negative,
    # so the upper bound is the threshold: suspect_span [-20, 20] -> 20.
    out: dict[str, float] = {}
    tilt_cfg = qc_ranges.get("tilt", {})
    if "suspect_span" in tilt_cfg:
        out["suspect_threshold"] = float(tilt_cfg["suspect_span"][1])
    if "fail_span" in tilt_cfg:
        out["fail_threshold"] = float(tilt_cfg["fail_span"][1])
    return out


#: The two ways to give a flat-line window; a level that uses one drops the other.
_FLAT_WINDOW_KEYS = ({"suspect_seconds", "fail_seconds"}, {"suspect_n", "fail_n"})


def _resolve_flat_line(base: dict, override: dict) -> dict:
    """Merge a ``qc_flat_line`` block onto *base*, the window taken in the override's units.

    A variable whose override gives seconds (``suspect_seconds`` / ``fail_seconds``) or counts
    (``suspect_n`` / ``fail_n``) loses the other family from *base*, so an old
    ``fail_n`` never mixes with a default ``suspect_seconds``.
    """
    base = copy.deepcopy(base)
    seconds_keys, count_keys = _FLAT_WINDOW_KEYS
    for var, cfg in override.items():
        if not (isinstance(cfg, dict) and isinstance(base.get(var), dict)):
            continue
        if seconds_keys & set(cfg):
            for key in count_keys:
                base[var].pop(key, None)
        if count_keys & set(cfg):
            for key in seconds_keys:
                base[var].pop(key, None)
    return _deep_merge(base, override)


def load_qc_config(  # noqa: C901
    mooring_dict: dict[str, Any] | None = None,
    entry: dict[str, Any] | None = None,
    *,
    mooring_cfg: dict[str, Any] | None = None,
) -> tuple[dict, dict, dict, dict]:
    """Return ``(gross_range, spike, tilt, flat_line)`` thresholds for one instrument.

    Defaults, then the mooring's, then the instrument's settings; tilt, pitch and roll leave the gross range.

    Parameters
    ----------
    mooring_dict : dict
        The loaded mooring YAML.
    entry : dict
        The instrument's entry.
    mooring_cfg : dict, optional
        Deprecated name of *mooring_dict*; removed in 0.8.0.

    Returns
    -------
    tuple of dict
    """
    mooring_dict = _deprecated.resolve_keyword(
        "oceanarray.pipeline.qc.load_qc_config(mooring_cfg=)",
        mooring_dict,
        mooring_cfg,
        required="mooring_dict",
    )
    if entry is None:
        raise TypeError("load_qc_config() missing required argument: 'entry'")
    gr = copy.deepcopy(params.QC_GROSS_RANGE)
    sp = copy.deepcopy(params.QC_SPIKE)
    tilt = copy.deepcopy(params.QC_TILT)
    fl = copy.deepcopy(params.QC_FLAT_LINE)

    # Mooring-level overrides
    if "qc_ranges" in mooring_dict:
        gr = _deep_merge(gr, mooring_dict["qc_ranges"])
        tilt.update(_tilt_from_span(mooring_dict["qc_ranges"]))
    if "qc_spike" in mooring_dict:
        sp = _deep_merge(sp, mooring_dict["qc_spike"])
    if "tilt_qc" in mooring_dict:
        tilt.update(mooring_dict["tilt_qc"])
    if "qc_flat_line" in mooring_dict:
        fl = _resolve_flat_line(fl, mooring_dict["qc_flat_line"])

    # Instrument-level overrides
    if "qc_ranges" in entry:
        gr = _deep_merge(gr, entry["qc_ranges"])
        tilt.update(_tilt_from_span(entry["qc_ranges"]))
    if "qc_spike" in entry:
        sp = _deep_merge(sp, entry["qc_spike"])
    if "tilt_qc" in entry:
        tilt.update(entry["tilt_qc"])
    if "qc_flat_line" in entry:
        fl = _resolve_flat_line(fl, entry["qc_flat_line"])

    for key in TILT_KEYS:
        gr.pop(key, None)

    return gr, sp, tilt, fl


def apply_tilt_qc(
    ds: xr.Dataset,
    tilt_cfg: dict[str, Any],
) -> tuple[xr.Dataset, int, int]:
    """Flag velocity where the geometric tilt exceeds ``QC_TILT`` (updated by *tilt_cfg*).

    Writes the thresholds as global attrs; returns ``(ds, n_suspect, n_bad)``, a no-op without pitch and roll.
    """
    tilt = physics.instrument_tilt(ds)
    if tilt is None:
        return ds, 0, 0
    tilt_cfg = {**params.QC_TILT, **tilt_cfg}
    suspect_thresh = float(tilt_cfg["suspect_threshold"])
    fail_thresh = float(tilt_cfg["fail_threshold"])
    tilt_flags = np.where(
        ~np.isfinite(tilt),
        np.int8(9),
        np.where(
            tilt >= fail_thresh,
            np.int8(4),
            np.where(tilt >= suspect_thresh, np.int8(3), np.int8(1)),
        ),
    ).astype(np.int8)

    n_suspect = int(np.sum(tilt_flags == 3))
    n_bad = int(np.sum(tilt_flags == 4))

    # Persist thresholds so the report can draw reference lines on the tilt panel.
    ds.attrs["tilt_suspect_threshold"] = suspect_thresh
    ds.attrs["tilt_fail_threshold"] = fail_thresh

    if n_suspect == 0 and n_bad == 0:
        return ds, 0, 0

    vel_vars = [v for v in _VELOCITY_VARS if v in ds.data_vars]
    for varname in vel_vars:
        qc_varname = f"{varname}_qc"
        # For ADCP, velocity is 2-D (time, N_BINS); broadcast (time,) → (time, N_BINS).
        if ds[varname].values.ndim > 1:
            flags_for_var = np.broadcast_to(
                tilt_flags[:, np.newaxis], ds[varname].shape
            ).copy()
        else:
            flags_for_var = tilt_flags.copy()
        if qc_varname in ds:
            existing = ds[qc_varname].values.astype(np.int8)
            new_flags = _merge_flags(existing, flags_for_var)
        else:
            new_flags = flags_for_var
        ds[qc_varname] = xr.Variable(
            ds[varname].dims,
            new_flags,
            attrs={"long_name": f"quality flag for {varname}"},
        )

    return ds, n_suspect, n_bad


def compute_salinity_data(
    ds: xr.Dataset,
) -> xr.Dataset:
    """Add Practical Salinity (``salinity``) from T, C and P, in place; no flags yet.

    Run before :func:`apply_qc_tests` (so salinity is range-tested) and
    :func:`merge_salinity_parent_qc`.

    Parameters
    ----------
    ds : xarray.Dataset
        Dataset with temperature, conductivity (``mS cm-1``) and pressure.

    Returns
    -------
    xarray.Dataset

    Raises
    ------
    UnitsError
        Conductivity is not ``mS cm-1``.
    """
    return _compute_salinity_data(ds)


def _compute_salinity_data(
    ds: xr.Dataset,
) -> xr.Dataset:
    """Implement :func:`compute_salinity_data`."""
    required = {"temperature", "conductivity", "pressure"}
    if not required.issubset(ds.data_vars):
        return ds
    cond_units = str(ds["conductivity"].attrs.get("units", "")).strip()
    canonical = params.VARIABLES["conductivity"]["units"]
    if cond_units != canonical:
        raise UnitsError(
            f"conductivity units are {cond_units!r}, not the canonical {canonical!r}; "
            f"run to_canonical_units before computing salinity (salinity from S/m "
            f"would be 10x too small)."
        )
    try:
        import gsw
    except ImportError:
        log.warning("gsw not installed — salinity not computed")
        return ds

    C = ds["conductivity"].values.astype(float)  # mS/cm
    t = ds["temperature"].values.astype(float)  # °C ITS-90
    p = ds["pressure"].values.astype(float)  # dbar

    SP = gsw.SP_from_C(C, t, p)
    ds["salinity"] = xr.Variable(
        "time",
        SP,
        attrs={
            "units": "1",
            "long_name": "Practical Salinity",
            "standard_name": "sea_water_practical_salinity",
            "coverage_content_type": "physicalMeasurement",
            "comment": "Derived from conductivity, temperature, pressure via gsw.SP_from_C",
        },
    )
    return ds


def merge_salinity_parent_qc(
    ds: xr.Dataset,
) -> xr.Dataset:
    """Fold the worst temperature, conductivity and pressure flag into ``salinity_qc``, after the QC tests."""
    if "salinity" not in ds.data_vars:
        return ds
    parent_flags = []
    for varname in ("temperature", "conductivity", "pressure"):
        qv = f"{varname}_qc"
        if qv not in ds.data_vars:
            continue
        f = ds[qv].values.astype(np.int8).copy()
        if varname == "pressure":
            # Interpolated pressure (flag 8) does not degrade salinity: T and C
            # are still directly measured, so salinity is valid.  Treat flag 8
            # as good (1) when propagating from pressure to salinity.
            f[f == 8] = np.int8(1)
        parent_flags.append(f)
    if not parent_flags:
        return ds

    parent_merged = _merge_flags(*parent_flags)
    if "salinity_qc" in ds:
        existing_attrs = dict(ds["salinity_qc"].attrs)
        new_flags = _merge_flags(
            ds["salinity_qc"].values.astype(np.int8), parent_merged
        )
    else:
        existing_attrs = {}
        new_flags = parent_merged

    ds["salinity_qc"] = xr.Variable(
        "time",
        new_flags,
        attrs={
            **existing_attrs,
            "long_name": "quality flag for salinity",
            "comment": "QARTOD gross-range + worst of T/C/P parent flags",
        },
    )
    return ds


#: Default flat-line windows (seconds): a value unchanged this long is suspect / bad.
#: Real sensor stops last days; slack water at a deep mooring can hold one pressure
#: count for over an hour, so the windows are hours, not samples.
FLAT_LINE_SUSPECT_SECONDS = 3 * 3600.0
FLAT_LINE_FAIL_SECONDS = 6 * 3600.0


def _flat_runs(data: np.ndarray, tolerance: float) -> list[tuple[int, int]]:
    """Return ``(start, stop)`` index pairs of runs whose consecutive values differ by less than *tolerance*.

    NaN samples belong to no run.
    """
    finite = np.isfinite(data)
    if not finite.any():
        return []
    step = np.abs(np.diff(data))
    joined = (step < tolerance) & finite[1:] & finite[:-1]
    # A run starts at each finite sample not joined to the one before it.
    starts = np.flatnonzero(finite & ~np.r_[False, joined])
    # ...and ends after each finite sample not joined to the one after it.
    stops = np.flatnonzero(finite & ~np.r_[joined, False]) + 1
    return list(zip(starts.tolist(), stops.tolist(), strict=True))


def _flat_line_flags(
    data: np.ndarray,
    time_values: np.ndarray,
    cfg: dict[str, Any],
    varname: str,
    existing: np.ndarray | None,
) -> np.ndarray | None:
    """Return flat-line flags for *data* (1, 3 or 4), or None when the test cannot run.

    A run of values whose consecutive steps are below ``tolerance`` is flagged as a whole:
    4 when it lasts ``fail_seconds`` or longer, else 3 when it lasts ``suspect_seconds``. Samples
    flagged 8 in *existing* are left out (set to NaN before the runs are found).
    """
    times = time_values.astype("datetime64[ns]")
    # NaT would become the smallest int64; as NaN its runs get no duration and no flag.
    time_seconds = np.where(np.isnat(times), np.nan, times.astype(np.int64) / 1e9)
    if np.isfinite(time_seconds).sum() < 2:
        return None
    step_seconds = float(np.nanmedian(np.diff(time_seconds)))
    if not step_seconds > 0:
        log.warning(
            "flat_line_test skipped for '%s': median time interval is %.1f s "
            "(all timestamps identical?)",
            varname,
            step_seconds,
        )
        return None
    if "suspect_n" in cfg or "fail_n" in cfg:
        suspect_seconds = int(cfg.get("suspect_n", 3)) * step_seconds
        fail_seconds = int(cfg.get("fail_n", 10)) * step_seconds
    else:
        suspect_seconds = float(cfg.get("suspect_seconds", FLAT_LINE_SUSPECT_SECONDS))
        fail_seconds = float(cfg.get("fail_seconds", FLAT_LINE_FAIL_SECONDS))
    tolerance = float(cfg.get("tolerance", 0.0))
    values = data.astype(float).copy()
    if existing is not None:
        values[np.asarray(existing) == 8] = np.nan
    flags = np.ones(len(values), dtype=np.int8)
    for start, stop in _flat_runs(values, tolerance):
        if stop - start < 2:
            continue  # one sample is not a flat line, however long the gap after it
        # First to last sample, plus one sampling step (at most the median one, so
        # a gap after the run does not lengthen it).
        last = stop - 1
        after_seconds = (
            time_seconds[stop] - time_seconds[last]
            if stop < len(time_seconds)
            else step_seconds
        )
        duration_seconds = (
            time_seconds[last] - time_seconds[start] + min(after_seconds, step_seconds)
        )
        if duration_seconds >= fail_seconds:
            flags[start:stop] = 4
        elif duration_seconds >= suspect_seconds:
            flags[start:stop] = 3
    return flags


def apply_qc_tests(  # noqa: C901
    ds: xr.Dataset,
    gross_range: dict[str, Any],
    spike: dict[str, Any],
    flat_line: dict[str, Any] | None = None,
) -> xr.Dataset:
    """Apply the QARTOD gross-range, spike and flat-line tests, writing ``<var>_qc``.

    The worst flag wins, an existing one included (e.g. interpolated pressure, 8); thresholds go on each flag variable.

    The flat-line test flags a whole run of values whose steps stay below ``tolerance`` for
    ``suspect_seconds`` / ``fail_seconds`` (counts ``suspect_n`` / ``fail_n``, when given,
    become seconds by the median step). Samples already flagged 8 (interpolated) are
    not flat-line tested: their steps are the source's, not a sensor's. By default only
    pressure is flat-line tested.

    Parameters
    ----------
    ds : xarray.Dataset
        The instrument's dataset.
    gross_range : dict
        Variable → ``fail_span`` / ``suspect_span``.
    spike : dict
        Variable → ``suspect_threshold`` / ``fail_threshold``.
    flat_line : dict, optional
        Variable → ``suspect_seconds`` / ``fail_seconds`` (or ``suspect_n`` / ``fail_n``) / ``tolerance``.

    Returns
    -------
    xarray.Dataset
    """
    from ioos_qc import qartod

    _flat = flat_line or {}
    test_vars = [
        v
        for v in ds.data_vars
        if (v in gross_range or v in spike or v in _flat) and not v.endswith("_qc")
    ]

    for varname in test_vars:
        data = ds[varname].values.copy().astype(float)
        # Start with flag 1 (good) for all non-NaN, 9 (missing) for NaN
        base_flags = np.where(np.isfinite(data), np.int8(1), np.int8(9))
        flags_list = [base_flags]

        if varname in gross_range:
            cfg = gross_range[varname]
            flags_list.append(
                _qartod_flags(
                    qartod.gross_range_test(
                        inp=data,
                        fail_span=tuple(cfg["fail_span"]),
                        suspect_span=tuple(cfg.get("suspect_span", cfg["fail_span"])),
                    )
                )
            )

        if varname in spike:
            cfg = spike[varname]
            flags_list.append(
                _qartod_flags(
                    qartod.spike_test(
                        inp=data,
                        suspect_threshold=cfg.get("suspect_threshold"),
                        fail_threshold=cfg.get("fail_threshold"),
                    )
                )
            )

        if varname in _flat and "time" in ds and data.ndim != 1:
            log.warning(
                "flat_line_test skipped for '%s': it has %d dimensions, the test needs 1",
                varname,
                data.ndim,
            )
        elif varname in _flat and "time" in ds:
            existing = (
                ds[f"{varname}_qc"].values if f"{varname}_qc" in ds.data_vars else None
            )
            flat = _flat_line_flags(
                data, ds["time"].values, _flat[varname], varname, existing
            )
            if flat is not None:
                flags_list.append(flat)

        new_flags = _merge_flags(*flags_list)

        qc_varname = f"{varname}_qc"
        if qc_varname in ds:
            existing = ds[qc_varname].values.astype(np.int8)
            new_flags = _merge_flags(existing, new_flags)

        # Store the actual thresholds applied so downstream tools (e.g. the
        # report histogram) can show exactly what was used without re-reading YAML.
        threshold_attrs: dict[str, Any] = {}
        if varname in gross_range:
            gcfg = gross_range[varname]
            if "fail_span" in gcfg:
                threshold_attrs["qc_gross_range_fail_min"] = float(gcfg["fail_span"][0])
                threshold_attrs["qc_gross_range_fail_max"] = float(gcfg["fail_span"][1])
            if "suspect_span" in gcfg:
                threshold_attrs["qc_gross_range_suspect_min"] = float(
                    gcfg["suspect_span"][0]
                )
                threshold_attrs["qc_gross_range_suspect_max"] = float(
                    gcfg["suspect_span"][1]
                )
        if varname in spike:
            scfg = spike[varname]
            if "suspect_threshold" in scfg:
                threshold_attrs["qc_spike_suspect_threshold"] = float(
                    scfg["suspect_threshold"]
                )
            if "fail_threshold" in scfg:
                threshold_attrs["qc_spike_fail_threshold"] = float(
                    scfg["fail_threshold"]
                )
        if varname in _flat:
            fl_cfg = _flat[varname]
            if "suspect_n" in fl_cfg or "fail_n" in fl_cfg:
                threshold_attrs["qc_flat_line_suspect_count"] = int(
                    fl_cfg.get("suspect_n", 3)
                )
                threshold_attrs["qc_flat_line_fail_count"] = int(
                    fl_cfg.get("fail_n", 10)
                )
            else:
                threshold_attrs["qc_flat_line_suspect_seconds"] = float(
                    fl_cfg.get("suspect_seconds", FLAT_LINE_SUSPECT_SECONDS)
                )
                threshold_attrs["qc_flat_line_fail_seconds"] = float(
                    fl_cfg.get("fail_seconds", FLAT_LINE_FAIL_SECONDS)
                )

        ds[qc_varname] = xr.Variable(
            ds[varname].dims,
            new_flags,
            attrs={
                "long_name": f"quality flag for {varname}",
                **threshold_attrs,
            },
        )

    return ds


def apply_enu_velocity_qc(
    ds: xr.Dataset,
    gr_cfg: dict[str, Any],
) -> xr.Dataset:
    """Apply gross-range QC to ENU velocity (after rotation) and pass ``up_velocity_qc`` 3/4 to east and north.

    No spike test: burst-mode Aquadopps trip it at every burst boundary.
    """
    enu_gr = {
        k: v
        for k, v in gr_cfg.items()
        if k in ("east_velocity", "north_velocity", "up_velocity")
    }
    if enu_gr:
        ds = apply_qc_tests(ds, enu_gr, {})

    if "up_velocity_qc" in ds.data_vars:
        up_flags = ds["up_velocity_qc"].values.astype(np.int8)
        for vel_var in ("east_velocity", "north_velocity"):
            qc_varname = f"{vel_var}_qc"
            if qc_varname in ds.data_vars:
                existing = ds[qc_varname].values.astype(np.int8)
                merged = _merge_flags(existing, up_flags)
                ds[qc_varname] = xr.Variable(
                    ds[vel_var].dims, merged, attrs=dict(ds[qc_varname].attrs)
                )
    return ds


def unify_velocity_qc(ds: xr.Dataset) -> xr.Dataset:
    """Write the worst of the three ENU velocity flags to all three, so any one masks alike (after tilt QC)."""
    keys = [
        v
        for v in ("east_velocity_qc", "north_velocity_qc", "up_velocity_qc")
        if v in ds.data_vars
    ]
    if not keys:
        return ds
    combined = np.ones(ds[keys[0]].shape, dtype=np.int8)
    for k in keys:
        combined = _merge_flags(combined, ds[k].values.astype(np.int8))
    for k in keys:
        ds[k] = xr.Variable(ds[k].dims, combined.copy(), attrs=dict(ds[k].attrs))
    return ds


def derive_oxygen_saturation(ds: xr.Dataset) -> xr.Dataset:
    """Add ``oxygen_saturation_pct`` (%) and ``apparent_oxygen_utilization`` (µmol kg-1).

    ``O2sol = gsw.O2sol_SP_pt(SP, pt)``; ``umol L-1`` oxygen is divided by in-situ density.

    Density for ``umol L-1`` is ``gsw.rho / 1000`` (~2.5 % off fresh water); the position for
    ``SA_from_SP`` comes from the global attributes, else 0.

    Parameters
    ----------
    ds : xarray.Dataset
        With ``dissolved_oxygen``, ``temperature``, ``salinity`` and ``pressure``.

    Returns
    -------
    xarray.Dataset
        Unchanged when an input or gsw is missing.

    Raises
    ------
    UnitsError
        Oxygen in other units.
    """
    required = {"dissolved_oxygen", "temperature", "salinity", "pressure"}
    if not required.issubset(ds.data_vars):
        return ds
    try:
        import gsw
    except ImportError:
        return ds

    O2 = ds["dissolved_oxygen"].values.astype(float)
    o2_units = str(ds["dissolved_oxygen"].attrs.get("units", "")).strip()
    t = ds["temperature"].values.astype(float)
    SP = ds["salinity"].values.astype(float)
    p = ds["pressure"].values.astype(float)
    try:
        lon = float(ds.attrs.get("longitude", 0.0))
    except (ValueError, TypeError):
        lon = 0.0
    try:
        lat = float(ds.attrs.get("latitude", 0.0))
    except (ValueError, TypeError):
        lat = 0.0

    # Mask already-flagged dissolved oxygen so bad values produce NaN saturation
    # rather than spurious negative percentages that would then back-propagate.
    if "dissolved_oxygen_qc" in ds.data_vars:
        _do_qc = ds["dissolved_oxygen_qc"].values.astype(np.int8)
        O2 = O2.copy()
        O2[np.isin(_do_qc, [4, 9])] = np.nan

    SA = gsw.SA_from_SP(SP, p, lon, lat)
    CT = gsw.CT_from_t(SA, t, p)
    pt = gsw.pt0_from_t(SA, t, p)

    O2sol = gsw.O2sol_SP_pt(SP, pt)  # µmol/kg at equilibrium

    # Bring the measured oxygen to per mass (µmol/kg) to match O2sol, by its units.
    if o2_units == "umol kg-1":
        O2_kg = O2  # already per mass
    elif o2_units == "umol L-1":
        rho_sw = gsw.rho(SA, CT, p)  # kg/m³ in-situ seawater density
        O2_kg = O2 / (rho_sw / 1000.0)  # per volume -> per mass (divide by kg/L)
    else:
        raise UnitsError(
            f"dissolved_oxygen units {o2_units!r} is neither 'umol kg-1' nor "
            f"'umol L-1'; cannot derive saturation without a known mass/volume basis."
        )

    pct_sat = 100.0 * O2_kg / O2sol
    aou = O2sol - O2_kg

    # Back-flag: pct_sat < 0 is physically impossible (negative dissolved oxygen).
    # Set saturation to NaN and flag the underlying dissolved_oxygen as bad (4).
    neg_sat = np.isfinite(pct_sat) & (pct_sat < 0.0)
    n_neg = int(np.sum(neg_sat))
    if n_neg > 0:
        pct_sat[neg_sat] = np.nan
        aou[neg_sat] = np.nan
        if "dissolved_oxygen_qc" in ds.data_vars:
            do_qc = ds["dissolved_oxygen_qc"].values.astype(np.int8).copy()
            do_qc[neg_sat] = np.int8(4)
            ds["dissolved_oxygen_qc"] = xr.Variable(
                ds["dissolved_oxygen_qc"].dims,
                do_qc,
                attrs=dict(ds["dissolved_oxygen_qc"].attrs),
            )

    return ds.assign(
        oxygen_saturation_pct=xr.Variable(
            "time",
            pct_sat.astype(np.float32),
            {
                "long_name": "Dissolved Oxygen Percent Saturation",
                "units": "%",
                "comment": (
                    "100 × O2_meas / O2sol. O2_meas converted from µmol/L to µmol/kg "
                    "using in-situ seawater density gsw.rho(SA,CT,p); "
                    "O2sol = gsw.O2sol_SP_pt(SP, pt0). "
                    f"Back-flagged {n_neg} sample(s) where pct_sat < 0 as bad (flag 4)."
                    if n_neg
                    else (
                        "100 × O2_meas / O2sol. O2_meas converted from µmol/L to µmol/kg "
                        "using in-situ seawater density gsw.rho(SA,CT,p); "
                        "O2sol = gsw.O2sol_SP_pt(SP, pt0)."
                    )
                ),
            },
        ),
        apparent_oxygen_utilization=xr.Variable(
            "time",
            aou.astype(np.float32),
            {
                "long_name": "Apparent Oxygen Utilization",
                "standard_name": "apparent_oxygen_utilization",
                "units": "umol kg-1",
                "comment": (
                    "AOU = O2sol - O2_meas (µmol/kg); positive = undersaturated "
                    "(oxygen consumed). Uses in-situ seawater density for µmol/L → µmol/kg."
                ),
            },
        ),
    )


def _worst_flag(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Element-wise worst QC flag on the OceanSITES priority ordering."""
    # rank[flag_value] gives priority; higher rank = worse flag. Weakest to strongest:
    # unknown 0 < good 1 < probably_good 2 < nominal 7 < interpolated 8
    # < potentially_correctable_bad 3 < bad 4 < missing 9. The LUT is shared with the
    # qc module's flag merge so the two merge paths cannot drift.
    _rank = params.QC_MERGE_PRIORITY_LUT
    # NaN -> 9 (missing) so levels with no data are never promoted to 0 (unknown).
    a = np.where(np.isfinite(a), a, 9.0)
    b = np.where(np.isfinite(b), b, 9.0)
    ai = np.clip(np.round(a).astype(np.int8), 0, 9)
    bi = np.clip(np.round(b).astype(np.int8), 0, 9)
    take_b = _rank[bi] > _rank[ai]
    out = ai.copy()
    out[take_b] = bi[take_b]
    return out
