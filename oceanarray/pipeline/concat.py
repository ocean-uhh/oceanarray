"""Join one site's deployment stacks end to end in time: :func:`concat` and its file verb.

Time series are stored by depth (``time, N_DEPTHS``); depth indices are renumbered when a
deployment or the depth-matching rule changes, so a depth's value is ``nominal_depth``.
"""

from __future__ import annotations

import contextlib
import logging
import math
import os
import re
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
import xarray as xr

from oceanarray import _deprecated, paths, provenance
from oceanarray import mooring as _mooring
from oceanarray.config import parameters as params
from oceanarray.exceptions import MooringError
from oceanarray.history import append_history
from oceanarray.mask_flags import (
    FLAG_SOURCES,
    STACK_ATTR,
    from_attrs,
    mask_flags_text,
    resolve_mask_flags,
    to_json,
)
from oceanarray.mooring.location import parse_coordinate
from oceanarray.originator_flags import MAPPED_SUFFIX
from oceanarray.paths import PathLike
from oceanarray.pipeline import _attribution as attribution
from oceanarray.pipeline import _stage, sensors
from oceanarray.pipeline.dataset import time_axis
from oceanarray.provenance import sha256
from oceanarray.writers import write

log = logging.getLogger(__name__)

#: Per-level coordinates every stack carries (``N_LEVELS``).
_LEVEL_COORDS = ("serial", "hab", "instrument_type", "source_stage")
#: Flag written outside a deployment's own steps (OceanSITES "missing value").
_QC_MISSING = params.QC_MISSING


def _stack_settings(ds: xr.Dataset) -> dict:
    """Return the ``stack:`` block a stack was built with (from ``deployment_settings``)."""
    text = ds.attrs.get("deployment_settings", "")
    settings = _mooring.settings_from_yaml(text)
    if text and not settings:
        log.warning(
            "%s: its deployment_settings do not parse; "
            "the default depth-matching rule is used for it.",
            ds.attrs.get("mooring_name", "a stack"),
        )
    block = settings.get("stack")
    return block if isinstance(block, Mapping) else {}


def _depth_rule(
    stacks: Sequence[xr.Dataset], names: Sequence[str]
) -> tuple[str, float]:
    """Return the one depth reference and tolerance every deployment agrees on."""
    rules = []
    for ds in stacks:
        block = _stack_settings(ds)
        rules.append(
            (
                str(block.get("depth_match", params.CONCAT_DEPTH_MATCH)),
                float(block.get("depth_tolerance_m", params.CONCAT_DEPTH_TOLERANCE_M)),
            )
        )
    if len(set(rules)) > 1:
        listed = ", ".join(
            f"{n}: {r} ±{t:g} m" for n, (r, t) in zip(names, rules, strict=True)
        )
        raise MooringError(
            f"The deployments set different depth-matching rules ({listed}); set the same "
            "stack: depth_match and depth_tolerance_m in each mooring YAML."
        )
    reference, tolerance = rules[0]
    if reference not in ("depth", "hab"):
        raise MooringError(
            f"stack: depth_match must be 'depth' or 'hab', not {reference!r}."
        )
    return reference, tolerance


def _check_time_steps(stacks: Sequence[xr.Dataset], names: Sequence[str]) -> int:
    """Return the shared ``dt_seconds``; raise MooringError for differing steps or an axis off whole steps."""
    steps = {n: ds.attrs.get("dt_seconds") for n, ds in zip(names, stacks, strict=True)}
    if any(v is None for v in steps.values()) or len(set(steps.values())) > 1:
        listed = ", ".join(f"{n}: {v}" for n, v in steps.items())
        raise MooringError(
            f"The deployments' stacks have different time steps ({listed}); restack "
            "them with the same stack: dt_seconds."
        )
    dt = int(next(iter(steps.values())))
    step_ns = np.int64(dt) * 1_000_000_000
    for name, ds in zip(names, stacks, strict=True):
        times = ds["time"].values.astype("datetime64[ns]").astype(np.int64)
        if np.any(times % step_ns):
            raise MooringError(
                f"{name}: its stack's time axis is not on whole multiples of {dt} s "
                "(stacked by an older oceanarray); restack it before concatenating."
            )
        if np.any(np.diff(times) != step_ns):
            raise MooringError(
                f"{name}: its stack's time axis skips steps; concat places each "
                "stack as one run of whole steps, so restack it."
            )
    return dt


def _check_people_cleaned(stacks: Sequence[xr.Dataset], names: Sequence[str]) -> None:
    """Raise MooringError for a stack whose stage files' people were not cleaned at stage 1."""
    stale = [
        n
        for n, ds in zip(names, stacks, strict=True)
        if ds.attrs.get("people_not_cleaned")
        or not provenance.requires_version(ds.attrs, attribution.CLEANED_SINCE)
    ]
    if stale:
        raise MooringError(
            f"{', '.join(stale)}: built from stage files whose people were not "
            "cleaned at stage 1; rerun from stage 1, then stack, before "
            "concatenating."
        )


def _waterdepth(ds: xr.Dataset) -> float:
    """Return a stack's water depth (m), NaN when absent or not a number (``"UNK"``)."""
    try:
        return float(ds.attrs.get("waterdepth", "nan"))
    except (TypeError, ValueError):
        return float("nan")


def _level_depth(ds: xr.Dataset) -> np.ndarray:
    """Return each level's nominal depth (water depth − hab), NaN without a water depth."""
    return _waterdepth(ds) - ds["hab"].values.astype(float)


def _family(instrument_type: str, serial: str = "") -> str:
    """Return a level's depth family; an unlisted type is its own, and an ADCP head (``_hd``) is ``adcp_head``."""
    itype = str(instrument_type).lower()
    family = params.INSTRUMENT_FAMILIES.get(itype, itype)
    if family == "adcp" and str(serial).endswith("_hd"):
        return "adcp_head"
    return family


def _tolerances(levels: list[dict], tolerance: float) -> np.ndarray:
    """Return each level's depth tolerance (m): half the bin spacing for ADCP bins, else *tolerance*."""
    out = np.full(len(levels), float(tolerance))
    groups: dict[tuple[int, str], list[int]] = {}
    for i, lev in enumerate(levels):
        if _family(lev["instrument_type"], lev["serial"]) == "adcp":
            groups.setdefault(
                (lev["deployment"], paths.adcp_parent_serial(lev["serial"])), []
            ).append(i)
    for members in groups.values():
        bins = sorted(levels[i]["hab"] for i in members)
        steps = np.abs(np.diff(bins))
        steps = steps[np.isfinite(steps) & (steps > 0)]
        if steps.size:
            out[members] = float(np.median(steps)) / 2
    return out


# Deployments in time order; a level joins the nearest depth of its family whose center is
# within the tolerance and holds no level of its deployment yet, else opens a new depth.
def _assign_depths(
    levels: list[dict], reference: str, tolerance: float
) -> tuple[np.ndarray, list[dict]]:
    """Give every level a depth index and return ``(index, depth table)``."""
    depth_groups: list[dict] = []
    tolerances = _tolerances(levels, tolerance)
    out = np.full(len(levels), -1, dtype=np.int32)
    for i, lev in enumerate(levels):
        family = _family(lev["instrument_type"], lev["serial"])
        value = float(lev[reference])
        tol = float(tolerances[i])
        best, best_dist = None, None
        if np.isfinite(value):
            for k, depth_group in enumerate(depth_groups):
                if (
                    depth_group["family"] != family
                    or lev["deployment"] in depth_group["deployments"]
                ):
                    continue
                dist = abs(depth_group["center"] - value)
                if dist <= max(tol, depth_group["tolerance"]) and (
                    best_dist is None or dist < best_dist
                ):
                    best, best_dist = k, dist
        if best is None:
            depth_groups.append(
                {
                    "family": family,
                    "center": value,
                    "tolerance": tol,
                    "values": [value],
                    "deployments": {lev["deployment"]},
                }
            )
            best = len(depth_groups) - 1
        else:
            depth_group = depth_groups[best]
            depth_group["deployments"].add(lev["deployment"])
            depth_group["values"].append(value)
            depth_group["tolerance"] = max(depth_group["tolerance"], tol)
            # The center follows its members, so an instrument re-hung a little
            # deeper each deployment stays in one depth.
            depth_group["center"] = float(np.mean(depth_group["values"]))
        out[i] = best
    for depth_group in depth_groups:
        far = [
            v
            for v in depth_group["values"]
            if np.isfinite(v)
            and abs(v - depth_group["center"]) > depth_group["tolerance"]
        ]
        if far:
            log.warning(
                "a %s depth (center %.0f m) has levels more than %g m from its "
                "center: %s m; check the grouping in the report's instrument table.",
                depth_group["family"],
                depth_group["center"],
                depth_group["tolerance"],
                ", ".join(f"{v:.0f}" for v in far),
            )
    return out, depth_groups


def _time_text(value: object) -> str:
    """Return a stack's deployment or recovery time as ISO 8601, or as given when blank."""
    try:
        return _stage.iso_time(value)
    except (TypeError, ValueError):
        return "" if value is None else str(value)


def _deployment_code(ds: xr.Dataset) -> str:
    """Return a stack's deployment code, ``YYYYMM`` of its deployment time ("" if unknown)."""
    try:
        return pd.Timestamp(str(ds.attrs["deployment_time"])).strftime("%Y%m")
    except (KeyError, ValueError):
        return ""


def _per_level(ds: xr.Dataset, name: str) -> np.ndarray | None:
    """Return a per-level (``N_LEVELS``) or scalar variable broadcast to the levels."""
    if name not in ds.variables or "time" in ds[name].dims:
        return None
    values = ds[name].values
    n = ds.sizes["N_LEVELS"]
    return np.full(n, values.item(), dtype=values.dtype) if values.ndim == 0 else values


def _join_level_values(parts: list[np.ndarray | None], sizes: list[int]) -> np.ndarray:
    """Join one per-level variable across deployments; fill a missing one."""
    present = [p for p in parts if p is not None]
    numeric = all(p.dtype.kind in "fiub" for p in present)
    if numeric:
        filled = [
            p.astype(np.float64) if p is not None else np.full(n, np.nan)
            for p, n in zip(parts, sizes, strict=True)
        ]
    else:
        filled = [
            p.astype(str).astype(object)
            if p is not None
            else np.full(n, "", dtype=object)
            for p, n in zip(parts, sizes, strict=True)
        ]
    return np.concatenate(filled)


class _Placement(NamedTuple):
    """Where each level sits, and the overlap block's rows, depths and levels."""

    level_index: np.ndarray
    overlap_rows: np.ndarray
    overlap_depths: np.ndarray
    overlap_levels: np.ndarray


def _place(
    starts: Sequence[int],
    lengths: Sequence[int],
    level_depth_index: np.ndarray,
    level_deployment: np.ndarray,
    n_time: int,
    n_depths: int,
    overlap: str,
) -> _Placement:
    """Return which level fills each step of each depth, and the overlap block's rows, depths and levels."""
    level_index = np.full((n_time, n_depths), -1, dtype=np.int32)
    ov_rows, ov_depths, ov_levels = [], [], []
    for lvl in range(level_depth_index.size):
        k = int(level_deployment[lvl])
        s = int(level_depth_index[lvl])
        rows = np.arange(starts[k], starts[k] + lengths[k])
        current = level_index[rows, s]
        taken = current >= 0
        if overlap == "newer":
            # Placed in time order, so this level is the newer one: it takes the
            # step and the level it displaces goes to the overlap block.
            ov_rows.append(rows[taken])
            ov_depths.append(np.full(taken.sum(), s))
            ov_levels.append(current[taken])
            level_index[rows, s] = lvl
        else:
            ov_rows.append(rows[taken])
            ov_depths.append(np.full(taken.sum(), s))
            ov_levels.append(np.full(taken.sum(), lvl))
            level_index[rows[~taken], s] = lvl
    rows = np.concatenate(ov_rows) if ov_rows else np.array([], dtype=np.int64)
    overlap_depth_index = (
        np.concatenate(ov_depths) if ov_depths else np.array([], dtype=np.int64)
    )
    levels = np.concatenate(ov_levels) if ov_levels else np.array([], dtype=np.int64)
    order = np.lexsort((overlap_depth_index, rows))
    return _Placement(
        level_index=level_index,
        overlap_rows=rows[order],
        overlap_depths=overlap_depth_index[order],
        overlap_levels=levels[order],
    )


def _same_value(a: object, b: object) -> bool:
    """Return whether two attribute values agree, as numbers (NaN equal to NaN) or as text."""
    try:
        x, y = float(a), float(b)  # type: ignore[arg-type]
        return x == y or (math.isnan(x) and math.isnan(y))
    except (TypeError, ValueError):
        return str(a).strip() == str(b).strip()


#: The DEPLOYMENT record variable of each field in ``mooring.SOURCE_FIELDS``
#: whose name differs from the field's: its source is ``<record variable>_source``.
_SOURCE_RECORD: dict[str, str] = {
    "waterdepth": "deployment_waterdepth",
    "latitude": "deployment_latitude",
    "longitude": "deployment_longitude",
}

#: Global attributes concat writes itself (or as its own DEPLOYMENT variables);
#: any other stack attribute is kept once when every deployment agrees, else it
#: becomes a ``deployment_<name>`` variable.
_OWN_ATTRS = frozenset(
    {
        "mooring_name",
        "site_name",
        "waterdepth",
        "latitude",
        "longitude",
        "deployment_time",
        "recovery_time",
        "dt_seconds",
        "deployment_settings",
        "history",
        "Conventions",
        *(f"{field}_source" for field in _mooring.SOURCE_FIELDS),
        "featureType",
        "data_mode",
        "oceanarray_version",
        "oceanarray_commit",  # development builds before 0.6.1; never carried over
        *(f"source_{f}" for f in attribution.CITATION_FIELDS),
        "source_note",
        "citation",
        "license",
        "references",
        "people_not_cleaned",
        STACK_ATTR,
        *attribution.PI_ATTRS.values(),
        *attribution.CONTRIBUTOR_ATTRS.values(),
    }
)


def concat(
    stacks: Sequence[xr.Dataset],
    *,
    name: str,
    overlap: str = "newer",
    sources: Sequence[tuple[str, str]] | None = None,
    mooring_dicts: Sequence[Mapping] | None = None,
    mask_flags: Iterable[int] | Mapping[str, Iterable[int]] | None = None,
    descriptions: Sequence[Mapping] | None = None,
) -> xr.Dataset:
    """Join one site's deployment stacks end to end on one time axis, by depth.

    Each level gets a depth (same family, within the tolerance, one level per deployment),
    stored on ``(time, N_DEPTHS)`` with ``level_index`` naming the level behind each value;
    nothing is interpolated or filled across a turnaround. Where two deployments overlap, the
    overlap rule picks the value and the other goes to the overlap block (``N_OVERLAP``).
    Depth indices renumber when a deployment or the matching rule changes: use
    ``nominal_depth`` (or ``depth_match_value``).

    Parameters
    ----------
    stacks : sequence of xarray.Dataset
        Two or more deployment stacks, in any order; each variable is read once, so peak
        memory is about the result plus one variable of one stack.
    name : str
        The site's name, for the file stem and ``site_name``.
    overlap : {"newer", "older"}, optional
        Which deployment fills a step where two are in the water.
    sources : sequence of (str, str), optional
        ``(file path, sha256)`` of each stack, in the order of *stacks*.
    mooring_dicts : sequence of Mapping, optional
        Each deployment's mooring YAML, for the ``DEPLOYMENT`` record.
    mask_flags : iterable of int, or Mapping, optional
        The Stack cat's rule; by default the deployments' rule, which must then match; each
        deployment's own is kept in ``deployment_stack_mask_flags``.
    descriptions : sequence of Mapping, optional
        Deprecated name of *mooring_dicts*; removed in 0.8.0.

    Returns
    -------
    xarray.Dataset
        Time series on ``(time, N_DEPTHS)``, the level, depth and deployment tables, and the overlap block.

    Raises
    ------
    MooringError
        Fewer than two stacks, differing steps or depth rules, or differing masks with none given.
    """
    mooring_dicts = _deprecated.resolve_keyword(
        "oceanarray.pipeline.concat.concat(descriptions=)", mooring_dicts, descriptions
    )
    if len(stacks) < 2:
        raise MooringError("concat needs at least two deployment stacks.")
    if overlap not in ("newer", "older"):
        raise MooringError(f"overlap must be 'newer' or 'older', not {overlap!r}.")
    stacks, sources, mooring_dicts = _sort_by_start(stacks, sources, mooring_dicts)
    deployment_names = [
        str(ds.attrs.get("mooring_name", f"deployment {ii}"))
        for ii, ds in enumerate(stacks)
    ]
    dt = _check_time_steps(stacks, deployment_names)
    depth_reference, tolerance = _depth_rule(stacks, deployment_names)
    deployment_mask_flags, site_mask_flags = _resolve_site_mask_flags(
        stacks, deployment_names, mask_flags, name
    )
    time, starts, lengths = _site_time_axis(stacks, dt)
    levels = _build_level_table(stacks, deployment_names, depth_reference, tolerance)
    placed = _place(
        starts,
        lengths,
        levels["depth_index"],
        levels["deployment"],
        time.size,
        len(levels["depth_groups"]),
        overlap,
    )
    data_vars, overlap_series = _join_time_series(stacks, levels, placed, starts)
    _join_level_variables(data_vars, stacks, levels["sizes"])
    _join_sensor_records(data_vars, stacks, deployment_names, levels["sizes"])
    _add_level_table(data_vars, levels, depth_reference)
    _add_overlap_block(data_vars, time, placed, overlap_series)
    data_vars["deployment_index"] = xr.Variable(
        ("time",),
        _deployment_index(starts, lengths, time.size, overlap),
        {
            "long_name": "deployment whose levels count at this step (-1: none in the water)",
            "comment": (
                f"where two deployments overlap, the {overlap} one counts; a depth "
                "that deployment has no level in keeps the other's (see level_index)"
            ),
        },
    )
    shared = _add_deployment_record(
        data_vars,
        stacks,
        deployment_names,
        deployment_mask_flags,
        mooring_dicts,
        sources,
    )
    # Deployments may come from different packages (DOIs differ by year); only a
    # second license draws a warning, since a user must follow each.
    joined_sources = attribution.join_sources(
        [ds.attrs for ds in stacks],
        what=f"{name}: the deployments",
        warn=("source_license",),
    )
    out = xr.Dataset(data_vars, coords=_level_coords(stacks, levels, time))
    out.attrs.update(shared)
    out.attrs.pop("stack_mask_flag_sources", None)
    out.attrs.update(
        attribution.to_attrs(
            attribution.merge_people(attribution.read_own(ds.attrs) for ds in stacks)
        )
    )
    out.attrs.update(joined_sources)
    out.attrs.update(
        {
            "site_name": name,
            "mooring_name": name,
            "deployments": " ".join(deployment_names),
            "n_deployments": len(stacks),
            "dt_seconds": dt,
            "depth_match": depth_reference,
            "depth_tolerance_m": tolerance,
            "overlap_rule": overlap,
            STACK_ATTR: site_mask_flags,
            "stack_mask_flag_sources": FLAG_SOURCES,
            **_site_position(data_vars),
            "deployment_time": _time_text(stacks[0].attrs.get("deployment_time")),
            "recovery_time": _time_text(stacks[-1].attrs.get("recovery_time")),
            "featureType": "timeSeries",
            "Conventions": "CF-1.13",
            "data_mode": "P",
            "history": "",
        }
    )
    _add_site_history(out, deployment_names, dt, len(levels["depth_groups"]), overlap)
    product_sources = attribution.deployment_sources(
        {},
        {
            key: value.values
            for key, value in data_vars.items()
            if key.startswith("deployment_source_")
        },
    )
    return attribution.apply_product_citation(
        out, f"{name} site stack", product_sources
    )


def _sort_by_start(
    stacks: Sequence[xr.Dataset],
    sources: Sequence[tuple[str, str]] | None,
    mooring_dicts: Sequence[Mapping] | None,
) -> tuple[list[xr.Dataset], list | None, list | None]:
    """Return the stacks, sources and mooring dicts in order of each stack's first time."""
    order = np.argsort([ds["time"].values[0] for ds in stacks], kind="stable")
    return (
        [stacks[ii] for ii in order],
        [sources[ii] for ii in order] if sources is not None else None,
        [mooring_dicts[ii] for ii in order] if mooring_dicts is not None else None,
    )


def _resolve_site_mask_flags(
    stacks: Sequence[xr.Dataset],
    deployment_names: Sequence[str],
    mask_flags: Iterable[int] | Mapping[str, Iterable[int]] | None,
    name: str,
) -> tuple[list[str], str]:
    """Return each deployment's mask flags and the site's, as JSON; raise MooringError when they cannot agree."""
    deployment_mask_flags = [to_json(from_attrs(ds.attrs)) for ds in stacks]
    if mask_flags is not None:
        try:
            return deployment_mask_flags, to_json(resolve_mask_flags(mask_flags))
        except ValueError as exc:
            raise MooringError(f"{name}: {exc}") from exc
    if len(set(deployment_mask_flags)) > 1:
        raise MooringError(
            f"{name}: the deployments hide different flags ("
            + "; ".join(
                f"{deployment} {flags}"
                for deployment, flags in zip(
                    deployment_names, deployment_mask_flags, strict=True
                )
            )
            + "); give mask_flags (CLI --mask-flags) for the site."
        )
    return deployment_mask_flags, deployment_mask_flags[0]


def _site_time_axis(
    stacks: Sequence[xr.Dataset], dt: int
) -> tuple[np.ndarray, list[int], list[int]]:
    """Return the site's time axis, and each stack's first row and length on it."""
    # The joined axis is the stack axis of the whole site window: every stack sits
    # on whole steps of the same dt, so each one's steps are a run of it.
    first_times = [ds["time"].values[0].astype("datetime64[ns]") for ds in stacks]
    last_times = [ds["time"].values[-1].astype("datetime64[ns]") for ds in stacks]
    time = time_axis(first_times[0], max(last_times), dt)
    step = np.timedelta64(dt, "s").astype("timedelta64[ns]")
    starts = [int((first - time[0]) // step) for first in first_times]
    return time, starts, [ds.sizes["time"] for ds in stacks]


def _build_level_table(
    stacks: Sequence[xr.Dataset],
    deployment_names: Sequence[str],
    depth_reference: str,
    tolerance: float,
) -> dict:
    """Return every level's deployment, serial, type, hab, depth, id and depth index, and the depths deep-first."""
    sizes = [ds.sizes["N_LEVELS"] for ds in stacks]
    deployment = np.repeat(np.arange(len(stacks), dtype=np.int16), sizes)
    serial = np.concatenate([ds["serial"].values.astype(str) for ds in stacks])
    instrument_type = np.concatenate(
        [ds["instrument_type"].values.astype(str) for ds in stacks]
    )
    hab = np.concatenate([ds["hab"].values.astype(float) for ds in stacks])
    depth = np.concatenate([_level_depth(ds) for ds in stacks])
    level_id = np.array(
        [
            f"{deployment_names[kk]}/{level_serial}"
            for kk, level_serial in zip(deployment, serial, strict=True)
        ],
        dtype=object,
    )
    if len(set(level_id)) != level_id.size:
        raise MooringError(
            "Two levels share a deployment and serial; the deployments need distinct "
            "names (mooring_name) and serials."
        )
    level_dicts = [
        {
            "deployment": int(kk),
            "serial": level_serial,
            "instrument_type": level_type,
            "depth": float(level_depth),
            "hab": float(level_hab),
        }
        for kk, level_serial, level_type, level_depth, level_hab in zip(
            deployment, serial, instrument_type, depth, hab, strict=True
        )
    ]
    depth_index, depths = _assign_depths(level_dicts, depth_reference, tolerance)
    # Number the depths deep-first (largest depth, or smallest hab, first); a depth
    # with no known reference value goes last.
    depth_order = sorted(
        range(len(depths)),
        key=lambda kk: (
            not np.isfinite(depths[kk]["center"]),
            -depths[kk]["center"]
            if depth_reference == "depth"
            else depths[kk]["center"],
        ),
    )
    renumber = {old: new for new, old in enumerate(depth_order)}
    return {
        "sizes": sizes,
        "deployment": deployment,
        "serial": serial,
        "instrument_type": instrument_type,
        "hab": hab,
        "depth": depth,
        "level_id": level_id,
        "depth_index": np.array(
            [renumber[int(index)] for index in depth_index], dtype=np.int32
        ),
        "depth_groups": [depths[kk] for kk in depth_order],
    }


def _join_time_series(
    stacks: Sequence[xr.Dataset],
    levels: Mapping,
    placed: _Placement,
    starts: Sequence[int],
) -> tuple[dict[str, xr.Variable], dict[str, xr.Variable]]:
    """Return each time series on ``(time, N_DEPTHS)`` with ``level_index``, and its overlap values."""
    level_index = placed.level_index
    overlap_rows = placed.overlap_rows
    overlap_levels = placed.overlap_levels
    var_names: list[str] = []
    for ds in stacks:
        var_names += [
            var_name
            for var_name in ds.data_vars
            if ds[var_name].dims == ("time", "N_LEVELS") and var_name not in var_names
        ]
    first_of = {
        var_name: next(ds[var_name] for ds in stacks if var_name in ds.data_vars)
        for var_name in var_names
    }
    # Only a flag gets the "missing" flag where its depth is empty; any other
    # variable becomes float so its gaps can be NaN.
    flags = {
        var_name
        for var_name, da in first_of.items()
        if da.dtype.kind in "iu" and var_name.endswith(("_qc", "_flag", MAPPED_SUFFIX))
    }
    fill = {
        var_name: (_QC_MISSING, first_of[var_name].dtype)
        if var_name in flags
        else (np.nan, np.float32)
        for var_name in var_names
    }
    series = {
        var_name: np.full(level_index.shape, *fill[var_name]) for var_name in var_names
    }
    overlap_series = {
        var_name: np.full(overlap_rows.size, *fill[var_name]) for var_name in var_names
    }
    level_offset = np.cumsum([0, *levels["sizes"]])
    for kk, ds in enumerate(stacks):
        rows = slice(starts[kk], starts[kk] + ds.sizes["time"])
        for var_name in var_names:
            values = _deployment_values(ds, var_name, flags, first_of[var_name].dtype)
            if values is None:
                continue
            for jj in range(levels["sizes"][kk]):
                level = level_offset[kk] + jj
                depth_index = levels["depth_index"][level]
                mine = np.flatnonzero(level_index[rows, depth_index] == level)
                series[var_name][starts[kk] + mine, depth_index] = values[mine, jj]
                spill = np.flatnonzero(overlap_levels == level)
                if spill.size:
                    overlap_series[var_name][spill] = values[
                        overlap_rows[spill] - starts[kk], jj
                    ]
            del values
    data_vars = {
        var_name: xr.Variable(
            ("time", "N_DEPTHS"), series[var_name], attrs=dict(first_of[var_name].attrs)
        )
        for var_name in var_names
    }
    data_vars["level_index"] = xr.Variable(
        ("time", "N_DEPTHS"),
        level_index.astype(np.int16),
        {
            "long_name": "index into N_LEVELS of the level behind each value (-1: none)",
        },
    )
    return data_vars, {
        var_name: xr.Variable(
            ("N_OVERLAP",),
            overlap_series[var_name],
            attrs=dict(first_of[var_name].attrs),
        )
        for var_name in var_names
    }


def _deployment_values(
    ds: xr.Dataset, var_name: str, flags: set[str], dtype: np.dtype
) -> np.ndarray | None:
    """Return one deployment's ``(time, N_LEVELS)`` values of a variable, a filled-in flag, or None."""
    if var_name in ds.data_vars:
        return ds[var_name].transpose("time", "N_LEVELS").values
    parents = (
        ["east_velocity", "north_velocity", "up_velocity"]
        if var_name == "velocity_flag"
        else [var_name.removesuffix(MAPPED_SUFFIX).removesuffix("_qc")]
    )
    parents = [parent for parent in parents if parent in ds.data_vars]
    if var_name not in flags or not parents:
        return None
    # A deployment without this flag variable: 0 (not QC'd) where it has a value
    # (any velocity component, for velocity_flag), 9 where it has none.
    has_value = np.zeros((ds.sizes["time"], ds.sizes["N_LEVELS"]), dtype=bool)
    for parent in parents:
        has_value |= np.isfinite(ds[parent].transpose("time", "N_LEVELS").values)
    return np.where(has_value, params.QC_NOT_EVALUATED, _QC_MISSING).astype(dtype)


def _join_level_variables(
    data_vars: dict, stacks: Sequence[xr.Dataset], sizes: Sequence[int]
) -> None:
    """Add every per-level (``N_LEVELS``) or scalar stack variable, joined across deployments."""
    level_var_names = sorted(
        {
            var_name
            for ds in stacks
            for var_name in ds.variables
            if var_name not in _LEVEL_COORDS
            and not sensors._is_record(var_name)
            and "time" not in ds[var_name].dims
            and ds[var_name].dims in ((), ("N_LEVELS",))
        }
    )
    for var_name in level_var_names:
        first = next(ds[var_name] for ds in stacks if var_name in ds.variables)
        joined = _join_level_values([_per_level(ds, var_name) for ds in stacks], sizes)
        if var_name.endswith(("_flag_translation", "_flag_translation_counts")):
            # A deployment whose instruments had no originator flags.
            empty = "none" if var_name.endswith("_translation") else "{}"
            joined = np.where(joined == "", empty, joined)
        data_vars[var_name] = xr.Variable(
            ("N_LEVELS",), joined, attrs=dict(first.attrs)
        )


def _join_sensor_records(
    data_vars: dict,
    stacks: Sequence[xr.Dataset],
    deployment_names: Sequence[str],
    sizes: Sequence[int],
) -> None:
    """Add each deployment's sensor records, named with its deployment code, and relink the levels."""
    # Named per deployment so an instrument recalibrated between deployments keeps
    # a record per deployment.
    codes = [_deployment_code(ds) for ds in stacks]
    if "" in codes or len(set(codes)) < len(codes):
        # Two deployments in one month, or one without a deployment time: the
        # deployment names keep the records apart.
        codes = [re.sub(r"\W+", "_", deployment) for deployment in deployment_names]
    renamed: list[dict[str, str]] = []
    for ds, code in zip(stacks, codes, strict=True):
        new_names = {}
        for record, attrs in sensors.records(ds).items():
            new_names[record] = f"{record}_{code}" if code else record
            data_vars[new_names[record]] = xr.Variable((), np.int8(0), attrs=attrs)
        renamed.append(new_names)
    if "sensor" not in data_vars:
        return
    offsets = np.cumsum([0, *sizes])
    links = np.array(data_vars["sensor"].values, dtype=object)
    for kk, new_names in enumerate(renamed):
        for jj in range(offsets[kk], offsets[kk + 1]):
            links[jj] = new_names.get(str(links[jj]), str(links[jj]))
    data_vars["sensor"] = xr.Variable(
        ("N_LEVELS",), links, attrs=dict(data_vars["sensor"].attrs)
    )


def _add_level_table(data_vars: dict, levels: Mapping, depth_reference: str) -> None:
    """Add the per-level deployment, id, depth and depth index, and the depth table (``N_DEPTHS``)."""
    depth, depth_index, depths = (
        levels["depth"],
        levels["depth_index"],
        levels["depth_groups"],
    )
    data_vars["deployment"] = xr.Variable(
        ("N_LEVELS",),
        levels["deployment"],
        {"long_name": "index into DEPLOYMENT of this level"},
    )
    data_vars["level_id"] = xr.Variable(
        ("N_LEVELS",),
        levels["level_id"],
        {
            "long_name": "deployment/serial: unique per level (serials repeat across deployments)"
        },
    )
    data_vars["depth"] = xr.Variable(
        ("N_LEVELS",),
        depth.astype(np.float32),
        {"long_name": "nominal depth (water depth − hab) of the level", "units": "m"},
    )
    data_vars["depth_index"] = xr.Variable(
        ("N_LEVELS",),
        depth_index,
        {
            "long_name": "index into N_DEPTHS of the level: its depth, shared across deployments",
            "comment": (
                f"same instrument family, {depth_reference} within the depth tolerance; depth "
                "numbers change when a deployment is added or the depth-matching rule changes, "
                "so a depth's value is nominal_depth, never its number"
            ),
        },
    )
    nominal_depth = np.array(
        [
            float(np.nanmean(depth[depth_index == kk]))
            if np.isfinite(depth[depth_index == kk]).any()
            else np.nan
            for kk in range(len(depths))
        ]
    )
    data_vars["depth_family"] = xr.Variable(
        ("N_DEPTHS",), np.array([group["family"] for group in depths], dtype=object)
    )
    data_vars["depth_match_value"] = xr.Variable(
        ("N_DEPTHS",),
        np.array([group["center"] for group in depths], dtype=np.float32),
        {
            "long_name": f"mean {depth_reference} of the levels at this depth",
            "units": "m",
        },
    )
    data_vars["nominal_depth"] = xr.Variable(
        ("N_DEPTHS",),
        nominal_depth.astype(np.float32),
        {"long_name": "mean nominal depth of the levels at this depth", "units": "m"},
    )
    data_vars["depth_tolerance"] = xr.Variable(
        ("N_DEPTHS",),
        np.array([group["tolerance"] for group in depths], dtype=np.float32),
        {
            "long_name": f"largest {depth_reference} distance from the depth's center that joined it",
            "comment": "half the bin size for ADCP depths",
            "units": "m",
        },
    )


def _add_overlap_block(
    data_vars: dict,
    time: np.ndarray,
    placed: _Placement,
    overlap_series: Mapping[str, xr.Variable],
) -> None:
    """Add the overlap block (``N_OVERLAP``): the values a deployment overlap left out of the series."""
    overlap_rows = placed.overlap_rows
    overlap_depths = placed.overlap_depths
    overlap_levels = placed.overlap_levels
    data_vars["overlap_time"] = xr.Variable(
        ("N_OVERLAP",),
        time[overlap_rows],
        {"long_name": "step of the overlapping value"},
    )
    data_vars["overlap_depth_index"] = xr.Variable(
        ("N_OVERLAP",),
        overlap_depths.astype(np.int32),
        {"long_name": "depth index of the value"},
    )
    data_vars["overlap_level_index"] = xr.Variable(
        ("N_OVERLAP",),
        overlap_levels.astype(np.int32),
        {"long_name": "index into N_LEVELS of the level the value is from"},
    )
    for var_name, variable in overlap_series.items():
        data_vars[f"overlap_{var_name}"] = variable


def _deployment_index(
    starts: Sequence[int], lengths: Sequence[int], n_times: int, overlap: str
) -> np.ndarray:
    """Return the deployment that counts at each step: -1 in gaps, the overlap rule where two are in the water."""
    index = np.full(n_times, -1, dtype=np.int16)
    order = range(len(starts)) if overlap == "newer" else reversed(range(len(starts)))
    for kk in order:
        index[starts[kk] : starts[kk] + lengths[kk]] = kk
    return index


def _deployment_variable(
    values: list, attrs: dict | None = None, dtype: type = object
) -> xr.Variable:
    """Return one value per deployment as a ``DEPLOYMENT`` variable."""
    return xr.Variable(("DEPLOYMENT",), np.array(values, dtype=dtype), attrs or {})


def _add_deployment_record(
    data_vars: dict,
    stacks: Sequence[xr.Dataset],
    deployment_names: Sequence[str],
    deployment_mask_flags: Sequence[str],
    mooring_dicts: Sequence[Mapping] | None,
    sources: Sequence[tuple[str, str]] | None,
) -> dict[str, object]:
    """Add the DEPLOYMENT record; return the stack attributes every deployment shares."""
    latitudes = [parse_coordinate(ds.attrs.get("latitude")) for ds in stacks]
    longitudes = [parse_coordinate(ds.attrs.get("longitude")) for ds in stacks]
    data_vars.update(
        {
            "deployment_name": _deployment_variable(deployment_names),
            "deployment_stack_mask_flags": _deployment_variable(deployment_mask_flags),
            "deployment_time": _deployment_variable(
                [_time_text(ds.attrs.get("deployment_time")) for ds in stacks]
            ),
            "recovery_time": _deployment_variable(
                [_time_text(ds.attrs.get("recovery_time")) for ds in stacks]
            ),
            "deployment_latitude": _deployment_variable(
                [np.nan if value is None else value for value in latitudes],
                {"units": "degrees_north"},
                np.float64,
            ),
            "deployment_longitude": _deployment_variable(
                [np.nan if value is None else value for value in longitudes],
                {"units": "degrees_east"},
                np.float64,
            ),
            "deployment_waterdepth": _deployment_variable(
                [_waterdepth(ds) for ds in stacks],
                {"units": "m"},
                np.float64,
            ),
            "deployment_settings": _deployment_variable(
                [str(ds.attrs.get("deployment_settings", "")) for ds in stacks],
                {"comment": "the settings that built each stack, as YAML"},
            ),
            "deployment_history": _deployment_variable(
                [str(ds.attrs.get("history", "")) for ds in stacks]
            ),
        }
    )
    # Each deployment's people, as its stack names them.
    people = [attribution.to_attrs(attribution.read_own(ds.attrs)) for ds in stacks]
    for attr in (
        *attribution.PI_ATTRS.values(),
        *attribution.CONTRIBUTOR_ATTRS.values(),
    ):
        listed = [own.get(attr, "") for own in people]
        if any(listed):
            data_vars[f"deployment_{attr}"] = _deployment_variable(listed)
    # Where each deployment's mooring-level value came from, beside its record
    # variable (empty for a deployment that does not say).
    for field in _mooring.SOURCE_FIELDS:
        key = f"{field}_source"
        if any(ds.attrs.get(key) for ds in stacks):
            record = _SOURCE_RECORD.get(field, field)
            data_vars[f"{record}_source"] = _deployment_variable(
                [str(ds.attrs.get(key) or "") for ds in stacks]
            )
    if mooring_dicts is not None:
        _add_cruises(data_vars, mooring_dicts)
    if sources is not None:
        data_vars["stack_file"] = _deployment_variable(
            [path for path, _ in sources],
            {
                "long_name": "the deployment's stack file, relative to the site directory"
            },
        )
        data_vars["stack_sha256"] = _deployment_variable(
            [digest for _, digest in sources],
            {"long_name": "SHA-256 of the stack file"},
        )
    # Where each deployment's data came from (its stack's source_*), always one
    # value per deployment; the joined, de-duplicated lists go in the globals.
    for key in attribution.SOURCE_ATTRS:
        values = [str(ds.attrs.get(key) or "") for ds in stacks]
        if any(values):
            data_vars[f"deployment_{key}"] = _deployment_variable(values)
    return _shared_attributes(data_vars, stacks)


def _add_cruises(data_vars: dict, mooring_dicts: Sequence[Mapping]) -> None:
    """Add each deployment's deployment and recovery cruise and ship from its mooring YAML."""
    # The legacy single cruise/ship keys are the deployment values only.
    for side, keys in (
        ("deployment_cruise", ("deployment_cruise", "cruise")),
        ("deployment_ship", ("deployment_ship", "ship")),
        ("recovery_cruise", ("recovery_cruise",)),
        ("recovery_ship", ("recovery_ship",)),
    ):
        data_vars[side] = _deployment_variable(
            [
                str(
                    next(
                        (
                            mooring_dict[key]
                            for key in keys
                            if mooring_dict.get(key) not in (None, "")
                        ),
                        "",
                    )
                )
                for mooring_dict in mooring_dicts
            ]
        )


def _shared_attributes(
    data_vars: dict, stacks: Sequence[xr.Dataset]
) -> dict[str, object]:
    """Return the stack attributes every deployment agrees on; add the others as ``deployment_<name>``."""
    shared: dict[str, object] = {}
    for key in sorted({key for ds in stacks for key in ds.attrs} - _OWN_ATTRS):
        values = [ds.attrs.get(key) for ds in stacks]
        if all(value is not None for value in values) and all(
            _same_value(value, values[0]) for value in values
        ):
            shared[key] = values[0]
        else:
            data_vars[f"deployment_{key}"] = _deployment_variable(
                ["" if value is None else str(value) for value in values]
            )
    return shared


def _level_coords(
    stacks: Sequence[xr.Dataset], levels: Mapping, time: np.ndarray
) -> dict[str, xr.Variable]:
    """Return the site stack's coordinates: time, and each level's serial, hab, type and source stage."""
    coords = {
        "time": xr.Variable(
            "time", time, {"long_name": "time", "axis": "T", "standard_name": "time"}
        ),
        "serial": xr.Variable("N_LEVELS", levels["serial"]),
        "hab": xr.Variable(
            "N_LEVELS",
            levels["hab"],
            {"units": "m", "long_name": "height above bottom"},
        ),
        "instrument_type": xr.Variable("N_LEVELS", levels["instrument_type"]),
    }
    with_stage = [ds for ds in stacks if "source_stage" in ds.variables]
    if with_stage:
        coords["source_stage"] = xr.Variable(
            "N_LEVELS",
            _join_level_values(
                [_per_level(ds, "source_stage") for ds in stacks], levels["sizes"]
            ),
            dict(with_stage[0]["source_stage"].attrs),
        )
    return coords


def _site_position(data_vars: Mapping[str, xr.Variable]) -> dict[str, float]:
    """Return the median deployment latitude and longitude, or nothing when either is unknown."""
    latitudes = data_vars["deployment_latitude"].values
    longitudes = data_vars["deployment_longitude"].values
    if not (np.isfinite(latitudes).any() and np.isfinite(longitudes).any()):
        return {}
    return {
        "latitude": float(np.nanmedian(latitudes)),
        "longitude": float(np.nanmedian(longitudes)),
    }


def _add_site_history(
    out: xr.Dataset,
    deployment_names: Sequence[str],
    dt: int,
    n_depths: int,
    overlap: str,
) -> None:
    """Add one dated history entry per step, so the page's processing table reads them back."""
    n_overlap = out.sizes.get("N_OVERLAP", 0)
    append_history(
        out,
        f"join: {len(deployment_names)} deployment stacks ({', '.join(deployment_names)}) "
        f"on one {dt} s time axis in {n_depths} depths, each depth empty outside its "
        "levels' deployments, nothing filled across a turnaround",
    )
    append_history(
        out,
        f"overlaps: where two deployments overlap the {overlap} one fills the depth, "
        f"the other's {n_overlap} depth steps are in the overlap block"
        if n_overlap
        else "overlaps: no deployments overlap",
    )
    append_history(
        out,
        f"flags: values flagged {mask_flags_text(from_attrs(out.attrs))} "
        "by oceanarray or the originator hidden on the site pages and left out of "
        "the site grid "
        f"({STACK_ATTR})",
    )


def _is_site_stack(ds: xr.Dataset) -> bool:
    """Return whether *ds* is a site stack (:func:`concat` output) rather than a deployment's."""
    return "N_DEPTHS" in ds.dims and "level_index" in ds and "deployment_index" in ds


def cell_deployment(ds: xr.Dataset) -> np.ndarray:
    """Return, on ``(time, N_DEPTHS)``, the deployment behind each value of a site stack (-1 none).

    Parameters
    ----------
    ds : xarray.Dataset
        A site stack.

    Returns
    -------
    numpy.ndarray of int
        ``deployment`` of the level behind each value, -1 where the depth is empty.
    """
    level = ds["level_index"].values.astype(np.int64)
    deployment = ds["deployment"].values.astype(np.int64)
    return np.where(level >= 0, deployment[np.clip(level, 0, None)], -1)


def depth_types(ds: xr.Dataset) -> list[str]:
    """Return each depth's instrument type: the most common among its levels (``""`` for none).

    Parameters
    ----------
    ds : xarray.Dataset
        A site stack.

    Returns
    -------
    list of str
        One type per ``N_DEPTHS``, ``""`` for a depth with no level.
    """
    from collections import Counter

    index = ds["depth_index"].values
    types = [str(t) for t in ds["instrument_type"].values]
    out = []
    for k in range(ds.sizes["N_DEPTHS"]):
        kinds = Counter(types[i] for i in np.flatnonzero(index == k))
        out.append(kinds.most_common(1)[0][0] if kinds else "")
    return out


def own_levels(ds: xr.Dataset) -> np.ndarray:
    """Return, on ``(time, N_DEPTHS)``, True where a value is from the deployment ``deployment_index`` names.

    A profile is never made of two moorings; a turnaround (index -1) keeps nothing.

    Parameters
    ----------
    ds : xarray.Dataset
        A site stack.

    Returns
    -------
    numpy.ndarray of bool
        True where the value counts.
    """
    counts = ds["deployment_index"].values.astype(np.int64)[:, None]
    return (counts >= 0) & (cell_deployment(ds) == counts)


def adcp_bins(ds: xr.Dataset) -> dict[tuple[int, str], list[int]]:
    """Return the nearest, farthest and middle bins of each ADCP a per-depth figure shows.

    Only bins below the surface with east velocity for at least
    :data:`~oceanarray.config.parameters.SPECTRAL_MIN_FILLED` of their steps (all bins with any, if none has).

    Parameters
    ----------
    ds : xarray.Dataset
        A site stack.

    Returns
    -------
    dict of (int, str) to list of int
        ``(deployment, ADCP serial)`` → depth indices, nearest first.
    """
    if "east_velocity" not in ds:
        return {}
    serials = [str(s) for s in ds["serial"].values]
    types = ds["instrument_type"].values
    depth_index = ds["depth_index"].values
    level = ds["level_index"].values
    finite = np.isfinite(ds["east_velocity"].transpose("time", "N_DEPTHS").values)
    nominal = ds["nominal_depth"].values
    bins: dict[tuple[int, str], list[tuple[int, int, float]]] = {}
    for i, serial in enumerate(serials):
        s = int(depth_index[i])
        if _family(types[i], serial) != "adcp" or "_b" not in serial or s < 0:
            continue
        if nominal[s] <= 0:
            continue
        own = level[:, s] == i
        filled = float(finite[own, s].mean()) if own.any() else 0.0
        key = (int(ds["deployment"].values[i]), paths.adcp_parent_serial(serial))
        bins.setdefault(key, []).append((int(serial.rsplit("_b", 1)[1]), s, filled))
    out = {}
    for key, members in bins.items():
        full = [m for m in members if m[2] >= params.SPECTRAL_MIN_FILLED]
        pool = sorted(full or [m for m in members if m[2] > 0])
        if pool:
            picks = [pool[0], pool[len(pool) // 2], pool[-1]]
            out[key] = list(dict.fromkeys(s for _n, s, _f in picks))
    return out


def shown_depths(
    ds: xr.Dataset, *, which_bins: str | None = None, bins: str | None = None
) -> np.ndarray:
    """Return which depths of a site stack a figure draws (no ADCP bin at or above 0 m).

    Parameters
    ----------
    ds : xarray.Dataset
        A site stack.
    which_bins : {"all", "three"}, optional
        Every ADCP bin below the surface (default), or the three :func:`adcp_bins` picks.
    bins : {"all", "three"}, optional
        Deprecated name of *which_bins*; removed in 0.8.0.

    Returns
    -------
    numpy.ndarray of bool
    """
    which_bins = _deprecated.resolve_keyword(
        "oceanarray.pipeline.concat.shown_depths(bins=)", which_bins, bins
    )
    family = ds["depth_family"].values.astype(str)
    is_bin = family == "adcp"
    keep = ~(is_bin & (ds["nominal_depth"].values <= 0))
    if which_bins == "three":
        chosen = np.zeros_like(keep)
        for picks in adcp_bins(ds).values():
            chosen[picks] = True
        keep &= ~is_bin | chosen
    return keep


def select_depths(ds: xr.Dataset, keep: np.ndarray) -> xr.Dataset:
    """Return a site stack with only the depths *keep* marks, renumbered with their levels.

    Parameters
    ----------
    ds : xarray.Dataset
        A site stack.
    keep : numpy.ndarray of bool
        One per ``N_DEPTHS`` (:func:`shown_depths`).

    Returns
    -------
    xarray.Dataset
        The kept depths, their levels and overlap values, renumbered.
    """
    keep = np.asarray(keep, bool)
    if keep.all():
        return ds
    depth_index = ds["depth_index"].values
    levels = np.flatnonzero(keep[depth_index])
    renumber = {
        "depth": np.cumsum(keep) - 1,
        "level": np.full(ds.sizes["N_LEVELS"], -1),
    }
    renumber["level"][levels] = np.arange(levels.size)
    sel = {"N_DEPTHS": np.flatnonzero(keep), "N_LEVELS": levels}
    if "overlap_depth_index" in ds:
        sel["N_OVERLAP"] = np.flatnonzero(keep[ds["overlap_depth_index"].values])
    out = ds.isel(sel)
    for name, kind in (
        ("depth_index", "depth"),
        ("overlap_depth_index", "depth"),
        ("level_index", "level"),
        ("overlap_level_index", "level"),
    ):
        if name in out:
            old = out[name].values
            new = np.where(old >= 0, renumber[kind][np.clip(old, 0, None)], -1)
            out[name] = out[name].copy(data=new.astype(old.dtype))
    return out


#: Seconds per chunk along time in the site stack file: about one year.
_CHUNK_SECONDS = 365 * 86400


def _chunks(ds: xr.Dataset) -> dict[str, int]:
    """Return chunk lengths of about one year along time, whole along the rest, so a reader decompresses a year at a time."""
    if "dt_seconds" not in ds.attrs:
        raise MooringError("the site stack has no dt_seconds attribute.")
    dt = max(int(ds.attrs["dt_seconds"]), 1)
    return {"time": max(1, min(ds.sizes["time"], _CHUNK_SECONDS // dt))}


def concat_moorings(
    mooring_paths: Sequence[PathLike] | None = None,
    *,
    name: str,
    out_dir: PathLike | None = None,
    force: bool = False,
    dry_run: bool = False,
    mask_flags: Iterable[int] | Mapping[str, Iterable[int]] | None = None,
    descriptions: Sequence[PathLike] | None = None,
    overwrite: bool | None = None,
) -> Path:
    """Concatenate the stacks of the moorings named, and write the site stack.

    Parameters
    ----------
    mooring_paths : sequence of str or Path
        Each mooring's ``*.mooring.yaml``; its stack is read from the YAML's folder.
    name : str
        The site's name; the output is ``<out_dir>/<name>_stackcat.nc``.
    out_dir : str or Path, optional
        Where to write; default ``<parent of the first mooring's folder>/<name>``.
    force : bool, optional
        Replace an existing site stack.
    dry_run : bool, optional
        Check and report, write nothing.
    mask_flags : iterable of int, or Mapping, optional
        The site's rule, needed when the deployments' rules differ.
    descriptions : sequence of str or Path, optional
        Deprecated name of *mooring_paths*; removed in 0.8.0.
    overwrite : bool, optional
        Deprecated name of *force*; removed in 0.8.0.

    Returns
    -------
    Path
        The site stack's path (written unless *dry_run*).

    Raises
    ------
    MooringError
        A missing stack, an existing output without *force*, uncleaned people, or :func:`concat` refusing.
    """
    mooring_paths = _deprecated.resolve_keyword(
        "oceanarray.pipeline.concat.concat_moorings(descriptions=)",
        mooring_paths,
        descriptions,
        required="mooring_paths",
    )
    force = bool(
        _deprecated.resolve_keyword(
            "oceanarray.pipeline.concat.concat_moorings(overwrite=)",
            force or None,
            overwrite,
        )
    )
    first_dir = Path(mooring_paths[0]).parent
    target_dir = Path(out_dir) if out_dir is not None else first_dir.parent / name
    out_path = paths.product_path(target_dir, mooring_name=name, product="stackcat")
    # A deployment's own folder holds its mooring YAML and its stack; the site
    # stack goes elsewhere, so it can never replace a deployment's files.
    if any(target_dir.glob("*.mooring.yaml")):
        raise MooringError(
            f"{target_dir} holds a mooring YAML; write the site stack to "
            "its own folder (out_dir= / -o)."
        )
    if out_path.exists() and not force and not dry_run:
        raise MooringError(f"{out_path} exists; pass force=True (CLI --force).")
    with contextlib.ExitStack() as opened:
        stacks, sources, mooring_dicts = [], [], []
        for mooring_path in map(Path, mooring_paths):
            mooring_dict = _mooring.load(mooring_path)
            stack_path = paths.product_path(
                mooring_path.parent, mooring_name=mooring_dict["name"], product="stack"
            )
            if not stack_path.exists():
                raise MooringError(
                    f"{mooring_dict['name']}: no stack at {stack_path}; "
                    "run its stack first."
                )
            # Opened, not loaded: concat reads one variable of one stack at a time.
            stacks.append(
                opened.enter_context(xr.open_dataset(stack_path, engine="netcdf4"))
            )
            # Relative to the site folder, so the site report can link each deployment.
            rel = os.path.relpath(stack_path.resolve(), target_dir.resolve())
            sources.append((Path(rel).as_posix(), sha256(stack_path)))
            mooring_dicts.append(mooring_dict)
        _check_people_cleaned(stacks, [c["name"] for c in mooring_dicts])
        ds = concat(
            stacks,
            name=name,
            sources=sources,
            mooring_dicts=mooring_dicts,
            mask_flags=mask_flags,
        )
    if dry_run:
        log.info(
            "would write %s (%d steps × %d depths, %d levels, %d overlap steps)",
            out_path,
            ds.sizes["time"],
            ds.sizes["N_DEPTHS"],
            ds.sizes["N_LEVELS"],
            ds.sizes["N_OVERLAP"],
        )
        return out_path
    target_dir.mkdir(parents=True, exist_ok=True)
    write(ds, out_path, overwrite=force, chunks=_chunks(ds))
    log.info("wrote %s", out_path)
    return out_path


#: Released names now private: each still imports, warning, until 0.8.0.
__getattr__ = _deprecated.moved_names(
    __name__,
    {
        "chunks": lambda: _chunks,
        "is_site_stack": lambda: _is_site_stack,
    },
)
