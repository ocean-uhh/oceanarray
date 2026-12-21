"""Compare what ``stack()``, ``concat()`` and ``_validate_mooring()`` return before and after a refactor.

Temporary: kept while the pipeline giants are split, then deleted.

Run the test suite once on ``main`` with ``--save`` and once on the branch with
``--compare``. Every call the tests make is recorded by test and call number;
datasets are compared with ``xr.testing.assert_identical`` and validation issues
with ``==``; values that change with the clock are left out (see ``_normalized``).

    python scripts/compare_outputs.py --save /tmp/outputs-main
    python scripts/compare_outputs.py --compare /tmp/outputs-main
"""

from __future__ import annotations

import argparse
import functools
import os
import pickle
import re
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import xarray as xr

FUNCTIONS = (
    "oceanarray.pipeline.stack:stack",
    "oceanarray.pipeline.concat:concat",
    "oceanarray.mooring.validation:_validate_mooring",
)
STAMP = re.compile(r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}(:\d{2}(\.\d+)?)?Z?")


def _normalized(ds: xr.Dataset) -> xr.Dataset:
    """Return a copy of *ds* without what changes with the clock.

    Time stamps are blanked in ``history`` and in the per-deployment
    ``deployment_history``; ``stack_sha256`` and ``stage_sha256`` are dropped: they hash
    files the tests write, which carry their own time stamps.
    """
    out = ds.drop_vars(["stack_sha256", "stage_sha256"], errors="ignore")
    if "history" in out.attrs:
        out.attrs["history"] = STAMP.sub("<time>", str(out.attrs["history"]))
    if "deployment_history" in out.variables:
        variable = out["deployment_history"]
        out["deployment_history"] = variable.copy(
            data=[STAMP.sub("<time>", str(text)) for text in variable.values]
        )
    return out


class Recorder:
    """A pytest plugin that wraps the functions and saves or compares each result."""

    def __init__(self, folder: Path, mode: str) -> None:
        self.folder = folder
        self.mode = mode
        self.counts: dict[str, int] = {}
        self.test = "outside-a-test"
        self.n_compared = 0
        self.failures: list[str] = []
        self.missing: list[str] = []
        self.consumed: set[str] = set()

    def pytest_configure(self, config: pytest.Config) -> None:  # noqa: ARG002  # pytest hook signature
        """Wrap each function before any test module imports it."""
        import importlib

        for target in FUNCTIONS:
            module_name, name = target.split(":")
            module = importlib.import_module(module_name)
            setattr(module, name, self._wrap(getattr(module, name), name))

    def pytest_runtest_setup(self, item: pytest.Item) -> None:
        """Remember which test is running."""
        self.test = item.nodeid

    def _wrap(self, func: Callable[..., Any], name: str) -> Callable[..., Any]:
        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            result = func(*args, **kwargs)
            key = f"{self.test}::{name}"
            self.counts[key] = self.counts.get(key, 0) + 1
            stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", f"{key}::{self.counts[key]}")
            path = self.folder / f"{stem}.pkl"
            if isinstance(result, xr.Dataset):
                self._record(path, _normalized(result), stem)
            elif isinstance(result, list):
                self._record(path, list(result), stem)
            return result

        return wrapper

    def _record(self, path: Path, result: xr.Dataset | list, stem: str) -> None:
        loaded = result.load() if isinstance(result, xr.Dataset) else result
        if self.mode == "save":
            path.write_bytes(pickle.dumps(loaded))
            return
        if not path.exists():
            self.missing.append(stem)
            return
        self.consumed.add(stem)
        expected = pickle.loads(path.read_bytes())
        self.n_compared += 1
        if isinstance(loaded, list):
            if loaded != expected:
                self.failures.append(f"{stem}\nbranch: {loaded}\nmain: {expected}")
            return
        try:
            xr.testing.assert_identical(loaded, _normalized(expected))
        except AssertionError as exc:
            self.failures.append(f"{stem}\n{exc}")

    def dropped(self) -> list[str]:
        """Return snapshots saved on main that the branch never produced.

        A call the branch no longer makes (removed or renamed) leaves its main
        snapshot unconsumed; without this the comparison would report success for
        an output set that lost a member.
        """
        if self.mode != "compare":
            return []
        saved = {path.stem for path in self.folder.glob("*.pkl")}
        return sorted(saved - self.consumed)

    def report(self) -> str:
        """Return what was saved or compared."""
        if self.mode == "save":
            return (
                f"saved {len(list(self.folder.glob('*.pkl')))} results in {self.folder}"
            )
        dropped = self.dropped()
        lines = [
            f"compared {self.n_compared}; differ {len(self.failures)}; "
            f"not on main {len(self.missing)}; dropped on branch {len(dropped)}"
        ]
        lines += [failure[:3000] for failure in self.failures[:20]]
        lines += [f"not on main: {stem}" for stem in self.missing[:20]]
        lines += [f"dropped on branch: {stem}" for stem in dropped[:20]]
        return "\n".join(lines)


def main() -> int:
    """Run the test suite with the recorder."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--save", type=Path)
    group.add_argument("--compare", type=Path)
    parser.add_argument(
        "pytest_args",
        nargs="*",
        default=[
            "tests",
            "-q",
            "--no-cov",
            "-p",
            "no:randomly",
            # Measures peak memory, which the recorder's copies inflate; run it in the plain suite.
            "--deselect",
            "tests/unit/test_concat.py::test_the_build_holds_about_one_result",
        ],
    )
    args = parser.parse_args()
    folder = args.save or args.compare
    folder.mkdir(parents=True, exist_ok=True)
    if args.save:
        # Start from a clean baseline so a removed call cannot leave a stale snapshot.
        for old in folder.glob("*.pkl"):
            old.unlink()
    recorder = Recorder(folder, "save" if args.save else "compare")
    os.environ.setdefault("MPLBACKEND", "Agg")
    code = pytest.main(args.pytest_args, plugins=[recorder])
    print(recorder.report())
    if recorder.mode == "compare" and (
        recorder.failures or recorder.missing or recorder.dropped()
    ):
        return 1
    return int(code)


if __name__ == "__main__":
    sys.exit(main())
