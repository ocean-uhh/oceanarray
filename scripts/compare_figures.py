r"""Draw figures before and after a refactor, and say which ones changed.

The tests named after ``--`` are run twice: once in a git worktree of the base
branch (``before``), once in this checkout (``after``). Each call the tests make to
a named figure function is drawn to a PNG, by test and call number, in
``<out_dir>/before/`` and ``<out_dir>/after/``. A pair that is not pixel-equal also
gets ``<out_dir>/diff/<name>.png`` (before, after and their difference side by
side). The script ends with a list of changed and unmatched figures and exits 1 if
there is one.

A figure renamed on the branch is named twice, base name then branch name::

    python scripts/compare_figures.py --base main \
        --out-dir /tmp/oceanarray-figures \
        --function oceanarray.plotters.current:draw_aquadopp_speed_profile:fig_stack_speed_profile \
        -- tests/unit/test_stack_plotters.py

The base checkout is a temporary ``git worktree add --detach``, removed at the end.
"""

from __future__ import annotations

import argparse
import functools
import importlib
import os
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

DPI = 100


def _parse_function(spec: str) -> tuple[str, str, str]:
    """Return ``(module, base_name, branch_name)`` from ``module:base[:branch]``."""
    module, _, names = spec.partition(":")
    base_name, _, branch_name = names.partition(":")
    if not module or not base_name:
        raise argparse.ArgumentTypeError(f"not module:name[:new_name]: {spec!r}")
    return module, base_name, branch_name or base_name


class _FigureRecorder:
    """Pytest plugin that draws each figure a named function returns."""

    def __init__(self, functions: list[tuple[str, str]], out_dir: Path) -> None:
        self.functions = functions
        self.out_dir = out_dir
        self.test_id = "outside-a-test"
        self.n_calls: dict[str, int] = {}

    def pytest_configure(self, config: Any) -> None:  # noqa: ARG002  # pytest hook signature
        """Wrap each named function wherever a loaded module holds it."""
        for module_name, func_name in self.functions:
            module = importlib.import_module(module_name)
            original = getattr(module, func_name)
            wrapped = self._wrap(original, func_name)
            for loaded in list(sys.modules.values()):
                for attr_name, value in list(vars(loaded).items()) if loaded else ():
                    if value is original:
                        setattr(loaded, attr_name, wrapped)

    def pytest_runtest_setup(self, item: Any) -> None:
        """Note the test, so each drawing is named by it."""
        self.test_id = item.nodeid.replace("/", ".").replace("::", "--")

    def _wrap(self, func: Callable[..., Any], func_name: str) -> Callable[..., Any]:
        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            fig = func(*args, **kwargs)
            if fig is not None and hasattr(fig, "savefig"):
                key = f"{self.test_id}--{func_name}"
                n_call = self.n_calls.get(key, 0) + 1
                self.n_calls[key] = n_call
                self.out_dir.mkdir(parents=True, exist_ok=True)
                fig.savefig(self.out_dir / f"{key}-{n_call}.png", dpi=DPI)
            return fig

        return wrapper


def _record(args: argparse.Namespace) -> int:
    """Run pytest with the recorder (the step run inside each checkout)."""
    import pytest

    functions = [
        (module, base_name if args.side == "before" else branch_name)
        for module, base_name, branch_name in args.function
    ]
    recorder = _FigureRecorder(functions, args.out_dir / args.side)
    pytest.main(
        [*args.pytest_args, "-q", "--no-cov", "-p", "no:randomly"], plugins=[recorder]
    )
    return 0


def _rename_keys(out_dir: Path, functions: list[tuple[str, str, str]]) -> None:
    """Give the after-side files the base names, so each pair has one name."""
    for _module, base_name, branch_name in functions:
        if base_name == branch_name:
            continue
        for png_path in (out_dir / "after").glob(f"*--{branch_name}-*.png"):
            png_path.rename(
                png_path.with_name(
                    png_path.name.replace(f"--{branch_name}-", f"--{base_name}-")
                )
            )


def _compare(out_dir: Path) -> list[str]:
    """Return a line for each figure that differs or has no pair; write the diffs."""
    import matplotlib.image as mpimg

    before = {png_path.name for png_path in (out_dir / "before").glob("*.png")}
    after = {png_path.name for png_path in (out_dir / "after").glob("*.png")}
    problems = [f"only before: {name}" for name in sorted(before - after)]
    problems += [f"only after: {name}" for name in sorted(after - before)]
    diff_dir = out_dir / "diff"
    for name in sorted(before & after):
        image_before = mpimg.imread(out_dir / "before" / name)
        image_after = mpimg.imread(out_dir / "after" / name)
        if image_before.shape == image_after.shape and np.array_equal(
            image_before, image_after
        ):
            continue
        problems.append(f"differs: {name}")
        n_rows = max(image_before.shape[0], image_after.shape[0])
        panels = []
        for image in (image_before, image_after):
            padded = np.ones((n_rows, image.shape[1], 4))
            padded[: image.shape[0], :, : image.shape[2]] = image
            padded[: image.shape[0], :, 3] = 1.0
            panels.append(padded)
        if image_before.shape == image_after.shape:
            changed = (
                np.abs(image_before[..., :3] - image_after[..., :3]).max(axis=2) > 0
            )
            shade = np.where(changed, 0.0, 1.0)
            panels.append(np.dstack([shade, shade, shade, np.ones(changed.shape)]))
        diff_dir.mkdir(parents=True, exist_ok=True)
        mpimg.imsave(diff_dir / name, np.hstack(panels))
    return problems


def _write_page(out_dir: Path, problems: list[str]) -> Path:
    """Write ``index.html``: each before and after pair side by side, problems first."""
    import html

    status = {line.split(": ", 1)[1]: line.split(": ", 1)[0] for line in problems}
    names = {
        png_path.name
        for side in ("before", "after")
        for png_path in (out_dir / side).glob("*.png")
    }
    rows = []
    for name in sorted(names, key=lambda nn: (nn not in status, nn)):
        cells = "".join(
            f'<td><img src="{side}/{html.escape(name)}"></td>'
            if (out_dir / side / name).exists()
            else "<td>(none)</td>"
            for side in ("before", "after")
        )
        title = html.escape(name.removesuffix(".png").replace("--", " | "))
        rows.append(
            f'<tr><th colspan="2">{title}: {status.get(name, "pixel-equal")}</th></tr>'
            f"<tr>{cells}</tr>"
        )
    page_path = out_dir / "index.html"
    page_path.write_text(
        '<!DOCTYPE html><meta charset="utf-8"><title>Figures before and after</title>'
        "<style>body{font-family:sans-serif}th{text-align:left;padding-top:1.5em}"
        "td{width:50%;vertical-align:top}img{max-width:100%}</style>"
        f"<p>Left: before. Right: after. {len(problems)} changed or unmatched.</p>"
        f"<table>{''.join(rows)}</table>",
        encoding="utf-8",
    )
    return page_path


def main() -> int:
    """Draw the figures on both sides and report the changes."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--base", default="main", help="Branch or commit to compare against."
    )
    parser.add_argument(
        "--out-dir", type=Path, required=True, help="Folder for before/, after/, diff/."
    )
    parser.add_argument(
        "--function",
        type=_parse_function,
        action="append",
        required=True,
        help="module:name, or module:base_name:branch_name for a renamed figure.",
    )
    parser.add_argument("--side", choices=("before", "after"), help=argparse.SUPPRESS)
    parser.add_argument("pytest_args", nargs="*", help="Tests to run (after --).")
    args = parser.parse_args()

    if args.side:
        return _record(args)

    repo_dir = Path(__file__).resolve().parents[1]
    if args.out_dir.exists():
        shutil.rmtree(args.out_dir)
    function_args = [f"--function={m}:{b}:{n}" for m, b, n in args.function]
    worktree_dir = Path(tempfile.mkdtemp(prefix="oceanarray-base-"))
    subprocess.run(
        ["git", "worktree", "add", "--detach", str(worktree_dir), args.base],
        cwd=repo_dir,
        check=True,
    )
    try:
        for side, checkout_dir in (("before", worktree_dir), ("after", repo_dir)):
            env = {**os.environ, "PYTHONPATH": str(checkout_dir)}
            command = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--side",
                side,
                "--out-dir",
                str(args.out_dir.resolve()),
                *function_args,
                "--",
                *args.pytest_args,
            ]
            subprocess.run(command, cwd=checkout_dir, env=env, check=False)
    finally:
        subprocess.run(
            ["git", "worktree", "remove", "--force", str(worktree_dir)],
            cwd=repo_dir,
            check=False,
        )

    _rename_keys(args.out_dir, args.function)
    problems = _compare(args.out_dir)
    n_figures = len(list((args.out_dir / "before").glob("*.png")))
    print(f"{n_figures} figures drawn before; {len(problems)} changed or unmatched")
    for line in problems:
        print(f"  {line}")
    print(f"Side by side: {_write_page(args.out_dir, problems)}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
