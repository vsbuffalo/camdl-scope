"""Wheel build hook: ship the built SPA *inside* the package.

The frontend is a Vite bundle under ``web/dist``, which is gitignored — a build
artifact, not source. Without this hook the wheel contains only ``camdl_scope``,
so every non-editable install (``uv tool install git+…``, ``uvx --from``,
``uv add --dev``) yields a server that answers the API but 404s at ``/``: the
app looks for the bundle relative to a repo root that does not exist in
site-packages, and there is nothing to find there anyway.

So the hook copies the bundle to ``camdl_scope/_web`` in the wheel, next to the
code that serves it, and builds it first when it is missing (an sdist / fresh
clone has ``web/src`` but no ``web/dist``). Building requires npm; when npm is
absent the build FAILS with an actionable message rather than quietly producing
the bundle-less wheel that caused this in the first place.

Escape hatch: set ``CAMDL_SCOPE_SKIP_WEB_BUILD=1`` to build an API-only wheel
deliberately (CI that only runs the Python suite). The server then says so at
startup instead of 404-ing.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

from hatchling.builders.hooks.plugin.interface import BuildHookInterface
from hatchling.metadata.plugin.interface import MetadataHookInterface

#: Where the bundle lands inside the wheel, relative to the package root.
PACKAGED_WEB = "camdl_scope/_web"


class WebBundleBuildHook(BuildHookInterface):
    """Put ``web/dist`` into the wheel at :data:`PACKAGED_WEB`."""

    PLUGIN_NAME = "camdl-scope-web"

    def initialize(self, version: str, build_data: dict) -> None:
        if os.environ.get("CAMDL_SCOPE_SKIP_WEB_BUILD"):
            self.app.display_warning(
                "CAMDL_SCOPE_SKIP_WEB_BUILD set — building an API-only wheel "
                "with no frontend bundle."
            )
            return

        root = Path(self.root)
        dist = root / "web" / "dist"
        if not (dist / "index.html").is_file():
            self._build_frontend(root)
        if not (dist / "index.html").is_file():
            raise RuntimeError(
                f"frontend bundle missing after build: {dist}/index.html not found"
            )

        # force_include copies at wheel-assembly time, so the bundle needs no
        # entry in `packages` and stays out of the source tree.
        build_data["force_include"][str(dist)] = PACKAGED_WEB
        build_data["artifacts"].append(f"/{PACKAGED_WEB}")

    def _build_frontend(self, root: Path) -> None:
        web = root / "web"
        if not (web / "package.json").is_file():
            raise RuntimeError(
                f"cannot build the frontend: {web}/package.json is missing. "
                "The sdist/checkout appears incomplete."
            )
        npm = shutil.which("npm")
        if npm is None:
            raise RuntimeError(
                "npm is required to build the camdl-scope frontend bundle "
                "and was not found on PATH.\n"
                "  Fix: install Node.js (https://nodejs.org), then reinstall.\n"
                "  Or:  set CAMDL_SCOPE_SKIP_WEB_BUILD=1 to build an API-only "
                "wheel (no browser UI)."
            )
        self.app.display_info("camdl-scope: building the frontend bundle …")
        # `npm ci` when the lockfile is present (reproducible), else `npm install`.
        install = ["ci"] if (web / "package-lock.json").is_file() else ["install"]
        subprocess.run([npm, *install], cwd=web, check=True)
        subprocess.run([npm, "run", "build"], cwd=web, check=True)


class CommitVersionHook(MetadataHookInterface):
    """The package version: ``camdl_scope.__version__`` with the commit as a
    PEP 440 local label, ``0.1.0+g909850316``, and ``.dirty`` added when the
    tree has uncommitted changes.

    Every commit used to build as ``camdl_scope-0.1.0``, so ``uv tool run
    --from <wheel>`` and pip took a new build for one already installed and
    silently kept the old one. With the commit in the version they differ.

    Without git (an sdist), the version recorded in the sdist's ``PKG-INFO``
    is used, which carries the label of the commit it was made from; failing
    that, the bare base version."""

    PLUGIN_NAME = "camdl-scope-version"

    def update(self, metadata: dict) -> None:
        root = Path(self.root)
        base = _base_version(root)
        label = _commit_label(root)
        if label is not None:
            metadata["version"] = f"{base}+{label}"
            return
        metadata["version"] = _sdist_version(root) or base


def _base_version(root: Path) -> str:
    """``__version__`` from ``camdl_scope/__init__.py``, read as text so the
    build does not import the package."""
    for line in (root / "camdl_scope" / "__init__.py").read_text().splitlines():
        if line.startswith("__version__"):
            return line.split("=", 1)[1].strip().strip("\"'")
    raise RuntimeError("camdl_scope/__init__.py has no __version__")


def _commit_label(root: Path) -> str | None:
    """``g<9 hex>`` for HEAD, plus ``.dirty`` for uncommitted changes to
    tracked files; ``None`` when ``root`` is not a git checkout."""
    def git(*args: str) -> str | None:
        try:
            out = subprocess.run(["git", "-C", str(root), *args],
                                 capture_output=True, text=True, check=True)
        except (OSError, subprocess.CalledProcessError):
            return None
        return out.stdout.strip()

    sha = git("rev-parse", "--short=9", "HEAD")
    if not sha:
        return None
    dirty = git("status", "--porcelain", "--untracked-files=no")
    return f"g{sha}" + (".dirty" if dirty else "")


def _sdist_version(root: Path) -> str | None:
    pkg_info = root / "PKG-INFO"
    if not pkg_info.is_file():
        return None
    for line in pkg_info.read_text().splitlines():
        if line.startswith("Version:"):
            return line.split(":", 1)[1].strip()
    return None
