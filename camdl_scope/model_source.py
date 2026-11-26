"""A result's model source, found by asking camdl.

A ``model_source`` result holds how a model file is shown: ``source.camdl``
(``source.ir.json`` for a model given as IR), ``docs.json`` (the model's
``description`` and its ``#'`` documentation), ``declared.json`` (the model as
its author declared it: compartments, parameters with bounds and priors, the
time unit and date origin), and, for a ``.camdl`` model that camdlc rendered,
``model.render.json`` (the mathematics as KaTeX strings) and
``model.graph.json`` (the compartment flow graph).

Which model source answers for a result is camdl's rule (``Store::listings``:
the invocation records that listed the result, a label's alone, failed and
busy listings passed over, a running one marked unfinished), and it answers for
a fit that is still running. The scope does not restate it. It runs ``camdl path <result folder> model_source:<name>`` and
reads the file camdl names.

A lookup has three outcomes, kept apart because the views treat them apart:

* :class:`Found`, the file camdl names;
* :class:`Absent`, the model source holds no such file (a model given as IR has
  no render or graph; camdlc failed to render it), which a view shows as
  "nothing to show";
* :class:`LookupFailed`, camdl could not answer (no binary, an unknown result,
  an unreadable store), which a view shows as an error with camdl's reason.
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Literal

from . import camdl_cli, store

#: A model source's logical file names, as ``camdl path`` takes them.
SourceFile = Literal["docs", "declared", "source", "render", "graph"]


@dataclass(frozen=True)
class Found:
    path: Path


@dataclass(frozen=True)
class Absent:
    """camdl's words for why the file is not there."""

    reason: str


@dataclass(frozen=True)
class LookupFailed:
    reason: str


Lookup = Found | Absent | LookupFailed

#: ``camdl path``'s exit status when the result holds no such file (an IR-only
#: model's ``model_source:render``). It exits 1 for a lookup that failed or a
#: misspelled name, and 2 for a usage error.
_EXIT_ABSENT = 3


def locate(root: Path, result: Path, name: SourceFile) -> Lookup:
    """Where the model source that answers for ``result`` (a result folder in
    the store at ``root``) keeps ``name``. Cached until an invocation record is
    added or rewritten, since that is what can change the answer."""
    return _locate(root.resolve(), result.resolve(), name, store.invocations_stamp(root))


@lru_cache(maxsize=8192)
def _locate(root: Path, result: Path, name: SourceFile, _stamp: tuple[int, int]) -> Lookup:
    camdl = camdl_cli.resolved()
    if camdl is None:
        return LookupFailed(f"the camdl binary {camdl_cli.CAMDL_BIN!r} was not found (set CAMDL_BIN)")
    try:
        out = subprocess.run(
            [camdl, "path", "--store", str(root), str(result), f"model_source:{name}"],
            capture_output=True, text=True, timeout=30,
        )
    except (OSError, subprocess.TimeoutExpired) as e:
        return LookupFailed(f"camdl path could not run: {e}")
    if out.returncode == 0:
        return Found(Path(out.stdout.strip()))
    reason = _error_line(out.stderr) or f"camdl path exited {out.returncode}"
    return Absent(reason) if out.returncode == _EXIT_ABSENT else LookupFailed(reason)


def _error_line(stderr: str) -> str:
    for line in stderr.splitlines():
        if line.startswith("error:"):
            return line[len("error:"):].strip()
    return stderr.strip()


def read_object(path: Path) -> dict:
    """A model-source JSON file (``model.render.json``, ``model.graph.json``,
    ``declared.json``, ``docs.json``) as a dict. Raises ``ValueError`` naming
    the file when it is unreadable or not a JSON object."""
    try:
        parsed = json.loads(path.read_text())
    except (OSError, ValueError) as e:
        raise ValueError(f"{path} is unreadable: {e}") from e
    if not isinstance(parsed, dict):
        raise ValueError(f"{path} is not a JSON object")
    return parsed
