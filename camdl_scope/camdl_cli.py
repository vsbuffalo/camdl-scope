"""The ``camdl`` binary the scope asks when a question has one answer in camdl.

Three readers run it: Compare (``camdl compare``), a leaf's verdict when the
run has no event log (``camdl fit summary``), and a result's model source
(``camdl path``, :mod:`camdl_scope.model_source`). All three must run the same
build, the one that wrote the store, so they share this one setting.
"""

from __future__ import annotations

import os
import shutil

#: The binary: ``CAMDL_BIN`` when set, else ``camdl`` on PATH.
CAMDL_BIN = os.environ.get("CAMDL_BIN", "camdl")


def resolved() -> str | None:
    """The binary's full path, or ``None`` when it cannot be found."""
    return shutil.which(CAMDL_BIN)
