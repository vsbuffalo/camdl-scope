"""Every test reads a kit's model sources through :func:`tests.storekit.fake_locate`:
camdl cannot read a kit's store, and the readers ask camdl for a result's model
source. The scenario store, which camdl writes, exercises the real lookup."""

from __future__ import annotations

import pytest

from camdl_scope import model_source
from tests import storekit


@pytest.fixture(autouse=True)
def _kit_model_sources(monkeypatch, request):
    if request.node.get_closest_marker("real_camdl") is None:
        monkeypatch.setattr(model_source, "locate", storekit.fake_locate)
