"""The dashboard's API output on the camdl-made scenario store.

The store is written by the real ``camdl`` (``make scenarios``), so these are
the tests that read through camdl rather than through the kit's fakes: the
committed snapshots (``tests/scenarios/snapshots``), and each run's model
source found by ``camdl path``.

Skipped unless ``make scenarios`` has built ``build/scenarios``, and unless the
``camdl`` the scope runs (``CAMDL_BIN``, else ``camdl`` on PATH) is the build
that wrote the store: Compare and the model-source lookups shell out to it, and
another build answers differently. A failure after a camdl update is the point:
review what changed, then ``make scenario-snapshots`` and commit the diff.
"""

from __future__ import annotations

import json
import re
import tomllib
import subprocess

import pytest
from fastapi.testclient import TestClient

from camdl_scope import camdl_cli
from tests.scenarios import scenarios

_MANIFEST = scenarios.DEFAULT_OUT / "manifest.json"


def _skip_reason() -> str | None:
    if not _MANIFEST.exists():
        return "no scenario store: run `make scenarios`"
    camdl = camdl_cli.resolved()
    if camdl is None:
        return f"camdl binary {camdl_cli.CAMDL_BIN!r} not found"
    built_by = json.loads(_MANIFEST.read_text())["camdl"]
    runs = subprocess.run([camdl, "--version"], capture_output=True, text=True).stdout.strip()
    if runs != built_by:
        return f"the store was written by {built_by!r}, but the scope would run {runs!r} ({camdl})"
    return None


pytestmark = [
    pytest.mark.real_camdl,
    pytest.mark.skipif(_skip_reason() is not None, reason=_skip_reason() or ""),
]


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("CAMDL_STORE", str(scenarios.DEFAULT_OUT / scenarios.STORE_DIR))
    from camdl_scope.api.app import app

    return TestClient(app)


def test_api_matches_scenario_snapshots(client):
    assert scenarios.snapshot(scenarios.DEFAULT_OUT, check=True) == 0


def test_every_completed_fit_finds_its_model_math_and_graph_through_camdl(client):
    fits = json.loads(_MANIFEST.read_text())["fits"]
    finished = {c: f["run_id"] for c, f in fits.items() if not f["derived"] and f["kind"] != "score"}
    assert finished
    for config, run_id in finished.items():
        states = _compartments(config)
        detail = client.get(f"/api/runs/{run_id}").json()
        assert detail["has_model_render"] and detail["has_model_graph"], config
        assert client.get(f"/api/runs/{run_id}/model-render").json()["states"] == states, config
        graph = client.get(f"/api/runs/{run_id}/model-graph").json()
        assert {n["id"] for n in graph["nodes"]} == set(states), config


def _compartments(config: str) -> list[str]:
    """The compartments the model a scenario fit config names declares, read
    off the model file's ``compartments { ... }`` line."""
    fit = tomllib.loads((scenarios.INPUTS / f"{config}.toml").read_text())
    model = (scenarios.INPUTS / fit["model"]["camdl"]).read_text()
    found = re.search(r"^compartments \{([^}]*)\}", model, re.M)
    assert found, config
    return [c.strip() for c in found.group(1).split(",")]
