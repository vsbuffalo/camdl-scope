"""The wire contract for a model's rendered math (``model.render.json``, a
model-source file): :class:`ModelRender` validates camdlc's output. Where the
file is found is camdl's answer (:mod:`camdl_scope.model_source`)."""

from __future__ import annotations

import json
from pathlib import Path

from camdl_scope.api.models import ModelRender

_EXAMPLE = {
    "model": "sir_basic",
    "mode": "indexed",
    "states": ["S", "I", "R"],
    "dimensions": [{"name": "region", "levels": ["north", "south"]}],
    "parameters": [
        {"name": "beta", "symbol": "\\beta", "description": "per-capita transmission rate"},
        {"name": "gamma", "symbol": "\\gamma", "description": "recovery rate"},
    ],
    "definitions": [{"name": "N", "tex": "N = S + I + R"}],
    "transitions": [
        {"name": "infection", "reactants": "S", "products": "I", "rate": "\\frac{\\beta\\,S\\,I}{N}"}
    ],
    "dynamics": [{"state": "S", "tex": "\\dot{S} = -\\frac{\\beta\\,S\\,I}{N}"}],
}


def test_validates_the_agreed_shape():
    m = ModelRender.model_validate(json.loads(json.dumps(_EXAMPLE)))
    assert m.model == "sir_basic" and m.mode == "indexed"
    assert m.states == ["S", "I", "R"]
    assert m.dimensions[0].name == "region"
    assert m.parameters[0].symbol == "\\beta"
    assert m.transitions[0].rate == "\\frac{\\beta\\,S\\,I}{N}"
    assert m.dynamics[0].tex.startswith("\\dot{S}")


def test_validate_tolerates_missing_optional_sections(tmp_path: Path):
    # A minimal render (only the required identity) validates with empty sections
    # — the contract stays forward/backward compatible.
    minimal = {"model": "m", "mode": "flat"}
    m = ModelRender.model_validate(minimal)
    assert m.parameters == [] and m.transitions == [] and m.dynamics == []
