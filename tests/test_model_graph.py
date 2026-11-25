"""The wire contract for a model's flow graph (``model.graph.json``, a
model-source file): :class:`ModelGraph` validates camdlc's output, the committed
emitter samples in ``model-graph-samples/`` included (in particular the
``from``/``to`` aliasing). Where the file is found is camdl's answer
(:mod:`camdl_scope.model_source`)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from camdl_scope.api.models import ModelGraph

_SAMPLES_DIR = Path(__file__).resolve().parents[1] / "model-graph-samples"
_SAMPLES = sorted(_SAMPLES_DIR.glob("*.graph.json"))

def test_edge_from_to_alias_and_exogenous():
    """``from``/``to`` map onto ``source``/``target``; ``None`` marks an
    exogenous flow (birth has no source, death no target)."""
    graph = {
        "model": "m",
        "nodes": [{"id": "S", "label": "S"}],
        "edges": [
            {"id": "birth", "from": None, "to": "S", "rate": "\\delta", "reads_pool": True},
            {"id": "death", "from": "c", "to": None, "rate": "\\mu"},
        ],
    }
    m = ModelGraph.model_validate(graph)
    birth, death = m.edges
    assert birth.source is None and birth.target == "S" and birth.reads_pool is True
    assert death.source == "c" and death.target is None
    # Round-trips back to the wire spelling FastAPI serializes with.
    assert m.model_dump(by_alias=True)["edges"][0]["from"] is None
    assert m.model_dump(by_alias=True)["edges"][0]["to"] == "S"


def test_validate_tolerates_missing_optional_sections():
    m = ModelGraph.model_validate({"model": "m"})
    assert m.nodes == [] and m.edges == [] and m.plates == [] and m.couplings == []


@pytest.mark.skipif(not _SAMPLES, reason="no model-graph-samples present")
@pytest.mark.parametrize("path", _SAMPLES, ids=lambda p: p.stem)
def test_real_emitter_samples_validate(path: Path):
    """Every committed emitter sample validates against the wire contract."""
    raw = json.loads(path.read_text())
    m = ModelGraph.model_validate(raw)
    assert m.model
    assert len(m.nodes) == len(raw["nodes"])
    assert len(m.edges) == len(raw["edges"])
    # Every edge endpoint is a known node id, the iterator "c", or None
    # (exogenous). This is the invariant the diagram layout relies on.
    ids = {n.id for n in m.nodes} | {"c", None}
    for e in m.edges:
        assert e.source in ids, f"{path.stem}:{e.id} bad source {e.source}"
        assert e.target in ids, f"{path.stem}:{e.id} bad target {e.target}"
    # Every coupling references a real edge id.
    edge_ids = {e.id for e in m.edges}
    for c in m.couplings:
        assert c.edge in edge_ids, f"{path.stem}: coupling on unknown edge {c.edge}"
