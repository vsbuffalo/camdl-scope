"""A running sampler read from a pulled copy of a store (``camdl-cloud pull``).

The copy differs from a store on the running machine in three ways, and each
once hid the run: its owner is on another host, so only the progress file's age
says it is alive, and that file is minutes old; camdl has not yet written
``fit.meta.json``, which it writes when a run ends, so the parameters are known
only from ``fit.toml``; and early on every row is inside the declared burn-in.
"""

from __future__ import annotations

import json
import time

import pytest
from fastapi.testclient import TestClient

from camdl_scope import store
from tests.storekit import StoreKit

PARAMS = ["beta_school", "z_gen", "E0"]  # declared order, not alphabetical
BURN_IN = 500
N_CHAINS = 3


def _trace(rows: int, chain: int) -> str:
    cols = sorted(PARAMS)  # camdl writes the trace's parameters in its own order
    head = "\t".join(["step", "log_likelihood", "log_posterior", "accepted", *cols])
    body = [
        "\t".join(map(str, [i, -100.0 - i - chain, -110.0 - i, i % 2, *[0.1 * (k + 1) + 0.001 * i for k in range(len(cols))]]))
        for i in range(rows)
    ]
    return "\n".join([head, *body]) + "\n"


def _pulled_run(kit: StoreKit, *, rows: int, progress_age: float):
    problem = kit.problem(name="m5a-pulled")
    leaf = kit.fit_run(
        problem, algorithm="pmmh", status="running", meta=None,
        method={"backend": "chain_binomial", "chains": N_CHAINS, "iterations": 2000,
                "burn_in": BURN_IN, "thin": 10},
        fit_toml="[estimate]\n" + "".join(f"{p} = {{}}\n" for p in PARAMS),
    )
    for c in range(N_CHAINS):
        tp = leaf / f"chain_{c}" / "trace.tsv"
        tp.parent.mkdir(parents=True)
        tp.write_text(_trace(rows + c, c))
    owner = {"host": "1e641d4bc9a8", "pid": 60, "started": "2026-11-30T20:54:25.840Z"}
    (kit.root / ".owners" / "1e641d4bc9a8-60.json").write_text(json.dumps({"format": 1, **owner, "beat": 8742}))
    rec = json.loads((leaf / "run.json").read_text())
    rec["owner"] = owner
    (leaf / "run.json").write_text(json.dumps(rec))
    kit.beat(leaf, phase="burn_in", step=rows, total=2000, age=progress_age)
    return problem.name


@pytest.fixture
def kit(tmp_path, monkeypatch):
    k = StoreKit.create(tmp_path / "camdl-store")
    monkeypatch.setenv("CAMDL_STORE", str(k.root))
    return k


def _client() -> TestClient:
    from camdl_scope.api.app import app
    return TestClient(app)


def test_a_pulled_run_minutes_old_reads_as_live(kit):
    rid = _pulled_run(kit, rows=425, progress_age=170)
    run = _client().get(f"/api/runs/{rid}").json()
    assert run["status"] == "warming"  # live, in burn-in


def test_a_pulled_run_past_the_window_reads_as_stalled(kit):
    rid = _pulled_run(kit, rows=425, progress_age=store.REMOTE_PROGRESS_STALE_S + 60)
    assert _client().get(f"/api/runs/{rid}").json()["status"] == "stalled"


def test_a_running_fit_lists_its_declared_parameters_before_fit_meta_exists(kit):
    rid = _pulled_run(kit, rows=425, progress_age=10)
    assert _client().get(f"/api/runs/{rid}").json()["estimated"] == PARAMS


def test_inside_burn_in_every_row_is_shown_and_marked_warm_up(kit):
    rows = 425
    rid = _pulled_run(kit, rows=rows, progress_age=10)
    t = _client().get(f"/api/runs/{rid}/traces?max_points=4000").json()
    assert t["all_warmup"] is True and t["warmup_cutoff"] == BURN_IN
    assert t["params"] == [*PARAMS, "log_posterior", "log_likelihood"]
    for trace in t["traces"]:
        assert [s["chain"] for s in trace["series"]] == list(range(N_CHAINS))
        for s in trace["series"]:
            assert s["iters"] == list(range(rows + s["chain"]))


def test_past_burn_in_the_warm_up_is_trimmed_as_before(kit):
    rid = _pulled_run(kit, rows=800, progress_age=10)
    t = _client().get(f"/api/runs/{rid}/traces?max_points=4000").json()
    assert t["all_warmup"] is False and t["warmup_cutoff"] == BURN_IN
    assert all(s["iters"][0] == BURN_IN for tr in t["traces"] for s in tr["series"])


def test_a_slider_cutoff_inside_burn_in_is_honoured(kit):
    rid = _pulled_run(kit, rows=425, progress_age=10)
    t = _client().get(f"/api/runs/{rid}/traces?warmup_pct=50&max_points=4000").json()
    assert t["all_warmup"] is False
    assert all(s["iters"][0] >= t["warmup_cutoff"] > 0 for tr in t["traces"] for s in tr["series"])


def test_inside_burn_in_the_pair_draws_are_every_chains_warm_up_rows(kit):
    rows = 425
    rid = _pulled_run(kit, rows=rows, progress_age=10)
    d = _client().get(f"/api/runs/{rid}/draws?max_draws=5000").json()
    assert d["all_warmup"] is True and d["warmup_cutoff"] == BURN_IN
    assert d["params"] == PARAMS
    assert d["n_draws"] == sum(rows + c for c in range(N_CHAINS))
    assert sorted(set(d["chain"])) == list(range(N_CHAINS))


def test_past_burn_in_the_pair_draws_are_post_warm_up_only(kit):
    rid = _pulled_run(kit, rows=800, progress_age=10)
    d = _client().get(f"/api/runs/{rid}/draws?max_draws=5000").json()
    assert d["all_warmup"] is False
    assert d["n_draws"] == sum(800 + c - BURN_IN for c in range(N_CHAINS))
