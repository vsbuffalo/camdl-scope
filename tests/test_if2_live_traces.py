"""A running IF2 fit shows its per-iteration parameter traces.

camdl's IF2 streams ``chain_<k>/parameter_traces.tsv`` while it runs: a ``#``
version comment, a header whose iteration column is ``iteration``, and a
``loglik`` column that is the literal ``NA`` until the run ends (the in-run
value is ``if2_perturbed_loglik``). None of its chains has finished, so the
restart table is empty; the run must still be listed, with every row plotted
from iteration 0 (IF2 has no burn-in to trim).
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from tests.storekit import StoreKit

PARAMS = ["beta", "gamma"]
ROWS = 30


def _trace(chain: int) -> str:
    head = "\t".join(["iteration", "loglik", "if2_perturbed_loglik", *PARAMS])
    body = [
        "\t".join([str(i), "NA", str(-200.0 + i - chain),
                   *[str(0.1 * (k + 1) + 0.001 * i + chain) for k in range(len(PARAMS))]])
        for i in range(ROWS)
    ]
    return "\n".join(["# camdl 0.9.0", head, *body]) + "\n"


@pytest.fixture
def run_id(tmp_path, monkeypatch):
    kit = StoreKit.create(tmp_path / "camdl-store")
    monkeypatch.setenv("CAMDL_STORE", str(kit.root))
    problem = kit.problem(name="if2-live")
    leaf = kit.fit_run(
        problem, algorithm="if2", status="running", meta=None,
        method={"chains": 2, "iterations": 100},
        fit_toml="[estimate]\n" + "".join(f"{p} = {{}}\n" for p in PARAMS),
    )
    for c in range(2):
        tp = leaf / f"chain_{c}" / "parameter_traces.tsv"
        tp.parent.mkdir(parents=True)
        tp.write_text(_trace(c))
    kit.beat(leaf, phase="if2", step=ROWS, total=100)
    return problem.name


def _client() -> TestClient:
    from camdl_scope.api.app import app
    return TestClient(app)


def test_a_running_if2_fit_is_listed_with_its_declared_parameters(run_id):
    runs = _client().get("/api/runs").json()
    run = next(r for r in runs if r["run_id"] == run_id)
    assert run["chain_ids"] == [0, 1]
    assert run["max_iter"] == ROWS - 1
    assert _client().get(f"/api/runs/{run_id}").json()["estimated"] == PARAMS


def test_if2_traces_return_every_row_from_iteration_zero(run_id):
    body = _client().get(f"/api/runs/{run_id}/traces").json()
    by_param = {t["param"]: t for t in body["traces"]}
    assert set(by_param) == {*PARAMS, "if2_perturbed_loglik"}  # loglik is all NA: no panel
    assert not body["all_warmup"]
    for t in by_param.values():
        assert sorted(s["chain"] for s in t["series"]) == [0, 1]
        for s in t["series"]:
            assert s["iters"] == list(range(ROWS))
    chain1 = next(s for s in by_param["beta"]["series"] if s["chain"] == 1)
    assert chain1["values"][0] == pytest.approx(1.1)


def test_if2_pair_draws_are_every_iteration_of_every_chain(run_id):
    """The pair plot pools every iteration of every chain, untrimmed, with the
    perturbed log-likelihood to pair against; the all-NA clean `loglik` is not
    offered, since it would drop every row of the aligned draws."""
    d = _client().get(f"/api/runs/{run_id}/draws?max_draws=5000").json()
    assert d["params"] == PARAMS
    assert d["objectives"] == ["if2_perturbed_loglik"]
    n_rows = _trace(0).count("\n") - 2  # the comment and header lines
    assert d["n_draws"] == 2 * n_rows
    assert sorted(set(d["chain"])) == [0, 1]


def test_if2_pair_and_traces_take_the_same_chain_and_warm_up_controls(run_id):
    """With no slider set, every iteration is shown and the cutoff reported is
    the first one; a slider value trims the start of each search; a chain
    include-list restricts both views, as for a sampler."""
    c = _client()
    d = c.get(f"/api/runs/{run_id}/draws?max_draws=5000").json()
    t = c.get(f"/api/runs/{run_id}/traces?max_points=4000").json()
    assert d["warmup_cutoff"] == 0 and t["warmup_cutoff"] == 0
    half = c.get(f"/api/runs/{run_id}/draws?max_draws=5000&warmup_pct=50").json()
    assert 0 < half["n_draws"] < d["n_draws"]
    one = c.get(f"/api/runs/{run_id}/draws?max_draws=5000&chains=1").json()
    assert set(one["chain"]) == {1}
    one_t = c.get(f"/api/runs/{run_id}/traces?max_points=4000&chains=1").json()
    assert all(s["chain"] == 1 for tr in one_t["traces"] for s in tr["series"])


def test_if2_progress_ranks_chains_by_recent_perturbed_loglik(run_id):
    """Each chain's current log-likelihood is the mean of its last `window`
    perturbed values, chains leader first; its estimates are the last row."""
    d = _client().get(f"/api/runs/{run_id}/if2-progress").json()
    w = d["window"]
    assert d["params"] == PARAMS and d["n_iterations"] == 100
    assert [c["chain"] for c in d["chains"]] == [0, 1]  # chain 0 is 1 nat ahead at every row
    lead, second = d["chains"]
    recent = [-200.0 + i for i in range(ROWS - w, ROWS)]
    assert lead["recent_mean"] == pytest.approx(sum(recent) / w)
    assert lead["recent_n"] == w and lead["iteration"] == ROWS - 1
    assert lead["behind_leader"] == 0 and second["behind_leader"] == pytest.approx(1.0)
    assert second["estimates"]["beta"] == pytest.approx(0.1 + 0.001 * (ROWS - 1) + 1)


def test_if2_progress_is_only_for_if2_runs(tmp_path, monkeypatch):
    from tests.storekit import StoreKit
    kit = StoreKit.create(tmp_path / "camdl-store")
    monkeypatch.setenv("CAMDL_STORE", str(kit.root))
    problem = kit.problem(name="mh-only")
    kit.fit_run(problem, algorithm="mh")
    assert _client().get(f"/api/runs/{problem.name}/if2-progress").status_code == 404


def test_if2_traces_overlay_clean_loglik_from_diagnostics_tsv(tmp_path, monkeypatch):
    """When `parameter_traces.tsv` has NA for `loglik`, /traces overlays the
    periodic clean-PF `loglik` series from `diagnostics.tsv` and applies the
    same `chains=` and `warmup_pct=` filters."""
    kit = StoreKit.create(tmp_path / "camdl-store")
    monkeypatch.setenv("CAMDL_STORE", str(kit.root))
    problem = kit.problem(name="if2-clean-overlay")
    leaf = kit.fit_run(
        problem, algorithm="if2", status="completed",
        method={"chains": 2, "iterations": ROWS},
        estimated=PARAMS,
        fit_toml="[estimate]\n" + "".join(f"{p} = {{}}\n" for p in PARAMS),
    )
    for c in range(2):
        tp = leaf / f"chain_{c}" / "parameter_traces.tsv"
        tp.parent.mkdir(parents=True)
        tp.write_text(_trace(c))

    (leaf / "diagnostics.tsv").write_text(
        "# camdl 0.9.0\n"
        "chain\titeration\tloglik\tif2_perturbed_loglik\n"
        "0\t0\t-190.0\t-200.0\n"
        "0\t10\t-182.0\t-190.0\n"
        "0\t20\t-176.0\t-180.0\n"
        "0\t29\t-172.0\t-171.0\n"
        "1\t0\t-191.0\t-201.0\n"
        "1\t10\t-183.0\t-191.0\n"
        "1\t20\t-177.0\t-181.0\n"
        "1\t29\t-173.0\t-172.0\n"
    )

    client = _client()
    full = client.get(f"/api/runs/{problem.name}/traces").json()
    by_param = {t["param"]: t for t in full["traces"]}
    assert "loglik" in full["params"]
    assert "loglik" in by_param
    ll_by_chain = {s["chain"]: s for s in by_param["loglik"]["series"]}
    assert sorted(ll_by_chain) == [0, 1]
    assert ll_by_chain[0]["iters"] == [0, 10, 20, 29]
    assert ll_by_chain[0]["values"] == pytest.approx([-190.0, -182.0, -176.0, -172.0])

    # Chain filter restricts the overlaid clean-PF loglik too.
    one = client.get(f"/api/runs/{problem.name}/traces?chains=1").json()
    ll_one = next(t for t in one["traces"] if t["param"] == "loglik")
    assert [s["chain"] for s in ll_one["series"]] == [1]

    # Warmup slider trims early clean-PF points just like the parameter traces.
    trimmed = client.get(f"/api/runs/{problem.name}/traces?warmup_pct=50").json()
    cutoff = trimmed["warmup_cutoff"]
    assert cutoff > 10
    ll_trim = next(t for t in trimmed["traces"] if t["param"] == "loglik")
    for s in ll_trim["series"]:
        assert s["iters"] == [20, 29]
        assert all(it >= cutoff for it in s["iters"])


def test_if2_diagnostics_for_running_if2_with_only_streamed_traces(run_id):
    """A running IF2 fit with only streamed parameter traces still answers
    /if2-diagnostics cleanly with live spread and null post-hoc artifacts."""
    r = _client().get(f"/api/runs/{run_id}/if2-diagnostics")
    assert r.status_code == 200
    body = r.json()
    assert body["run_id"] == run_id
    assert body["n_chains"] == 2
    assert body["n_iter"] == 100
    assert body["gate_verdict"] is None
    assert body["best_loglik"] is None
    assert body["best_chain"] is None
    assert body["chain_evals"] == []
    assert body["dt_check"] is None
    assert body["cooling"] is None
    assert body["findings"] == []
    assert body["particle_health"]["method"] == "if2"

    params = {p["name"]: p for p in body["params"]}
    assert list(params) == PARAMS
    assert params["beta"]["a_hat"] is None
    assert params["beta"]["a_hat_text"] is None
    assert params["beta"]["spread_lo"] == pytest.approx(0.1 + 0.001 * (ROWS - 1))
    assert params["beta"]["spread_hi"] == pytest.approx(1.1 + 0.001 * (ROWS - 1))
