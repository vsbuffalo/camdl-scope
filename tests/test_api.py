"""API tests — the typed JSON projection of the run store.

Each test points ``CAMDL_STORE`` at a freshly-built golden store *before*
importing the FastAPI app (so ``current_store()`` reads it) and drives the app
through Starlette's ``TestClient``. The golden store carries the full
``docs``/``schema`` sidecar, so these assert the doc-labelled posterior contract
the first frontend screen (a forest plot) depends on.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient

from tests.fixtures.make_golden_store import (
    DEFAULT_PREDICT,
    FIT_META,
    FIT_TOML,
    KEYED_OPTIONS,
    KEYED_PREDICT,
    PARAM_NAMES,
    RUN_DIR,
    build,
    leaf_path,
)
from tests.storekit import BUILD, PREDICTION_REQUESTS


@pytest.fixture
def client(tmp_path, monkeypatch):
    """A TestClient over the app, pointed at a golden store in ``tmp_path``."""
    build(tmp_path)
    monkeypatch.setenv("CAMDL_STORE", str(tmp_path))
    # current_store() reads the env fresh per request, so importing once is fine.
    from camdl_scope.api.app import app

    return TestClient(app)


def test_health_sees_the_store(client):
    r = client.get("/api/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["runs"] == 1
    assert "discovery_error" not in body


def test_health_names_why_discovery_failed(client, tmp_path):
    """An invocation record this build cannot read fails every run listing;
    health stays 200 but says why, rather than reporting an empty store."""
    inv = next((tmp_path / ".invocations").glob("*.json"))
    inv.write_text(inv.read_text().replace('"format": 2', '"format": 99', 1))
    body = client.get("/api/health").json()
    assert body["runs"] == 0
    assert "format 99" in body["discovery_error"]


def test_list_runs_one_documented_run(client):
    r = client.get("/api/runs")
    assert r.status_code == 200
    runs = r.json()
    assert len(runs) == 1
    run = runs[0]
    assert run["run_id"] == RUN_DIR
    # target_sweeps rides on the summary (from fit.toml) so the run bar can draw a
    # completion fraction against max_iter even without a progress.json heartbeat.
    assert run["target_sweeps"] == 600  # FIT_TOML: sweeps = 600
    assert run["max_iter"] is not None
    assert run["has_docs"] is True
    assert run["n_params"] == 6
    assert run["n_chains"] == 2
    # The real chain ids, ascending — the chain selector keys off these rather
    # than synthesizing 0..n-1 (a store may number chains from 1).
    assert run["chain_ids"] == [0, 1]
    assert run["status"] == "done"
    assert run["algorithm"] == "pgas"
    assert run["backend"] == "chain_binomial"


def test_run_detail_schema_streams_and_dimensions(client):
    runs = client.get("/api/runs").json()
    run_id = runs[0]["run_id"]
    r = client.get(f"/api/runs/{run_id}")
    assert r.status_code == 200
    detail = r.json()

    streams = {s["name"]: s for s in detail["streams"]}
    assert "cases" in streams
    assert streams["cases"]["index_dims"] == ["patch"]
    assert streams["cases"]["likelihood"] == "neg_binomial"

    dims = {d["name"]: d for d in detail["dimensions"]}
    assert "patch" in dims
    assert dims["patch"]["levels"] == ["Bo", "Bombali"]

    assert detail["available_streams"] == ["cases"]
    assert detail["target_sweeps"] == 600
    assert detail["estimated"] == [
        "beta", "sigma", "gamma", "rho", "k_raw_Bo", "k_raw_Bombali",
    ]


def test_run_detail_lists_predicts_default_first(client):
    """Each prediction is a result inside the run; the detail lists the run's
    two free-forward predictions in folder order, the first shown."""
    detail = client.get(f"/api/runs/{RUN_DIR}").json()
    default, keyed = DEFAULT_PREDICT, KEYED_PREDICT
    assert [(p["key"], p["default"]) for p in detail["predicts"]] == [
        (default, True), (keyed, False),
    ]
    assert detail["predicts"][1]["options"] == {
        "requests": PREDICTION_REQUESTS["free_forward"], **KEYED_OPTIONS}
    assert detail["predict"] == default


def test_predictive_reads_the_selected_predict(client):
    keyed = KEYED_PREDICT
    times = lambda body: {p["time"] for p in body["predictive"]}  # noqa: E731
    default = client.get(f"/api/runs/{RUN_DIR}/predictive/cases")
    picked = client.get(f"/api/runs/{RUN_DIR}/predictive/cases", params={"predict": keyed})
    assert default.status_code == picked.status_code == 200
    # The fixture's keyed predict runs to t=28, the default to t=18.
    assert max(times(default.json())) == 18
    assert max(times(picked.json())) == 28
    assert client.get(f"/api/runs/{RUN_DIR}", params={"predict": keyed}).json()[
        "predict"] == keyed


def test_unknown_predict_is_404_not_the_default(client):
    """A key this run has no predict under — another run's, say — must not be
    answered with this run's default, which would plot the wrong run."""
    bogus = "000000000000"
    assert client.get(f"/api/runs/{RUN_DIR}", params={"predict": bogus}).status_code == 404
    r = client.get(f"/api/runs/{RUN_DIR}/predictive/cases", params={"predict": bogus})
    assert r.status_code == 404


def test_run_detail_404(client):
    r = client.get("/api/runs/does-not-exist")
    assert r.status_code == 404


def test_posterior_doc_labelled_params(client):
    runs = client.get("/api/runs").json()
    run_id = runs[0]["run_id"]
    r = client.get(f"/api/runs/{run_id}/posterior", params={"warmup_pct": 50})
    assert r.status_code == 200
    body = r.json()

    assert body["warmup_pct"] == 50
    assert body["n_tail"] > 0
    params = {p["name"]: p for p in body["params"]}
    estimated = [p["name"] for p in body["params"] if not p["is_objective"]]
    objectives = [p["name"] for p in body["params"] if p["is_objective"]]
    assert estimated == [
        "beta", "sigma", "gamma", "rho", "k_raw_Bo", "k_raw_Bombali",
    ]
    # The pooled objectives close the forest (Stan's lp__) — flagged, prior-free,
    # and sourced as "derived", never mixed in with the estimands.
    assert objectives == ["log_posterior", "log_likelihood"]
    for o in objectives:
        assert params[o]["prior"] is None
        assert params[o]["symbol"] is None
        assert params[o]["source"] == "derived"

    beta = params["beta"]
    assert beta["symbol"] == "β"
    assert beta["reference"] == "Anderson & May 1991"
    assert "transmission" in beta["description"]
    assert beta["prior"] == "LogNormal(μ=-0.6, σ=0.4)"
    assert beta["source"] == "fit_toml"

    # Expanded coordinate resolves to its base (k_raw) doc block.
    k_bo = params["k_raw_Bo"]
    assert k_bo["symbol"] == "k"
    assert k_bo["prior"] == "Normal(μ=0, σ=1)"
    assert k_bo["bounds"] == [-5.0, 5.0]

    # rho is documented but has no @ref.
    assert params["rho"]["symbol"] == "ρ"
    assert params["rho"]["reference"] is None
    assert params["rho"]["prior"] == "Beta(α=3, β=6)"

    # Every row (params and objectives) ships finite, ordered quantiles.
    for p in body["params"]:
        assert p["q05"] <= p["q25"] <= p["q50"] <= p["q75"] <= p["q95"]
        for key in ("mean", "sd", "q05", "q50", "q95"):
            assert isinstance(p[key], float)
    # Estimated params carry R̂/ESS from camdl's authoritative summary.
    for p in body["params"]:
        if not p["is_objective"]:
            assert p["rhat"] is not None
            assert p["ess"] is not None


def test_posterior_404(client):
    r = client.get("/api/runs/nope/posterior")
    assert r.status_code == 404


# --- Source tab: the sources stored with the fit ----------------------------


def test_source_reads_the_problems_model_and_the_runs_fit_toml(client, tmp_path):
    """The Source tab serves the problem's own ``model.camdl`` and the run's own
    ``fit.toml``, both stored with the fit, so their origin is ``leaf``."""
    model_src = "compartments { S, I, R }\nparameters { beta ~ log_normal() }\n"
    problem = leaf_path(tmp_path).parents[2]
    (problem / "model.camdl").write_text(model_src)

    r = client.get(f"/api/runs/{RUN_DIR}/source")
    assert r.status_code == 200
    body = r.json()

    model = body["model"]
    assert model["present"] is True
    assert model["origin"] == "leaf"
    assert model["text"] == model_src
    assert model["html"]  # highlighted, non-empty

    assert body["fit_toml"]["present"] is True
    assert body["fit_toml"]["origin"] == "leaf"
    assert body["fit_toml"]["text"] == FIT_TOML
    assert body["model_identity"] == FIT_META["model_identity"]


def test_source_missing_model_reads_as_absent(client, tmp_path):
    """No other copy is looked for: without the problem's ``model.camdl`` the
    model reads ``present: false``, still from the fit's own folder."""
    (leaf_path(tmp_path).parents[2] / "model.camdl").unlink()
    model = client.get(f"/api/runs/{RUN_DIR}/source").json()["model"]
    assert model["present"] is False
    assert model["origin"] == "leaf"


def test_source_404(client):
    r = client.get("/api/runs/nope/source")
    assert r.status_code == 404


# --- Chain selector: drop a stuck chain from draws/traces/diagnostics --------


def test_draws_chain_filter_pools_only_selected(client):
    """`?chains=0` pools draws from chain 0 only — every row carries chain 0."""
    full = client.get(f"/api/runs/{RUN_DIR}/draws?warmup_pct=0").json()
    assert set(full["chain"]) == {0, 1}  # golden store has 2 chains

    one = client.get(f"/api/runs/{RUN_DIR}/draws?warmup_pct=0&chains=0").json()
    assert set(one["chain"]) == {0}
    assert one["n_draws"] < full["n_draws"]


def test_traces_chain_filter_drops_series(client):
    """`?chains=1` leaves each parameter with a single chain-1 series."""
    r = client.get(f"/api/runs/{RUN_DIR}/traces?chains=1")
    assert r.status_code == 200
    for pt in r.json()["traces"]:
        assert [s["chain"] for s in pt["series"]] == [1]


def test_diagnostics_chain_filter_recomputes_live(client):
    """Dropping to one chain forces the live arviz path (camdl's all-chain
    summary can't be recomputed for a subset), so `source` is `live`, `n_chains`
    is 1, and R̂ — undefined for a single chain — comes back null."""
    r = client.get(f"/api/runs/{RUN_DIR}/diagnostics?chains=0")
    assert r.status_code == 200
    body = r.json()
    assert body["n_chains"] == 1
    assert body["source"] == "live"
    assert all(p["rhat"] is None for p in body["params"])


def test_chain_filter_unknown_ids_fall_back_to_all(client):
    """A selection that would keep nothing (all ids unknown) is treated as
    "all" — a request can never blank the run."""
    full = client.get(f"/api/runs/{RUN_DIR}/draws?warmup_pct=0").json()
    bogus = client.get(f"/api/runs/{RUN_DIR}/draws?warmup_pct=0&chains=99").json()
    assert bogus["n_draws"] == full["n_draws"]
    assert set(bogus["chain"]) == {0, 1}


# --- A warming chain must not suppress diagnostics for the ready ones --------


def _chain_buffer(cid: int, n: int):
    """A minimal ChainBuffer carrying `n` sweeps (0..n-1) for _drop_warming."""
    from camdl_scope.state import ChainBuffer

    buf = ChainBuffer(cid=cid, path=Path("x"))
    buf.iters = np.arange(n, dtype=np.int64)
    return buf


def test_drop_warming_chains_prunes_empty_and_short():
    """Chains with fewer than the arviz floor of post-cutoff draws are dropped;
    the ready ones remain, so a rectangular array can still be built."""
    from camdl_scope.api.routes import _drop_warming_chains

    rs = SimpleNamespace(
        chains={0: _chain_buffer(0, 500), 1: _chain_buffer(1, 500),
                2: _chain_buffer(2, 500), 3: _chain_buffer(3, 0)},
    )
    dropped = _drop_warming_chains(rs, cutoff=250)
    assert dropped == 1
    assert set(rs.chains) == {0, 1, 2}


def test_drop_warming_chains_noop_when_none_ready():
    """If no chain clears the floor, leave the run untouched so the usual
    "no draws yet" path applies rather than blanking it."""
    from camdl_scope.api.routes import _drop_warming_chains

    rs = SimpleNamespace(chains={0: _chain_buffer(0, 2), 1: _chain_buffer(1, 2)})
    assert _drop_warming_chains(rs, cutoff=0) == 0  # 2 draws each < floor of 4
    assert set(rs.chains) == {0, 1}


def test_diagnostics_survive_a_warming_chain(client, tmp_path):
    """A run with 2 full chains and a 3rd that has produced no draws (header
    only) must still return R̂/ESS — computed over the 2 ready chains — instead
    of the empty ``n_tail=0`` the whole-run short-circuit used to yield. The
    warming chain is reported via ``n_chains_warming``."""
    _add_warming_chain(tmp_path)

    body = client.get(f"/api/runs/{RUN_DIR}/diagnostics?warmup_pct=50").json()
    assert body["n_chains"] == 2  # the two chains with draws
    assert body["source"] == "live"  # a dropped chain forces the live path
    assert body["n_tail"] > 0
    assert len(body["params"]) > 0
    assert any(p["rhat"] is not None for p in body["params"])
    # The golden store's run has stopped, so a chain that never wrote a draw is
    # DEAD, not warming — reporting it as warming tells the reader to wait for
    # draws that will never arrive (see _dead_chain_ids).
    assert body["n_chains_dead"] == 1
    assert body["dead_chain_ids"] == [2]
    assert body["n_chains_warming"] == 0


def test_zero_draw_chain_is_warming_not_dead_while_the_run_is_live(
    client, tmp_path, monkeypatch
):
    """The same header-only chain in a RUNNING fit is still starting up. Only
    the run's status separates the two readings."""
    from camdl_scope.api import routes as routes_mod
    from camdl_scope.state import Status

    _add_warming_chain(tmp_path)
    monkeypatch.setattr(
        routes_mod, "_dead_chain_ids",
        lambda rs: [] if rs.status in (Status.RUNNING, Status.WARMING)
        else sorted(c for c, b in rs.chains.items() if b.n == 0),
    )
    body = client.get(f"/api/runs/{RUN_DIR}/diagnostics?warmup_pct=50").json()
    assert body["n_chains_dead"] + body["n_chains_warming"] == 1


def _add_warming_chain(tmp_path):
    """Add a header-only (zero-draw) 3rd chain to the golden run — the reader
    leaves its ``aux`` empty, reproducing a chain still in burn-in."""
    header = "\t".join(["sweep", *PARAM_NAMES, "log_likelihood", "log_posterior"])
    warming = leaf_path(tmp_path) / "chain_2" / "trace.tsv"
    warming.parent.mkdir(parents=True, exist_ok=True)
    warming.write_text(header + "\n")


def test_draws_objectives_survive_a_warming_chain(client, tmp_path):
    """A warming chain carries no aux columns, so gating objectives on *every*
    chain used to drop log_posterior/log_likelihood from the pair plot entirely.
    They must stay available — gated only on the chains that produced draws."""
    _add_warming_chain(tmp_path)
    body = client.get(f"/api/runs/{RUN_DIR}/draws?warmup_pct=50").json()
    assert body["objectives"] == ["log_posterior", "log_likelihood"]
    # And the pooled objective columns are populated (from the 2 real chains).
    assert len(body["draws"]["log_posterior"]) == body["n_draws"] > 0


# --- Upstream ESS/iteration + ESS/second (thinning-invariant) ----------------


def test_efficiency_metrics_formula_and_thinning_invariance():
    """`_efficiency_metrics` mirrors camdl's `fit summary`: min-param ESS over
    (n_samples × thin) and over wall-clock, keyed off the slowest parameter — and
    invariant to thinning ((500 draws, thin 1) == (50 draws, thin 10))."""
    from camdl_scope.api.routes import _efficiency_metrics
    from camdl_scope.state import ChainSummary

    def summ(thin, wall):
        return ChainSummary(
            stage="posterior", n_chains=2, rhat={},
            ess={"beta": 145.0, "sigma": 300.0},  # min ESS is 145
            ess_per_chain={}, thin=thin, wall_time_secs=wall,
        )

    epi, eps = _efficiency_metrics(summ(1, 11.8), n_samples=500)
    assert epi == pytest.approx(145.0 / 500)  # 0.290 per raw iteration
    assert eps == pytest.approx(145.0 / 11.8)  # 12.29 per second

    # 50 kept draws × thin 10 == the SAME 500 raw iterations → identical ESS/iter.
    epi_thinned, _ = _efficiency_metrics(summ(10, 5.0), n_samples=50)
    assert epi_thinned == pytest.approx(epi)

    # No summary, no usable ESS, or no wall-clock → graceful None.
    assert _efficiency_metrics(None, 500) == (None, None)
    empty = ChainSummary(stage="", n_chains=0, rhat={}, ess={}, ess_per_chain={})
    assert _efficiency_metrics(empty, 500) == (None, None)
    _, eps_nowall = _efficiency_metrics(summ(1, None), n_samples=500)
    assert eps_nowall is None


def test_diagnostics_report_ess_per_iter_from_summary(client):
    """The golden run's authoritative summary yields a run-level ESS/iteration
    (no execution.json → ESS/second stays None)."""
    body = client.get(f"/api/runs/{RUN_DIR}/diagnostics?warmup_pct=50").json()
    assert body["ess_per_iter"] is not None and body["ess_per_iter"] > 0
    assert body["ess_per_sec"] is None  # golden fixture writes no execution.json


def test_diagnostics_ess_per_iter_honors_thin_and_walltime(client, tmp_path):
    """Reading `thin` from the summary and `wall_time_seconds` from execution.json:
    thinning ×10 makes ESS/iteration 10× smaller (same raw iterations per kept
    draw), and ESS/second appears once wall-clock is recorded."""
    import json as _json

    seed = leaf_path(tmp_path)
    summ_path = seed / "pgas_summary.json"
    summary = _json.loads(summ_path.read_text())

    summary["thin"] = 1
    summ_path.write_text(_json.dumps(summary))
    base = client.get(f"/api/runs/{RUN_DIR}/diagnostics").json()["ess_per_iter"]

    summary["thin"] = 10
    summ_path.write_text(_json.dumps(summary))
    (seed / "execution.json").write_text(
        _json.dumps({"schema": "camdl.execution/v1", "wall_time_seconds": 8.0})
    )
    thinned = client.get(f"/api/runs/{RUN_DIR}/diagnostics").json()

    assert thinned["ess_per_iter"] == pytest.approx(base / 10)
    assert thinned["ess_per_sec"] is not None and thinned["ess_per_sec"] > 0


def test_diagnostics_live_ess_per_iter_while_running(client, tmp_path):
    """A still-sampling run (no authoritative summary) still reports an
    ESS/iteration — a live arviz estimate over the post-warm-up tail — so the
    efficiency strip isn't blank during monitoring. ESS/second stays absent (no
    final wall-clock)."""
    seed = leaf_path(tmp_path)
    (seed / "pgas_summary.json").unlink()  # drop the summary → looks live
    (seed / "diagnostics.json").unlink(missing_ok=True)

    body = client.get(f"/api/runs/{RUN_DIR}/diagnostics?warmup_pct=50").json()
    assert body["source"] == "live"
    assert body["ess_per_iter"] is not None and body["ess_per_iter"] > 0
    assert body["ess_per_sec"] is None


def test_diagnostics_read_nuts_summary(client, tmp_path):
    """The path is method-agnostic: nuts writes `nuts_summary.json` with the same
    rhat/ess/thin keys, and the watcher must read it (it previously only looked
    for pgas/pmmh). Renaming the golden summary is enough to exercise it."""
    seed = leaf_path(tmp_path)
    (seed / "pgas_summary.json").rename(seed / "nuts_summary.json")

    body = client.get(f"/api/runs/{RUN_DIR}/diagnostics?warmup_pct=50").json()
    assert body["source"] == "camdl"  # summary found → authoritative
    assert body["ess_per_iter"] is not None and body["ess_per_iter"] > 0


def test_efficiency_is_withheld_when_an_assessed_param_has_no_ess():
    """camdl-scope#4: filtering out a null ESS took the minimum over the
    CONVERGED parameters only, so the metric IMPROVED as the fit got worse. A
    parameter with a finite R̂ and no ESS means "chains disagree" — the blank is
    the diagnosis, and the minimum is unreportable."""
    from camdl_scope.api.routes import _efficiency_metrics, _min_ess
    from camdl_scope.state import ChainSummary

    # tau was assessed (R̂ 2.6) and has no ESS -> unreportable, tau named.
    bad = ChainSummary(
        stage="pgas", n_chains=4,
        rhat={"beta": 1.01, "tau": 2.6},
        ess={"beta": 559.0, "tau": None},
        ess_per_chain={}, thin=1, wall_time_secs=10.0,
    )
    assert _min_ess(bad) == (None, ["tau"])
    assert _efficiency_metrics(bad, 500) == (None, None)

    # The same fit improved: tau now reports, so the minimum is stateable — and
    # it is WORSE than the old filtered number, which is the whole point.
    good = ChainSummary(
        stage="pgas", n_chains=4,
        rhat={"beta": 1.01, "tau": 1.02},
        ess={"beta": 559.0, "tau": 73.0},
        ess_per_chain={}, thin=1, wall_time_secs=10.0,
    )
    min_ess, missing = _min_ess(good)
    assert missing == [] and min_ess == pytest.approx(73.0)


def test_unassessed_param_does_not_withhold_but_still_bounds_the_minimum():
    """A parameter with no finite R̂ was never assessable across chains (a
    constant column, or an excluded-chains view), so it must not trigger the
    withholding — otherwise every filtered view loses its efficiency line."""
    from camdl_scope.api.routes import _min_ess
    from camdl_scope.state import ChainSummary

    s = ChainSummary(
        stage="pgas", n_chains=1,
        rhat={"beta": 1.01, "const": None},
        ess={"beta": 559.0, "const": 12.0},
        ess_per_chain={}, thin=1,
    )
    min_ess, missing = _min_ess(s)
    assert missing == []           # `const` has no R̂ -> not evidence of disagreement
    assert min_ess == pytest.approx(12.0)  # but its ESS still bounds the run


def _run_with_divergences(div_by_chain: dict[int, np.ndarray], n_par: int = 60):
    """A two-param RunState whose chains carry the given per-sweep divergence
    flags. A chain whose entry is ``None`` writes no divergence column at all."""
    from camdl_scope.state import Backend, ChainBuffer, RunMeta, RunState

    meta = RunMeta(run_id="d", problem_dir=Path("/tmp"), leaf_dir=Path("/tmp"), chain_paths={},
                   model="m", algorithm="nuts", backend=Backend.ODE,
                   estimated=["a", "b"], target_sweeps=None, declared_burn_in=None)
    rs = RunState(meta=meta)
    for cid, div in div_by_chain.items():
        buf = ChainBuffer(cid=cid, path=Path("/tmp"))
        buf.iters = np.arange(n_par)
        buf.values = {"a": np.linspace(0, 1, n_par), "b": np.linspace(1, 2, n_par)}
        if div is not None:
            buf.aux = {"n_divergent": div}
        rs.chains[cid] = buf
    return meta, rs


def test_divergence_flag_is_thinned_with_the_draws_it_labels():
    """The flag must survive thinning ROW-ALIGNED with the draws. If the two
    were sampled separately the scatter would colour the wrong points, and
    over-sampling divergences would inflate their apparent density in an
    alpha-blended cloud — the one comparison the overlay exists to support."""
    from camdl_scope.api import routes

    div = np.zeros(60, dtype=np.int64)
    div[::3] = 1  # every third sweep diverges -> a stable 1/3 rate under thinning
    meta, rs = _run_with_divergences({1: div})
    s = routes._build_draws(meta, rs, cutoff=0, max_draws=15)

    assert len(s.divergent) == len(s.chain) == 15
    assert s.n_divergent_draws == 20  # true total, over all 60 retained draws
    # Row-aligned: every flagged row is one whose 'a' value came from a
    # divergent sweep, checked against the source column rather than the count.
    a_div = {round(v, 9) for v in np.linspace(0, 1, 60)[div > 0]}
    for value, flag in zip(s.cols["a"], s.divergent, strict=True):
        assert (round(float(value), 9) in a_div) == flag


def test_no_divergence_column_reports_none_not_zero():
    """An MH/ODE fit writes no divergence column. Reporting 0 would claim a
    clean run; None lets the UI hide the control instead."""
    from camdl_scope.api import routes

    meta, rs = _run_with_divergences({1: None})
    s = routes._build_draws(meta, rs, cutoff=0, max_draws=50)
    assert s.n_divergent_draws is None
    assert s.divergent == []


def test_a_chain_that_never_logged_divergences_does_not_vote_zero():
    """One silent chain must not be filled with zeros and pooled — that would
    report 'nothing diverged here' about a chain that never said."""
    from camdl_scope.api import routes

    meta, rs = _run_with_divergences({1: np.ones(60, dtype=np.int64), 2: None})
    s = routes._build_draws(meta, rs, cutoff=0, max_draws=50)
    assert s.n_divergent_draws is None


def test_log_axis_follows_the_declared_prior_not_the_draws():
    """The model decides the scale, not the sample. A LogNormal coordinate is
    drawn on log however narrow its posterior turns out; a Beta proportion
    stays linear however wide. Deriving from observed spread instead made the
    axis depend on the display's point cap and let a parameter silently change
    scale as a live fit accumulated draws."""
    from camdl_scope.api import routes
    from camdl_scope.state import (
        Backend, ChainBuffer, PriorFamily, PriorSpec, RunMeta, RunState,
    )

    rng = np.random.default_rng(0)
    n = 4000
    names = ["wide_log", "narrow_log", "wide_beta", "spans_zero_log"]
    meta = RunMeta(run_id="l", problem_dir=Path("/tmp"), leaf_dir=Path("/tmp"), chain_paths={},
                   model="m", algorithm="nuts", backend=Backend.ODE,
                   estimated=names, target_sweeps=None, declared_burn_in=None)
    rs = RunState(meta=meta)
    buf = ChainBuffer(cid=1, path=Path("/tmp"))
    buf.iters = np.arange(n)
    buf.values = {
        "wide_log": 10.0 ** rng.uniform(-6, -1, n),    # many decades
        "narrow_log": rng.lognormal(0.0, 0.02, n),     # far under a decade
        "wide_beta": rng.beta(0.2, 0.2, n),            # wide, but a proportion
        "spans_zero_log": rng.normal(0.0, 1.0, n),     # log prior, non-positive draws
    }
    rs.chains[1] = buf
    rs.priors = {
        "wide_log": PriorSpec(param="wide_log", family=PriorFamily.LOGUNIFORM),
        "narrow_log": PriorSpec(param="narrow_log", family=PriorFamily.LOGNORMAL),
        "wide_beta": PriorSpec(param="wide_beta", family=PriorFamily.BETA),
        "spans_zero_log": PriorSpec(param="spans_zero_log", family=PriorFamily.LOGNORMAL),
    }
    # Narrow spread does not demote a log coordinate; wide spread does not
    # promote a linear one; a non-positive draw excludes it whatever the prior.
    picks = {
        cap: routes._build_draws(meta, rs, cutoff=0, max_draws=cap).log_scale
        for cap in (50, 200, 800, 5000)
    }
    assert all(v == ["wide_log", "narrow_log"] for v in picks.values()), picks


def test_bounded_flat_prior_gets_a_normalised_uniform_band():
    """A flat prior WITH bounds is a proper Uniform, and its band is the only
    prior information such a parameter carries — it shows the region the
    parameter was allowed to occupy. Skipping every flat prior left those
    diagonals with no prior at all. The density must integrate to 1: the
    diagonal compares it against posterior bars in probability-mass units, and
    log_prior_density returns an unnormalised constant for FLAT."""
    from camdl_scope.api import routes
    from camdl_scope.state import PriorFamily, PriorSpec, RunMeta, RunState
    from camdl_scope.state import Backend

    meta = RunMeta(run_id="f", problem_dir=Path("/tmp"), leaf_dir=Path("/tmp"), chain_paths={},
                   model="m", algorithm="pgas", backend=Backend.CHAIN_BINOMIAL,
                   estimated=["bounded", "unbounded"], target_sweeps=None,
                   declared_burn_in=None)
    rs = RunState(meta=meta)
    rs.priors = {
        "bounded": PriorSpec(param="bounded", family=PriorFamily.FLAT, bounds=(2.0, 18.0)),
        "unbounded": PriorSpec(param="unbounded", family=PriorFamily.FLAT),
    }
    cols = {
        "bounded": np.linspace(4.0, 14.0, 500),
        "unbounded": np.linspace(4.0, 14.0, 500),
    }
    curves = routes._prior_curves(rs, ["bounded", "unbounded"], cols, {})

    # An improper (unbounded) flat has no density to draw.
    assert "unbounded" not in curves
    ys = [y for y in curves["bounded"].y if y > 0]
    assert ys, "bounded flat prior must produce a band"
    assert ys == pytest.approx([1.0 / 16.0] * len(ys))  # 1 / (18 - 2)


# --- Store workspace ---------------------------------------------------------


def _store_snapshot(client, timeout_s: float = 30.0):
    """Drive /api/store until the background walk publishes a snapshot."""
    import time

    deadline = time.time() + timeout_s
    body = client.get("/api/store").json()
    while body["snapshot"] is None and time.time() < deadline:
        time.sleep(0.05)
        body = client.get("/api/store").json()
    return body


def test_store_starts_a_scan_and_reports_progress(client):
    # The first call must return immediately rather than block on the walk — a
    # real store is millions of files and takes minutes.
    body = client.get("/api/store").json()
    assert body["scan"]["state"] in {"scanning", "done"}


def test_store_snapshot_projects_runs_with_their_status(client):
    body = _store_snapshot(client)
    snap = body["snapshot"]
    assert snap is not None
    assert snap["total_files"] > 0
    assert snap["total_alloc"] >= snap["total_bytes"]
    # The golden store's one run must be joined to a real status and label, not
    # left as an unreadable directory.
    assert len(snap["runs"]) == 1
    row = snap["runs"][0]
    assert row["status"] is not None
    assert row["label"]
    assert row["bytes"] > 0
    assert snap["orphan_dirs"] == 0
    assert sum(snap["status_counts"].values()) == 1


def test_store_counts_a_non_run_directory_as_an_orphan(client, tmp_path):
    # Debris the watcher cannot open must be visible AS debris; folding it into
    # the run list with a blank status is how a store hides junk.
    (tmp_path / BUILD / "fit" / "not-a-run-deadbeef").mkdir()
    client.post("/api/store/rescan")
    snap = _store_snapshot(client)["snapshot"]
    assert snap["orphan_dirs"] == 1
    orphans = [r for r in snap["runs"] if r["status"] is None]
    assert [r["run_id"] for r in orphans] == ["not-a-run-deadbeef"]


def test_store_kinds_roll_up_by_filename(client):
    snap = _store_snapshot(client)["snapshot"]
    names = {k["name"] for k in snap["kinds"]}
    assert "trace.tsv" in names
    assert sum(k["files"] for k in snap["kinds"]) <= snap["total_files"]


def test_store_rescan_is_idempotent_and_keeps_serving(client):
    _store_snapshot(client)
    r = client.post("/api/store/rescan")
    assert r.status_code == 200
    # The previous snapshot stays served while a new walk runs.
    assert r.json()["scan"]["state"] in {"scanning", "done"}


def _set_burn_in(tmp_path, burn_in: int) -> None:
    toml = leaf_path(tmp_path) / "method.toml"
    toml.write_text(toml.read_text().replace("burn_in = 300", f"burn_in = {burn_in}"))


def test_warm_up_defaults_to_the_declared_burn_in(client, tmp_path):
    """camdl computes R-hat, ESS and its verdict after the fit's declared
    burn_in. A viewer cutting elsewhere by default reported a different ESS
    beside camdl's (bulk-ESS 388 at half of each chain, where camdl, at
    burn_in 1000 of 3000, reported 473 and a converged fit)."""
    _set_burn_in(tmp_path, 150)
    detail = client.get(f"/api/runs/{RUN_DIR}").json()
    assert detail["declared_burn_in"] == 150
    for path in ("diagnostics", "posterior", "traces", "prior-posterior"):
        body = client.get(f"/api/runs/{RUN_DIR}/{path}").json()
        assert body["warmup_cutoff"] == 150, path
        assert body.get("warmup_pct") is None, path
    # The slider still overrides it.
    moved = client.get(f"/api/runs/{RUN_DIR}/diagnostics", params={"warmup_pct": 50}).json()
    assert moved["warmup_cutoff"] != 150 and moved["warmup_pct"] == 50


def test_camdls_empty_verdict_is_its_all_clear_not_ours(client):
    """A stage summary with no findings is camdl's verdict that the fit is
    clean. It used to be read as "no verdict", and the viewer's own findings
    (at its own warm-up) were shown under the "camdl · verdict" header."""
    body = client.get(f"/api/runs/{RUN_DIR}/diagnostics").json()
    assert body["source"] == "camdl"
    assert [(f["kind"], f["severity"]) for f in body["findings"]] == [("ok", "info")]
    assert "camdl" in body["findings"][0]["headline"]


def test_predictive_carries_the_fits_convergence(client):
    """camdl.predictive/v3 names the producing fit's worst R-hat and ESS
    ``fit_rhat_max`` / ``fit_ess_min``. Reading the pre-v3 names left the
    Predictive tab's convergence badge blank on every current predict."""
    body = client.get(f"/api/runs/{RUN_DIR}/predictive/cases").json()
    assert body["rhat_max"] == pytest.approx(1.01)
    assert body["ess_min"] == pytest.approx(480)


def test_diagnostics_say_which_rhat_and_ess_they_are(client):
    """The table's R-hat / ESS head depends on it (camdl-scope#7)."""
    body = client.get(f"/api/runs/{RUN_DIR}/diagnostics").json()
    assert body["stats_vintage"] == "rank_bulk"


# --- Fit families, capabilities, enriched MLE, and IF2 diagnostics -----------


def test_fit_family_and_capabilities_across_families(tmp_path, monkeypatch):
    """/api/runs and /api/runs/{id} expose `fit_family` and `capabilities` for
    posterior, IF2 (with and without predictions), and NLopt runs."""
    from tests.storekit import StoreKit

    kit = StoreKit.create(tmp_path / "store")
    monkeypatch.setenv("CAMDL_STORE", str(kit.root))
    from camdl_scope.api.app import app

    c = TestClient(app)

    # 1. Posterior (pgas)
    p_post = kit.problem(name="fam-post")
    kit.fit_run(p_post, algorithm="pgas", method={"backend": "chain_binomial", "chains": 2})

    # 2. IF2 without predictions
    p_if2_plain = kit.problem(name="fam-if2-plain")
    kit.fit_run(p_if2_plain, algorithm="if2", method={"backend": "chain_binomial", "chains": 2})

    # 3. IF2 with predictions
    p_if2_pred = kit.problem(name="fam-if2-pred")
    leaf_pred = kit.fit_run(
        p_if2_pred, algorithm="if2", method={"backend": "chain_binomial", "chains": 2},
    )
    pdir = kit.prediction(leaf_pred, requests="free_forward")
    pred_tsv = pdir / "predictive" / "cases.tsv"
    pred_tsv.parent.mkdir(parents=True, exist_ok=True)
    pred_tsv.write_text("time\tq05\tq25\tq50\tq75\tq95\n0\t1\t2\t3\t4\t5\n")

    # 4. NLopt optimizer
    p_opt = kit.problem(name="fam-opt")
    kit.fit_run(p_opt, algorithm="nl-sbplx", method={"backend": "ode", "chains": 2})

    by_id = {r["run_id"]: r for r in c.get("/api/runs").json()}

    assert by_id["fam-post"]["fit_family"] == "posterior"
    assert by_id["fam-post"]["capabilities"] == {
        "posterior": True, "prior": True, "estimate": False, "starts": False,
        "traces": True, "pair": True, "diagnostics": True,
        "predictive": True, "quantities": False, "model": True,
    }

    assert by_id["fam-if2-plain"]["fit_family"] == "if2"
    assert by_id["fam-if2-plain"]["capabilities"] == {
        "posterior": False, "prior": False, "estimate": True, "starts": True,
        "traces": True, "pair": True, "diagnostics": True,
        "predictive": False, "quantities": False, "model": True,
    }

    assert by_id["fam-if2-pred"]["fit_family"] == "if2"
    assert by_id["fam-if2-pred"]["capabilities"]["predictive"] is True

    assert by_id["fam-opt"]["fit_family"] == "optimizer"
    assert by_id["fam-opt"]["capabilities"] == {
        "posterior": False, "prior": False, "estimate": True, "starts": True,
        "traces": False, "pair": False, "diagnostics": False,
        "predictive": False, "quantities": False, "model": True,
    }

    # Detail endpoint agrees with the summary for every family.
    for rid in ("fam-post", "fam-if2-plain", "fam-if2-pred", "fam-opt"):
        detail = c.get(f"/api/runs/{rid}").json()
        assert detail["fit_family"] == by_id[rid]["fit_family"]
        assert detail["capabilities"] == by_id[rid]["capabilities"]


def test_mle_endpoint_returns_enriched_if2_telemetry_and_at_bound(tmp_path, monkeypatch):
    """/api/runs/{id}/mle carries clean-eval SE, ESS, eval_particles, and at_bound."""
    from tests.storekit import StoreKit

    kit = StoreKit.create(tmp_path / "store")
    monkeypatch.setenv("CAMDL_STORE", str(kit.root))
    from camdl_scope.api.app import app

    c = TestClient(app)
    prob = kit.problem(name="if2-mle-enriched")
    leaf = kit.fit_run(
        prob,
        algorithm="if2",
        method={"backend": "chain_binomial", "chains": 2, "iterations": 50},
        estimated=["beta", "gamma"],
        meta={
            "resolved_priors": [
                {"param": "beta", "source": "fit_toml", "prior": {"flat": {}}, "bounds": [0.05, 1.0]},
                {"param": "gamma", "source": "fit_toml", "prior": {"flat": {}}, "bounds": [0.1, 0.5]},
            ],
        },
        fit_toml=(
            "[estimate.beta]\nbounds = [0.05, 1.0]\n"
            "[estimate.gamma]\nbounds = [0.1, 0.5]\n"
        ),
    )
    (leaf / "mle_params.toml").write_text(
        "beta = 0.35\n"
        "gamma = 0.1\n"  # pinned at lower bound 0.1
        "\n"
        "[provenance]\n"
        "log_likelihood = -178.2\n"
        "loglik_sd = 0.45\n"
        "n_particles = 4000\n"
        "ess_mean = 420.5\n"
        "ess_min = 85.2\n"
    )
    (leaf / "chain_evaluations.tsv").write_text(
        "# camdl 0.9.0\n"
        "chain\tloglik\tse\tess_mean\tess_min\tess_min_step\tn_neg_inf_incr\tbeta\tgamma\n"
        "0\t-180.4\t0.62\t390.1\t60.4\t-1\t2\t0.31\t0.14\n"
        "1\t-178.2\t0.45\t420.5\t85.2\t14\t0\t0.35\t0.10\n"
    )

    r = c.get("/api/runs/if2-mle-enriched/mle")
    assert r.status_code == 200
    body = r.json()

    assert body["loglik"] == pytest.approx(-178.2)
    assert body["loglik_sd"] == pytest.approx(0.45)
    assert body["eval_particles"] == 4000
    assert body["ess_mean"] == pytest.approx(420.5)
    assert body["ess_min"] == pytest.approx(85.2)

    params = {p["name"]: p for p in body["params"]}
    assert params["beta"]["at_bound"] is False
    assert params["gamma"]["at_bound"] is True

    restarts = {row["chain"]: row for row in body["restarts"]}
    assert restarts[1]["se"] == pytest.approx(0.45)
    assert restarts[1]["ess_mean"] == pytest.approx(420.5)
    assert restarts[1]["ess_min"] == pytest.approx(85.2)
    assert restarts[1]["ess_min_step"] == 14
    assert restarts[1]["n_neg_inf_incr"] == 0
    # Negative sentinel (-1) becomes null on the wire.
    assert restarts[0]["ess_min_step"] is None
    assert restarts[0]["n_neg_inf_incr"] == 2


def test_if2_diagnostics_finished_leaf(tmp_path, monkeypatch):
    """/api/runs/{id}/if2-diagnostics projects fit_state, summary, findings,
    chain_evals, particle_health, dt_check, and cooling cleanly with no NaNs."""
    import json as _json
    from tests.storekit import StoreKit, events_jsonl

    kit = StoreKit.create(tmp_path / "store")
    monkeypatch.setenv("CAMDL_STORE", str(kit.root))
    from camdl_scope.api.app import app

    c = TestClient(app)
    prob = kit.problem(name="if2-diag-full")
    leaf = kit.fit_run(
        prob,
        algorithm="if2",
        method={"backend": "chain_binomial", "chains": 2, "iterations": 50},
        estimated=["beta", "gamma", "I0"],
        meta={
            "resolved_priors": [
                {"param": "beta", "source": "fit_toml", "prior": {"flat": {}}, "bounds": [0.05, 1.0]},
                {"param": "gamma", "source": "fit_toml", "prior": {"flat": {}}, "bounds": [0.1, 0.5]},
                {"param": "I0", "source": "fit_toml", "prior": {"flat": {}}, "bounds": [1.0, 100.0]},
            ],
        },
        fit_toml=(
            "[estimate.beta]\nbounds = [0.05, 1.0]\n"
            "[estimate.gamma]\nbounds = [0.1, 0.5]\n"
            "[estimate.I0]\nbounds = [1.0, 100.0]\n"
        ),
    )
    (leaf / "diagnostics.tsv").write_text(
        "# camdl 0.9.0\n"
        "chain\titeration\tloglik\tif2_perturbed_loglik\n"
        "0\t0\t-210.50\t-225.00\n"
        "0\t10\t-195.25\t-205.00\n"
        "0\t49\t-180.40\t-185.90\n"
        "1\t0\t-212.00\t-226.00\n"
        "1\t10\t-190.00\t-198.00\n"
        "1\t49\t-178.20\t-181.70\n"
    )
    (leaf / "chain_evaluations.tsv").write_text(
        "# camdl 0.9.0\n"
        "chain\tloglik\tse\tess_mean\tess_min\tess_min_step\tn_neg_inf_incr\tbeta\tgamma\tI0\n"
        "1\t-178.2\t0.45\t420.5\t85.2\t14\t0\t0.35\t0.10\t10.0\n"
        "0\t-180.4\t0.62\t390.1\t60.4\t0\t2\t0.31\t0.14\t18.5\n"
    )
    (leaf / "mle_params.toml").write_text(
        "beta = 0.35\n"
        "gamma = 0.10\n"
        "I0 = 10.0\n"
        "\n"
        "[provenance]\n"
        "log_likelihood = -178.2\n"
        "loglik_sd = 0.45\n"
        "n_particles = 4000\n"
        "ess_mean = 420.5\n"
        "ess_min = 85.2\n"
        "chain = 1\n"
    )
    (leaf / "fit_state.toml").write_text(
        'schema = "camdl.fit-state/1"\n'
        'method = "if2"\n'
        "seed = 1\n"
        "best_loglik = -178.2\n"
        "best_chain = 1\n"
        "n_chains = 2\n"
        "n_good_chains = 2\n"
        'initial_state_params = ["I0"]\n'
        "chain_eval_ids = [0, 1]\n"
        "chain_eval_logliks = [-180.4, -178.2]\n"
        "chain_eval_ses = [0.62, 0.45]\n"
        'chain_init_source = "prior"\n'
        'chain_starts_kind = "dispersed"\n'
        "\n"
        "[tail_chain_agreement]\n"
        "beta = 1.004\n"
        "gamma = nan\n"
        "I0 = 1.18\n"
        "\n"
        "[resolved_gate]\n"
        "a_thresh = 1.01\n"
        "decibans_thresh = 30.0\n"
        "\n"
        "[resolved_loglik_eval]\n"
        "n_particles = 4000\n"
        "n_replicates = 8\n"
        'combine = "log_mean_exp"\n'
        "\n"
        "[dt_check]\n"
        'verdict = "marginal"\n'
        "leg1_delta_nats = -0.35\n"
        "leg2_delta_nats = -2.40\n"
        "threshold_nats = 2.0\n"
        "threshold_se_aware_nats = 2.1\n"
        "pf_se_inflation = true\n"
        'notes = "halving stable"\n'
        "\n"
        "[[dt_check.ladder]]\n"
        "dt = 0.25\n"
        "loglik = -178.2\n"
        "se = 0.45\n"
        "\n"
        "[[dt_check.ladder]]\n"
        "dt = 0.125\n"
        "loglik = -178.55\n"
        "se = 0.50\n"
    )
    (leaf / "summary.json").write_text(_json.dumps({
        "schema": "camdl.fit-run-summary/v1",
        "report": {
            "method_result": {
                "method": "if2",
                "best_loglik": -178.2,
                "best_chain": 1,
                "max_chain_agreement": 1.18,
                "gate_verdict": "Pass",
                "ess_at_mle": {"ess_min": 85.2, "ess_mean": 420.5, "ess_min_step": 14},
                "n_chains": 2,
                "n_iter": 50,
            }
        },
    }))
    (leaf / "diagnostics.json").write_text(_json.dumps([
        {
            "severity": "warning",
            "message": "gamma is at its lower bound",
            "kind": {"type": "param_near_bound", "param": "gamma"},
        },
        {
            "severity": "warning",
            "message": "Low particle ESS at MLE",
            "kind": {"type": "low_ess_at_mle"},
        },
    ]))
    (leaf / "events.jsonl").write_text(events_jsonl([{
        "schema": "camdl.events/v1",
        "seq": 0,
        "elapsed": 1.0,
        "event": "method_report",
        "outcome": "completed",
        "report": {
            "name": "if2",
            "method": "if2",
            "verdict": {"kind": "not_applicable"},
            "gate": {"overall_pass": True},
        },
    }]))

    r = c.get("/api/runs/if2-diag-full/if2-diagnostics")
    assert r.status_code == 200
    body = r.json()

    assert body["run_id"] == "if2-diag-full"
    assert body["verdict"]["kind"] == "gate_pass"
    assert body["verdict"]["status"] == "ok"
    assert body["gate_verdict"] == "pass"
    assert body["best_loglik"] == pytest.approx(-178.2)
    assert body["best_chain"] == 1
    assert body["n_chains"] == 2
    assert body["n_good_chains"] == 2
    assert body["n_iter"] == 50
    assert body["max_a_hat"] == pytest.approx(1.18)
    assert body["max_a_hat_dynamics"] == pytest.approx(1.004)
    assert body["chain_init_source"] == "prior"
    assert body["chain_starts_kind"] == "dispersed"
    assert body["resolved_gate"] == {"a_thresh": 1.01, "decibans_thresh": 30.0}
    assert body["resolved_loglik_eval"] == {
        "n_particles": 4000, "n_replicates": 8, "combine": "log_mean_exp",
    }

    finding_kinds = {f["kind"] for f in body["findings"]}
    assert finding_kinds == {"param_near_bound", "low_ess_at_mle"}

    params = {p["name"]: p for p in body["params"]}
    assert params["beta"]["a_hat"] == pytest.approx(1.004)
    assert params["beta"]["a_hat_text"] is None
    assert params["beta"]["at_bound"] is False
    assert params["beta"]["is_initial_state"] is False
    # Non-finite a_hat ships as null + "NaN" text (never bare JSON NaN).
    assert params["gamma"]["a_hat"] is None
    assert params["gamma"]["a_hat_text"] == "NaN"
    assert params["gamma"]["at_bound"] is True
    assert params["I0"]["is_initial_state"] is True

    assert [e["chain"] for e in body["chain_evals"]] == [0, 1]
    assert body["chain_evals"][1]["loglik"] == pytest.approx(-178.2)
    assert body["chain_evals"][1]["ess_min_step"] == 14

    ph = body["particle_health"]
    assert ph["method"] == "if2"
    assert ph["available"] is True
    assert ph["ess_min_by_chain"] == {"0": 60.4, "1": 85.2}
    assert ph["ess_mean_by_chain"] == {"0": 390.1, "1": 420.5}

    dt = body["dt_check"]
    assert dt["verdict"] == "marginal"
    assert dt["pf_se_inflation"] is True
    assert len(dt["ladder"]) == 2
    assert dt["ladder"][0]["dt"] == pytest.approx(0.25)

    cooling = body["cooling"]
    assert cooling["clean_loglik"] == pytest.approx(-178.2)
    assert cooling["perturbed_loglik"] == pytest.approx(-181.7)
    assert cooling["bias_nats"] == pytest.approx(3.5)
    assert cooling["n_clean_evals"] == 3


def test_if2_diagnostics_404_for_non_if2_and_unknown(tmp_path, monkeypatch):
    """/if2-diagnostics returns 404 for posterior, NLopt, and unknown runs."""
    from tests.storekit import StoreKit

    kit = StoreKit.create(tmp_path / "store")
    monkeypatch.setenv("CAMDL_STORE", str(kit.root))
    from camdl_scope.api.app import app

    c = TestClient(app)
    p_mh = kit.problem(name="only-mh")
    kit.fit_run(p_mh, algorithm="mh")
    p_opt = kit.problem(name="only-opt")
    kit.fit_run(p_opt, algorithm="nl-sbplx")

    assert c.get("/api/runs/does-not-exist/if2-diagnostics").status_code == 404
    assert c.get("/api/runs/only-mh/if2-diagnostics").status_code == 404
    assert c.get("/api/runs/only-opt/if2-diagnostics").status_code == 404


def test_keep_best_ranks_the_whole_pool_before_thinning(client):
    """`keep_best_pct` keeps the draws at or above the (100 - pct)-th percentile
    of the likelihood over EVERY retained draw, then thins. Ranking after
    thinning would make "the best 10%" the best of an even stride, missing the
    best draws the sampler actually visited."""
    full = client.get(f"/api/runs/{RUN_DIR}/draws?warmup_pct=0&max_draws=5000").json()
    assert full["best"] is None
    ll = np.array(full["draws"]["log_likelihood"])
    cutoff = np.percentile(ll, 90)

    best = client.get(
        f"/api/runs/{RUN_DIR}/draws?warmup_pct=0&max_draws=5000&keep_best_pct=10"
    ).json()
    info = best["best"]
    assert info["objective"] == "log_likelihood"
    assert info["n_pool"] == full["n_draws"]
    assert info["cutoff"] == pytest.approx(cutoff)
    assert info["n_kept"] == int((ll >= cutoff).sum()) == best["n_draws"]
    assert min(best["draws"]["log_likelihood"]) >= cutoff
    params = best["params"]
    vectors = {tuple(best["draws"][p][i] for p in params) for i in range(best["n_draws"])}
    assert info["n_distinct"] == len(vectors)
    # Every row-aligned column survives together.
    assert len(best["chain"]) == len(best["draws"]["log_posterior"]) == best["n_draws"]

    # Thinned to a small cap, the kept rows are still drawn from the best set.
    thin = client.get(
        f"/api/runs/{RUN_DIR}/draws?warmup_pct=0&max_draws=50&keep_best_pct=10"
    ).json()
    assert min(thin["draws"]["log_likelihood"]) >= cutoff
