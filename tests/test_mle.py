"""MLE ('scout') fit discovery + reader + endpoint — over a crafted store."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from camdl_scope import ingest
from camdl_scope.mle import FAILED_LOGLIK, is_at_bound, read_mle
from camdl_scope.state import capabilities_for, fit_family_of
from tests.storekit import StoreKit


def _scout_run(store: Path, problem: str = "opt-aa") -> Path:
    """A completed pure MLE run: one ``nl-sbplx`` fit run whose folder holds
    ``mle_params.toml`` (θ̂) and ``chain_results.tsv`` (per-restart optima).
    Returns the run's own folder."""
    kit = StoreKit.create(store)
    seed = kit.fit_run(kit.problem("opt", name=problem), algorithm="nl-sbplx",
                       estimated=["a", "b"])
    (seed / "mle_params.toml").write_text(
        "a = 1.5\nb = 2.5\n\n[provenance]\nlog_likelihood = -10.0\n"
    )
    # 3 restarts: two converged (best a=1.5), one failed (sentinel).
    (seed / "chain_results.tsv").write_text(
        "chain\tloglik\tstatus\tn_evals\ta\tb\n"
        "1\t-10.0\txtol_reached\t500\t1.5\t2.5\n"
        "2\t-12.0\txtol_reached\t480\t1.2\t2.9\n"
        "3\t-1e100\txtol_reached\t100\t9.9\t9.9\n"
    )
    return seed


def test_read_mle_estimate_and_restarts(tmp_path):
    seed = _scout_run(tmp_path / "camdl-store")
    fit = read_mle(seed, ["a", "b"])
    assert fit is not None
    assert fit.loglik == -10.0
    assert fit.n_restarts == 3 and fit.n_converged == 2
    # Restarts are best-first; the sentinel one is last.
    assert [r.chain for r in fit.restarts] == [1, 2, 3]
    assert fit.restarts[-1].loglik <= -1e99
    # θ̂ + converged-restart spread (the failed restart's 9.9 is excluded).
    a = next(p for p in fit.params if p.name == "a")
    assert a.value == 1.5 and (a.restart_lo, a.restart_hi) == (1.2, 1.5)


def test_mle_run_is_discovered_and_kind_tagged(tmp_path):
    _scout_run(tmp_path / "camdl-store")
    runs = ingest.discover_runs(tmp_path / "camdl-store")
    assert len(runs) == 1
    meta = runs[0]
    assert meta.fit_kind == "mle"
    assert meta.algorithm == "nl-sbplx" and meta.backend.value == "ode"
    assert meta.chain_paths == {}  # no draws


def test_mle_endpoints(tmp_path, monkeypatch):
    store = tmp_path / "camdl-store"
    _scout_run(store, "opt-bb")
    monkeypatch.setenv("CAMDL_STORE", str(store))
    from camdl_scope.api.app import app

    c = TestClient(app)
    run = c.get("/api/runs").json()[0]
    assert run["fit_kind"] == "mle" and run["status"] == "done"

    body = c.get(f"/api/runs/{run['run_id']}/mle").json()
    assert body["loglik"] == -10.0
    assert body["n_restarts"] == 3 and body["n_converged"] == 2
    assert [p["name"] for p in body["params"]] == ["a", "b"]
    assert body["restarts"][0]["chain"] == 1  # best first

    # A posterior-only run 404s on /mle.
    assert c.get("/api/runs/nope/mle").status_code == 404


def test_restart_table_reads_the_current_filename_and_columns(tmp_path: Path):
    """camdl renamed ``chain_results.tsv`` to ``chain_evaluations.tsv``, gave it
    a leading ``# <version>`` stamp, and replaced NLopt's ``status``/``n_evals``
    with IF2's ``se``/``ess_mean``/``ess_min``. Reading only the old name left a
    current MLE fit reporting zero restarts and no spread — a point estimate
    with nothing to say about whether the optimizer found the mode."""
    seed = tmp_path / "if2-802e7013" / "seed_1-06cbd6b3"
    seed.mkdir(parents=True)
    (seed / "mle_params.toml").write_text(
        "beta = 0.6148\ngamma = 0.2388\n\n[provenance]\nlog_likelihood = -543.4\n"
    )
    (seed / "chain_evaluations.tsv").write_text(
        "# 0.1.0+57c607c1 (2026-09-10)\n"
        "chain\tloglik\tse\tess_mean\tess_min\tbeta\tgamma\n"
        "1\t-543.4\t0.99\t2986.9\t12.1\t0.6148\t0.2388\n"
        "2\t-547.2\t0.98\t3359.7\t169.4\t0.7508\t0.2762\n"
        "3\t-1e100\t0.00\t0.0\t0.0\t9.9\t9.9\n"
    )

    fit = read_mle(seed, ["beta", "gamma"])
    assert fit is not None
    assert fit.n_restarts == 3 and fit.n_converged == 2
    # The columns IF2 does not write are simply absent, not a parse failure.
    assert fit.restarts[0].status == "" and fit.restarts[0].n_evals == 0
    # Older finished IF2 runs lacking [provenance] se/ess fall back to winning restart.
    assert fit.loglik_sd == 0.99
    assert fit.ess_mean == 2986.9
    assert fit.ess_min == 12.1
    assert fit.eval_particles is None
    beta = next(p for p in fit.params if p.name == "beta")
    assert beta.value == 0.6148
    assert (beta.restart_lo, beta.restart_hi) == (0.6148, 0.7508)


def test_zero_loglik_is_not_treated_as_failed(tmp_path: Path):
    """A finite 0.0 log-likelihood is falsy in Python and must NOT fall back to
    FAILED_LOGLIK."""
    seed = tmp_path / "nl-sbplx-00" / "seed_1-00"
    seed.mkdir(parents=True)
    (seed / "mle_params.toml").write_text(
        "a = 1.0\n\n[provenance]\nlog_likelihood = 0.0\n"
    )
    (seed / "chain_results.tsv").write_text(
        "chain\tloglik\tstatus\tn_evals\ta\n"
        "0\t0.0\txtol_reached\t42\t1.0\n"
        "1\t-5.0\txtol_reached\t50\t1.2\n"
        "2\tNaN\txtol_reached\t10\t9.9\n"
    )
    fit = read_mle(seed, ["a"])
    assert fit is not None
    assert fit.loglik == 0.0
    assert fit.n_restarts == 3 and fit.n_converged == 2
    assert fit.restarts[0].chain == 0 and fit.restarts[0].loglik == 0.0
    assert fit.restarts[-1].chain == 2 and fit.restarts[-1].loglik == FAILED_LOGLIK
    # NLopt restarts leave IF2 clean-eval fields as None.
    r0 = fit.restarts[0]
    assert r0.se is None and r0.ess_mean is None and r0.ess_min is None
    assert r0.ess_min_step is None and r0.n_neg_inf_incr is None


def test_if2_chain_evaluations_and_provenance(tmp_path: Path):
    """IF2 ``chain_evaluations.tsv`` telemetry and ``mle_params.toml``
    ``[provenance]`` metadata are parsed accurately, including ``-1`` sentinels."""
    seed = tmp_path / "if2-11" / "seed_1-11"
    seed.mkdir(parents=True)
    (seed / "mle_params.toml").write_text(
        "beta = 0.61\ngamma = 0.24\n\n"
        "[provenance]\n"
        "log_likelihood = -543.4\n"
        "loglik_sd = 0.85\n"
        "n_particles = 4000\n"
        "ess_mean = 3100.5\n"
        "ess_min = 45.2\n"
    )
    (seed / "chain_evaluations.tsv").write_text(
        "# 0.1.0\n"
        "chain\tloglik\tse\tess_mean\tess_min\tess_min_step\tn_neg_inf_incr\tbeta\tgamma\n"
        "0\t-543.4\t0.99\t2986.9\t12.1\t17\t0\t0.61\t0.24\n"
        "1\t-547.2\t0.98\t3359.7\t169.4\t-1\t3\t0.75\t0.28\n"
        "2\t-550.0\t1.10\t1200.0\t5.0\tnot_an_int\t\t0.50\t0.30\n"
    )

    fit = read_mle(seed, ["beta", "gamma"])
    assert fit is not None
    # Provenance from mle_params.toml is authoritative over winning restart values.
    assert fit.loglik == -543.4
    assert fit.loglik_sd == 0.85
    assert fit.eval_particles == 4000
    assert fit.ess_mean == 3100.5
    assert fit.ess_min == 45.2

    r0, r1, r2 = fit.restarts
    assert r0.chain == 0
    assert (r0.se, r0.ess_mean, r0.ess_min) == (0.99, 2986.9, 12.1)
    assert r0.ess_min_step == 17 and r0.n_neg_inf_incr == 0

    assert r1.chain == 1
    assert r1.ess_min_step is None  # -1 sentinel -> None
    assert r1.n_neg_inf_incr == 3

    assert r2.chain == 2
    assert r2.ess_min_step is None  # non-integer -> None
    assert r2.n_neg_inf_incr is None  # empty -> None


def test_provisional_mle_leaves_provenance_none(tmp_path: Path):
    """Before ``mle_params.toml`` exists, fit-level provenance fields stay None."""
    seed = tmp_path / "if2-22" / "seed_1-22"
    seed.mkdir(parents=True)
    (seed / "chain_evaluations.tsv").write_text(
        "chain\tloglik\tse\tess_mean\tess_min\tess_min_step\tn_neg_inf_incr\tbeta\n"
        "0\t-100.0\t0.5\t500.0\t20.0\t4\t0\t0.6\n"
    )
    fit = read_mle(seed, ["beta"])
    assert fit is not None and fit.provisional is True
    assert fit.loglik == -100.0
    assert fit.loglik_sd is None
    assert fit.eval_particles is None
    assert fit.ess_mean is None
    assert fit.ess_min is None
    assert fit.restarts[0].se == 0.5


def test_is_at_bound_edge_cases():
    assert is_at_bound(None, (0.0, 1.0)) is False
    assert is_at_bound(0.0, None) is False
    assert is_at_bound(float("nan"), (0.0, 1.0)) is False
    assert is_at_bound(float("inf"), (0.0, 1.0)) is False
    assert is_at_bound(0.0, (0.0, float("inf"))) is False
    assert is_at_bound(1.0, (float("-inf"), 1.0)) is False

    # Exact and within tolerance at lo and hi
    assert is_at_bound(0.0, (0.0, 10.0)) is True
    assert is_at_bound(1e-7, (0.0, 10.0)) is True
    assert is_at_bound(10.0, (0.0, 10.0)) is True
    assert is_at_bound(10.0 - 1e-5, (0.0, 10.0)) is True  # 1e-6 * (10 + 1) = 1.1e-5
    # Clearly interior
    assert is_at_bound(5.0, (0.0, 10.0)) is False
    assert is_at_bound(1e-4, (0.0, 10.0)) is False
    # Large magnitude scaling: 1e-6 * (1e4 + 1) ≈ 0.010001
    assert is_at_bound(10000.0 - 0.005, (0.0, 10000.0)) is True
    assert is_at_bound(10000.0 - 0.05, (0.0, 10000.0)) is False


def test_fit_family_and_capabilities_mapping(tmp_path: Path):
    assert fit_family_of("if2") == "if2"
    assert fit_family_of("IF2") == "if2"
    assert fit_family_of("nl-sbplx") == "optimizer"
    assert fit_family_of("NL-BOBYQA") == "optimizer"
    assert fit_family_of("pgas") == "posterior"
    assert fit_family_of("pmmh") == "posterior"
    assert fit_family_of("mh") == "posterior"
    assert fit_family_of("nuts") == "posterior"
    assert fit_family_of("") == "posterior"

    post = capabilities_for("posterior")
    assert post.posterior is True and post.prior is True
    assert post.estimate is False and post.starts is False
    assert post.traces is True and post.pair is True and post.diagnostics is True
    assert post.predictive is True and post.quantities is False and post.model is True

    if2_base = capabilities_for("if2")
    assert if2_base.posterior is False and if2_base.prior is False
    assert if2_base.estimate is True and if2_base.starts is True
    assert if2_base.traces is True and if2_base.pair is True and if2_base.diagnostics is True
    assert if2_base.predictive is False and if2_base.quantities is False and if2_base.model is True

    if2_full = capabilities_for("if2", has_predict=True, has_quantities=True)
    assert if2_full.predictive is True and if2_full.quantities is True

    opt = capabilities_for("optimizer", has_predict=False, has_quantities=True)
    assert opt.posterior is False and opt.prior is False
    assert opt.estimate is True and opt.starts is True
    assert opt.traces is False and opt.pair is False and opt.diagnostics is False
    assert opt.predictive is False and opt.quantities is True and opt.model is True

    # Discovery sets fit_family alongside fit_kind.
    kit = StoreKit.create(tmp_path / "camdl-store")
    opt_seed = kit.fit_run(kit.problem("m", name="opt-p"), algorithm="nl-sbplx", estimated=["a"])
    (opt_seed / "mle_params.toml").write_text("a = 1.0\n[provenance]\nlog_likelihood = -1.0\n")
    if2_seed = kit.fit_run(kit.problem("m", name="if2-p"), algorithm="if2", estimated=["a"])
    (if2_seed / "mle_params.toml").write_text("a = 1.0\n[provenance]\nlog_likelihood = -1.0\n")
    kit.fit_run(kit.problem("m", name="mh-p"), algorithm="mh", estimated=["a"])

    by_id = {m.run_id: m for m in ingest.discover_runs(kit.root)}
    assert by_id["opt-p"].fit_kind == "mle" and by_id["opt-p"].fit_family == "optimizer"
    assert by_id["if2-p"].fit_kind == "mle" and by_id["if2-p"].fit_family == "if2"
    assert by_id["mh-p"].fit_kind == "posterior" and by_id["mh-p"].fit_family == "posterior"
