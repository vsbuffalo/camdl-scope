"""Tests for camdl_scope.if2 — pure read-only IF2 diagnostics reader."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from camdl_scope import if2
from camdl_scope.docs import DocBlock, ModelDocs
from camdl_scope.state import (
    Backend,
    ChainBuffer,
    PriorFamily,
    PriorSpec,
    RunMeta,
    RunState,
)


def _meta(
    leaf_dir: Path,
    estimated: list[str] | None = None,
    docs: ModelDocs | None = None,
) -> RunMeta:
    return RunMeta(
        run_id="test-if2",
        problem_dir=leaf_dir.parent.parent,
        leaf_dir=leaf_dir,
        chain_paths={},
        model="seir",
        algorithm="if2",
        backend=Backend.CHAIN_BINOMIAL,
        estimated=estimated if estimated is not None else ["beta", "gamma", "I0"],
        target_sweeps=50,
        declared_burn_in=None,
        fit_kind="mle",
        docs=docs or ModelDocs(),
    )


def _write_full_if2_leaf(leaf: Path) -> None:
    leaf.mkdir(parents=True, exist_ok=True)

    (leaf / "diagnostics.tsv").write_text(
        "# camdl 0.9.0\n"
        "chain\titeration\tloglik\tif2_perturbed_loglik\n"
        "0\t0\t-210.50\t-225.00\n"
        "0\t1\tNA\t-220.00\n"
        "0\t10\t-195.25\t-205.00\n"
        "0\t49\t-180.40\t-185.90\n"
        "1\t0\t-212.00\t-226.00\n"
        "1\t10\t-190.00\t-198.00\n"
        "1\t49\t-178.20\t-181.70\n"
    )

    (leaf / "chain_evaluations.tsv").write_text(
        "# camdl 0.9.0\n"
        "chain\tloglik\tse\tess_mean\tess_min\tess_min_step\tn_neg_inf_incr\tbeta\tgamma\tI0\n"
        "1\t-178.200000\t0.450000\t420.50\t85.20\t14\t0\t0.35\t0.10\t10.0\n"
        "0\t-180.400000\t0.620000\t390.10\t60.40\t0\t2\t0.31\t0.14\t18.5\n"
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
        "gamma = 1.009\n"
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
        'notes = "halving stable, plateau borderline"\n'
        "\n"
        "[[dt_check.ladder]]\n"
        "dt = 0.25\n"
        "loglik = -178.2\n"
        "se = 0.45\n"
        "\n"
        "[[dt_check.ladder]]\n"
        "dt = 0.125\n"
        "loglik = -177.85\n"
        "se = 0.50\n"
        "\n"
        "[[dt_check.ladder]]\n"
        "dt = 0.0625\n"
        "loglik = -175.80\n"
        "se = 1.10\n"
    )

    (leaf / "summary.json").write_text(
        json.dumps(
            {
                "schema": "camdl.fit-run-summary/v1",
                "report": {
                    "verdict": "fail",
                    "gate": {"overall_pass": False},
                    "method_result": {
                        "method": "if2",
                        "best_loglik": -178.2,
                        "best_chain": 1,
                        "max_chain_agreement": 1.18,
                        "gate_verdict": "fail_a",
                        "ess_at_mle": {
                            "ess_min": 85.2,
                            "ess_mean": 420.5,
                            "ess_min_step": 14,
                        },
                        "n_chains": 2,
                        "n_iter": 50,
                    },
                },
            }
        )
    )


def test_read_clean_loglik_traces_skips_comments_and_na_and_sorts(tmp_path):
    (tmp_path / "diagnostics.tsv").write_text(
        "# camdl 0.9.0\n"
        "chain\titeration\tloglik\tif2_perturbed_loglik\n"
        "1\t20\t-100.5\t-105.0\n"
        "1\t10\tNA\t-110.0\n"
        "1\t0\t-120.0\t-130.0\n"
        "0\t5\tNaN\t-115.0\n"
        "0\t10\t-inf\t-112.0\n"
        "2\t0\tNA\t-99.0\n"
        "0\t20\t-101.2\t-104.0\n"
    )
    traces = if2.read_clean_loglik_traces(tmp_path)
    assert list(traces.keys()) == [0, 1]  # chain 2 had only NA
    assert traces[0] == ([20], [-101.2])
    assert traces[1] == ([0, 20], [-120.0, -100.5])


def test_read_clean_loglik_traces_missing_file(tmp_path):
    assert if2.read_clean_loglik_traces(tmp_path) == {}


def test_read_chain_evals_parses_sorts_and_handles_sentinels(tmp_path):
    (tmp_path / "chain_evaluations.tsv").write_text(
        "# camdl 0.9.0\n"
        "chain\tloglik\tse\tess_mean\tess_min\tess_min_step\tn_neg_inf_incr\tbeta\n"
        "2\t-99.5\t0.25\t500.0\t120.0\t0\t0\t0.4\n"
        "0\tNA\tNaN\tNA\tNA\t-1\tNA\t0.2\n"
        "1\t-101.0\t0.50\t300.0\t45.0\t-1\t3\t0.3\n"
    )
    evals = if2.read_chain_evals(tmp_path)
    assert [e.chain for e in evals] == [0, 1, 2]

    e0, e1, e2 = evals
    assert e0.loglik is None and e0.se is None and e0.ess_mean is None
    assert e0.ess_min is None and e0.ess_min_step is None and e0.n_neg_inf_incr is None

    assert e1.loglik == pytest.approx(-101.0)
    assert e1.ess_min_step is None  # -1 sentinel -> None
    assert e1.n_neg_inf_incr == 3

    assert e2.ess_min_step == 0  # 0-based obs index preserved, not turned into None
    assert e2.n_neg_inf_incr == 0


def test_read_fit_state_parses_all_if2_fields_and_dt_check(tmp_path):
    _write_full_if2_leaf(tmp_path)
    fs = if2.read_fit_state(tmp_path)
    assert fs is not None
    assert fs.best_loglik == pytest.approx(-178.2)
    assert fs.best_chain == 1
    assert fs.n_chains == 2
    assert fs.n_good_chains == 2
    assert fs.tail_chain_agreement == {
        "beta": pytest.approx(1.004),
        "gamma": pytest.approx(1.009),
        "I0": pytest.approx(1.18),
    }
    assert fs.initial_state_params == ("I0",)
    assert fs.resolved_gate == if2.If2GateConfig(a_thresh=1.01, decibans_thresh=30.0)
    assert fs.resolved_loglik_eval == if2.If2EvalConfig(
        n_particles=4000, n_replicates=8, combine="log_mean_exp"
    )
    assert fs.chain_init_source == "prior"
    assert fs.chain_starts_kind == "dispersed"
    assert fs.dt_check is not None
    assert fs.dt_check.verdict == "marginal"
    assert fs.dt_check.pf_se_inflation is True
    assert fs.dt_check.leg1_delta_nats == pytest.approx(-0.35)
    assert fs.dt_check.leg2_delta_nats == pytest.approx(-2.40)
    assert fs.dt_check.threshold_nats == pytest.approx(2.0)
    assert fs.dt_check.threshold_se_aware_nats == pytest.approx(2.1)
    assert fs.dt_check.notes == "halving stable, plateau borderline"
    assert len(fs.dt_check.ladder) == 3
    assert fs.dt_check.ladder[0] == if2.DtLadderEntry(dt=0.25, loglik=-178.2, se=0.45)
    assert fs.dt_check.ladder[2].dt == pytest.approx(0.0625)


def test_read_fit_state_preserves_nonfinite_a_hat(tmp_path):
    (tmp_path / "fit_state.toml").write_text(
        'method = "if2"\n'
        "best_loglik = -100.0\n"
        "best_chain = 0\n"
        "n_chains = 4\n"
        "\n"
        "[tail_chain_agreement]\n"
        "beta = 1.005\n"
        "gamma = nan\n"
        "sigma = inf\n"
        "\n"
        "[dt_check]\n"
        'verdict = "skipped"\n'
        "ladder = []\n"
        "leg1_delta_nats = nan\n"
        "leg2_delta_nats = nan\n"
        "threshold_nats = 2.0\n"
        "threshold_se_aware_nats = 2.0\n"
        "pf_se_inflation = false\n"
        'notes = "disabled"\n'
    )
    fs = if2.read_fit_state(tmp_path)
    assert fs is not None
    assert fs.tail_chain_agreement["beta"] == pytest.approx(1.005)
    assert fs.tail_chain_agreement["gamma"] is not None
    assert math.isnan(fs.tail_chain_agreement["gamma"])
    assert fs.tail_chain_agreement["sigma"] is not None
    assert math.isinf(fs.tail_chain_agreement["sigma"])
    assert fs.dt_check is not None
    assert fs.dt_check.verdict == "skipped"
    assert fs.dt_check.ladder == ()
    assert fs.dt_check.leg1_delta_nats is None
    assert fs.dt_check.leg2_delta_nats is None


@pytest.mark.parametrize("method", ["nl-sbplx", "nl-bobyqa", "nl-lbfgs", "pgas", "pmmh"])
def test_read_fit_state_rejects_non_if2_methods(tmp_path, method):
    # NLopt overloads tail_chain_agreement with relative bound range, NOT Â.
    (tmp_path / "fit_state.toml").write_text(
        f'method = "{method}"\n'
        "best_loglik = -50.0\n"
        "best_chain = 0\n"
        "n_chains = 4\n"
        "[tail_chain_agreement]\n"
        "beta = 0.02\n"
    )
    assert if2.read_fit_state(tmp_path) is None


def test_read_fit_state_handles_absent_and_corrupt(tmp_path):
    assert if2.read_fit_state(tmp_path) is None
    (tmp_path / "fit_state.toml").write_text("not = [valid toml")
    assert if2.read_fit_state(tmp_path) is None


@pytest.mark.parametrize(
    "raw_verdict,expected",
    [
        ("pass", "pass"),
        ("Pass", "pass"),
        ("FailA", "fail_a"),
        ("fail_db", "fail_db"),
        ("FailBoth", "fail_both"),
        ("NotAssessed", "not_assessed"),
        ({"fail_a": {"max_a": 1.2}}, "fail_a"),
        ({"FailDb": {}}, "fail_db"),
        ({"verdict": "Incomplete"}, "incomplete"),
    ],
)
def test_read_summary_json_parses_gate_verdict_defensively(tmp_path, raw_verdict, expected):
    (tmp_path / "summary.json").write_text(
        json.dumps(
            {
                "schema": "camdl.fit-run-summary/v1",
                "report": {
                    "method_result": {
                        "method": "if2",
                        "best_loglik": -100.0,
                        "best_chain": 0,
                        "max_chain_agreement": 1.003,
                        "gate_verdict": raw_verdict,
                        "ess_at_mle": {
                            "ess_min": 50.0,
                            "ess_mean": 250.0,
                            "ess_min_step": 0,
                        },
                        "n_chains": 4,
                        "n_iter": 100,
                    }
                },
            }
        )
    )
    s = if2.read_summary_json(tmp_path)
    assert s is not None
    assert s.gate_verdict == expected
    assert s.ess_min_step == 0
    assert s.n_chains == 4 and s.n_iter == 100


def test_read_summary_json_ignores_non_if2_and_corrupt(tmp_path):
    assert if2.read_summary_json(tmp_path) is None
    (tmp_path / "summary.json").write_text("{bad json")
    assert if2.read_summary_json(tmp_path) is None
    (tmp_path / "summary.json").write_text(
        json.dumps({"report": {"method_result": {"method": "pgas"}}})
    )
    assert if2.read_summary_json(tmp_path) is None


def test_build_if2_diagnostics_combines_artifacts_and_dynamics_only_a_hat(tmp_path):
    _write_full_if2_leaf(tmp_path)
    docs = ModelDocs(
        parameters={
            "beta": DocBlock(symbol="β"),
            "gamma": DocBlock(symbol="γ"),
        }
    )
    meta = _meta(tmp_path, estimated=["beta", "gamma", "I0"], docs=docs)
    priors = {
        "beta": PriorSpec(param="beta", family=PriorFamily.UNIFORM, bounds=(0.0, 1.0)),
        "gamma": PriorSpec(param="gamma", family=PriorFamily.UNIFORM, bounds=(0.10, 2.0)),
        "I0": PriorSpec(param="I0", family=PriorFamily.FLAT, bounds=(0.0, math.inf)),
    }
    rs = RunState(meta=meta, priors=priors)

    diag = if2.build_if2_diagnostics(tmp_path, meta, rs)
    assert diag.gate_verdict == "fail_a"
    assert diag.max_a_hat == pytest.approx(1.18)
    assert diag.max_a_hat_dynamics == pytest.approx(1.009)
    assert len(diag.chain_evals) == 2
    assert [e.chain for e in diag.chain_evals] == [0, 1]

    by_name = {p.name: p for p in diag.params}
    assert by_name["beta"].symbol == "β"
    assert by_name["beta"].mle_value == pytest.approx(0.35)
    assert by_name["beta"].spread_lo == pytest.approx(0.31)
    assert by_name["beta"].spread_hi == pytest.approx(0.35)
    assert by_name["beta"].bounds == (0.0, 1.0)
    assert by_name["beta"].at_bound is False
    assert by_name["beta"].is_initial_state is False

    # gamma MLE == 0.10 sits exactly on its lower bound 0.10
    assert by_name["gamma"].symbol == "γ"
    assert by_name["gamma"].at_bound is True

    # I0 has an infinite upper bound -> bounds is None, at_bound is False
    assert by_name["I0"].bounds is None
    assert by_name["I0"].at_bound is False
    assert by_name["I0"].is_initial_state is True

    # Cooling summary compares final-iter clean vs perturbed on best_chain (1)
    assert diag.cooling is not None
    assert diag.cooling.clean_loglik == pytest.approx(-178.20)
    assert diag.cooling.perturbed_loglik == pytest.approx(-181.70)
    assert diag.cooling.bias_nats == pytest.approx(-178.20 - (-181.70))
    assert diag.cooling.n_clean_evals == 3  # iters 0, 10, 49


def test_build_if2_diagnostics_dynamics_a_hat_none_without_initial_state_params(tmp_path):
    (tmp_path / "fit_state.toml").write_text(
        'method = "if2"\n'
        "best_loglik = -100.0\n"
        "best_chain = 0\n"
        "n_chains = 2\n"
        "[tail_chain_agreement]\n"
        "beta = 1.002\n"
        "gamma = 1.007\n"
    )
    meta = _meta(tmp_path, estimated=["beta", "gamma"])
    rs = RunState(meta=meta)
    diag = if2.build_if2_diagnostics(tmp_path, meta, rs)
    assert diag.max_a_hat == pytest.approx(1.007)
    assert diag.max_a_hat_dynamics is None


def test_build_if2_diagnostics_nonfinite_a_hat_excluded_from_max(tmp_path):
    (tmp_path / "fit_state.toml").write_text(
        'method = "if2"\n'
        "best_loglik = -100.0\n"
        "best_chain = 0\n"
        "n_chains = 2\n"
        'initial_state_params = ["I0"]\n'
        "[tail_chain_agreement]\n"
        "beta = 1.006\n"
        "gamma = nan\n"
        "I0 = inf\n"
    )
    meta = _meta(tmp_path, estimated=["beta", "gamma", "I0"])
    rs = RunState(meta=meta)
    diag = if2.build_if2_diagnostics(tmp_path, meta, rs)
    by_name = {p.name: p for p in diag.params}
    assert math.isnan(by_name["gamma"].a_hat)
    assert math.isinf(by_name["I0"].a_hat)
    assert diag.max_a_hat == pytest.approx(1.006)
    assert diag.max_a_hat_dynamics == pytest.approx(1.006)


def test_build_if2_diagnostics_at_bound_tolerance(tmp_path):
    (tmp_path / "mle_params.toml").write_text(
        "near_lo = 1.000001\n"
        "near_hi = 999.9995\n"
        "interior = 5.0\n"
        "[provenance]\n"
        "log_likelihood = -10.0\n"
    )
    meta = _meta(tmp_path, estimated=["near_lo", "near_hi", "interior"])
    priors = {
        # tol_lo = 1e-6 * (1 + 1) = 2e-6 -> 1.000001 is within tolerance
        "near_lo": PriorSpec(param="near_lo", family=PriorFamily.UNIFORM, bounds=(1.0, 10.0)),
        # tol_hi = 1e-6 * (1000 + 1) = 0.001001 -> 999.9995 is within tolerance
        "near_hi": PriorSpec(param="near_hi", family=PriorFamily.UNIFORM, bounds=(0.0, 1000.0)),
        "interior": PriorSpec(param="interior", family=PriorFamily.UNIFORM, bounds=(0.0, 10.0)),
    }
    rs = RunState(meta=meta, priors=priors)
    diag = if2.build_if2_diagnostics(tmp_path, meta, rs)
    by_name = {p.name: p for p in diag.params}
    assert by_name["near_lo"].at_bound is True
    assert by_name["near_hi"].at_bound is True
    assert by_name["interior"].at_bound is False


def test_build_if2_diagnostics_running_fit_uses_live_chain_spread(tmp_path):
    meta = _meta(tmp_path, estimated=["beta", "gamma"])
    c0 = ChainBuffer(cid=0, path=tmp_path / "chain_0/parameter_traces.tsv")
    c0.iters = np.array([0, 1, 2], dtype=np.int64)
    c0.values = {
        "beta": np.array([0.1, 0.2, 0.25]),
        "gamma": np.array([0.5, 0.4, np.nan]),  # last finite is 0.4
    }
    c1 = ChainBuffer(cid=1, path=tmp_path / "chain_1/parameter_traces.tsv")
    c1.iters = np.array([0, 1, 2], dtype=np.int64)
    c1.values = {
        "beta": np.array([0.8, 0.7, 0.55]),
        "gamma": np.array([0.2, 0.3, 0.6]),
    }
    rs = RunState(meta=meta, chains={0: c0, 1: c1})

    diag = if2.build_if2_diagnostics(tmp_path, meta, rs)
    assert diag.fit_state is None
    assert diag.summary is None
    assert diag.chain_evals == ()
    assert diag.cooling is None
    assert diag.gate_verdict is None
    assert diag.max_a_hat is None

    by_name = {p.name: p for p in diag.params}
    assert by_name["beta"].mle_value is None
    assert by_name["beta"].spread_lo == pytest.approx(0.25)
    assert by_name["beta"].spread_hi == pytest.approx(0.55)
    assert by_name["gamma"].spread_lo == pytest.approx(0.4)
    assert by_name["gamma"].spread_hi == pytest.approx(0.6)
