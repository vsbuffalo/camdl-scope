"""Particle-health tests: the two samplers, and the readings that matter."""
from __future__ import annotations
from pathlib import Path
import numpy as np
from camdl_scope import particles
from camdl_scope.state import ChainBuffer, RunState


class _Meta:
    def __init__(self, algo, particles_n=None, leaf_dir=None):
        self.algorithm = algo
        self.algorithm_config = {"particles": particles_n} if particles_n else {}
        if leaf_dir is not None:
            self.leaf_dir = leaf_dir


def _run(algo, per_chain, n=200, particles_n=None, leaf_dir=None):
    chains = {}
    for cid, cols in per_chain.items():
        b = ChainBuffer(cid=cid, path=Path(f"chain_{cid}/trace.tsv"))
        b.iters = np.arange(n, dtype=np.int64)
        for k, v in cols.items():
            b.aux[k] = v
        chains[cid] = b
    return RunState(meta=_Meta(algo, particles_n, leaf_dir=leaf_dir), chains=chains)


def test_pgas_reports_renewal_and_the_profile():
    n = 200
    prof = {f"renewal_b{i}": np.full(n, 0.05 + 0.1 * i) for i in range(10)}
    rs = _run("pgas", {1: {"trajectory_renewal": np.full(n, 0.4),
                           "as_accept": np.full(n, 0.02),
                           "as_opportunity": np.full(n, 90.0),
                           "as_proposed": np.full(n, 70.0), **prof}}, n, 4800)
    h = particles.particle_health(rs, 0)
    assert h.method == "pgas" and h.available
    assert h.particles == 4800
    assert len(h.renewal_profile) == 10
    assert h.renewal_profile[0] < h.renewal_profile[-1]
    assert {s.key for s in h.stats} >= {"trajectory_renewal", "as_accept", "as_opportunity"}


def test_a_frozen_path_reads_as_a_number_not_a_grade():
    n = 200
    rs = _run("pgas", {1: {"trajectory_renewal": np.full(n, 0.0005),
                           "as_opportunity": np.full(n, 90.0)}}, n)
    h = particles.particle_health(rs, 0)
    r = next(s for s in h.stats if s.key == "trajectory_renewal")
    assert r.value < 0.001 and r.severity == "none"  # camdl's findings grade it


def test_no_ancestry_draws_is_reported_separately_from_a_bad_filter():
    # camdl gh#718: low renewal with as_opportunity near zero is a SCHEDULE
    # with nowhere to renew — more particles will not help. The two causes must
    # not collapse into one warning.
    n = 200
    rs = _run("pgas", {1: {"trajectory_renewal": np.full(n, 0.001),
                           "as_opportunity": np.full(n, 0.0)}}, n)
    h = particles.particle_health(rs, 0)
    opp = next(s for s in h.stats if s.key == "as_opportunity")
    assert opp.value == 0.0 and opp.severity == "none"


def test_per_chain_renewal_exposes_one_frozen_chain():
    n = 200
    rs = _run("pgas", {1: {"trajectory_renewal": np.full(n, 0.5)},
                       2: {"trajectory_renewal": np.full(n, 0.5)},
                       3: {"trajectory_renewal": np.full(n, 0.0)}}, n)
    h = particles.particle_health(rs, 0)
    assert h.renewal_by_chain[3] == 0.0
    assert h.renewal_by_chain[1] == 0.5


def test_pmmh_reports_the_longest_stall_not_just_acceptance():
    # A healthy average acceptance hiding one long stall is the PMMH failure
    # that a rate alone cannot show.
    n = 200
    acc = np.ones(n); acc[50:150] = 0.0   # 100-sweep stall, 50% acceptance
    rs = _run("pmmh", {1: {"accepted": acc}}, n)
    h = particles.particle_health(rs, 0)
    assert h.method == "pmmh"
    stall = next(s for s in h.stats if s.key == "longest_stall")
    assert stall.value == 100.0
    assert stall.severity == "none"
    rate = next(s for s in h.stats if s.key == "accepted")
    assert rate.value == 0.5 and rate.severity == "none" and rate.band is None


def test_pmmh_gets_no_pgas_fields():
    n = 200
    rs = _run("pmmh", {1: {"accepted": np.ones(n)}}, n)
    h = particles.particle_health(rs, 0)
    assert h.renewal_profile == []
    assert h.renewal_by_chain == {}


def test_a_non_particle_sampler_says_so():
    rs = _run("nuts", {1: {"accepted": np.ones(200)}})
    h = particles.particle_health(rs, 0)
    assert not h.available
    assert "not a particle method" in (h.reason or "")


def test_if2_finished_reports_clean_eval_ess_and_particle_counts(tmp_path):
    (tmp_path / "chain_evaluations.tsv").write_text(
        "# camdl 0.9.0\n"
        "chain\tloglik\tse\tess_mean\tess_min\tess_min_step\tn_neg_inf_incr\tbeta\n"
        "0\t-180.4\t0.62\t390.1\t60.4\t3\t2\t0.31\n"
        "1\t-178.2\t0.45\t420.5\t85.2\t14\t1\t0.35\n"
    )
    (tmp_path / "fit_state.toml").write_text(
        'method = "if2"\n'
        "best_loglik = -178.2\n"
        "best_chain = 1\n"
        "n_chains = 2\n"
        "[resolved_loglik_eval]\n"
        "n_particles = 4000\n"
        "n_replicates = 8\n"
        'combine = "log_mean_exp"\n'
    )
    rs = _run("if2", {}, particles_n=1000, leaf_dir=tmp_path)
    h = particles.particle_health(rs, 0)

    assert h.method == "if2"
    assert h.available is True
    assert h.reason is None
    assert h.particles == 1000
    assert h.ess_min_by_chain == {0: 60.4, 1: 85.2}
    assert h.ess_mean_by_chain == {0: 390.1, 1: 420.5}

    by_key = {s.key: s for s in h.stats}
    assert by_key["ess_min"].value == 85.2
    assert by_key["ess_min"].label == "min ESS at MLE"
    assert by_key["ess_mean"].value == 420.5
    assert by_key["ess_mean"].label == "mean ESS at MLE"
    assert by_key["ess_min_step"].value == 14.0
    assert "0-based" in by_key["ess_min_step"].note
    assert by_key["n_neg_inf_incr"].value == 3.0  # total across chains: 2 + 1
    assert by_key["eval_particles"].value == 4000.0
    assert "8 replicates" in by_key["eval_particles"].note
    assert by_key["particles"].value == 1000.0
    assert by_key["particles"].label == "IF2 swarm particles"
    assert all(s.severity == "none" and s.band is None and s.unit == "" for s in h.stats)


def test_if2_finished_falls_back_to_mle_provenance_and_skips_missing_step(tmp_path):
    (tmp_path / "chain_evaluations.tsv").write_text(
        "# camdl 0.9.0\n"
        "chain\tloglik\tse\tess_mean\tess_min\tess_min_step\tn_neg_inf_incr\tbeta\n"
        "0\t-150.0\t0.3\t250.0\t40.0\t-1\t0\t0.25\n"
    )
    (tmp_path / "mle_params.toml").write_text(
        "beta = 0.25\n"
        "[provenance]\n"
        "log_likelihood = -150.0\n"
        "n_particles = 2500\n"
        "chain = 0\n"
    )
    rs = _run("if2", {}, particles_n=None, leaf_dir=tmp_path)
    h = particles.particle_health(rs, 0)

    assert h.method == "if2" and h.available is True and h.reason is None
    by_key = {s.key: s for s in h.stats}
    assert by_key["eval_particles"].value == 2500.0
    assert by_key["n_neg_inf_incr"].value == 0.0
    assert "ess_min_step" not in by_key  # -1 sentinel omitted
    assert "particles" not in by_key


def test_if2_running_with_particles_shows_swarm_count_and_no_non_particle_reason(tmp_path):
    rs = _run("if2", {}, particles_n=800, leaf_dir=tmp_path)
    h = particles.particle_health(rs, 0)
    assert h.method == "if2"
    assert h.available is True
    assert h.particles == 800
    assert [s.key for s in h.stats] == ["particles"]
    assert h.ess_min_by_chain == {}
    assert h.ess_mean_by_chain == {}
    assert "not a particle method" not in (h.reason or "")


def test_if2_running_without_particles_gives_clean_eval_reason(tmp_path):
    rs = _run("if2", {}, particles_n=None, leaf_dir=tmp_path)
    h = particles.particle_health(rs, 0)
    assert h.method == "if2"
    assert h.available is False
    assert h.stats == []
    assert h.reason == "IF2 particle filter ESS is written when clean-eval finishes at the end of the run."
    assert "not a particle method" not in h.reason
