"""Tests for camdl_scope.filter_ess and its particle_health / API projection."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from camdl_scope import filter_ess
from camdl_scope.api.app import app
from tests.storekit import StoreKit


def _write_pgas_filter_ess(leaf: Path) -> None:
    leaf.mkdir(parents=True, exist_ok=True)
    (leaf / "filter_ess.tsv").write_text(
        "chain\tobs\ttime\tess_mean\tess_min\tn_sweeps\n"
        "all\t0\t10\t800.0000\t600.0000\t3\n"
        "all\t1\t20\t3.0000\t2.0000\t3\n"
        "all\t2\t30\t700.0000\t500.0000\t3\n"
        "0\t0\t10\t900.0000\t800.0000\t2\n"
        "0\t1\t20\t3.0000\t2.0000\t2\n"
        "0\t2\t30\t800.0000\t700.0000\t2\n"
        "1\t0\t10\t600.0000\t600.0000\t1\n"
        "1\t1\t20\t3.0000\t3.0000\t1\n"
        "1\t2\t30\t500.0000\t500.0000\t1\n"
    )
    (leaf / "pgas_summary.json").write_text(
        json.dumps(
            {
                "filter_ess": {
                    "n_particles": 1000,
                    "starved_fraction": 0.01,
                    "starved_below": 10.0,
                    "n_obs": 3,
                    "n_starved": 1,
                    "worst": [
                        {
                            "obs": 1,
                            "time": 20.0,
                            "mean": 3.0,
                            "min": 2.0,
                            "n_sweeps": 3,
                        }
                    ],
                    "mean_min": 3.0,
                    "mean_low": 142.4,
                    "mean_median": 700.0,
                    "low_quantile": 0.10,
                    "n_sweeps": 3,
                    "n_chains": 2,
                    "table": "filter_ess.tsv",
                }
            }
        )
    )


def test_reads_standard_pgas_filter_ess(tmp_path: Path) -> None:
    _write_pgas_filter_ess(tmp_path)
    fe = filter_ess.read_filter_ess(tmp_path)
    assert fe is not None
    assert fe.n_particles == 1000
    assert fe.starved_fraction == pytest.approx(0.01)
    assert fe.starved_below == pytest.approx(10.0)
    assert fe.n_obs == 3
    assert fe.n_starved == 1
    assert fe.mean_min == pytest.approx(3.0)
    assert fe.mean_low == pytest.approx(142.4)
    assert fe.mean_median == pytest.approx(700.0)
    assert fe.n_sweeps == 3
    assert fe.n_chains == 2
    assert fe.stream_ess_mode == "none"
    assert fe.streams == []
    assert fe.chains_filtered is False

    assert len(fe.pooled) == 3
    assert fe.pooled[1].obs == 1
    assert fe.pooled[1].time == pytest.approx(20.0)
    assert fe.pooled[1].ess_mean == pytest.approx(3.0)
    assert fe.pooled[1].ess_min == pytest.approx(2.0)

    assert sorted(fe.per_chain.keys()) == [0, 1]
    assert len(fe.per_chain[0]) == 3
    assert fe.per_chain[0][0].ess_mean == pytest.approx(900.0)
    assert fe.per_chain[1][2].ess_mean == pytest.approx(500.0)
    assert len(fe.worst) == 1
    assert fe.worst[0].obs == 1


def test_tsv_without_summary_does_not_invent_starvation_threshold(tmp_path: Path) -> None:
    (tmp_path / "filter_ess.tsv").write_text(
        "chain\tobs\ttime\tess_mean\tess_min\tn_sweeps\n"
        "all\t0\t1\t50.0\t40.0\t10\n"
        "all\t1\t2\t5.0\t1.0\t10\n"
    )
    fe = filter_ess.read_filter_ess(tmp_path)
    assert fe is not None
    assert fe.starved_below is None
    assert fe.starved_fraction is None
    assert fe.n_starved is None
    assert fe.n_obs == 2
    assert fe.mean_min == pytest.approx(5.0)
    assert fe.mean_median == pytest.approx(27.5)
    assert len(fe.worst) == 2
    assert fe.worst[0].obs == 1


def test_summary_only_without_tsv_still_surfaces_summary(tmp_path: Path) -> None:
    (tmp_path / "pgas_summary.json").write_text(
        json.dumps(
            {
                "filter_ess": {
                    "n_particles": 500,
                    "starved_fraction": 0.01,
                    "starved_below": 5.0,
                    "n_obs": 10,
                    "n_starved": 2,
                    "worst": [
                        {"obs": 4, "time": 28.0, "mean": 1.2, "min": 1.0, "n_sweeps": 50}
                    ],
                    "mean_min": 1.2,
                    "mean_low": 20.0,
                    "mean_median": 210.0,
                    "low_quantile": 0.1,
                    "n_sweeps": 50,
                    "n_chains": 2,
                    "table": "filter_ess.tsv",
                }
            }
        )
    )
    fe = filter_ess.read_filter_ess(tmp_path)
    assert fe is not None
    assert fe.n_particles == 500
    assert fe.n_starved == 2
    assert fe.pooled == []
    assert len(fe.worst) == 1
    assert fe.worst[0].obs == 4


def test_chain_subset_filtering_recomputes_pooled_exactly(tmp_path: Path) -> None:
    _write_pgas_filter_ess(tmp_path)
    fe = filter_ess.read_filter_ess(tmp_path, selected_chains={1})
    assert fe is not None
    assert fe.chains_filtered is True
    assert list(fe.per_chain.keys()) == [1]
    assert fe.n_chains == 1
    assert fe.pooled[0].ess_mean == pytest.approx(600.0)
    assert fe.pooled[1].ess_mean == pytest.approx(3.0)
    assert fe.pooled[1].ess_min == pytest.approx(3.0)
    assert fe.pooled[2].ess_mean == pytest.approx(500.0)
    # camdl's persisted threshold is preserved
    assert fe.starved_below == pytest.approx(10.0)
    assert fe.n_starved == 1


def test_schedule_only_mode_annotates_observed_streams(tmp_path: Path) -> None:
    _write_pgas_filter_ess(tmp_path)
    obs_dir = tmp_path / "observed"
    obs_dir.mkdir(parents=True)
    (obs_dir / "cases.tsv").write_text(
        "time\tvalue\n"
        "10\t12\n"
        "20\t45\n"
        "30\t\n"
    )
    (obs_dir / "deaths.tsv").write_text(
        "time\tvalue\n"
        "20\t3\n"
        "30\t5\n"
    )

    fe = filter_ess.read_filter_ess(tmp_path)
    assert fe is not None
    assert fe.stream_ess_mode == "schedule_only"
    assert fe.streams == ["cases", "deaths"]
    assert fe.pooled[0].active_streams == ["cases"]
    assert fe.pooled[1].active_streams == ["cases", "deaths"]
    assert fe.pooled[2].active_streams == ["deaths"]
    assert fe.worst[0].active_streams == ["cases", "deaths"]


def test_forward_compatible_per_stream_column(tmp_path: Path) -> None:
    (tmp_path / "filter_ess.tsv").write_text(
        "chain\tstream\tobs\ttime\tess_mean\tess_min\tn_sweeps\n"
        "all\tall\t0\t10\t120.0\t80.0\t20\n"
        "all\tall\t1\t20\t4.0\t2.0\t20\n"
        "all\tcases\t0\t10\t300.0\t200.0\t20\n"
        "all\tcases\t1\t20\t250.0\t180.0\t20\n"
        "all\tdeaths\t0\t10\t400.0\t300.0\t20\n"
        "all\tdeaths\t1\t20\t4.5\t2.1\t20\n"
        "0\tall\t0\t10\t120.0\t80.0\t20\n"
        "0\tcases\t0\t10\t300.0\t200.0\t20\n"
        "0\tdeaths\t1\t20\t4.5\t2.1\t20\n"
    )
    fe = filter_ess.read_filter_ess(tmp_path)
    assert fe is not None
    assert fe.stream_ess_mode == "per_stream"
    assert fe.streams == ["cases", "deaths"]
    assert len(fe.pooled) == 2
    assert set(fe.by_stream.keys()) == {"cases", "deaths"}
    assert fe.by_stream["deaths"].pooled[1].ess_mean == pytest.approx(4.5)
    assert fe.by_stream["cases"].pooled[1].ess_mean == pytest.approx(250.0)


def test_diagnostics_endpoint_exposes_filter_ess_for_pgas_and_if2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CAMDL_STORE", str(tmp_path))
    sk = StoreKit.create(tmp_path)
    prob = sk.problem("sir")

    # PGAS run with filter_ess.tsv, pgas_summary.json, and a prediction with observed streams
    pgas_leaf = sk.fit_run(
        prob,
        algorithm="pgas",
        seed=1,
        method={"backend": "chain_binomial", "chains": 2, "particles": 1000, "sweeps": 10, "burn_in": 2},
        estimated=["beta"],
    )
    _write_pgas_filter_ess(pgas_leaf)
    for cid in (0, 1):
        cdir = pgas_leaf / f"chain_{cid}"
        cdir.mkdir(parents=True)
        rows = ["sweep\tbeta\tlog_likelihood\tlog_posterior\ttrajectory_renewal"]
        for i in range(1, 11):
            rows.append(f"{i}\t{0.3 + cid * 0.01 + i * 0.001:.4f}\t{-100.0 + i:.2f}\t{-101.0 + i:.2f}\t0.45")
        (cdir / "trace.tsv").write_text("\n".join(rows) + "\n")
    pdir = sk.prediction(pgas_leaf, "free_forward")
    obs_dir = pdir / "observed"
    obs_dir.mkdir(parents=True)
    (obs_dir / "cases.tsv").write_text("time\tvalue\n10\t12\n20\t45\n")
    (obs_dir / "deaths.tsv").write_text("time\tvalue\n20\t3\n30\t5\n")

    # IF2 leaf with filter_ess.tsv to verify IF2 readiness
    if2_leaf = sk.fit_run(
        prob,
        algorithm="if2",
        seed=2,
        method={"backend": "chain_binomial", "chains": 1, "particles": 500, "n_iter": 10},
        estimated=["beta"],
    )
    (if2_leaf / "filter_ess.tsv").write_text(
        "chain\tobs\ttime\tess_mean\tess_min\tn_sweeps\n"
        "all\t0\t5\t420.0\t390.0\t4\n"
        "all\t1\t10\t12.0\t8.0\t4\n"
    )
    (if2_leaf / "chain_evaluations.tsv").write_text(
        "chain\tloglik\tse\tess_mean\tess_min\tess_min_step\tn_neg_inf_incr\tbeta\n"
        "0\t-150.0\t0.5\t216.0\t8.0\t1\t0\t0.32\n"
    )

    client = TestClient(app)
    runs = client.get("/api/runs").json()
    by_algo = {r["algorithm"]: r["run_id"] for r in runs}
    assert "pgas" in by_algo and "if2" in by_algo

    # PGAS diagnostics
    pgas_resp = client.get(f"/api/runs/{by_algo['pgas']}/diagnostics")
    assert pgas_resp.status_code == 200
    pgas_fe = pgas_resp.json()["particle_health"]["filter_ess"]
    assert pgas_fe is not None
    assert pgas_fe["n_particles"] == 1000
    assert pgas_fe["n_starved"] == 1
    assert pgas_fe["starved_below"] == pytest.approx(10.0)
    assert pgas_fe["stream_ess_mode"] == "schedule_only"
    assert pgas_fe["streams"] == ["cases", "deaths"]
    assert pgas_fe["pooled"][1]["active_streams"] == ["cases", "deaths"]
    assert len(pgas_fe["pooled"]) == 3
    assert set(pgas_fe["per_chain"].keys()) == {"0", "1"}

    # PGAS with ?chains=1
    sub_resp = client.get(f"/api/runs/{by_algo['pgas']}/diagnostics?chains=1")
    assert sub_resp.status_code == 200
    sub_fe = sub_resp.json()["particle_health"]["filter_ess"]
    assert sub_fe["chains_filtered"] is True
    assert list(sub_fe["per_chain"].keys()) == ["1"]
    assert sub_fe["pooled"][0]["ess_mean"] == pytest.approx(600.0)

    # IF2 diagnostics automatically surfaces filter_ess when filter_ess.tsv exists
    if2_resp = client.get(f"/api/runs/{by_algo['if2']}/if2-diagnostics")
    assert if2_resp.status_code == 200
    if2_fe = if2_resp.json()["particle_health"]["filter_ess"]
    assert if2_fe is not None
    assert if2_fe["n_obs"] == 2
    assert if2_fe["mean_min"] == pytest.approx(12.0)
