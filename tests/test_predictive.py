"""Predictive-artifact reader tests. No ``camdl fit predict`` output exists in
the reference store, so these use synthetic TSV fixtures written to a tmp dir,
matching camdl's on-disk column layout (predict.rs renderer):

* predictive/<stream>.tsv (camdl.predictive/v13, less the per-row channels):
    time | <dims…> | condition | origin | lead | treatment | fit_rhat_max | fit_ess_min |
    n_draws | q05 … q95
* observed/<stream>.tsv:
    time | <dims…> | value
"""

from __future__ import annotations

from pathlib import Path

import json

from camdl_scope import predictive
from tests.storekit import PREDICTION_REQUESTS, StoreKit

_PRED_HEADER = (
    "time\tpatch\tcondition\torigin\tlead\ttreatment\tfit_rhat_max\tfit_ess_min\tn_draws"
    "\tq05\tq25\tq50\tq75\tq95\n"
)
_PRED_ROWS = (
    "0\tBo\tnone\t0\t0\tcounterfactual\t1.01\t820\t2000\t0.5\t1.2\t2.0\t2.8\t3.6\n"
    "1\tBo\tnone\t0\t1\tcounterfactual\t1.01\t815\t2000\t0.6\t1.4\t2.3\t3.1\t4.0\n"
)
_OBS = "time\tpatch\tvalue\n0\tBo\t2\n1\tBo\t\n"  # second row: an observed hole


def _write_predict(run_dir: Path, stream: str = "cases") -> None:
    (run_dir / "predictive").mkdir(parents=True, exist_ok=True)
    (run_dir / "observed").mkdir(parents=True, exist_ok=True)
    (run_dir / "predictive" / f"{stream}.tsv").write_text(_PRED_HEADER + _PRED_ROWS)
    (run_dir / "observed" / f"{stream}.tsv").write_text(_OBS)


def test_discover_streams_union(tmp_path: Path):
    _write_predict(tmp_path, "cases")
    # An observed-only stream still surfaces (union of both dirs).
    (tmp_path / "observed" / "deaths.tsv").write_text("time\tvalue\n0\t1\n")
    assert predictive.discover_streams(tmp_path) == ["cases", "deaths"]


def test_discover_streams_absent_is_empty(tmp_path: Path):
    # No predictive/observed dirs at all (a fit that was never predicted).
    assert predictive.discover_streams(tmp_path) == []


def test_read_predictive_columns_and_values(tmp_path: Path):
    _write_predict(tmp_path)
    series = predictive.read_predictive(tmp_path, "cases")
    assert series is not None
    assert series.stream == "cases"
    df = series.table
    assert df.height == 2
    # The renderer's column layout round-trips faithfully.
    assert df.columns == [
        "time", "patch", "condition", "origin", "lead", "treatment", "fit_rhat_max", "fit_ess_min",
        "n_draws", "q05", "q25", "q50", "q75", "q95",
    ]
    assert df["q50"].to_list() == [2.0, 2.3]
    assert df["patch"].to_list() == ["Bo", "Bo"]


def test_read_observed_columns_and_hole(tmp_path: Path):
    _write_predict(tmp_path)
    series = predictive.read_observed(tmp_path, "cases")
    assert series is not None
    assert series.stream == "cases"
    df = series.table
    assert df.columns == ["time", "patch", "value"]
    # The hole (empty cell) reads back as a null.
    assert df["value"].to_list() == [2, None]


def test_read_absent_stream_is_none(tmp_path: Path):
    _write_predict(tmp_path, "cases")
    assert predictive.read_predictive(tmp_path, "nope") is None
    assert predictive.read_observed(tmp_path, "nope") is None
    # And an entirely un-predicted run.
    empty = tmp_path / "empty_run"
    empty.mkdir()
    assert predictive.read_predictive(empty, "cases") is None
    assert predictive.read_observed(empty, "cases") is None


def test_empty_file_is_none(tmp_path: Path):
    (tmp_path / "predictive").mkdir()
    (tmp_path / "predictive" / "cases.tsv").write_text("")  # 0 bytes -> NoDataError
    assert predictive.read_predictive(tmp_path, "cases") is None


_CALENDAR = '{"calendar": {"origin": "1910-01-01", "time_unit": "days", "days_per_unit": 1.0}}'


def test_read_calendar_from_predictive_sidecar(tmp_path: Path):
    (tmp_path / "predictive.json").write_text(_CALENDAR)
    cal = predictive.read_calendar(tmp_path)
    assert cal is not None
    assert cal.origin == "1910-01-01"
    assert cal.time_unit == "days"
    assert cal.days_per_unit == 1.0


def test_read_calendar_falls_back_to_observed_sidecar(tmp_path: Path):
    # No predictive.json; observed.json carries the calendar.
    (tmp_path / "observed.json").write_text(_CALENDAR)
    cal = predictive.read_calendar(tmp_path)
    assert cal is not None and cal.origin == "1910-01-01"


def test_read_calendar_absent_is_none(tmp_path: Path):
    # A relative-time fit: no sidecar / no calendar block -> no dates.
    assert predictive.read_calendar(tmp_path) is None
    (tmp_path / "predictive.json").write_text('{"schema": "camdl.predictive/v1"}')
    assert predictive.read_calendar(tmp_path) is None


def test_read_calendar_ignores_calendar_without_origin(tmp_path: Path):
    # A malformed / origin-less calendar is treated as no calendar, not a crash.
    (tmp_path / "predictive.json").write_text('{"calendar": {"time_unit": "days"}}')
    assert predictive.read_calendar(tmp_path) is None
    (tmp_path / "predictive.json").write_text("not json{")
    assert predictive.read_calendar(tmp_path) is None


def _run(root: Path) -> tuple[StoreKit, Path]:
    kit = StoreKit.create(root)
    return kit, kit.fit_run(kit.problem())


def test_predict_dirs_list_the_default_pair_first_then_each_kind_in_folder_order(tmp_path):
    kit, leaf = _run(tmp_path)
    forecast = kit.prediction(leaf, "forecast", name="forecast-000000000002")
    one_step = kit.prediction(leaf, "one_step", name="one_step-000000000001")
    long = kit.prediction(leaf, options={"n_draws": 400}, name="free_forward-bbbbbbbbbbbb")
    short = kit.prediction(leaf, name="free_forward-aaaaaaaaaaaa")
    both = kit.prediction(leaf, "all", name="all-cccccccccccc")
    dirs = predictive.predict_dirs(leaf)
    assert [(d.key, d.default) for d in dirs] == [
        (both.name, True), (short.name, False), (long.name, False),
        (one_step.name, False), (forecast.name, False),
    ]
    assert dirs[2].options == {"requests": PREDICTION_REQUESTS["free_forward"], "n_draws": 400}
    assert predictive.resolve_predict_dir(leaf) == both
    assert predictive.resolve_predict_dir(leaf, long.name) == long


def test_a_row_is_labelled_by_its_condition_except_in_a_forecast():
    assert predictive.row_request("none", "all") == "free_forward"
    assert predictive.row_request("filter", "all") == "one_step"
    assert predictive.row_request("filter", "one_step") == "one_step"
    # A forecast's rows are filtered through the origin, and are a forecast.
    assert predictive.row_request("filter", "forecast") == "forecast"
    # An undocumented condition keeps its own name.
    assert predictive.row_request("smoother", "all") == "smoother"


def test_another_runs_prediction_is_not_found(tmp_path):
    kit, leaf = _run(tmp_path)
    other = kit.fit_run(kit.problem("seir"))
    theirs = kit.prediction(other)
    kit.prediction(leaf)
    # Never substituted with this run's default.
    assert predictive.resolve_predict_dir(leaf, theirs.name) is None


def test_a_run_with_only_a_one_step_prediction_opens_it(tmp_path):
    kit, leaf = _run(tmp_path)
    one_step = kit.prediction(leaf, "one_step")
    assert predictive.resolve_predict_dir(leaf) == one_step


def test_only_completed_predictions_are_listed(tmp_path):
    kit, leaf = _run(tmp_path)
    done = kit.prediction(leaf, name="free_forward-bbbbbbbbbbbb")
    # A prediction still being written: its record says running. StoreKit
    # writes predictions completed, so the record is rewritten here.
    running = kit.prediction(leaf, name="free_forward-aaaaaaaaaaaa")
    rec = json.loads((running / "run.json").read_text())
    (running / "run.json").write_text(json.dumps({**rec, "status": "running", "finished": None}))
    # A folder with no records yet: a claim being made.
    (leaf / "predict" / "free_forward-000000000000" / "predictive").mkdir(parents=True)
    assert [d.key for d in predictive.predict_dirs(leaf)] == [done.name]


def test_never_predicted_run_reads_nothing(tmp_path):
    _kit, leaf = _run(tmp_path)
    assert predictive.predict_dirs(leaf) == []
    assert predictive.resolve_predict_dir(leaf) is None
