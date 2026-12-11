"""The chain census: where every chain of a multi-chain fit stands, folded from
``events.jsonl`` (see ``camdl_scope/census.py``)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from camdl_scope.census import read_census

SCHEMA = "camdl.events/v1"


def _line(event: dict, at: str) -> str:
    return json.dumps({"format": 1, "n": 0, "at": at, "event": {"schema": SCHEMA, **event}}) + "\n"


def _progress(chain: int, step: int, at: str, of: int = 10) -> str:
    return _line({"event": "progress", "chain": chain, "step": step, "of": of}, at)


def _dropped(chain: int, at: str) -> str:
    reason = "EssCollapsed { last_ess: [1.1] } at obs_window=503"
    return _line(
        {"event": "finding",
         "finding": {"kind": {"type": "bad_init", "chain_id": chain, "reason": reason}}},
        at,
    )


def _t(seconds: int) -> str:
    return f"2026-12-11T00:{seconds // 60:02d}:{seconds % 60:02d}Z"


@pytest.fixture
def leaf(tmp_path: Path) -> Path:
    return tmp_path


def test_counts_each_chain_by_state(leaf: Path):
    # Chain 0 finished, 1 running at 4, 2 dropped after reaching 3, and of the
    # 5 declared, 3 and 4 have not reported.
    (leaf / "events.jsonl").write_text(
        _progress(0, 5, _t(0)) + _progress(1, 2, _t(0)) + _progress(2, 3, _t(10))
        + _dropped(2, _t(15)) + _progress(0, 10, _t(20)) + _progress(1, 4, _t(20))
    )
    c = read_census(leaf, 5)
    assert c is not None
    assert (c.n_finished, c.running, c.n_dropped, c.n_not_started) == (1, {1: 4}, 1, 2)
    g = c.dropped[0]
    assert (g.kind, g.n, g.reached_min, g.reached_max) == ("EssCollapsed", 1, 3, 3)


def test_percent_counts_work_forfeited_by_drops_as_resolved(leaf: Path):
    # 5 chains x 10 iterations = 50 planned. Resolved: 10 (finished) + 4
    # (running) + 3 run and 7 forfeited (dropped) = 24, so 48%.
    (leaf / "events.jsonl").write_text(
        _progress(0, 10, _t(0)) + _progress(1, 4, _t(10)) + _progress(2, 3, _t(20))
        + _dropped(2, _t(20))
    )
    assert read_census(leaf, 5).pct == 48


def test_eta_is_remaining_work_over_the_rate_so_far(leaf: Path):
    # 17 chain-iterations reported over 20 s; remaining: chain 1's 6 plus 2
    # unstarted chains x 10 = 26, so 26 / (17/20) seconds.
    (leaf / "events.jsonl").write_text(
        _progress(0, 10, _t(0)) + _progress(1, 4, _t(10)) + _progress(2, 3, _t(20))
        + _dropped(2, _t(20))
    )
    assert read_census(leaf, 5).eta_seconds == pytest.approx(26 / (17 / 20))


def test_reads_only_appended_whole_lines(leaf: Path):
    log = leaf / "events.jsonl"
    log.write_text(_progress(0, 2, _t(0)))
    assert read_census(leaf, 2).running == {0: 2}
    # A line still being written is left for the next read.
    whole = _progress(0, 6, _t(5))
    with log.open("a") as fh:
        fh.write(whole[:20])
    assert read_census(leaf, 2).running == {0: 2}
    with log.open("a") as fh:
        fh.write(whole[20:])
    assert read_census(leaf, 2).running == {0: 6}


def test_a_replaced_log_is_folded_again_from_the_start(leaf: Path):
    log = leaf / "events.jsonl"
    log.write_text(_progress(0, 2, _t(0)) + _progress(1, 2, _t(0)))
    assert read_census(leaf, 2).n_not_started == 0
    log.write_text(_progress(0, 1, _t(0)))
    c = read_census(leaf, 2)
    assert (c.running, c.n_not_started) == ({0: 1}, 1)


def test_no_census_without_a_log_or_before_any_chain_reports(leaf: Path):
    assert read_census(leaf, 4) is None
    (leaf / "events.jsonl").write_text(_line({"event": "begin"}, _t(0)))
    assert read_census(leaf, 4) is None


def test_without_a_declared_count_states_are_counted_but_not_the_whole(leaf: Path):
    (leaf / "events.jsonl").write_text(_progress(0, 10, _t(0)) + _progress(1, 3, _t(9)))
    c = read_census(leaf, None)
    assert (c.n_finished, len(c.running), c.n_not_started, c.pct) == (1, 1, None, None)
