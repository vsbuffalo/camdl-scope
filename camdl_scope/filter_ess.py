"""Time-indexed particle-filter ESS profile (``filter_ess.tsv`` + summary block).

Reads the per-observation effective sample size profile that camdl writes at
the end of a PGAS run (``filter_ess.tsv`` + ``pgas_summary.json["filter_ess"]``),
and is ready for IF2/PMMH the moment upstream emits the same table alongside
``summary.json``.

Upstream TSV contract (``camdl/rust/crates/cli/src/fit/filter_ess.rs``)::

    chain\tobs\ttime\tess_mean\tess_min\tn_sweeps
    all\t0\t10\t482.1000\t310.5000\t200
    0\t0\t10\t490.2000\t310.5000\t100

Forward-compatible per-stream extension: if upstream later emits an optional
``stream`` column (e.g. ``all`` for the joint weight vector and ``<stream>``
for single-stream counterfactual ESS), every stream gets its own pooled and
per-chain series and ``stream_ess_mode`` reports ``"per_stream"``.

When no ``stream`` column exists (current camdl), the filter scores every
stream scheduled at a time stop jointly into one weight vector. If the run has
``observed/<stream>.tsv`` artifacts, this module matches each observation's
``time`` against the non-null observed times per stream so the UI can annotate
and highlight stops where a given stream was observed
(``stream_ess_mode == "schedule_only"``), while remaining explicit that the ESS
values themselves are the joint filter ESS at those stops.

Nothing here invents a starvation threshold: ``starved_below`` and
``starved_fraction`` are taken strictly from camdl's persisted summary block
and stay ``None`` when camdl did not record them.
"""

from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from . import predictive as predictive_mod

FILTER_ESS_TSV = "filter_ess.tsv"
FILTER_ESS_KEY = "filter_ess"
_SUMMARY_CANDIDATES = ("pgas_summary.json", "summary.json")
_TIME_MATCH_TOL = 1e-6

StreamEssMode = Literal["none", "schedule_only", "per_stream"]


@dataclass(frozen=True)
class FilterEssPoint:
    """One observation step's ESS summary across retained sweeps."""

    obs: int
    time: float
    ess_mean: float
    ess_min: float
    n_sweeps: int
    active_streams: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class FilterEssSeries:
    """Pooled + per-chain ESS series for one stream key (``"all"`` or a stream)."""

    pooled: list[FilterEssPoint] = field(default_factory=list)
    per_chain: dict[int, list[FilterEssPoint]] = field(default_factory=dict)


@dataclass(frozen=True)
class FilterEssProfile:
    """Full filter ESS profile + camdl's persisted summary metadata."""

    n_particles: int | None = None
    starved_fraction: float | None = None
    starved_below: float | None = None
    low_quantile: float | None = None
    n_obs: int = 0
    n_starved: int | None = None
    mean_min: float | None = None
    mean_low: float | None = None
    mean_median: float | None = None
    n_sweeps: int | None = None
    n_chains: int | None = None
    pooled: list[FilterEssPoint] = field(default_factory=list)
    per_chain: dict[int, list[FilterEssPoint]] = field(default_factory=dict)
    worst: list[FilterEssPoint] = field(default_factory=list)
    #: ``"per_stream"`` when ``filter_ess.tsv`` carries a ``stream`` column;
    #: ``"schedule_only"`` when observed stream schedules were matched onto
    #: joint-only ESS; ``"none"`` otherwise.
    stream_ess_mode: StreamEssMode = "none"
    #: Stream names available for selection / annotation, sorted.
    streams: list[str] = field(default_factory=list)
    #: Populated only when ``stream_ess_mode == "per_stream"`` (keyed by stream
    #: name, excluding ``"all"`` which lives in ``pooled`` / ``per_chain``).
    by_stream: dict[str, FilterEssSeries] = field(default_factory=dict)
    #: True when the pooled profile was recomputed over a user-selected chain
    #: subset rather than taken directly from camdl's all-chains summary.
    chains_filtered: bool = False


def _finite_float(x: object) -> float | None:
    if isinstance(x, bool) or x is None:
        return None
    if isinstance(x, (int, float)):
        v = float(x)
        return v if math.isfinite(v) else None
    if isinstance(x, str):
        s = x.strip()
        if not s:
            return None
        try:
            v = float(s)
        except ValueError:
            return None
        return v if math.isfinite(v) else None
    return None


def _opt_int(x: object) -> int | None:
    if isinstance(x, bool) or x is None:
        return None
    if isinstance(x, int):
        return x
    if isinstance(x, float) and math.isfinite(x) and x.is_integer():
        return int(x)
    if isinstance(x, str):
        s = x.strip()
        if not s:
            return None
        try:
            return int(s)
        except ValueError:
            return None
    return None


def _read_summary_block(leaf_dir: Path) -> dict[str, object] | None:
    """Return the ``filter_ess`` dict from ``pgas_summary.json`` or
    ``summary.json``, or ``None`` when absent / unreadable."""
    for name in _SUMMARY_CANDIDATES:
        path = leaf_dir / name
        if not path.is_file():
            continue
        try:
            raw = json.loads(path.read_text())
        except (OSError, UnicodeDecodeError, ValueError):
            continue
        if isinstance(raw, dict):
            block = raw.get(FILTER_ESS_KEY)
            if isinstance(block, dict):
                return block
    return None


def _read_observed_schedules(leaf_dir: Path) -> dict[str, list[float]]:
    """Map each observed stream name to its sorted non-null observation times.

    Reads ``observed/<stream>.tsv`` from the run's default predict directory
    (CAS layout ``<leaf>/predict/<key>/observed/``), falling back to a direct
    ``<leaf>/observed/`` directory when present. Missing or unparseable
    artifacts yield ``{}``.
    """
    pdir = predictive_mod.resolve_predict_dir(leaf_dir)
    obs_dir = (
        pdir / predictive_mod.OBSERVED_DIR
        if pdir is not None
        else leaf_dir / predictive_mod.OBSERVED_DIR
    )
    if not obs_dir.is_dir():
        return {}

    schedules: dict[str, list[float]] = {}
    for path in sorted(obs_dir.glob("*.tsv")):
        stream = path.stem
        table = predictive_mod._read_tsv(path)
        if table is None or table.height == 0:
            continue
        if "time" not in table.columns or "value" not in table.columns:
            continue
        times: set[float] = set()
        for t_raw, v_raw in zip(table["time"].to_list(), table["value"].to_list()):
            t = _finite_float(t_raw)
            v = _finite_float(v_raw)
            if t is not None and v is not None:
                times.add(t)
        if times:
            schedules[stream] = sorted(times)
    return schedules


def _time_in_sorted(times: list[float], target: float, tol: float = _TIME_MATCH_TOL) -> bool:
    """Binary search whether ``target`` matches any value in sorted ``times``."""
    lo, hi = 0, len(times)
    while lo < hi:
        mid = (lo + hi) // 2
        if times[mid] < target:
            lo = mid + 1
        else:
            hi = mid
    if lo < len(times) and abs(times[lo] - target) <= tol:
        return True
    if lo > 0 and abs(times[lo - 1] - target) <= tol:
        return True
    return False


def _annotate_streams(
    points: list[FilterEssPoint],
    schedules: dict[str, list[float]],
) -> list[FilterEssPoint]:
    if not schedules or not points:
        return points
    stream_names = sorted(schedules.keys())
    out: list[FilterEssPoint] = []
    for pt in points:
        active = [
            s for s in stream_names if _time_in_sorted(schedules[s], pt.time)
        ]
        out.append(
            FilterEssPoint(
                obs=pt.obs,
                time=pt.time,
                ess_mean=pt.ess_mean,
                ess_min=pt.ess_min,
                n_sweeps=pt.n_sweeps,
                active_streams=active,
            )
        )
    return out


def _parse_tsv(
    path: Path,
) -> tuple[dict[str, FilterEssSeries], bool] | None:
    """Parse ``filter_ess.tsv`` into ``({stream_key: FilterEssSeries}, has_stream_col)``.

    Returns ``None`` when the file is missing, unreadable, or has no valid rows.
    """
    if not path.is_file():
        return None
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return None

    reader = csv.DictReader(text.splitlines(), delimiter="\t")
    if not reader.fieldnames:
        return None
    fields = {f.strip() for f in reader.fieldnames if f}
    required = {"chain", "obs", "time", "ess_mean", "ess_min", "n_sweeps"}
    if not required.issubset(fields):
        return None
    has_stream_col = "stream" in fields

    pooled_map: dict[str, list[FilterEssPoint]] = {}
    chain_map: dict[str, dict[int, list[FilterEssPoint]]] = {}

    for row in reader:
        chain_raw = (row.get("chain") or "").strip()
        obs = _opt_int(row.get("obs"))
        time = _finite_float(row.get("time"))
        ess_mean = _finite_float(row.get("ess_mean"))
        ess_min = _finite_float(row.get("ess_min"))
        n_sweeps = _opt_int(row.get("n_sweeps"))
        if (
            not chain_raw
            or obs is None
            or time is None
            or ess_mean is None
            or ess_min is None
            or n_sweeps is None
            or n_sweeps <= 0
        ):
            continue

        stream_key = (row.get("stream") or "").strip() if has_stream_col else "all"
        if not stream_key:
            stream_key = "all"

        pt = FilterEssPoint(
            obs=obs,
            time=time,
            ess_mean=ess_mean,
            ess_min=ess_min,
            n_sweeps=n_sweeps,
        )
        if chain_raw.lower() == "all":
            pooled_map.setdefault(stream_key, []).append(pt)
        else:
            cid = _opt_int(chain_raw)
            if cid is None:
                continue
            chain_map.setdefault(stream_key, {}).setdefault(cid, []).append(pt)

    keys = sorted(set(pooled_map.keys()) | set(chain_map.keys()))
    if not keys:
        return None

    out: dict[str, FilterEssSeries] = {}
    for k in keys:
        pooled = sorted(pooled_map.get(k, []), key=lambda p: (p.obs, p.time))
        per_chain = {
            cid: sorted(pts, key=lambda p: (p.obs, p.time))
            for cid, pts in sorted(chain_map.get(k, {}).items())
        }
        out[k] = FilterEssSeries(pooled=pooled, per_chain=per_chain)
    return out, has_stream_col


def _pool_from_chains(
    per_chain: dict[int, list[FilterEssPoint]],
) -> list[FilterEssPoint]:
    """Exact sweep-weighted pooled mean and minimum across chains per ``obs``."""
    by_obs: dict[int, list[FilterEssPoint]] = {}
    for pts in per_chain.values():
        for pt in pts:
            by_obs.setdefault(pt.obs, []).append(pt)

    pooled: list[FilterEssPoint] = []
    for obs in sorted(by_obs.keys()):
        pts = by_obs[obs]
        total_sweeps = sum(p.n_sweeps for p in pts)
        if total_sweeps <= 0:
            continue
        wmean = sum(p.ess_mean * p.n_sweeps for p in pts) / total_sweeps
        wmin = min(p.ess_min for p in pts)
        pooled.append(
            FilterEssPoint(
                obs=obs,
                time=pts[0].time,
                ess_mean=wmean,
                ess_min=wmin,
                n_sweeps=total_sweeps,
                active_streams=list(pts[0].active_streams),
            )
        )
    return pooled


def _quantile_linear(values: list[float], q: float) -> float | None:
    """Linear-interpolated quantile matching camdl's ``crate::quantile::quantile``."""
    if not values:
        return None
    s = sorted(values)
    if len(s) == 1:
        return s[0]
    pos = max(0.0, min(1.0, q)) * (len(s) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return s[lo]
    frac = pos - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


def _parse_worst_from_summary(block: dict[str, object]) -> list[FilterEssPoint]:
    raw = block.get("worst")
    if not isinstance(raw, list):
        return []
    out: list[FilterEssPoint] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        obs = _opt_int(item.get("obs"))
        time = _finite_float(item.get("time"))
        mean = _finite_float(item.get("mean"))
        mn = _finite_float(item.get("min"))
        n_sweeps = _opt_int(item.get("n_sweeps"))
        if (
            obs is None
            or time is None
            or mean is None
            or mn is None
            or n_sweeps is None
        ):
            continue
        out.append(
            FilterEssPoint(
                obs=obs,
                time=time,
                ess_mean=mean,
                ess_min=mn,
                n_sweeps=n_sweeps,
            )
        )
    return out


def _filter_series(
    series: FilterEssSeries,
    selected_chains: set[int] | None,
) -> tuple[FilterEssSeries, bool]:
    """Filter ``per_chain`` to ``selected_chains`` when it strictly narrows
    the available chains, recomputing the exact sweep-weighted ``pooled`` line."""
    if selected_chains is None or not series.per_chain:
        pooled = series.pooled or _pool_from_chains(series.per_chain)
        return FilterEssSeries(pooled=pooled, per_chain=series.per_chain), False

    all_ids = set(series.per_chain.keys())
    kept_ids = all_ids & selected_chains
    if kept_ids == all_ids:
        pooled = series.pooled or _pool_from_chains(series.per_chain)
        return FilterEssSeries(pooled=pooled, per_chain=series.per_chain), False

    sub_chains = {cid: series.per_chain[cid] for cid in sorted(kept_ids)}
    return FilterEssSeries(pooled=_pool_from_chains(sub_chains), per_chain=sub_chains), True


def read_filter_ess(
    leaf_dir: Path | None,
    *,
    selected_chains: set[int] | None = None,
) -> FilterEssProfile | None:
    """Read a run's time-indexed particle-filter ESS profile, or ``None`` if
    neither ``filter_ess.tsv`` nor a ``filter_ess`` summary block is present.

    When ``selected_chains`` strictly subsets the chains present in
    ``filter_ess.tsv``, per-chain series are restricted to that subset and the
    pooled series and summary statistics are recomputed exactly over those
    chains (while preserving camdl's persisted ``starved_below`` /
    ``starved_fraction`` / ``n_particles``).
    """
    if leaf_dir is None:
        return None
    leaf_dir = Path(leaf_dir)

    summary = _read_summary_block(leaf_dir)
    parsed = _parse_tsv(leaf_dir / FILTER_ESS_TSV)
    if summary is None and parsed is None:
        return None

    # Metadata persisted by camdl (never invented when absent).
    n_particles = _opt_int(summary.get("n_particles")) if summary else None
    starved_fraction = _finite_float(summary.get("starved_fraction")) if summary else None
    starved_below = _finite_float(summary.get("starved_below")) if summary else None
    low_quantile = _finite_float(summary.get("low_quantile")) if summary else None

    pooled: list[FilterEssPoint] = []
    per_chain: dict[int, list[FilterEssPoint]] = {}
    by_stream: dict[str, FilterEssSeries] = {}
    stream_ess_mode: StreamEssMode = "none"
    streams: list[str] = []
    chains_filtered = False

    if parsed is not None:
        series_by_key, has_stream_col = parsed
        joint_raw = series_by_key.get("all")
        if joint_raw is None and len(series_by_key) == 1:
            joint_raw = next(iter(series_by_key.values()))
        if joint_raw is not None:
            joint, chains_filtered = _filter_series(joint_raw, selected_chains)
            pooled = joint.pooled
            per_chain = joint.per_chain

        named_keys = [k for k in sorted(series_by_key.keys()) if k != "all"]
        if has_stream_col and named_keys:
            stream_ess_mode = "per_stream"
            streams = named_keys
            for k in named_keys:
                s_filtered, _ = _filter_series(series_by_key[k], selected_chains)
                by_stream[k] = s_filtered
        else:
            schedules = _read_observed_schedules(leaf_dir)
            if schedules:
                matched_streams = sorted(
                    s
                    for s, times in schedules.items()
                    if any(_time_in_sorted(times, pt.time) for pt in pooled)
                )
                if matched_streams:
                    matched_schedules = {s: schedules[s] for s in matched_streams}
                    pooled = _annotate_streams(pooled, matched_schedules)
                    per_chain = {
                        cid: _annotate_streams(pts, matched_schedules)
                        for cid, pts in per_chain.items()
                    }
                    stream_ess_mode = "schedule_only"
                    streams = matched_streams

    # Summary numbers: use camdl's exact persisted numbers when unfiltered;
    # recompute from the filtered pooled curve when chains were subsetted or
    # when only the TSV exists.
    if summary is not None and not chains_filtered:
        n_obs = _opt_int(summary.get("n_obs")) or len(pooled)
        n_starved = _opt_int(summary.get("n_starved"))
        mean_min = _finite_float(summary.get("mean_min"))
        mean_low = _finite_float(summary.get("mean_low"))
        mean_median = _finite_float(summary.get("mean_median"))
        n_sweeps = _opt_int(summary.get("n_sweeps"))
        n_chains = _opt_int(summary.get("n_chains"))
        worst = _parse_worst_from_summary(summary)
        if stream_ess_mode == "schedule_only" and worst:
            by_obs_streams = {pt.obs: pt.active_streams for pt in pooled}
            worst = [
                FilterEssPoint(
                    obs=w.obs,
                    time=w.time,
                    ess_mean=w.ess_mean,
                    ess_min=w.ess_min,
                    n_sweeps=w.n_sweeps,
                    active_streams=list(by_obs_streams.get(w.obs, [])),
                )
                for w in worst
            ]
    else:
        means = [p.ess_mean for p in pooled]
        n_obs = len(pooled)
        q_low = low_quantile if low_quantile is not None else 0.10
        mean_min = min(means) if means else None
        mean_low = _quantile_linear(means, q_low)
        mean_median = _quantile_linear(means, 0.5)
        n_chains = len(per_chain) if per_chain else None
        # Total sweeps across chains (max n_sweeps at any obs in pooled).
        n_sweeps = max((p.n_sweeps for p in pooled), default=0) or None
        if starved_below is not None:
            starved = [p for p in pooled if p.ess_mean < starved_below]
            starved.sort(key=lambda p: (p.ess_mean, p.obs))
            n_starved = len(starved)
            worst = starved[:5]
        else:
            n_starved = None
            worst = sorted(pooled, key=lambda p: (p.ess_mean, p.obs))[:5]

    return FilterEssProfile(
        n_particles=n_particles,
        starved_fraction=starved_fraction,
        starved_below=starved_below,
        low_quantile=low_quantile,
        n_obs=n_obs,
        n_starved=n_starved,
        mean_min=mean_min,
        mean_low=mean_low,
        mean_median=mean_median,
        n_sweeps=n_sweeps,
        n_chains=n_chains,
        pooled=pooled,
        per_chain=per_chain,
        worst=worst,
        stream_ess_mode=stream_ess_mode,
        streams=streams,
        by_stream=by_stream,
        chains_filtered=chains_filtered,
    )
