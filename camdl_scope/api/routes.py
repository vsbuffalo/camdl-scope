"""Read-only API routes — the typed projection of the run store as JSON.

Each request resolves the store fresh via ``current_store()`` (so the CLI and
tests can repoint it), discovers runs through :mod:`camdl_scope.ingest`, builds
a :class:`~camdl_scope.state.RunState` server-side, and serializes the
diagnostics / docs / schema the core already computed. No statistic is computed
in the browser; every number here is produced in Python (the proposal's
correctness guardrail).

A run state is rebuilt per request (a full tail-read of each chain). That is
fine for finished fits polled infrequently; a signature-keyed cache is a clean
later optimization, not a correctness requirement.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from fastapi import APIRouter, HTTPException, Query

from .. import compare as compare_mod
from .. import chainrecord as chainrecord_mod
from .. import crosschain as crosschain_mod
from .. import decomposition as decomp_mod
from .. import if2 as if2_mod
from .. import particles as particles_mod
from .. import diagnostics as diag_mod
from .. import ingest
from .. import mle as mle_mod
from .. import model_source as model_source_mod
from .. import predictive
from .. import sims as sims_mod
from .. import storeinfo
from .. import verdict as verdict_mod
from .. import profiles as profiles_mod
from .. import quantities as quantities_mod
from . import if2_routes
from ..assembly import RunOverview, build_run_overview, build_run_state
from ..grouping import group_params
from ..highlight import HIGHLIGHT_CSS, highlight_camdl, highlight_toml
from ..verdict import UnsupportedSchema
from ..state import (
    AUX_COLUMNS,
    ChainSummary,
    PriorFamily,
    PriorSpec,
    RunMeta,
    RunProgress,
    RunState,
    Status,
    capabilities_for,
)
from ..census import ChainCensus
from .models import (
    BestDrawsModel,
    ChainCensusModel,
    DroppedGroupModel,
    Calendar,
    ChainLoglikModel,
    ChainLoglikRow,
    ChainMessage,
    ChainMixing,
    If2ChainProgress,
    If2DiagnosticsResponse,
    If2ProgressResponse,
    PanelColumn,
    RhatWithheldGroup,
    PriorPosteriorResponse,
    PriorPosteriorRow,
    RunCapabilitiesModel,
    SamplerPanel,
    CompareCandidate,
    CompareCandidates,
    CompareResponse,
    CompareRow,
    DiagnosticsResponse,
    DimensionInfo,
    DrawsResponse,
    FindingGroup,
    MleParam,
    MleResponse,
    MleSearch,
    MleRestart,
    ModelGraph,
    ModelRender,
    ObservedPoint,
    ParamDiagnostic,
    ParamFamily,
    ParamGroups,
    ParamPosterior,
    ParamTrace,
    PosteriorResponse,
    PredictivePoint,
    PredictiveResponse,
    PriorCurve,
    ProfilePendingPoint,
    ProfilePoint,
    ProfileResponse,
    ProfileSummary,
    ProgressInfo,
    QuantityBandPoint,
    QuantityInfo,
    PredictInfo,
    QuantityScalarRow,
    QuantityScalarsResponse,
    QuantitySeriesResponse,
    RunDetail,
    RunSummary,
    SimBandPoint,
    SimMemberSeries,
    SimSeriesResponse,
    SimSummary,
    SourceFile,
    SourceResponse,
    StreamInfo,
    TraceSeries,
    TracesResponse,
    StoreDirRow,
    StoreKindRow,
    StoreResponse,
    StoreRunRow,
    StoreScanState,
    StoreSnapshotModel,
    StreamSpreadRow,
    TargetDecompositionModel,
    TargetTermRow,
    CrossChainCompatModel,
    FilterEssModel,
    FilterEssPointModel,
    FilterEssSeriesModel,
    HealthStatRow,
    LeafRowModel,
    ParticleHealthModel,
    VerdictModel,
)

router = APIRouter(prefix="/api")

_QUANTILES = (0.05, 0.25, 0.5, 0.75, 0.95)


def _store() -> Path:
    """The store to read, resolved fresh per request. Imported lazily from the
    app module to keep the import acyclic (app.py imports this module to mount
    the router)."""
    from .app import current_store

    return current_store()


# ---------------------------------------------------------------------------
# Run-state assembly (server-side; never shipped raw)
# ---------------------------------------------------------------------------


#: The warm-up share used when the run declares none.
_FALLBACK_WARMUP_PCT = 50


def _warmup_cutoff(rs: RunState, warmup_pct: int | None) -> int:
    """Iteration index that splits warm-up from the retained tail.

    ``warmup_pct`` is the viewer's slider. Without one, the cutoff is the
    warm-up the run declares (``burn_in``/``warmup`` in its fit.toml), which is
    the cutoff camdl's own R-hat, ESS and findings were computed at; numbers
    shown beside camdl's must come from the same draws. Only a run declaring
    none falls back to half of each chain."""
    lo = rs.min_iter() or 0
    hi = rs.max_iter() or lo
    if warmup_pct is None:
        declared = rs.meta.declared_burn_in
        if declared is not None:
            return min(max(int(declared), lo), hi)
        warmup_pct = _FALLBACK_WARMUP_PCT
    return int(lo + (hi - lo) * warmup_pct / 100.0)


def _all_warmup(rs: RunState, warmup_pct: int | None) -> bool:
    """Whether the run is still inside its declared burn-in, so every row is
    warm-up. Trimming at the cutoff would then leave at most the last row of
    each chain, which is when a sampler is most worth watching, so the trace
    and pair views show every row and say it is warm-up. A cutoff the viewer
    chose on the slider is honoured as set."""
    declared, last = rs.meta.declared_burn_in, rs.max_iter()
    return (warmup_pct is None and declared is not None
            and last is not None and last < declared)


def _first_shown_iter(rs: RunState, warmup_pct: int | None, cutoff: int) -> int:
    """The first iteration the trace and pair views show. Normally the warm-up
    cutoff; every row while the run is still inside its burn-in
    (:func:`_all_warmup`); and every row of an IF2 run, which has no burn-in,
    its rows being the path of a cooling search. A slider cutoff is honoured."""
    keep_all = _all_warmup(rs, warmup_pct) or (
        warmup_pct is None and ingest.is_point_estimate_algorithm(rs.meta.algorithm))
    return (rs.min_iter() or 0) if keep_all else cutoff


def _declared_warmup_pct(rs: RunState) -> float | None:
    """The declared warm-up as a share of the iterations on disk, for placing
    the slider; ``None`` when the run declares none or has no draws yet."""
    declared = rs.meta.declared_burn_in
    lo, hi = rs.min_iter(), rs.max_iter()
    if declared is None or lo is None or hi is None or hi <= lo:
        return None
    return min(max(100.0 * (declared - lo) / (hi - lo), 0.0), 100.0)


def _select_chains(rs: RunState, chains: str | None) -> bool:
    """Restrict ``rs.chains`` to a caller-chosen subset, in place; return whether
    a subset was actually applied.

    ``chains`` is a comma-separated include-list of chain ids (e.g. ``"0,2,3"``);
    ``None``/empty means all. Because every consumer (arviz R̂/ESS, pooled draws,
    per-chain traces) recomputes from ``rs.chains``, dropping a stuck chain here
    makes the whole run state — diagnostics included — reflect only the retained
    chains. Unknown ids are ignored; a selection that would keep nothing is
    treated as "all" so a request can never blank the run."""
    if not chains:
        return False
    keep = {int(tok) for tok in chains.split(",") if tok.strip().lstrip("-").isdigit()}
    kept = {cid: buf for cid, buf in rs.chains.items() if cid in keep}
    if kept and len(kept) < len(rs.chains):
        rs.chains = kept
        return True
    return False


def _chain_loglik_model(
    leaf: Path,
) -> tuple[ChainLoglikModel | None, str | None]:
    """camdl's persisted per-chain log-likelihood comparison for a leaf, as
    display text: ``(record, None)``, ``(None, None)`` when the leaf does not
    record one, or ``(None, why)`` when it does and this reader refused it."""
    try:
        rec = chainrecord_mod.read_chain_logliks(leaf)
    except ValueError as e:
        return None, f"camdl's chain log-likelihood record was not read: {e}"
    if rec is None:
        return None, None

    def t(v: float | None) -> str | None:
        return None if v is None else verdict_mod.number_text(v, decimals=2)

    return ChainLoglikModel(
        column=rec.column, column_absent=rec.column_absent,
        family_alpha=rec.family_alpha, min_ess=rec.min_ess,
        chains=[
            ChainLoglikRow(
                chain=c.chain, mean=t(c.mean), status=c.status, diff=t(c.diff),
                se=t(c.se), z=t(c.z), cutoff=t(c.cutoff), flagged=c.flagged,
                reason=c.reason, ess=t(c.ess),
            )
            for c in rec.chains
        ],
    ), None


def _camdl_findings(summary: ChainSummary | None) -> list[FindingGroup]:
    """camdl's stage findings, aggregated for display. Empty only when the
    stage wrote no summary (a run still sampling). A summary with no findings
    is camdl's all-clear and is shown as one: treating it as "no verdict"
    substituted the viewer's own findings, at its own warm-up, under a header
    that names camdl."""
    if summary is None:
        return []
    if not summary.findings:
        return [FindingGroup(
            kind="ok", severity="info",
            headline="No findings — camdl's diagnostics are within its thresholds.",
            params=[],
        )]
    return [
        FindingGroup(
            kind=g.kind, severity=g.severity.value,
            headline=g.headline, params=list(g.params),
            chain_messages=[ChainMessage(chain=c, message=m) for c, m in g.chain_messages],
        )
        for g in diag_mod.summarize_findings(summary.findings)
    ]


def _filter_ess_point(pt: object) -> FilterEssPointModel:
    return FilterEssPointModel(
        obs=pt.obs,  # type: ignore[attr-defined]
        time=float(pt.time),  # type: ignore[attr-defined]
        ess_mean=float(pt.ess_mean),  # type: ignore[attr-defined]
        ess_min=float(pt.ess_min),  # type: ignore[attr-defined]
        n_sweeps=int(pt.n_sweeps),  # type: ignore[attr-defined]
        active_streams=list(pt.active_streams),  # type: ignore[attr-defined]
    )


def _filter_ess_model(fe: object | None) -> FilterEssModel | None:
    if fe is None:
        return None
    return FilterEssModel(
        n_particles=fe.n_particles,  # type: ignore[attr-defined]
        starved_fraction=fe.starved_fraction,  # type: ignore[attr-defined]
        starved_below=fe.starved_below,  # type: ignore[attr-defined]
        low_quantile=fe.low_quantile,  # type: ignore[attr-defined]
        n_obs=fe.n_obs,  # type: ignore[attr-defined]
        n_starved=fe.n_starved,  # type: ignore[attr-defined]
        mean_min=fe.mean_min,  # type: ignore[attr-defined]
        mean_low=fe.mean_low,  # type: ignore[attr-defined]
        mean_median=fe.mean_median,  # type: ignore[attr-defined]
        n_sweeps=fe.n_sweeps,  # type: ignore[attr-defined]
        n_chains=fe.n_chains,  # type: ignore[attr-defined]
        pooled=[_filter_ess_point(p) for p in fe.pooled],  # type: ignore[attr-defined]
        per_chain={
            str(cid): [_filter_ess_point(p) for p in pts]
            for cid, pts in fe.per_chain.items()  # type: ignore[attr-defined]
        },
        worst=[_filter_ess_point(p) for p in fe.worst],  # type: ignore[attr-defined]
        stream_ess_mode=fe.stream_ess_mode,  # type: ignore[attr-defined]
        streams=list(fe.streams),  # type: ignore[attr-defined]
        by_stream={
            sname: FilterEssSeriesModel(
                pooled=[_filter_ess_point(p) for p in series.pooled],
                per_chain={
                    str(cid): [_filter_ess_point(p) for p in pts]
                    for cid, pts in series.per_chain.items()
                },
            )
            for sname, series in fe.by_stream.items()  # type: ignore[attr-defined]
        },
        chains_filtered=bool(fe.chains_filtered),  # type: ignore[attr-defined]
    )


def _particle_health(
    rs: RunState,
    cutoff: int,
    *,
    selected_chains: set[int] | None = None,
) -> ParticleHealthModel:
    """Project filter health. Chain-keyed maps go out with string keys, since
    JSON object keys are strings and a numeric key would round-trip as one
    anyway."""
    h = particles_mod.particle_health(
        rs, cutoff, selected_chains=selected_chains
    )
    return ParticleHealthModel(
        method=h.method,
        available=h.available,
        reason=h.reason,
        particles=h.particles,
        stats=[
            HealthStatRow(
                key=s.key, label=s.label, value=s.value, unit=s.unit,
                note=s.note, band=s.band, severity=s.severity,
            )
            for s in h.stats
        ],
        renewal_profile=h.renewal_profile,
        renewal_by_chain={str(k): v for k, v in h.renewal_by_chain.items()},
        longest_stall_by_chain={str(k): v for k, v in h.longest_stall_by_chain.items()},
        ess_min_by_chain={str(k): float(v) for k, v in h.ess_min_by_chain.items() if np.isfinite(v)},
        ess_mean_by_chain={str(k): float(v) for k, v in h.ess_mean_by_chain.items() if np.isfinite(v)},
        filter_ess=_filter_ess_model(h.filter_ess),
    )


def _cross_chain(meta: RunMeta) -> CrossChainCompatModel | None:
    """Project the cross-chain matrix, mapping non-finite cells to ``null``.

    JSON has no NaN, and emitting a bare ``NaN`` token produces a body the
    browser refuses to parse — the whole response would fail, not just the
    cell."""
    c = crosschain_mod.read_compat(meta.leaf_dir)
    if c is None:
        return None
    return CrossChainCompatModel(
        chains=c.chains,
        centred=[
            [(v if isinstance(v, float) and np.isfinite(v) else None) for v in row]
            for row in c.centred
        ],
        order=c.order,
        terms=c.terms,
        draw=c.draw,
        diagonal_dominance=c.diagonal_dominance,
        asymmetry=c.asymmetry,
        has_positive_offdiagonal=c.has_positive_offdiagonal,
        n_nonfinite=c.n_nonfinite,
    )


def _decomposition(rs: RunState, cutoff: int) -> TargetDecompositionModel:
    """Project the target decomposition, with the per-stream drill-down that
    answers the follow-up when the observation term is the one separating the
    chains."""
    d = decomp_mod.decompose_target(rs, cutoff)
    return TargetDecompositionModel(
        available=d.available,
        reason=d.reason,
        chain_ids=d.chain_ids,
        terms=[
            TargetTermRow(
                key=t.key, label=t.label, note=t.note, share=t.share,
                range_nats=t.range_nats, sd_nats=t.sd_nats,
                chain_means=t.chain_means,
            )
            for t in d.terms
        ],
        total_range=d.total_range,
        total_sd=d.total_sd,
        residual_max=d.residual_max,
        residual_tol=decomp_mod.RESIDUAL_TOL,
        initial_state_derived=d.initial_state_derived,
        streams=[
            StreamSpreadRow(
                stream=s.stream, share=s.share, range_nats=s.range_nats,
                chain_means=s.chain_means,
            )
            for s in (decomp_mod.decompose_streams(rs, cutoff) if d.available else [])
        ],
    )


def _dead_chain_ids(rs: RunState) -> list[int]:
    """Chains that produced NO draws and never will — a trace file with a
    header and nothing under it, in a run that has stopped.

    The run's status is what separates dead from merely behind: while sampling
    is live a header-only chain may still be starting up, but once the run is
    done/failed/stalled it never sampled at all. camdl skips a chain whose
    initial complete-data log-posterior is non-finite (``bad_init`` — e.g. an
    observation term of -inf) and completes the run regardless, so a finished
    fit can be missing half its chains while reporting ``done``. Calling those
    "warming up" told the reader to wait for draws that will never come."""
    if rs.status in (Status.RUNNING, Status.WARMING):
        return []
    return sorted(cid for cid, buf in rs.chains.items() if buf.n == 0)


def _drop_warming_chains(rs: RunState, cutoff: int, floor: int = 4) -> int:
    """Drop chains that have too few post-warm-up draws to diagnose, in place;
    return how many were dropped.

    A staggered fit can have chains that haven't produced draws yet (still in
    burn-in). ``_tail_arrays`` short-circuits to ``None`` the moment *any* chain
    is empty (arviz needs a rectangular array), so a single warming chain would
    otherwise suppress R̂/ESS for the whole run even when the others have
    hundreds of draws. Pruning the not-yet-ready chains here lets diagnostics
    compute on the chains that *are* ready. ``floor`` is arviz's minimum for a
    meaningful per-chain estimate. If no chain clears the floor we leave the run
    untouched so the normal "no draws yet" path still applies."""
    ready = {
        cid: buf
        for cid, buf in rs.chains.items()
        if buf.iters.size and int((buf.iters >= cutoff).sum()) >= floor
    }
    dropped = len(rs.chains) - len(ready)
    if ready and dropped:
        rs.chains = ready
        return dropped
    return 0


def _min_ess(summary: ChainSummary) -> tuple[float | None, list[str]]:
    """The min-param ESS that bounds a run's usable sample, or ``None`` with the
    parameters that make it unreportable.

    A parameter with no ESS is not a parameter to skip — it is the reason the
    minimum cannot be stated. Older camdl deliberately wrote no ESS for a
    parameter whose chains disagree (R̂ > 1.1), since summing per-chain ESS
    across separated chains overstates the effective N for the joint posterior.
    Filtering those out silently took the minimum over the CONVERGED parameters
    only, which inverts as a fit improves: as more parameters begin reporting an
    ESS, worse minima are admitted and the headline efficiency falls. Two real
    runs of one model differing only in particle count showed the better fit
    (R̂ 2.64 → 1.46) reporting 13× worse efficiency.

    "Assessed" is decided by R̂, not by ESS. A parameter with no finite R̂ was
    never assessable across chains (a constant column, or fewer than two usable
    chains), so it has no pooled ESS to suppress and must not trigger the
    withholding — otherwise every excluded-chains view loses its efficiency
    line. A parameter WITH a finite R̂ but no ESS means exactly "chains
    disagree", and that blank is the diagnosis.
    """
    # Only an ASSESSED parameter (finite R̂) missing its ESS withholds the
    # metric. A parameter without R̂ never had a cross-chain assessment to
    # suppress, so it cannot be evidence that chains disagree — but if it does
    # carry an ESS, that ESS still bounds the usable sample and belongs in the
    # minimum.
    missing = sorted(
        p
        for p, r in summary.rhat.items()
        if r is not None and np.isfinite(r) and summary.ess.get(p) is None
    )
    if missing:
        return None, missing
    vals = [
        v for v in summary.ess.values() if v is not None and np.isfinite(v) and v > 0
    ]
    return (min(vals) if vals else None), []


def _efficiency_metrics(
    summary: ChainSummary | None, n_samples: int
) -> tuple[float | None, float | None]:
    """Run-level, thinning-invariant efficiency, computed the way camdl's
    ``fit summary`` reports it — method-agnostic (PGAS / PMMH / mh-ode / nuts all
    write the same ``thin`` + ``ess`` primitives).

    ESS/iteration = min-param ESS / (n_samples × thin): ``n_samples`` is kept
    (thinned) draws across all chains, so ``× thin`` recovers the raw sampling
    steps, making the ratio invariant to the thinning factor and iteration count
    — the number to compare samplers with. ESS/second = min-param ESS /
    wall-clock (thinning-invariant but hardware-dependent). Both key off the
    *slowest* parameter (min ESS), which bounds usable ESS. ``(None, None)``
    without an authoritative summary (a still-live fit), and when the minimum is
    unreportable because an assessed parameter has no ESS — see
    :func:`_min_ess`, which is the semantics camdl's ``fit summary`` reports
    (its ``MinEss::{Reported, Unreportable, NoParams}``), rather than an
    independently-derived arithmetic that can disagree with it on the same fit.
    """
    if summary is None:
        return None, None
    min_ess, _missing = _min_ess(summary)
    if min_ess is None:
        return None, None
    raw_iters = n_samples * max(summary.thin, 1)
    ess_per_iter = (min_ess / raw_iters) if raw_iters > 0 else None
    wt = summary.wall_time_secs
    ess_per_sec = (min_ess / wt) if (wt is not None and wt > 0) else None
    return ess_per_iter, ess_per_sec


def _live_ess_per_iter(
    diag: "diag_mod.Diagnostics", n_chains: int, thin: int
) -> float | None:
    """A live ESS/iteration estimate for a still-sampling run that has no
    authoritative summary yet: min live arviz bulk-ESS over the post-warm-up
    tail, divided by the raw sampling iterations that tail spans (tail draws ×
    chains × thin, with ``thin`` from fit.toml). Same shape as the summary
    metric, so it updates live and is superseded by the authoritative number the
    moment the stage writes its summary. ESS/second stays absent — a running fit
    has no final wall-clock."""
    ess_vals = [
        d.bulk_ess
        for d in diag.per_param.values()
        if np.isfinite(d.bulk_ess) and d.bulk_ess > 0
    ]
    if not ess_vals:
        return None
    raw_iters = diag.n_tail * n_chains * max(thin, 1)
    return (min(ess_vals) / raw_iters) if raw_iters > 0 else None


# ---------------------------------------------------------------------------
# Formatting / projection helpers
# ---------------------------------------------------------------------------


def _g(x: float) -> str:
    """Compact number for a prior label: drops trailing zeros (``0.0`` -> ``0``,
    ``-0.6`` -> ``-0.6``)."""
    return f"{float(x):g}"


def _format_prior(spec: PriorSpec | None) -> str | None:
    """A resolved prior as a human label, e.g. ``LogNormal(μ=-0.6, σ=0.4)``,
    ``Beta(α=3, β=6)``, ``Uniform(0, 1)``, ``Flat[-5, 5]``. ``None`` when there
    is no prior to render."""
    if spec is None:
        return None
    a = spec.args
    f = spec.family
    if f is PriorFamily.NORMAL:
        return f"Normal(μ={_g(a.get('mu', 0.0))}, σ={_g(a.get('sigma', 1.0))})"
    if f is PriorFamily.LOGNORMAL:
        return f"LogNormal(μ={_g(a.get('mu', 0.0))}, σ={_g(a.get('sigma', 1.0))})"
    if f is PriorFamily.HALFNORMAL:
        return f"HalfNormal(σ={_g(a.get('sigma', 1.0))})"
    if f is PriorFamily.BETA:
        return f"Beta(α={_g(a.get('alpha', 1.0))}, β={_g(a.get('beta', 1.0))})"
    if f is PriorFamily.GAMMA:
        return f"Gamma(α={_g(a.get('alpha', 1.0))}, β={_g(a.get('beta', 1.0))})"
    if f is PriorFamily.EXPONENTIAL:
        return f"Exponential(rate={_g(a.get('rate', 1.0))})"
    if f is PriorFamily.UNIFORM:
        return f"Uniform({_g(a.get('lo', 0.0))}, {_g(a.get('hi', 1.0))})"
    if f is PriorFamily.LOGUNIFORM:
        return f"LogUniform({_g(a.get('lo', 1e-9))}, {_g(a.get('hi', 1.0))})"
    if f is PriorFamily.TRUNCNORMAL:
        lo, hi = ingest.trunc_support(spec)
        return (
            f"TruncNormal(μ={_g(a.get('mu', 0.0))}, σ={_g(a.get('sigma', 1.0))})"
            f"[{_g(lo)}, {_g(hi)}]"
        )
    # FLAT: a bounds-only / improper prior. When it stands in for a family this
    # build cannot draw, the label says so — the number beside it is a uniform's,
    # not the declared prior's, and that is the reader's to know.
    if spec.unsupported:
        box = f"[{_g(spec.bounds[0])}, {_g(spec.bounds[1])}]" if spec.bounds else ""
        return f"{spec.unsupported} (unsupported — read as Flat{box})"
    if spec.bounds is not None:
        lo, hi = spec.bounds
        return f"Flat[{_g(lo)}, {_g(hi)}]"
    return "Flat"


def _finite_or_none(x: float | None) -> float | None:
    """A diagnostic value for the wire: ``None`` unless it is a finite float
    (Starlette serializes with ``allow_nan=False``, so NaN/inf cannot ship)."""
    if x is None:
        return None
    x = float(x)
    return x if np.isfinite(x) else None


def _progress_info(prog: RunProgress | None) -> ProgressInfo | None:
    """Project camdl's ``progress.json`` heartbeat onto the wire, deriving a
    completion ``pct`` when step/total are known. ``None`` when the run has no
    heartbeat (older runs, or finished fits that never wrote one).

    Takes the heartbeat rather than a run state so the list, which has only an
    overview, and the detail, which has the whole thing, share one projection."""
    p = prog
    if p is None:
        return None
    pct: int | None = None
    if p.step is not None and p.total:
        pct = max(0, min(100, round(100.0 * p.step / p.total)))
    return ProgressInfo(
        state=p.state, phase=p.phase, step=p.step, total=p.total,
        pct=pct, reason=p.reason,
        updated_at=float(p.updated_at) if p.updated_at is not None else None,
    )


def _census_model(c: ChainCensus | None) -> ChainCensusModel | None:
    """Project a run's chain census onto the wire."""
    if c is None:
        return None
    its = list(c.running.values())
    return ChainCensusModel(
        n_chains=c.n_chains, iterations=c.iterations, n_finished=c.n_finished,
        n_running=len(its),
        running_iter_min=min(its) if its else None,
        running_iter_max=max(its) if its else None,
        n_dropped=c.n_dropped,
        dropped=[DroppedGroupModel(**asdict(g)) for g in c.dropped],
        n_not_started=c.n_not_started, pct=c.pct, eta_seconds=c.eta_seconds,
    )


def _capabilities_model(
    meta: RunMeta,
    *,
    has_predict: bool = False,
    has_quantities: bool = False,
) -> RunCapabilitiesModel:
    c = capabilities_for(
        meta.fit_family,
        has_predict=has_predict,
        has_quantities=has_quantities,
    )
    return RunCapabilitiesModel(
        posterior=c.posterior,
        prior=c.prior,
        estimate=c.estimate,
        starts=c.starts,
        traces=c.traces,
        pair=c.pair,
        diagnostics=c.diagnostics,
        predictive=c.predictive,
        quantities=c.quantities,
        model=c.model,
    )


def _run_summary(meta: RunMeta, ov: RunOverview) -> RunSummary:
    has_predict = bool(predictive.predict_dirs(meta.leaf_dir))
    return RunSummary(
        run_id=meta.run_id,
        label=meta.display_label,
        folder=meta.problem_dir.name,
        folder_default=meta.folder_default,
        seed=meta.seed,
        leaf=meta.leaf_dir.relative_to(meta.problem_dir).as_posix(),
        leaf_run_id=meta.leaf_run_id,
        method=meta.method,
        method_default=meta.method_default,
        user_label=meta.user_label,
        config_label=meta.derived_label,
        model=meta.model,
        algorithm=meta.algorithm,
        backend=meta.backend.value,
        status=ov.status.value,
        fit_kind=meta.fit_kind,
        fit_family=meta.fit_family,
        capabilities=_capabilities_model(
            meta, has_predict=has_predict, has_quantities=False
        ),
        n_chains=len(ov.chain_ids),
        chain_ids=ov.chain_ids,
        n_params=len(meta.estimated),
        has_docs=not meta.docs.is_empty(),
        has_prequential=compare_mod.find_prequential(meta.leaf_dir) is not None,
        progress=_progress_info(ov.progress),
        chain_census=_census_model(ov.census),
        max_iter=ov.max_iter,
        target_sweeps=meta.target_sweeps,
        updated_at=ov.updated_at,
    )


def _quantity_info(q: quantities_mod.QuantityMeta, meta: RunMeta) -> QuantityInfo:
    """A logical quantity for the wire, joined with its ``#'`` docs (symbol /
    description / citation) when the model carries them — exactly like params."""
    db = meta.docs.for_quantity(q.name)
    return QuantityInfo(
        name=q.name, shape=q.shape, source=q.source, index_dims=q.index_dims,
        reduce=q.reduce, unit=q.unit, censorable=q.censorable,
        symbol=(db.symbol if db else None),
        description=(db.text if db else None),
        reference=(db.reference if db else None),
    )


#: The ``?predict=`` query parameter every predict-reading endpoint takes.
_PREDICT_Q = Query(
    None,
    description="Which prediction of the run to read: a key from "
    "RunDetail.predicts. Omitted, the default one.",
)


def _predict_dir(meta: RunMeta, key: str | None) -> Path | None:
    """The prediction folder of the run ``meta`` shows. 404 for a ``key`` this
    run has no predict under; ``None`` (no key) for a never-predicted run."""
    d = predictive.resolve_predict_dir(meta.leaf_dir, key)
    if d is None and key is not None:
        raise HTTPException(status_code=404, detail=f"no predict {key!r} for this run")
    return d


def _run_detail(meta: RunMeta, rs: RunState, predict: str | None = None) -> RunDetail:
    schema = meta.schema
    streams = [
        StreamInfo(
            name=s.name,
            index_dims=list(s.index_dims),
            value_kind=s.value_kind,
            likelihood=s.likelihood,
        )
        for s in (schema.streams if schema else [])
    ]
    dimensions = [
        DimensionInfo(name=d.name, levels=list(d.levels))
        for d in (schema.dimensions.values() if schema else [])
    ]
    findings: list[FindingGroup] = []
    if rs.summary is not None:
        for g in diag_mod.summarize_findings(rs.summary.findings):
            findings.append(
                FindingGroup(
                    kind=g.kind,
                    severity=g.severity.value,
                    headline=g.headline,
                    params=list(g.params),
                )
            )
    dead = _dead_chain_ids(rs)
    pg = group_params(list(meta.estimated))
    groups = ParamGroups(
        scalars=pg.scalars,
        families=[ParamFamily(base=b, members=ms) for b, ms in pg.families.items()],
        default_selection=pg.default_selection(),
    )
    pdirs = predictive.predict_dirs(meta.leaf_dir)
    pdir = _predict_dir(meta, predict)
    shown = next((p.key for p in pdirs if p.path == pdir), None)
    if pdir is not None:
        _quantity_manifest = quantities_mod.read_manifest(pdir)
        cal = predictive.read_calendar(pdir)
        pred_streams = predictive.discover_streams(pdir)
    else:
        _quantity_manifest = quantities_mod.Manifest(quantities=[], scenarios=[])
        cal = None
        pred_streams = []
    return RunDetail(
        run_id=meta.run_id,
        label=meta.display_label,
        model=meta.model,
        algorithm=meta.algorithm,
        backend=meta.backend.value,
        status=rs.status.value,
        fit_kind=meta.fit_kind,
        fit_family=meta.fit_family,
        capabilities=_capabilities_model(
            meta,
            has_predict=bool(pred_streams),
            has_quantities=bool(_quantity_manifest.quantities),
        ),
        n_chains=len(rs.chains),
        dead_chain_ids=dead,
        frozen_chain_ids=chainrecord_mod.read_frozen_chains(meta.leaf_dir) or [],
        max_iter=rs.max_iter(),
        target_sweeps=meta.target_sweeps,
        declared_burn_in=meta.declared_burn_in,
        declared_warmup_pct=_declared_warmup_pct(rs),
        estimated=list(meta.estimated),
        groups=groups,
        streams=streams,
        dimensions=dimensions,
        findings=findings,
        verdict=_verdict_model(meta),
        leaves=_leaf_rows(meta),
        predicts=[
            PredictInfo(key=p.key, default=p.default, options=p.options) for p in pdirs
        ],
        predict=shown,
        available_streams=pred_streams,
        available_prior_streams=predictive.discover_prior_streams(meta.leaf_dir),
        available_quantities=[
            _quantity_info(q, meta) for q in _quantity_manifest.quantities
        ],
        quantity_scenarios=_quantity_manifest.scenarios,
        calendar=(
            Calendar(origin=cal.origin, time_unit=cal.time_unit, days_per_unit=cal.days_per_unit)
            if cal is not None else None
        ),
        has_model_render=_has_model_file(_store(), meta, "render"),
        has_model_graph=_has_model_file(_store(), meta, "graph"),
        algorithm_config=dict(meta.algorithm_config),
    )


def _param_posterior(
    meta: RunMeta,
    rs: RunState,
    diag,
    summary: ChainSummary | None,
    cutoff: int,
    param: str,
    *,
    is_objective: bool = False,
    verdict: verdict_mod.Verdict | None = None,
) -> ParamPosterior | None:
    """Project one coordinate onto the wire: pooled post-warmup quantiles
    (computed here), the resolved doc block + prior, and the effective R̂/ESS.
    ``None`` when the coordinate has no finite post-warmup draws.

    Reads an estimated param from ``values`` and an ``is_objective`` column
    (log_posterior / log_likelihood) from ``aux`` — an objective is a pooled fit
    summary, so it carries no prior/docs.

    ``summary`` is the authoritative stage summary to source R̂/ESS from, or
    ``None`` to force the live arviz estimate — the caller passes ``None`` once a
    chain has been dropped, since camdl's all-chains summary can't describe a
    subset (so the forest recomputes on the retained chains, like Diagnostics)."""
    parts = [
        (buf.values if param in buf.values else buf.aux)[param][buf.iters >= cutoff]
        for buf in rs.chains.values()
        if param in buf.values or param in buf.aux
    ]
    vals = np.concatenate(parts) if parts else np.empty(0)
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return None
    q05, q25, q50, q75, q95 = (float(x) for x in np.quantile(vals, _QUANTILES))
    mean = float(vals.mean())
    sd = float(vals.std(ddof=1)) if vals.size >= 2 else 0.0

    block = None if is_objective else meta.docs.for_param(param)
    spec = None if is_objective else rs.priors.get(param)
    rhat_v, _ = diag_mod.effective_rhat(diag, summary, param)
    ess_v, _ = diag_mod.effective_ess(diag, summary, param)
    return ParamPosterior(
        name=param,
        symbol=block.symbol if block else None,
        description=block.text if block else None,
        reference=block.reference if block else None,
        source="derived" if is_objective else (spec.source if spec else "unknown"),
        prior=_format_prior(spec),
        prior_unsupported=(spec.unsupported if spec else None),
        bounds=_finite_box(spec.bounds) if spec else None,
        mean=mean,
        sd=sd,
        q05=q05,
        q25=q25,
        q50=q50,
        q75=q75,
        q95=q95,
        rhat=_finite_or_none(rhat_v),
        ess=_finite_or_none(ess_v),
        rhat_text=_number_label(rhat_v),
        rhat_status=("neutral" if is_objective else _rhat_status(param, summary, verdict)),
        rhat_withheld=(None if is_objective else _withheld_refusal(param, summary)),
        is_objective=is_objective,
    )


# The objective aux columns exposed as pairable/plottable targets, in display
# order. MH/ODE traces carry ``log_posterior`` (marginal) + ``log_likelihood``.
# PGAS (chain-binomial) traces decompose differently: ``log_posterior`` there is
# the COMPLETE-DATA log posterior (path-dominated — see Backend.logpost_label),
# ``obs_ll`` is the data-fit term, ``transition_ll`` the latent-path term, and
# ``log_complete_data_ll`` their combined likelihood. Exposing the decomposition
# lets a PGAS fit pair params against the data fit (obs_ll) rather than only
# the path-dominated total.
_OBJECTIVE_FAMILY = (
    "log_posterior",
    "log_likelihood",
    "obs_ll",
    "transition_ll",
    "log_complete_data_ll",
    # IF2's in-run log-likelihood, under its parameter perturbations. Its clean
    # `loglik` is not here: it is NA until the run ends, and a column that is
    # missing on every row would drop every row of the aligned draws.
    "if2_perturbed_loglik",
)


def _present_objectives(rs: RunState) -> list[str]:
    """The objective aux columns present in every draw-bearing chain — the
    pooled fit summaries shown alongside the params in the draws, pair plot,
    posterior forest, and traces. Gated on the chains that actually contribute
    draws: a chain still warming up carries no aux, and must not veto an
    objective for the chains that have sampled."""
    contributing = [b for b in rs.chains.values() if b.n]
    return [
        c
        for c in _OBJECTIVE_FAMILY
        if c in AUX_COLUMNS and contributing and all(c in b.aux for b in contributing)
    ]


#: camdl's per-sweep divergence flag, written by an HMC/NUTS parameter block
#: alongside ``step_size`` / ``tree_depth`` / ``energy``. It sits in the SAME
#: trace row as the parameter values, which is what makes "where in parameter
#: space did this diverge?" answerable at all. A value > 0 means that sweep's
#: parameter update diverged.
_DIVERGENCE_COL = "n_divergent"

@dataclass(frozen=True)
class DrawSample:
    """Pooled, thinned post-warm-up draws for the pair plot and marginals.

    ``divergent`` is row-aligned with ``chain`` and ``cols``: it marks which
    rows OF THIS SAMPLE diverged, so the scatter can colour them without any
    second sampling rule. That alignment is the point. Divergences must be
    thinned at exactly the same rate as everything else, because the corner
    plot's scatter is alpha-blended and apparent density is what the eye reads
    — drawing every divergence over a 1-in-k thin of the rest would inflate the
    red cloud by a factor of k and destroy the one comparison the overlay
    exists to support ("do divergences sit where the bulk does not?"). The
    consequence is accepted deliberately: a run with a handful of divergences
    will show none of them here, and should be read off the true count instead.

    ``n_divergent_draws`` is that true count over all retained draws, before
    thinning. It is ``None`` when the sampler writes no divergence column at
    all (an MH/ODE fit) — a different statement from ``0``, which means it
    wrote one and nothing diverged.
    """

    chain: list[int]
    cols: dict[str, np.ndarray]
    objectives: list[str]
    divergent: list[bool]
    n_divergent_draws: int | None
    #: Params to draw on a log axis, decided against the full retained pool so
    #: the choice does not move with the display's point cap.
    log_scale: list[str]
    #: The best-draws lens (see :func:`_keep_best`), ``None`` when not applied.
    best: "BestDraws | None" = None


#: Columns the best-draws lens ranks by, most preferred first: the data-fit
#: likelihood (``obs_ll``, a PGAS fit's term for the observations) before the
#: full likelihood, before the posterior, before IF2's perturbed in-run value.
BEST_DRAWS_OBJECTIVES = ("obs_ll", "log_likelihood", "log_posterior", "if2_perturbed_loglik")


@dataclass(frozen=True)
class BestDraws:
    """The draws kept by the best-draws lens: those at or above the
    ``(100 - keep_pct)``-th percentile of ``objective`` over the whole retained
    pool. Ties at the cutoff are all kept (a rejecting sampler repeats a draw
    many times, and identical draws cannot be told apart), so ``n_kept`` can
    exceed ``keep_pct`` of ``n_pool``. ``n_distinct`` counts the distinct
    parameter vectors among them: a Metropolis–Hastings chain that rejects
    repeats its current draw, so the best draws can be one vector many times."""

    objective: str
    keep_pct: float
    cutoff: float
    n_pool: int
    n_kept: int
    n_distinct: int


def _keep_best(
    cols: dict[str, np.ndarray], params: list[str], objectives: list[str],
    keep_pct: float,
) -> tuple[np.ndarray, BestDraws] | None:
    """Row mask keeping the best ``keep_pct`` percent of draws by likelihood,
    or ``None`` when the lens does not apply (keep everything, or no objective
    column to rank by).

    A display lens for looking at the region around the best draws found. It
    must run on the full pool, before thinning: ranking a thinned sample would
    make "the best 1%" the best few of an even stride, not the best draws the
    sampler visited. Nothing downstream of it may be read as the posterior."""
    if keep_pct >= 100:
        return None
    objective = next((o for o in BEST_DRAWS_OBJECTIVES if o in objectives), None)
    if objective is None or cols[objective].size == 0:
        return None
    score = cols[objective]
    cutoff = float(np.percentile(score, 100.0 - keep_pct))
    keep = score >= cutoff
    kept_vectors = np.column_stack([cols[p][keep] for p in params]) if params else None
    n_distinct = (
        int(np.unique(kept_vectors, axis=0).shape[0]) if kept_vectors is not None
        else int(keep.sum())
    )
    return keep, BestDraws(
        objective=objective, keep_pct=keep_pct, cutoff=cutoff,
        n_pool=int(score.size), n_kept=int(keep.sum()), n_distinct=n_distinct,
    )


def _even_stride(n: int, cap: int) -> np.ndarray:
    """Indices of an even-stride subsample of ``n`` rows, at most ``cap``."""
    if n <= cap:
        return np.arange(n)
    return np.unique(np.linspace(0, n - 1, cap).astype(int))


#: Prior families that declare a coordinate lives on a multiplicative scale.
_LOG_PRIOR_FAMILIES = frozenset({PriorFamily.LOGNORMAL, PriorFamily.LOGUNIFORM})

def _finite_box(bounds: tuple[float, float] | None) -> tuple[float, float] | None:
    """A declared ``(lo, hi)`` only when it is a real, finite interval. A bound
    at infinity (writable in the fit TOML as ``[0, inf]``) bounds nothing."""
    if bounds is None:
        return None
    lo, hi = bounds
    if not (np.isfinite(lo) and np.isfinite(hi)) or hi <= lo:
        return None
    return (float(lo), float(hi))


def _log_scale_params(
    params: list[str], priors: dict[str, PriorSpec], cols: dict[str, np.ndarray]
) -> list[str]:
    """Which params to draw on a log axis: the ones the MODEL says are
    multiplicative.

    The declared prior family is the whole rule. A ``LogNormal`` or
    ``LogUniform`` prior is a statement that the author thinks about this
    coordinate in ratios, so that is the scale it is drawn on; a ``Beta``
    proportion, a ``HalfNormal`` scale or a ``Flat`` bound is not, whatever
    range its posterior happens to cover. Deriving the axis from the model
    rather than from the draws keeps it STABLE — it cannot change as a live fit
    accumulates draws, and it does not depend on how many points the plot
    shows.

    The posterior deliberately gets no vote. Gating on observed spread was
    tried and rejected: it made the axis a property of the sample rather than
    of the parameter, and any threshold silently reclassifies a parameter that
    drifts across it mid-run.

    The one hard exclusion is arithmetic, not taste: a parameter with a
    non-positive draw cannot be drawn on a log axis at all, and dropping those
    draws to force one would misreport the posterior."""
    out: list[str] = []
    for name in params:
        spec = priors.get(name)
        if spec is None or spec.family not in _LOG_PRIOR_FAMILIES:
            continue
        v = cols.get(name)
        if v is None or v.size == 0:
            continue
        v = v[np.isfinite(v)]
        if v.size == 0 or v.min() <= 0:
            continue
        out.append(name)
    return out


def _build_draws(
    meta: RunMeta, rs: RunState, cutoff: int, max_draws: int,
    keep_best_pct: float = 100.0,
) -> DrawSample:
    """Row-aligned, pooled, thinned post-warmup draws (params + objectives).

    Within a chain the i-th retained sweep is the same joint sample across
    columns; chains are concatenated (carrying a chain id per row). The objective
    aux columns (``log_posterior`` / ``log_likelihood``), when present in every
    draw-bearing chain, are pooled alongside the params so they can be paired
    against them (Stan's lp__). Rows where any column is non-finite are dropped so
    every column stays aligned and JSON-serializable, then thinned to
    ``max_draws`` by an even stride. ``keep_best_pct`` below 100 first keeps
    only the best draws by likelihood (:func:`_keep_best`)."""
    params = list(meta.estimated)
    objectives = _present_objectives(rs)
    wanted = params + objectives
    # Only claim a divergence count when EVERY draw-bearing chain reports one.
    # Filling a silent chain with zeros would report "nothing diverged here"
    # about a chain that simply never wrote the column.
    contributing = [b for b in rs.chains.values() if b.n]
    has_div = bool(contributing) and all(
        _DIVERGENCE_COL in b.aux for b in contributing
    )
    chain_parts: list[np.ndarray] = []
    div_parts: list[np.ndarray] = []
    col_parts: dict[str, list[np.ndarray]] = {p: [] for p in wanted}
    for cid, buf in sorted(rs.chains.items()):
        idx = np.where(buf.iters >= cutoff)[0]
        if idx.size == 0:
            continue
        chain_parts.append(np.full(idx.size, cid, dtype=np.int64))
        if has_div:
            div_parts.append(buf.aux[_DIVERGENCE_COL][idx] > 0)
        for p in params:
            col_parts[p].append(
                buf.values[p][idx] if p in buf.values else np.full(idx.size, np.nan)
            )
        for o in objectives:
            col_parts[o].append(
                buf.aux[o][idx] if o in buf.aux else np.full(idx.size, np.nan)
            )
    if not chain_parts:
        return DrawSample(
            chain=[], cols={p: np.empty(0) for p in wanted}, objectives=objectives,
            divergent=[], n_divergent_draws=0 if has_div else None, log_scale=[],
        )

    chain = np.concatenate(chain_parts)
    cols = {p: np.concatenate(col_parts[p]) for p in wanted}
    finite = np.ones(chain.size, dtype=bool)
    for p in wanted:
        finite &= np.isfinite(cols[p])
    chain = chain[finite]
    cols = {p: cols[p][finite] for p in wanted}

    # The true count is taken over the full retained pool; the flag that ships
    # is thinned with everything else, so the plotted red:grey ratio stays the
    # sample's own honest ratio.
    div = np.concatenate(div_parts)[finite] if has_div else None
    n_divergent_draws = int(div.sum()) if div is not None else None

    # Decide the axis scale against the FULL pool, before thinning.
    log_scale = _log_scale_params(params, rs.priors or {}, cols)

    # The best-draws lens ranks the full pool, then the survivors are thinned.
    # The divergence count above stays the count over every retained draw.
    best = _keep_best(cols, params, objectives, keep_best_pct)
    if best is not None:
        keep, best_info = best
        chain = chain[keep]
        cols = {p: cols[p][keep] for p in wanted}
        div = div[keep] if div is not None else None
    else:
        best_info = None

    sel = _even_stride(chain.size, max_draws)
    chain = chain[sel]
    cols = {p: cols[p][sel] for p in wanted}
    return DrawSample(
        chain=chain.tolist(), cols=cols, objectives=objectives,
        divergent=div[sel].tolist() if div is not None else [],
        n_divergent_draws=n_divergent_draws, log_scale=log_scale, best=best_info,
    )


def _find_meta(store: Path, run_id: str) -> RunMeta | None:
    return ingest.resolve_run(ingest.discover_runs(store, include_warming=True), run_id)


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------


@router.get("/runs", response_model=list[RunSummary])
def list_runs() -> list[RunSummary]:
    """Every discoverable run, newest first by last-written chain mtime.

    Built from :func:`build_run_overview`, NOT from a full run state: the list
    needs a status, a chain count, how far each chain got, and an mtime, and
    assembling the whole state to obtain them re-parsed every trace in the
    store on every poll — 11 s per request on a 3.6 GB store, once per polling
    interval, forever. The per-run endpoints still assemble properly; only this
    one, which touches every run, avoids it."""
    store = _store()
    summaries = [
        _run_summary(meta, build_run_overview(meta))
        for meta in ingest.discover_runs(store, include_warming=True)
    ]
    summaries.sort(key=lambda s: s.updated_at, reverse=True)
    return summaries


@router.get("/runs/{run_id}", response_model=RunDetail)
def get_run(run_id: str, predict: str | None = _PREDICT_Q) -> RunDetail:
    """One run's metadata, schema, and authoritative verdict."""
    store = _store()
    meta = _find_meta(store, run_id)
    if meta is None:
        raise HTTPException(status_code=404, detail=f"run not found: {run_id}")
    return _run_detail(meta, build_run_state(meta), predict)


def _thin(points: list[tuple[int, float | None]], cap: int) -> list[tuple[int, float | None]]:
    """At most ``cap`` points, evenly strided, always keeping the last (the
    search's current state)."""
    if len(points) <= cap:
        return points
    step = math.ceil(len(points) / cap)
    out = points[::step]
    return out if out[-1] == points[-1] else [*out, points[-1]]


#: How many of a chain's latest IF2 iterations its current log-likelihood is
#: averaged over: enough to steady the perturbed value's noise, few enough to
#: follow a search that is still moving.
IF2_RECENT_WINDOW = 10


@router.get("/runs/{run_id}/if2-progress", response_model=If2ProgressResponse)
def get_if2_progress(run_id: str) -> If2ProgressResponse:
    """A running IF2 fit's current estimates, from each chain's streamed
    trace: its latest parameter values, and its perturbed log-likelihood over
    its last :data:`IF2_RECENT_WINDOW` iterations, chains ranked leader first.
    camdl's clean evaluation of each chain replaces this when the chain ends
    (``/mle``)."""
    meta = _find_meta(_store(), run_id)
    if meta is None:
        raise HTTPException(status_code=404, detail=f"run not found: {run_id}")
    if meta.algorithm != "if2":
        raise HTTPException(status_code=404, detail=f"not an IF2 run: {run_id}")
    rs = build_run_state(meta)
    params = list(meta.estimated)
    rows: list[If2ChainProgress] = []
    for cid, buf in sorted(rs.chains.items()):
        if buf.n == 0:
            continue
        ll = buf.aux.get("if2_perturbed_loglik")
        recent = ll[-IF2_RECENT_WINDOW:] if ll is not None else np.array([])
        recent = recent[np.isfinite(recent)]
        rows.append(If2ChainProgress(
            chain=int(cid), iteration=int(buf.iters[-1]),
            recent_mean=float(recent.mean()) if recent.size else None,
            recent_sd=float(recent.std(ddof=1)) if recent.size > 1 else None,
            recent_n=int(recent.size),
            estimates={p: float(buf.values[p][-1]) for p in params
                       if p in buf.values and np.isfinite(buf.values[p][-1])},
        ))
    ranked = sorted(rows, key=lambda r: -math.inf if r.recent_mean is None else r.recent_mean, reverse=True)
    lead = ranked[0].recent_mean if ranked else None
    for r in ranked:
        r.behind_leader = (lead - r.recent_mean) if lead is not None and r.recent_mean is not None else None
    return If2ProgressResponse(
        run_id=run_id, window=IF2_RECENT_WINDOW, n_iterations=meta.target_sweeps,
        params=params, chains=ranked,
    )


@router.get("/runs/{run_id}/if2-diagnostics", response_model=If2DiagnosticsResponse)
def get_if2_diagnostics(run_id: str) -> If2DiagnosticsResponse:
    """IF2-specific diagnostics: persisted gate verdict, per-parameter Â
    agreement, per-chain clean-PF evaluations, particle-filter health,
    dt-check ladder, and cooling bias summary. 404 when the run does not exist
    or is not an IF2 fit."""
    store = _store()
    meta = _find_meta(store, run_id)
    if meta is None:
        raise HTTPException(status_code=404, detail=f"run not found: {run_id}")
    if meta.fit_family != "if2":
        raise HTTPException(status_code=404, detail=f"not an IF2 run: {run_id}")
    rs = build_run_state(meta)
    loglik_model, loglik_err = _chain_loglik_model(meta.leaf_dir)
    return if2_routes.build_if2_diagnostics_response(
        run_id,
        meta,
        rs,
        verdict=_verdict_model(meta),
        leaves=_leaf_rows(meta),
        findings=_camdl_findings(rs.summary),
        chain_logliks=loglik_model,
        chain_logliks_error=loglik_err,
        particle_health=_particle_health(rs, cutoff=0),
    )


@router.get("/runs/{run_id}/mle", response_model=MleResponse)
def get_mle(run_id: str) -> MleResponse:
    """The point estimate + multi-start results of an MLE ('scout') fit — or,
    while its optimizer runs, the starts finished so far and the best of them,
    marked provisional. 404 for a run that isn't an MLE fit, or one whose
    ``mle_params.toml`` is unreadable."""
    store = _store()
    meta = _find_meta(store, run_id)
    if meta is None or meta.fit_kind != "mle":
        raise HTTPException(status_code=404, detail=f"no MLE fit: {run_id}")
    fit = mle_mod.read_mle(
        meta.leaf_dir, list(meta.estimated),
        n_expected=ingest.read_expected_starts(meta.leaf_dir),
    )
    if fit is None:
        raise HTTPException(status_code=404, detail=f"unreadable MLE fit: {run_id}")
    priors = ingest.extract_priors(meta)  # for bounds — is θ̂ pinned at an edge?
    params = []
    for p in fit.params:
        block = meta.docs.for_param(p.name)
        spec = priors.get(p.name)
        box = _finite_box(spec.bounds) if spec else None
        val = _finite_or_none(p.value)
        params.append(MleParam(
            name=p.name,
            symbol=block.symbol if block else None,
            description=block.text if block else None,
            reference=block.reference if block else None,
            bounds=box,
            value=val,
            restart_lo=_finite_or_none(p.restart_lo),
            restart_hi=_finite_or_none(p.restart_hi),
            at_bound=mle_mod.is_at_bound(val, box),
        ))
    logliks, logliks_err = _chain_loglik_model(meta.leaf_dir)
    restarts = [
        MleRestart(
            chain=r.chain, loglik=_fnum(r.loglik), status=r.status, n_evals=r.n_evals,
            hit_maxeval=r.hit_maxeval,
            values={k: _finite_or_none(v) for k, v in r.values.items()},
            se=_finite_or_none(r.se),
            ess_mean=_finite_or_none(r.ess_mean),
            ess_min=_finite_or_none(r.ess_min),
            ess_min_step=r.ess_min_step,
            n_neg_inf_incr=r.n_neg_inf_incr,
        )
        for r in fit.restarts
    ]
    finished = {r.chain for r in fit.restarts}
    searches = [
        MleSearch(
            chain=t.chain, evals=t.evals, best_loglik=_finite_or_none(t.best_loglik),
            finished=t.chain in finished, started_nonfinite=t.started_nonfinite,
            trace=_thin([(pt.eval, _finite_or_none(pt.best_loglik)) for pt in t.points], 400),
        )
        for t in fit.searches
    ]
    return MleResponse(
        run_id=run_id, label=meta.display_label,
        algorithm=meta.algorithm, backend=meta.backend.value,
        searches=searches, provisional_from_running=fit.provisional_from_running,
        loglik=_finite_or_none(fit.loglik),
        n_restarts=fit.n_restarts, n_converged=fit.n_converged,
        params=params, restarts=restarts,
        provisional=fit.provisional, n_expected=fit.n_expected,
        n_maxeval=fit.n_maxeval, all_maxeval=fit.all_maxeval,
        chain_logliks=logliks, chain_logliks_error=logliks_err,
        loglik_sd=_finite_or_none(fit.loglik_sd),
        eval_particles=fit.eval_particles,
        ess_mean=_finite_or_none(fit.ess_mean),
        ess_min=_finite_or_none(fit.ess_min),
    )


@router.get("/runs/{run_id}/posterior", response_model=PosteriorResponse)
def get_posterior(
    run_id: str,
    warmup_pct: int | None = Query(default=None, ge=0, le=100),
    chains: str | None = Query(default=None),
) -> PosteriorResponse:
    """Doc-labelled posterior summary (the forest-plot payload). Params are in
    the model's estimated order; a run with no draws yet returns ``params=[]``
    and ``n_tail=0`` rather than erroring. ``chains`` restricts to an include-list
    of chain ids; the pooled quantiles and R̂/ESS then recompute on the retained
    chains (dropping a stuck chain here matches the Pair / Traces / Diagnostics
    tabs, which share this selection)."""
    store = _store()
    meta = _find_meta(store, run_id)
    if meta is None:
        raise HTTPException(status_code=404, detail=f"run not found: {run_id}")
    rs = build_run_state(meta)
    filtered = _select_chains(rs, chains)
    cutoff = _warmup_cutoff(rs, warmup_pct)
    if rs.max_iter() is None:  # warming up — no draws to summarize
        return PosteriorResponse(
            run_id=run_id, warmup_pct=warmup_pct, warmup_cutoff=cutoff,
            n_tail=0, params=[],
        )
    # Diagnose the estimated params AND the objective aux columns, so the
    # appended log_posterior / log_likelihood rows carry live R̂/ESS too.
    objectives = _present_objectives(rs)
    diag = diag_mod.compute_diagnostics(rs, cutoff, params=rs.params + objectives)
    # camdl's stage summary is over ALL chains and can't be recomputed for a
    # subset, so once a chain is dropped we source R̂/ESS from the live arviz
    # estimate over the retained chains (the quantiles already pool from them).
    summ = None if filtered else rs.summary
    verdict = verdict_mod.leaf_verdict(meta.leaf_dir)
    params = [
        pp
        for p in meta.estimated
        if (pp := _param_posterior(meta, rs, diag, summ, cutoff, p, verdict=verdict))
        is not None
    ]
    # The pooled objectives close the forest (Stan's lp__), flagged so the UI can
    # set them apart from the estimands.
    params += [
        pp
        for o in objectives
        if (pp := _param_posterior(meta, rs, diag, summ, cutoff, o, is_objective=True,
                                   verdict=verdict))
        is not None
    ]
    return PosteriorResponse(
        run_id=run_id, warmup_pct=warmup_pct, warmup_cutoff=cutoff,
        n_tail=diag.n_tail, params=params,
    )


def _sample_priors(rs: RunState, params: list[str], n: int = 2000) -> dict[str, list[float]]:
    """Marginal prior samples per param (for the pair-plot diagonal overlay).

    Drawn from each resolved :class:`PriorSpec` with a fixed seed (deterministic
    per request), truncated to bounds by the sampler. A param with no usable
    prior (e.g. an unbounded flat) yields an empty list."""
    rng = np.random.default_rng(0)
    out: dict[str, list[float]] = {}
    for p in params:
        spec = rs.priors.get(p)
        if spec is None:
            out[p] = []
            continue
        s = ingest.sample_prior(spec, n=n, rng=rng)
        out[p] = s[np.isfinite(s)].tolist()
    return out


def _prior_curves(
    rs: RunState,
    params: list[str],
    cols: dict[str, np.ndarray],
    prior_samples: dict[str, list[float]],
    n_grid: int = 160,
) -> dict[str, PriorCurve]:
    """Smooth analytic prior density per param, evaluated over the union of the
    posterior window and the prior's central 99% interval. The posterior part
    overlays the diagonal in "fit to posterior" mode; the wider part gives "show
    prior breadth" mode a curve to draw when the axis zooms out to the prior's
    scale (the posterior then reads as a spike). A binned histogram of clipped
    prior samples reads as noise; the analytic density is exact and smooth.

    An UNBOUNDED flat prior is improper — there is no density to draw — so it
    is skipped. A BOUNDED one is not: it is a proper Uniform on its box, and
    drawing it is the whole point, since the band showing which region the
    parameter was allowed to occupy is the only prior information it carries."""
    out: dict[str, PriorCurve] = {}
    for p in params:
        spec = rs.priors.get(p)
        if spec is None:
            continue
        flat_box = _finite_box(spec.bounds) if spec.family is PriorFamily.FLAT else None
        if spec.family is PriorFamily.FLAT and flat_box is None:
            continue
        arr = cols.get(p)
        if arr is None or arr.size < 2:
            continue
        lo, hi = float(np.min(arr)), float(np.max(arr))
        if not (np.isfinite(lo) and np.isfinite(hi)) or hi <= lo:
            continue
        # Widen to the prior's central 99% so the breadth view has a curve to
        # draw beyond the (tight) posterior window.
        ps = np.asarray(prior_samples.get(p, []), dtype=float)
        ps = ps[np.isfinite(ps)]
        if ps.size:
            lo = min(lo, float(np.quantile(ps, 0.005)))
            hi = max(hi, float(np.quantile(ps, 0.995)))
        pad = (hi - lo) * 0.04
        grid = np.linspace(lo - pad, hi + pad, n_grid)
        if flat_box is not None:
            # NOT log_prior_density: that returns an *unnormalised* constant for
            # FLAT (0 inside the box), which is right for reconstructing a log
            # posterior but would draw a band of height 1 here. The diagonal
            # compares the prior against posterior bars in probability-mass
            # units, so the density has to integrate to one.
            b0, b1 = flat_box
            dens = np.where((grid >= b0) & (grid <= b1), 1.0 / (b1 - b0), 0.0)
        else:
            dens = np.exp(ingest.log_prior_density(spec, grid))
        dens = np.where(np.isfinite(dens), dens, 0.0)
        if not np.any(dens > 0):
            continue
        out[p] = PriorCurve(x=grid.tolist(), y=dens.tolist())
    return out


@router.get("/runs/{run_id}/draws", response_model=DrawsResponse)
def get_draws(
    run_id: str,
    warmup_pct: int | None = Query(default=None, ge=0, le=100),
    max_draws: int = Query(default=1200, ge=50, le=5000),
    chains: str | None = Query(default=None),
    keep_best_pct: float = Query(default=100.0, gt=0, le=100),
) -> DrawsResponse:
    """Row-aligned post-warmup draws (plus marginal prior samples) for the
    marginal densities and the pair plot. Pooled across chains, thinned to
    ``max_draws``; ``params`` in estimated order. A run with no draws yet returns
    empty columns and ``n_draws=0`` (priors are still sampled). ``chains``
    restricts the pool to an include-list of chain ids (drop stuck chains).
    ``keep_best_pct`` below 100 keeps only that share of the pool with the
    highest likelihood, before thinning — a lens for the region around the best
    draws, not a posterior."""
    store = _store()
    meta = _find_meta(store, run_id)
    if meta is None:
        raise HTTPException(status_code=404, detail=f"run not found: {run_id}")
    rs = build_run_state(meta)
    _select_chains(rs, chains)
    cutoff = _warmup_cutoff(rs, warmup_pct)
    params = list(meta.estimated)
    prior = _sample_priors(rs, params)
    if rs.max_iter() is None:
        return DrawsResponse(
            run_id=run_id, warmup_pct=warmup_pct, warmup_cutoff=cutoff,
            n_draws=0, params=params, objectives=[], chain=[],
            draws={p: [] for p in params}, prior=prior, prior_density={},
        )
    all_warmup = _all_warmup(rs, warmup_pct)
    first = _first_shown_iter(rs, warmup_pct, cutoff)
    s = _build_draws(meta, rs, first, max_draws, keep_best_pct)
    return DrawsResponse(
        run_id=run_id, warmup_pct=warmup_pct, all_warmup=all_warmup,
        warmup_cutoff=(int(meta.declared_burn_in) if all_warmup else first),
        n_draws=len(s.chain), params=params, objectives=s.objectives,
        chain=s.chain, draws={k: v.tolist() for k, v in s.cols.items()},
        prior=prior, prior_density=_prior_curves(rs, params, s.cols, prior),
        divergent=s.divergent, n_divergent_draws=s.n_divergent_draws,
        log_scale=s.log_scale,
        best=(BestDrawsModel(**asdict(s.best)) if s.best else None),
    )


# ---------------------------------------------------------------------------
# Source tab
# ---------------------------------------------------------------------------


def _stored_source(path: Path, name: str, highlight) -> SourceFile:
    """A source file stored with the fit, highlighted; ``present`` false when it
    cannot be read."""
    try:
        text = path.read_text()
    except OSError:
        return SourceFile(path=name, present=False, origin="leaf")
    return SourceFile(path=name, present=True, origin="leaf", html=highlight(text), text=text)


@router.get("/runs/{run_id}/source", response_model=SourceResponse)
def get_source(run_id: str) -> SourceResponse:
    """The fit's sources, both stored with it: the problem's ``model.camdl`` and
    the run's ``fit.toml``, highlighted."""
    store = _store()
    meta = _find_meta(store, run_id)
    if meta is None:
        raise HTTPException(status_code=404, detail=f"run not found: {run_id}")
    try:
        meta_json = json.loads((meta.leaf_dir / "fit.meta.json").read_text())
    except (OSError, json.JSONDecodeError):
        meta_json = {}
    return SourceResponse(
        run_id=run_id,
        model=_stored_source(meta.problem_dir / "model.camdl", "model.camdl", highlight_camdl),
        model_identity=meta_json.get("model_identity"),
        fit_toml=_stored_source(meta.leaf_dir / "fit.toml", "fit.toml", highlight_toml),
        highlight_css=HIGHLIGHT_CSS,
    )


def _has_model_file(root: Path, meta: RunMeta, name: model_source_mod.SourceFile) -> bool:
    return isinstance(model_source_mod.locate(root, meta.leaf_dir, name), model_source_mod.Found)


def _model_file(run_id: str, name: model_source_mod.SourceFile) -> dict:
    """The run's model-source file ``name``, parsed. 404 when the run is
    unknown or its model source holds no such file (a model given as IR has no
    render or graph; camdlc failed to render it); 502 with camdl's reason when
    camdl could not answer or the file is unreadable."""
    store = _store()
    meta = _find_meta(store, run_id)
    if meta is None:
        raise HTTPException(status_code=404, detail=f"run not found: {run_id}")
    match model_source_mod.locate(store, meta.leaf_dir, name):
        case model_source_mod.Found(path=path):
            try:
                return model_source_mod.read_object(path)
            except ValueError as e:
                raise HTTPException(status_code=502, detail=str(e)) from e
        case model_source_mod.Absent(reason=reason):
            raise HTTPException(status_code=404, detail=reason)
        case model_source_mod.LookupFailed(reason=reason):
            raise HTTPException(status_code=502, detail=reason)


@router.get("/runs/{run_id}/model-render", response_model=ModelRender)
def get_model_render(run_id: str) -> ModelRender:
    """The run's structured model math (``model.render.json``) for the rendered
    model view: parameters, definitions, reactions and ODEs as KaTeX strings.
    404 when its model has none (the Source tab then shows the raw source)."""
    return ModelRender.model_validate(_model_file(run_id, "render"))


@router.get("/runs/{run_id}/model-graph", response_model=ModelGraph)
def get_model_graph(run_id: str) -> ModelGraph:
    """The run's compartmental flow graph (``model.graph.json``) for the Model
    tab's diagram: base compartments, plates, transition edges (KaTeX rates) and
    mean-field couplings. 404 when its model has none."""
    return ModelGraph.model_validate(_model_file(run_id, "graph"))


# ---------------------------------------------------------------------------
# Predictive tab
# ---------------------------------------------------------------------------


def _stream_index_dims(meta: RunMeta, stream: str) -> list[str]:
    if meta.schema is None:
        return []
    for s in meta.schema.streams:
        if s.name == stream:
            return list(s.index_dims)
    return []


def _fnum(v: object) -> float:
    """A finite float for the wire (Starlette can't serialize NaN/inf)."""
    try:
        f = float(v)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return 0.0
    return f if np.isfinite(f) else 0.0


def _opt_num(v: object) -> float | None:
    """A finite float, or ``None`` for an absent / blank / non-finite cell.
    Distinct from :func:`_fnum`: a missing diagnostic must stay missing rather
    than reading as 0 (which a threshold would score as catastrophic)."""
    if v is None or v == "":
        return None
    try:
        f = float(v)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return f if np.isfinite(f) else None


def _worst(
    acc: float | None, cell: object, pick: Callable[[float, float], float]
) -> float | None:
    """Fold ``cell`` into ``acc`` with ``pick`` (max for R̂, min for ESS),
    ignoring absent cells."""
    v = _opt_num(cell)
    if v is None:
        return acc
    return v if acc is None else pick(acc, v)


@router.get("/runs/{run_id}/predictive/{stream}", response_model=PredictiveResponse)
def get_predictive(
    run_id: str, stream: str, predict: str | None = _PREDICT_Q
) -> PredictiveResponse:
    """One stream's posterior-predictive ribbons (``camdl fit predict`` output)
    plus the observed series. 404 if the stream has no predictive artifact."""
    store = _store()
    meta = _find_meta(store, run_id)
    if meta is None:
        raise HTTPException(status_code=404, detail=f"run not found: {run_id}")
    pdir = _predict_dir(meta, predict)
    ps = predictive.read_predictive(pdir, stream) if pdir is not None else None
    if ps is None:
        raise HTTPException(status_code=404, detail=f"no predictive artifact for stream: {stream}")
    obs = predictive.read_observed(pdir, stream)
    index_dims = _stream_index_dims(meta, stream)

    def stratum(row: dict) -> dict[str, str]:
        return {d: str(row[d]) for d in index_dims if row.get(d) is not None}

    horizons: set[str] = set()
    treatments: set[str] = set()
    scenarios: list[str] = []
    pred_points: list[PredictivePoint] = []
    # The artifact's convergence channel, reduced to its worst case across rows
    # (normally constant — one producing stage per file). Blank/absent cells mean
    # the stage reported no summary (upstream `NotAssessed`), which stays None
    # rather than becoming a falsely-healthy number.
    rhat_max: float | None = None
    ess_min: float | None = None
    n_draws: int | None = None
    # The wire's ``horizon`` is the request that made the row (free_forward,
    # one_step, forecast), from its ``condition`` cell and the prediction's kind.
    requests = predictive.requests_of(pdir.name)
    for r in ps.table.to_dicts():
        h = predictive.row_request(str(r.get("condition") or ""), requests)
        t = str(r.get("treatment") or "")
        sc = str(r.get("scenario") or "as_fitted")
        horizons.add(h)
        treatments.add(t)
        if sc not in scenarios:
            scenarios.append(sc)
        # camdl.predictive/v3 (gh#794) names the fit's worst R-hat / ESS
        # ``fit_*``; every per-run predict directory (gh#896) is v3 or later.
        rhat_max = _worst(rhat_max, r.get("fit_rhat_max"), max)
        ess_min = _worst(ess_min, r.get("fit_ess_min"), min)
        nd = _opt_num(r.get("n_draws"))
        if nd is not None:
            n_draws = int(nd) if n_draws is None else min(n_draws, int(nd))
        pred_points.append(
            PredictivePoint(
                time=_fnum(r.get("time")), stratum=stratum(r),
                scenario=sc, horizon=h, treatment=t,
                q05=_fnum(r.get("q05")), q25=_fnum(r.get("q25")), q50=_fnum(r.get("q50")),
                q75=_fnum(r.get("q75")), q95=_fnum(r.get("q95")),
            )
        )
    obs_points: list[ObservedPoint] = []
    if obs is not None:
        for r in obs.table.to_dicts():
            v = r.get("value")
            obs_points.append(
                ObservedPoint(
                    time=_fnum(r.get("time")), stratum=stratum(r),
                    value=(_fnum(v) if v is not None else None),
                )
            )
    return PredictiveResponse(
        run_id=run_id, stream=stream, index_dims=index_dims,
        scenarios=scenarios, horizons=sorted(horizons), treatments=sorted(treatments),
        rhat_max=rhat_max, ess_min=ess_min, n_draws=n_draws,
        predictive=pred_points, observed=obs_points,
    )


# ---------------------------------------------------------------------------
# Quantities tab (generated quantities — camdl fit predict's quantities/)
# ---------------------------------------------------------------------------


def _band_cell(v: object) -> float | None:
    """A band quantile for the wire: ``None`` for an empty cell (a fully-censored
    scalar writes blank q*), else the finite float."""
    if v is None or v == "":
        return None
    return _finite_or_none(_fnum(v))


def _stratum_of(row: dict, dims: list[str]) -> dict[str, str]:
    return {d: str(row[d]) for d in dims if row.get(d) is not None}


@router.get(
    "/runs/{run_id}/quantity-series/{name}", response_model=QuantitySeriesResponse
)
def get_quantity_series(
    run_id: str, name: str, predict: str | None = _PREDICT_Q
) -> QuantitySeriesResponse:
    """One series quantity's banded trajectory (a ribbon). 404 if the run has no
    such series quantity in its manifest, or its TSV is missing."""
    store = _store()
    meta = _find_meta(store, run_id)
    if meta is None:
        raise HTTPException(status_code=404, detail=f"run not found: {run_id}")
    pdir = _predict_dir(meta, predict)
    if pdir is None:
        raise HTTPException(status_code=404, detail=f"no series quantity: {name}")
    manifest = quantities_mod.read_manifest(pdir)
    qm = next(
        (q for q in manifest.quantities if q.name == name and q.shape == "series"),
        None,
    )
    if qm is None:
        raise HTTPException(status_code=404, detail=f"no series quantity: {name}")
    df = quantities_mod.read_quantity(pdir, name)
    if df is None:
        raise HTTPException(status_code=404, detail=f"no data for quantity: {name}")
    points = [
        QuantityBandPoint(
            scenario=str(r.get("scenario") or "as_fitted"),
            time=_fnum(r.get("time")),
            stratum=_stratum_of(r, qm.index_dims),
            q05=_fnum(r.get("q05")), q25=_fnum(r.get("q25")), q50=_fnum(r.get("q50")),
            q75=_fnum(r.get("q75")), q95=_fnum(r.get("q95")),
        )
        for r in df.iter_rows(named=True)
    ]
    return QuantitySeriesResponse(
        run_id=run_id, name=name, index_dims=qm.index_dims,
        scenarios=manifest.scenarios, points=points,
    )


@router.get("/runs/{run_id}/quantity-scalars", response_model=QuantityScalarsResponse)
def get_quantity_scalars(
    run_id: str, predict: str | None = _PREDICT_Q
) -> QuantityScalarsResponse:
    """Every scalar quantity, one row per stratum cell — the quantities table.
    Manifest-driven (stale orphan TSVs are ignored)."""
    store = _store()
    meta = _find_meta(store, run_id)
    if meta is None:
        raise HTTPException(status_code=404, detail=f"run not found: {run_id}")
    pdir = _predict_dir(meta, predict)
    manifest = (
        quantities_mod.read_manifest(pdir) if pdir is not None
        else quantities_mod.Manifest(quantities=[], scenarios=[])
    )
    rows: list[QuantityScalarRow] = []
    for qm in manifest.quantities:
        if qm.shape != "scalar":
            continue
        df = quantities_mod.read_quantity(pdir, qm.name)
        if df is None:
            continue
        for r in df.iter_rows(named=True):
            pc = r.get("p_censored")
            rows.append(
                QuantityScalarRow(
                    name=qm.name,
                    scenario=str(r.get("scenario") or "as_fitted"),
                    reduce=qm.reduce, source=qm.source,
                    stratum=_stratum_of(r, qm.index_dims),
                    n_draws=int(r.get("n_draws") or 0),
                    p_censored=(_band_cell(pc) if pc is not None else None),
                    q05=_band_cell(r.get("q05")), q25=_band_cell(r.get("q25")),
                    q50=_band_cell(r.get("q50")), q75=_band_cell(r.get("q75")),
                    q95=_band_cell(r.get("q95")),
                )
            )
    return QuantityScalarsResponse(
        run_id=run_id, scenarios=manifest.scenarios, rows=rows
    )


# ---------------------------------------------------------------------------
# Traces tab
# ---------------------------------------------------------------------------


@router.get("/runs/{run_id}/traces", response_model=TracesResponse)
def get_traces(
    run_id: str,
    warmup_pct: int | None = Query(default=None, ge=0, le=100),
    max_points: int = Query(default=600, ge=50, le=4000),
    chains: str | None = Query(default=None),
) -> TracesResponse:
    """Per-parameter, per-chain iteration traces (thinned) for the trace grid.
    Includes the estimated coordinates plus any present objective aux columns
    (``log_posterior`` / ``log_likelihood``) — the first thing to eyeball for
    mixing. ``chains`` restricts to an include-list of chain ids."""
    store = _store()
    meta = _find_meta(store, run_id)
    if meta is None:
        raise HTTPException(status_code=404, detail=f"run not found: {run_id}")
    rs = build_run_state(meta)
    _select_chains(rs, chains)
    cutoff = _warmup_cutoff(rs, warmup_pct)
    all_warmup = _all_warmup(rs, warmup_pct)
    trim_at = _first_shown_iter(rs, warmup_pct, cutoff)

    objectives = [
        c for c in ("log_posterior", "log_likelihood", "if2_perturbed_loglik", "loglik")
        if c in AUX_COLUMNS and any(c in b.aux for b in rs.chains.values())
    ]
    traces: list[ParamTrace] = []
    for p in list(meta.estimated) + objectives:
        series: list[TraceSeries] = []
        for cid, buf in sorted(rs.chains.items()):
            arr = buf.values.get(p)
            if arr is None:
                arr = buf.aux.get(p)
            if arr is None or buf.iters.size == 0:
                continue
            m = min(buf.iters.size, arr.size)
            it, vv = buf.iters[:m], arr[:m]
            # Trim the burn-in off the left so the trace tab's slider actually
            # removes the messy initial transient (and the y-scale rescales to
            # the stationary region). At warmup_pct=0 the cutoff is the first
            # sweep, so nothing is dropped.
            keep = it >= trim_at
            it, vv = it[keep], vv[keep]
            if it.size > max_points:
                sel = np.unique(np.linspace(0, it.size - 1, max_points).astype(int))
                it, vv = it[sel], vv[sel]
            finite = np.isfinite(vv)
            if not finite.any():
                continue  # e.g. IF2's `loglik`, NA until the run ends
            series.append(
                TraceSeries(
                    chain=int(cid),
                    iters=it[finite].astype(np.int64).tolist(),
                    values=vv[finite].tolist(),
                )
            )
        if series:
            traces.append(ParamTrace(param=p, series=series))
    if meta.fit_family == "if2" and not any(t.param == "loglik" for t in traces):
        clean_by_chain = if2_mod.read_clean_loglik_traces(meta.leaf_dir)
        allowed = set(rs.chains) if rs.chains else None
        clean_series: list[TraceSeries] = []
        for cid, (raw_iters, raw_vals) in sorted(clean_by_chain.items()):
            if allowed is not None and cid not in allowed:
                continue
            it = np.asarray(raw_iters, dtype=np.int64)
            vv = np.asarray(raw_vals, dtype=float)
            keep = it >= trim_at
            it, vv = it[keep], vv[keep]
            if it.size > max_points:
                sel = np.unique(np.linspace(0, it.size - 1, max_points).astype(int))
                it, vv = it[sel], vv[sel]
            finite = np.isfinite(vv)
            if not finite.any():
                continue
            clean_series.append(
                TraceSeries(
                    chain=int(cid),
                    iters=it[finite].astype(np.int64).tolist(),
                    values=vv[finite].tolist(),
                )
            )
        if clean_series:
            traces.append(ParamTrace(param="loglik", series=clean_series))
    return TracesResponse(
        run_id=run_id, warmup_cutoff=(int(meta.declared_burn_in) if all_warmup else trim_at),
        params=[t.param for t in traces], traces=traces, all_warmup=all_warmup,
    )


# ---------------------------------------------------------------------------
# Diagnostics tab
# ---------------------------------------------------------------------------

def _verdict_model(meta: RunMeta) -> VerdictModel:
    """camdl's verdict on the leaf this run entry shows, as persisted by camdl
    (``events.jsonl``), or the reason there is none. Nothing is computed here."""
    return _to_verdict_model(verdict_mod.leaf_verdict(meta.leaf_dir))


def _to_verdict_model(v: verdict_mod.Verdict) -> VerdictModel:
    return VerdictModel(
        kind=v.kind, status=v.status, text=v.text, param=v.param, band=v.band,
        max_rhat=(None if v.max_rhat is None else verdict_mod.number_text(v.max_rhat)),
        error=v.error, chains=list(v.chains),
    )


def _leaf_rows(meta: RunMeta) -> list[LeafRowModel]:
    """Every method leaf of the run's problem folder, whichever the dashboard
    has open: completed, running and failed, each with its own verdict."""
    open_leaf = f"{meta.leaf_dir.parent.name}/{meta.leaf_dir.name}"
    return [
        LeafRowModel(
            leaf=r.leaf, method=r.method, run_id=r.run_id, status=r.status,
            verdict=_to_verdict_model(r.verdict), is_open=(r.leaf == open_leaf),
        )
        for r in verdict_mod.leaf_rows(meta.problem_dir)
    ]


def _rhat_status(
    param: str, summary: ChainSummary | None, verdict: verdict_mod.Verdict | None
) -> str:
    """The colour class of a parameter's R̂, from camdl's saved per-parameter
    verdict, findings and verdict.
    ``neutral`` whenever no camdl assessment describes the number on screen: a
    live estimate, or a recompute over a chain subset (camdl's summary covers
    all chains)."""
    if summary is None:
        return "neutral"
    return verdict_mod.rhat_status(
        param, summary.findings, verdict, summary.rhat_band.get(param),
    )


def _withheld_refusal(param: str, summary: ChainSummary | None) -> str | None:
    """camdl's reason for not grading this parameter's R̂, or ``None``."""
    w = summary.rhat_withheld.get(param) if summary is not None else None
    return w.refusal if w is not None else None


def _rhat_withheld_groups(summary: ChainSummary | None) -> list[RhatWithheldGroup]:
    """camdl's R̂ refusals grouped by reason (and the start rule and chain
    count it names), parameters in the summary's order."""
    if summary is None:
        return []
    groups: dict[tuple, list[str]] = {}
    for p, w in summary.rhat_withheld.items():
        groups.setdefault((w.refusal, w.n_chains, w.starts), []).append(p)
    return [
        RhatWithheldGroup(refusal=r, n_chains=n, starts=st, params=ps)
        for (r, n, st), ps in groups.items()
    ]


def _number_label(x: float | None) -> str | None:
    """A non-finite number as camdl spells it (``NaN``, ``inf``, ``-inf``), for
    the wire, where a JSON number cannot be one. ``None`` for a finite value or
    no value."""
    if x is None or np.isfinite(float(x)):
        return None
    return verdict_mod.number_text(float(x))


@router.get(
    "/runs/{run_id}/prior-predictive/{stream}", response_model=PredictiveResponse
)
def get_prior_predictive(
    run_id: str, stream: str, predict: str | None = _PREDICT_Q
) -> PredictiveResponse:
    """One stream's PRIOR predictive ribbon plus the observed series.

    Returns the same shape as the posterior predictive so the two are directly
    comparable and share the viewer's plotting path — the arm is tagged
    ``prior`` rather than a scenario name. 404 when this run has no prior
    predictive: camdl writes none by default (camdl#711), so it exists only
    when ``simulate --draws prior --obs-dir <run>/prior_predictive`` was run."""
    store = _store()
    meta = _find_meta(store, run_id)
    if meta is None:
        raise HTTPException(status_code=404, detail=f"run not found: {run_id}")
    bands = predictive.read_prior_bands(meta.leaf_dir, stream)
    if bands is None:
        raise HTTPException(
            status_code=404, detail=f"no prior predictive for stream: {stream}"
        )
    pred_points = [
        PredictivePoint(
            time=_fnum(r.get("time")), scenario="prior", horizon="prior", treatment="",
            q05=_fnum(r.get("q05")), q25=_fnum(r.get("q25")), q50=_fnum(r.get("q50")),
            q75=_fnum(r.get("q75")), q95=_fnum(r.get("q95")),
        )
        for r in bands.to_dicts()
    ]
    # The observed overlay is the point of a prior predictive CHECK; the
    # posterior predict already wrote it, into the run's predict directory.
    obs_points: list[ObservedPoint] = []
    pdir = _predict_dir(meta, predict)
    obs = predictive.read_observed(pdir, stream) if pdir is not None else None
    if obs is not None:
        for r in obs.table.to_dicts():
            v = r.get("value")
            obs_points.append(
                ObservedPoint(
                    time=_fnum(r.get("time")),
                    value=(_fnum(v) if v is not None else None),
                )
            )
    return PredictiveResponse(
        run_id=run_id, stream=stream, index_dims=[],
        scenarios=["prior"], horizons=["prior"], treatments=[""],
        predictive=pred_points, observed=obs_points,
    )


@router.get("/runs/{run_id}/prior-posterior", response_model=PriorPosteriorResponse)
def get_prior_posterior(
    run_id: str,
    warmup_pct: int | None = Query(default=None, ge=0, le=100),
    chains: str | None = Query(default=None),
) -> PriorPosteriorResponse:
    """What the data did to each prior: contraction, movement in prior SDs, and
    pressure against declared bounds, over the retained draws. Shares the
    warm-up / chain-selection lens with the other tabs so the numbers are
    comparable to what the Posterior and Diagnostics tabs show."""
    store = _store()
    meta = _find_meta(store, run_id)
    if meta is None:
        raise HTTPException(status_code=404, detail=f"run not found: {run_id}")
    rs = build_run_state(meta)
    _select_chains(rs, chains)
    cutoff = _warmup_cutoff(rs, warmup_pct)
    _drop_warming_chains(rs, cutoff)
    rows = [
        PriorPosteriorRow(
            param=r.param, symbol=r.symbol, prior_label=r.prior_label,
            prior_mean=_finite_or_none(r.prior_mean),
            prior_sd=_finite_or_none(r.prior_sd),
            post_mean=_finite_or_none(r.post_mean),
            post_median=_finite_or_none(r.post_median),
            post_sd=_finite_or_none(r.post_sd),
            contraction=_finite_or_none(r.contraction),
            z=_finite_or_none(r.z),
            bounds=r.bounds,
            bound_pressure=_finite_or_none(r.bound_pressure),
            bound_pressure_lo=_finite_or_none(r.bound_pressure_lo),
            bound_pressure_hi=_finite_or_none(r.bound_pressure_hi),
            prior_unsupported=r.prior_unsupported,
        )
        for r in diag_mod.prior_posterior(rs, cutoff)
    ]
    n_tail = sum(int((b.iters >= cutoff).sum()) for b in rs.chains.values())
    return PriorPosteriorResponse(
        run_id=run_id, warmup_pct=warmup_pct, warmup_cutoff=cutoff,
        n_tail=n_tail, rows=rows,
    )


@router.get("/runs/{run_id}/diagnostics", response_model=DiagnosticsResponse)
def get_diagnostics(
    run_id: str,
    warmup_pct: int | None = Query(default=None, ge=0, le=100),
    chains: str | None = Query(default=None),
) -> DiagnosticsResponse:
    """Convergence diagnostics: camdl's authoritative verdict (findings) and
    R̂/ESS where a stage summary exists, else the watcher's live arviz estimate;
    plus per-chain mixing (acceptance / trajectory renewal) and the PMMH MAP.
    ``chains`` restricts to an include-list of chain ids, so R̂/ESS recompute on
    the retained chains once a stuck one is dropped."""
    store = _store()
    meta = _find_meta(store, run_id)
    if meta is None:
        raise HTTPException(status_code=404, detail=f"run not found: {run_id}")
    rs = build_run_state(meta)
    # Run-level efficiency is a property of the *completed* sampling, not the
    # viewer's lens: capture the authoritative summary and the full kept-draw
    # count across all chains before any warm-up / chain-selection pruning.
    ess_per_iter, ess_per_sec = _efficiency_metrics(
        rs.summary, sum(b.n for b in rs.chains.values())
    )
    # Why the efficiency is blank, when it is: the parameters that made the
    # minimum unreportable, so the strip can say so instead of showing nothing.
    _, ess_missing = _min_ess(rs.summary) if rs.summary is not None else (None, [])
    filtered = _select_chains(rs, chains)
    cutoff = _warmup_cutoff(rs, warmup_pct)
    # Chains that never sampled at all, captured BEFORE pruning — otherwise they
    # vanish into the "warming" count and the run looks merely slow.
    dead = _dead_chain_ids(rs)
    # Prune chains still warming up (no usable post-warm-up draws) so one lagging
    # chain doesn't suppress R̂/ESS for the whole run; diagnose the ready ones.
    warming = _drop_warming_chains(rs, cutoff) - len(dead)
    # camdl's stage summary (R̂/ESS/per-chain) is over ALL chains and can't be
    # recomputed for a subset, so once we drop a chain — user-chosen or still
    # warming — we fall back to the live arviz estimate over the retained chains.
    summ = None if (filtered or warming or dead) else rs.summary
    # camdl's FINDINGS, though, describe what the sampler did — a chain skipped
    # for a non-finite initial log-posterior is a fact about the run, not about
    # the chains this view retained. Keeping them even when R̂/ESS falls back to
    # the live estimate is the whole fix: dropping the dead chains used to
    # discard the `bad_init` errors that explain why they are missing.
    reported = rs.summary
    verdict = verdict_mod.leaf_verdict(meta.leaf_dir)
    loglik_model, loglik_err = _chain_loglik_model(meta.leaf_dir)
    base = dict(
        verdict=_to_verdict_model(verdict), leaves=_leaf_rows(meta),
        frozen_chains=chainrecord_mod.read_frozen_chains(meta.leaf_dir),
        chain_logliks=loglik_model, chain_logliks_error=loglik_err,
        run_id=run_id, warmup_pct=warmup_pct, warmup_cutoff=cutoff,
        n_chains=len(rs.chains), n_chains_warming=warming,
        n_chains_dead=len(dead), dead_chain_ids=dead,
        decomposition=_decomposition(rs, cutoff),
        cross_chain=_cross_chain(meta),
        particle_health=_particle_health(
            rs,
            cutoff,
            selected_chains=set(rs.chains.keys()) if filtered else None,
        ),
        ess_unreportable=ess_missing,
        # camdl's v2 summary carries no stage name; the method names the verdict.
        stage=(
            summ.stage if summ is not None and summ.stage
            else ((reported.stage or meta.algorithm) if reported is not None else None)
        ),
        logpost_label=meta.backend.logpost_label,
        ess_per_iter=ess_per_iter, ess_per_sec=ess_per_sec,
        stats_vintage=(summ.stats_vintage if summ is not None else None),
        # From the full-run report even when the numbers fall back to a live
        # chain subset: chains that began at one point still did.
        rhat_withheld=_rhat_withheld_groups(reported),
    )
    if rs.max_iter() is None:
        return DiagnosticsResponse(
            **base, n_tail=0, source="live",
            findings=_camdl_findings(reported), params=[],
        )

    diag = diag_mod.compute_diagnostics(rs, cutoff, params=rs.params)

    # Still-sampling run with no authoritative summary: fall back to a live
    # ESS/iteration from the arviz diagnostics just computed (the Verdict already
    # frames these numbers as a live estimate). Done runs keep the summary value.
    # ...but never over a DELIBERATE withholding. An absent metric has two
    # causes and they want opposite treatment: no summary yet (estimate it) and
    # a summary that declined to state a minimum because chains disagree
    # (respect it). Substituting a live arviz number for the second would
    # restore exactly the confident-but-inverted figure #4 was about, since the
    # live estimate has no notion of suppression.
    if base["ess_per_iter"] is None and not ess_missing:
        base["ess_per_iter"] = _live_ess_per_iter(diag, len(rs.chains), meta.thin)

    # camdl's own findings whenever the stage wrote any — including when R̂/ESS
    # fell back to live because chains were dropped. A run with no summary yet
    # (still sampling) has no camdl findings and gets none: the verdict says
    # that camdl has not assessed it, and the live numbers below carry no status.
    findings = _camdl_findings(reported)

    params_out: list[ParamDiagnostic] = []
    for p in meta.estimated:
        pd = diag.per_param.get(p)
        if pd is None:
            continue
        rhat_v, _ = diag_mod.effective_rhat(diag, summ, p)
        ess_v, _ = diag_mod.effective_ess(diag, summ, p)
        block = meta.docs.for_param(p)
        epc = summ.ess_per_chain.get(p, []) if summ is not None else []
        params_out.append(ParamDiagnostic(
            name=p, symbol=(block.symbol if block else None),
            rhat=_finite_or_none(rhat_v), ess_bulk=_finite_or_none(ess_v),
            rhat_text=_number_label(rhat_v), ess_text=_number_label(ess_v),
            rhat_status=_rhat_status(p, summ, verdict),
            ess_tail=_finite_or_none(pd.tail_ess), mcse=_finite_or_none(pd.mcse),
            mean=_fnum(pd.mean), sd=_fnum(pd.sd),
            sep=_finite_or_none(diag.chain_separation.get(p)),
            ess_per_chain=[_fnum(x) for x in epc],
            rhat_refused=(summ.rhat_refused.get(p) if summ is not None else None),
            rhat_withheld=_withheld_refusal(p, reported),
        ))

    mixing = None
    mix = diag_mod.per_chain_mixing(rs, cutoff)
    if mix is not None:
        label, values, chain_ids, band = mix
        mixing = ChainMixing(
            label=label, values=[_fnum(v) for v in values],
            chains=[int(c) for c in chain_ids],
            band=((float(band[0]), float(band[1])) if band and len(band) == 2 else None),
        )

    # Chain ids behind the positional per-chain ESS columns — camdl's own numbers
    # (from 0), so the table labels agree with the chain selector.
    per_chain_n = max((len(p.ess_per_chain) for p in params_out), default=0)
    chain_ids_out = diag_mod.chain_ids_for(rs, per_chain_n) if per_chain_n else []

    panels_out = [
        SamplerPanel(
            id=p.id, title=p.title, note=p.note, rows=p.rows,
            columns=[
                PanelColumn(
                    key=c.key, label=c.label, note=c.note, band=c.band,
                    is_fraction=c.is_fraction,
                )
                for c in p.columns
            ],
            values=[[_finite_or_none(v) for v in row] for row in p.values],
        )
        for p in diag_mod.sampler_panels(rs, cutoff)
    ]

    source = "camdl" if (summ is not None and summ.rhat) else "live"
    return DiagnosticsResponse(
        **base, n_tail=diag.n_tail, source=source, chain_ids=chain_ids_out,
        sampler_panels=panels_out,
        findings=findings, params=params_out, mixing=mixing,
        map_loglik=(_finite_or_none(summ.map_loglik) if summ is not None else None),
        map_chain=(summ.map_chain if summ is not None else None),
    )


# ---------------------------------------------------------------------------
# Compare workspace
# ---------------------------------------------------------------------------


@router.get("/compare/candidates", response_model=CompareCandidates)
def compare_candidates() -> CompareCandidates:
    """Runs that can be compared: listed runs with a ``prequential.json``, plus
    the particle-filter scoring runs the run list omits."""
    store = _store()
    metas = ingest.discover_runs(store, include_warming=True)
    out: list[CompareCandidate] = []
    covered: set[Path] = set()
    n_without = 0
    for m in metas:
        if compare_mod.find_prequential(m.leaf_dir) is None:
            n_without += 1
            continue
        covered.add(m.leaf_dir)
        out.append(CompareCandidate(run_id=m.run_id, label=m.display_label))
    for r in compare_mod.discover_scored(store):
        if r.leaf not in covered:
            out.append(CompareCandidate(run_id=r.run_id, label=r.label))
    return CompareCandidates(candidates=out, n_without_prequential=n_without)


def _name_runs(note: str, labels: dict[str, str]) -> str:
    """camdl names each model in its notes by the name it was given, which is
    the run's entry id; show the run's label there instead, as the table does,
    when no two runs share it."""
    if len(set(labels.values())) < len(labels):
        return note
    for rid in sorted(labels, key=len, reverse=True):
        note = note.replace(rid, labels[rid])
    return note


@router.get("/compare", response_model=CompareResponse)
def compare(
    runs: list[str] = Query(..., description="run ids to compare (≥2)"),
    baseline: str | None = Query(default=None),
    allow_mismatched_horizon: bool = Query(default=False),
) -> CompareResponse:
    """Prequential model comparison via the authoritative ``camdl compare``.

    Resolves each run's ``prequential.json``, shells out (single source of truth
    for the elpd / Δelpd math and the evidence scale), and projects the result.
    Runs lacking a score artifact are dropped (reported in
    ``missing_prequential``). When the surviving models were scored on different
    horizons, camdl's commensurability guard trips: Δ columns come back ``None``
    and ``commensurable`` is false (the caller may still pass
    ``allow_mismatched_horizon`` to acknowledge it explicitly)."""
    store = _store()
    if not compare_mod.camdl_available():
        raise HTTPException(
            status_code=503,
            detail="camdl binary not found on PATH — model comparison needs it.",
        )

    specs: list[compare_mod.CompareSpec] = []
    labels: dict[str, str] = {}
    missing: list[str] = []
    scored = {r.run_id: r for r in compare_mod.discover_scored(store)}
    for rid in runs:
        meta = _find_meta(store, rid)
        if meta is not None:
            labels[rid] = meta.display_label
            pq = compare_mod.find_prequential(meta.leaf_dir)
        elif rid in scored:
            # A standalone particle-filter scoring run: not in the run list.
            labels[rid] = scored[rid].label
            pq = scored[rid].path
        else:
            raise HTTPException(status_code=404, detail=f"run not found: {rid}")
        if pq is None:
            missing.append(rid)
            continue
        specs.append(compare_mod.CompareSpec(name=rid, path=pq))

    if len(specs) < 2:
        raise HTTPException(
            status_code=422,
            detail=(
                "need ≥2 runs with a prequential.json to compare; "
                f"have {len(specs)} (missing: {missing})"
            ),
        )
    if baseline is not None and baseline not in {s.name for s in specs}:
        raise HTTPException(
            status_code=422,
            detail=f"baseline '{baseline}' has no prequential.json among the selected runs",
        )

    try:
        data, commensurable, notes = compare_mod.run_compare(
            specs, baseline=baseline, allow_mismatched=allow_mismatched_horizon
        )
    except compare_mod.CompareError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e

    base_name = data.get("baseline", "")
    rows: list[CompareRow] = []
    for r in data.get("rows", []):
        name = r["name"]
        d = r.get("delta_elpd")
        se = r.get("se_delta_elpd")
        pit = r.get("pit_cov90")
        rows.append(
            CompareRow(
                run_id=name,
                label=labels.get(name, name),
                t_score=int(r["t_score"]),
                elpd=_fnum(r.get("elpd")),
                delta_elpd=_finite_or_none(d),
                delta_elpd_db=_finite_or_none(r.get("delta_elpd_db")),
                evidence_label=r.get("evidence_label"),
                # camdl names it `lr` (the likelihood ratio); older camdl, `e_t`.
                e_t=_finite_or_none(r.get("lr", r.get("e_t"))),
                se_delta_elpd=_finite_or_none(se),
                mean_crps=_finite_or_none(r.get("mean_crps")),
                delta_mean_crps=_finite_or_none(r.get("delta_mean_crps")),
                pit_cov90=_finite_or_none(pit),
                is_baseline=(name == base_name),
                gap_is_real=(
                    d is not None and se not in (None, 0) and abs(d) > 2 * se
                ),
                overconfident=(pit is not None and pit < 0.70),
            )
        )

    # `camdl compare --format json` emits rows in input order (only the table/md
    # renderers sort). Present best-first by absolute elpd — the winner on top.
    rows.sort(key=lambda r: r.elpd, reverse=True)

    return CompareResponse(
        baseline=base_name,
        metrics=list(data.get("metrics", [])),
        commensurable=commensurable,
        notes=[_name_runs(n, labels) for n in notes],
        rows=rows,
        missing_prequential=missing,
    )


# ---------------------------------------------------------------------------
# Profile tab
# ---------------------------------------------------------------------------


def _profile_response(curve: profiles_mod.ProfileCurve) -> ProfileResponse:
    mle = curve.mle
    lo, hi = curve.ci_bounds_1d()  # (None, None) for a 2D surface
    prog = curve.starts_progress()
    return ProfileResponse(
        base_id=curve.base_id, label=curve.label, params=list(curve.params),
        method=curve.method, loglik_type=curve.loglik_type,
        points=[
            ProfilePoint(
                coords=list(p.coords), loglik=p.loglik,
                n_starts=p.n_starts, nuisance=p.nuisance,
                n_expected=p.n_expected, complete=p.complete,
                loglik_spread=_finite_or_none(p.loglik_spread),
            )
            for p in curve.points
        ],
        pending=[
            ProfilePendingPoint(coords=list(p.coords), n_expected=p.n_expected)
            for p in curve.pending
        ],
        mle_coords=list(mle.coords) if mle else [],
        mle_loglik=mle.loglik if mle else None,
        ci_level=profiles_mod.CI_LEVEL, ci_drop=curve.ci_drop,
        ci_lo=lo, ci_hi=hi,
        status=curve.status(), provisional=curve.provisional,
        n_estimate_points=sum(
            1 for p in curve.estimate_points if p.loglik > profiles_mod.SENTINEL_LOGLIK),
        n_starts_finished=prog[0] if prog else None,
        n_starts_expected=prog[1] if prog else None,
        heartbeat_at=curve.heartbeat_at,
    )


@router.get("/profiles", response_model=list[ProfileSummary])
def list_profiles() -> list[ProfileSummary]:
    """Every ``camdl profile`` command in the store — the selector list."""
    store = _store()
    out: list[ProfileSummary] = []
    for c in profiles_mod.discover_profiles(store):
        prog = c.starts_progress()
        out.append(ProfileSummary(
            base_id=c.base_id, label=c.label, params=list(c.params),
            method=c.method, n_points=len(c.points) + len(c.pending),
            mle_coords=list(c.mle.coords) if c.mle else [],
            status=c.status(),
            n_starts_finished=prog[0] if prog else None,
            n_starts_expected=prog[1] if prog else None,
        ))
    return out


@router.get("/profiles/{base_id}", response_model=ProfileResponse)
def get_profile(base_id: str) -> ProfileResponse:
    """One profile-likelihood curve: loglik vs the profiled value, its MLE, and
    the 95% CI bracket (interpolated; open on a side the grid doesn't bound)."""
    store = _store()
    curve = profiles_mod.load_profile(store, base_id)
    if curve is None:
        raise HTTPException(status_code=404, detail=f"profile not found: {base_id}")
    return _profile_response(curve)


# ---------------------------------------------------------------------------
# Sims (forward simulations)
# ---------------------------------------------------------------------------


@router.get("/sims", response_model=list[SimSummary])
def list_sims() -> list[SimSummary]:
    """Every forward-simulation run (``sims/`` tree), newest first."""
    store = _store()
    return [
        SimSummary(
            sim_id=s.sim_id, model=s.model, n_members=len(s.members),
            status=s.status, updated_at=s.updated_at,
        )
        for s in sims_mod.discover_sims(store)
    ]


# A sweep at or below this overlays its members directly; above it, the members
# are summarised as a quantile band (+ a few sample members to toggle on).
_SIM_OVERLAY_CAP = 12
_SIM_BAND_SAMPLE = 6
_SIM_TIME_POINTS = 400  # thin every trajectory to at most this many points


def _thin_idx(n: int, target: int = _SIM_TIME_POINTS) -> np.ndarray:
    """Evenly-spaced unique row indices thinning ``n`` rows to ``≤ target``."""
    if n <= target:
        return np.arange(n)
    return np.unique(np.linspace(0, n - 1, target).astype(int))


@router.get("/sims/{sim_id}/series", response_model=SimSeriesResponse)
def get_sim_series(
    sim_id: str,
    state: str | None = Query(default=None),
    t_from: float | None = Query(default=None),
    t_to: float | None = Query(default=None),
) -> SimSeriesResponse:
    """One compartment's trajectory across a sim's sweep members. ``state`` picks
    the compartment (defaults to the first); columns are resolved once (identical
    across members) and summed over strata. ``t_from``/``t_to`` window the axis
    (to zoom / cut burn-in) — the series is re-thinned *within* the window so a
    zoom keeps full resolution; ``t_min``/``t_max`` report the full domain. A
    small sweep ships each thinned member; a large one ships a band + samples."""
    store = _store()
    meta = next((s for s in sims_mod.discover_sims(store) if s.sim_id == sim_id), None)
    if meta is None or not meta.members:
        raise HTTPException(status_code=404, detail=f"sim not found: {sim_id}")
    roles = sims_mod.resolve_roles(meta.members[0])
    model = sims_mod.read_sim_model(meta)  # exact compartments + calendar
    exact = model.states or None
    states = sims_mod.available_series(roles, "state", exact)
    if not states:
        raise HTTPException(status_code=404, detail=f"sim has no state trajectories: {sim_id}")
    chosen = state if state in states else states[0]
    cal = (
        Calendar(origin=model.origin, time_unit=model.time_unit)
        if model.origin else None
    )

    # Read every member's compartment total; align on the common (first) time
    # grid, thinned. Members are the same length (same model/config).
    raw = [sims_mod.read_member_total(m, chosen, roles, "state", exact) for m in meta.members]
    raw = [r for r in raw if r is not None and r.value]
    if not raw:
        raise HTTPException(status_code=404, detail=f"no data for compartment {chosen}: {sim_id}")
    n_full = len(raw[0].time)
    t_all = raw[0].time
    t_min, t_max = t_all[0], t_all[-1]
    # Window to [t_from, t_to] (default full), then thin *within* the window so a
    # zoom keeps resolution. `sel` are indices into the full per-member arrays.
    lo = t_from if t_from is not None else t_min
    hi = t_to if t_to is not None else t_max
    win = [i for i, t in enumerate(t_all) if lo <= t <= hi] or list(range(n_full))
    sel = [win[k] for k in _thin_idx(len(win))]
    times = [t_all[i] for i in sel]
    aligned = [r for r in raw if len(r.value) == n_full]  # guard ragged members

    def thinned(r: sims_mod.SimSeries) -> SimMemberSeries:
        return SimMemberSeries(
            member=r.member, scenario=r.scenario,
            time=times, value=[r.value[i] for i in sel],
        )

    n_members = len(aligned)
    if n_members <= _SIM_OVERLAY_CAP:
        return SimSeriesResponse(
            sim_id=sim_id, model=meta.model, state=chosen, states=states,
            mode="members", n_members=n_members, members=[thinned(r) for r in aligned],
            calendar=cal, t_min=t_min, t_max=t_max,
        )

    # Large sweep → a quantile ribbon across members at each windowed-thinned time.
    mat = np.array([[r.value[i] for i in sel] for r in aligned], dtype=float)
    qs = np.quantile(mat, _QUANTILES, axis=0)  # (5, n_times)
    band = [
        SimBandPoint(
            time=times[j], q05=float(qs[0, j]), q25=float(qs[1, j]),
            q50=float(qs[2, j]), q75=float(qs[3, j]), q95=float(qs[4, j]),
        )
        for j in range(len(times))
    ]
    sample_idx = np.unique(np.linspace(0, n_members - 1, _SIM_BAND_SAMPLE).astype(int))
    samples = [thinned(aligned[k]) for k in sample_idx]
    return SimSeriesResponse(
        sim_id=sim_id, model=meta.model, state=chosen, states=states,
        mode="band", n_members=n_members, members=samples, band=band, calendar=cal,
        t_min=t_min, t_max=t_max,
    )


# ---------------------------------------------------------------------------
# Store workspace
# ---------------------------------------------------------------------------

# One scanner per store path, kept for the process's life. A full ``results/``
# walk is minutes, so the snapshot has to outlive the request that built it;
# keying by path means re-pointing the CLI at another store starts a fresh one
# rather than serving the previous store's numbers under a new name.
_scanners: dict[str, storeinfo.StoreScanner] = {}


def _scanner() -> storeinfo.StoreScanner:
    store = _store()
    key = str(store.resolve())
    sc = _scanners.get(key)
    if sc is None:
        sc = storeinfo.StoreScanner(store)
        _scanners[key] = sc
    return sc


def _project_snapshot(
    snap: storeinfo.StoreSnapshot, store: Path
) -> StoreSnapshotModel:
    """Join the walk against run discovery, so a directory the watcher cannot
    open is visible AS such rather than as a run with a blank status."""
    known: dict[str, RunOverview] = {}
    labels: dict[str, str] = {}
    for meta in ingest.discover_runs(store, include_warming=True):
        # The walk is per problem folder; its default run speaks for it.
        if not meta.folder_default:
            continue
        known[meta.problem_dir.name] = build_run_overview(meta)
        labels[meta.problem_dir.name] = meta.display_label

    rows: list[StoreRunRow] = []
    counts: dict[str, int] = {}
    orphans = 0
    for r in snap.runs:
        ov = known.get(r.run_id)
        status = ov.status.value if ov is not None else None
        if status is None:
            orphans += 1
        else:
            counts[status] = counts.get(status, 0) + 1
        rows.append(
            StoreRunRow(
                run_id=r.run_id, bytes=r.bytes, alloc_bytes=r.alloc_bytes,
                files=r.files, mtime=r.mtime,
                status=status, label=labels.get(r.run_id),
            )
        )

    return StoreSnapshotModel(
        root=snap.root,
        store=snap.store,
        scanned_at=snap.scanned_at,
        duration_s=snap.duration_s,
        total_bytes=snap.total_bytes,
        total_alloc=snap.total_alloc,
        total_files=snap.total_files,
        total_dirs=snap.total_dirs,
        children=[
            StoreDirRow(
                name=c.name, bytes=c.bytes, alloc_bytes=c.alloc_bytes,
                files=c.files, dirs=c.dirs,
                is_store=(c.name.endswith(f"/{ingest.FIT_KIND}")),
            )
            for c in snap.children
        ],
        kinds=[
            StoreKindRow(
                name=k.name, bytes=k.bytes, alloc_bytes=k.alloc_bytes,
                files=k.files,
            )
            for k in snap.kinds
        ],
        runs=rows,
        status_counts=counts,
        orphan_dirs=orphans,
        unreadable=snap.unreadable,
    )


def _scan_state(sc: storeinfo.StoreScanner) -> StoreScanState:
    p = sc.progress
    return StoreScanState(
        state=p.state, files=p.files, dirs=p.dirs,
        total_bytes=p.total_bytes, total_alloc=p.total_alloc,
        started_at=p.started_at, error=p.error,
    )


@router.get("/store", response_model=StoreResponse)
def get_store(scan: bool = Query(default=True)) -> StoreResponse:
    """Disk usage and run inventory for the whole store family.

    Returns the last completed walk immediately; the first call starts one in
    the background and returns ``scan.state == "scanning"`` with live counters,
    because a cold walk of a full ``results/`` tree is minutes and must never
    hold a request open. ``scan=false`` reads what is cached without starting
    anything."""
    sc = _scanner()
    if scan and sc.snapshot is None and not sc.scanning:
        sc.start()
    snap = sc.snapshot
    store = _store()
    return StoreResponse(
        root=str(store),
        store=str(store.resolve()),
        scan=_scan_state(sc),
        snapshot=_project_snapshot(snap, _store()) if snap is not None else None,
    )


@router.post("/store/rescan", response_model=StoreResponse)
def rescan_store() -> StoreResponse:
    """Start a fresh walk. A no-op while one is already running — two concurrent
    walks of the same tree would only halve each other's throughput. The
    previous snapshot stays served until the new one completes."""
    sc = _scanner()
    sc.start()
    snap = sc.snapshot
    store = _store()
    return StoreResponse(
        root=str(store),
        store=str(store.resolve()),
        scan=_scan_state(sc),
        snapshot=_project_snapshot(snap, _store()) if snap is not None else None,
    )
