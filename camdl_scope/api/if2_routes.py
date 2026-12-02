"""IF2 diagnostics API projection — serializes :mod:`camdl_scope.if2` onto the wire.

Nothing here computes scientific verdicts or thresholds: every number comes
straight from :func:`camdl_scope.if2.build_if2_diagnostics` and camdl's
persisted artifacts, sanitized so non-finite floats never break Starlette's
``allow_nan=False`` JSON encoder.
"""

from __future__ import annotations

import math

from .. import if2 as if2_mod
from .. import verdict as verdict_mod
from ..state import RunMeta, RunState
from .models import (
    ChainLoglikModel,
    DtCheckModel,
    DtLadderEntryModel,
    FindingGroup,
    If2ChainEvalModel,
    If2CoolingSummaryModel,
    If2DiagnosticsResponse,
    If2EvalConfigModel,
    If2GateConfigModel,
    If2ParamDiagModel,
    LeafRowModel,
    ParticleHealthModel,
    VerdictModel,
)


def _finite(x: float | None) -> float | None:
    """Return ``float(x)`` if finite, else ``None`` (``allow_nan=False``)."""
    if x is None:
        return None
    v = float(x)
    return v if math.isfinite(v) else None


def _nonfinite_text(x: float | None) -> str | None:
    """Return camdl's spelling (``NaN`` / ``inf`` / ``-inf``) for a non-finite
    float, or ``None`` when ``x`` is ``None`` or finite."""
    if x is None:
        return None
    v = float(x)
    if math.isfinite(v):
        return None
    return verdict_mod.number_text(v)


def _finite_bounds(
    bounds: tuple[float, float] | None,
) -> tuple[float, float] | None:
    if bounds is None:
        return None
    lo, hi = float(bounds[0]), float(bounds[1])
    if not (math.isfinite(lo) and math.isfinite(hi)):
        return None
    return (lo, hi)


def _dt_check_model(dc: if2_mod.DtCheck | None) -> DtCheckModel | None:
    if dc is None:
        return None
    return DtCheckModel(
        verdict=dc.verdict,
        ladder=[
            DtLadderEntryModel(
                dt=float(entry.dt),
                loglik=_finite(entry.loglik),
                se=_finite(entry.se),
            )
            for entry in dc.ladder
            if math.isfinite(entry.dt)
        ],
        leg1_delta_nats=_finite(dc.leg1_delta_nats),
        leg2_delta_nats=_finite(dc.leg2_delta_nats),
        threshold_nats=_finite(dc.threshold_nats),
        threshold_se_aware_nats=_finite(dc.threshold_se_aware_nats),
        pf_se_inflation=dc.pf_se_inflation,
        notes=dc.notes,
    )


def _cooling_model(
    cooling: if2_mod.If2CoolingSummary | None,
) -> If2CoolingSummaryModel | None:
    if cooling is None:
        return None
    return If2CoolingSummaryModel(
        clean_loglik=_finite(cooling.clean_loglik),
        perturbed_loglik=_finite(cooling.perturbed_loglik),
        bias_nats=_finite(cooling.bias_nats),
        n_clean_evals=cooling.n_clean_evals,
    )


def build_if2_diagnostics_response(
    run_id: str,
    meta: RunMeta,
    rs: RunState,
    *,
    verdict: VerdictModel,
    leaves: list[LeafRowModel],
    findings: list[FindingGroup],
    chain_logliks: ChainLoglikModel | None,
    chain_logliks_error: str | None,
    particle_health: ParticleHealthModel | None,
) -> If2DiagnosticsResponse:
    """Project an IF2 run's diagnostics onto :class:`If2DiagnosticsResponse`."""
    diag = if2_mod.build_if2_diagnostics(meta.leaf_dir, meta, rs)
    fs = diag.fit_state
    summ = diag.summary

    resolved_gate = (
        If2GateConfigModel(
            a_thresh=_finite(fs.resolved_gate.a_thresh),
            decibans_thresh=_finite(fs.resolved_gate.decibans_thresh),
        )
        if fs is not None and fs.resolved_gate is not None
        else None
    )
    resolved_eval = (
        If2EvalConfigModel(
            n_particles=fs.resolved_loglik_eval.n_particles,
            n_replicates=fs.resolved_loglik_eval.n_replicates,
            combine=fs.resolved_loglik_eval.combine,
        )
        if fs is not None and fs.resolved_loglik_eval is not None
        else None
    )

    finite_evals = [e for e in diag.chain_evals if _finite(e.loglik) is not None]
    best_eval = (
        max(finite_evals, key=lambda e: (float(e.loglik), -e.chain))  # type: ignore[arg-type]
        if finite_evals
        else None
    )

    best_loglik = _finite(fs.best_loglik) if fs is not None else None
    if best_loglik is None and summ is not None:
        best_loglik = _finite(summ.best_loglik)
    if best_loglik is None and best_eval is not None:
        best_loglik = _finite(best_eval.loglik)

    best_chain = fs.best_chain if fs is not None else None
    if best_chain is None and summ is not None:
        best_chain = summ.best_chain
    if best_chain is None and best_eval is not None:
        best_chain = best_eval.chain

    if fs is not None and fs.n_chains is not None:
        n_chains = fs.n_chains
    elif summ is not None and summ.n_chains is not None:
        n_chains = summ.n_chains
    elif rs.chains:
        n_chains = len(rs.chains)
    else:
        n_chains = len(diag.chain_evals)

    n_iter = (
        summ.n_iter
        if summ is not None and summ.n_iter is not None
        else meta.target_sweeps
    )

    params = [
        If2ParamDiagModel(
            name=p.name,
            symbol=p.symbol,
            a_hat=_finite(p.a_hat),
            a_hat_text=_nonfinite_text(p.a_hat),
            mle_value=_finite(p.mle_value),
            spread_lo=_finite(p.spread_lo),
            spread_hi=_finite(p.spread_hi),
            bounds=_finite_bounds(p.bounds),
            at_bound=p.at_bound,
            is_initial_state=p.is_initial_state,
        )
        for p in diag.params
    ]

    chain_evals = [
        If2ChainEvalModel(
            chain=e.chain,
            loglik=_finite(e.loglik),
            se=_finite(e.se),
            ess_mean=_finite(e.ess_mean),
            ess_min=_finite(e.ess_min),
            ess_min_step=e.ess_min_step,
            n_neg_inf_incr=e.n_neg_inf_incr,
        )
        for e in diag.chain_evals
    ]

    return If2DiagnosticsResponse(
        run_id=run_id,
        verdict=verdict,
        leaves=leaves,
        findings=findings,
        gate_verdict=diag.gate_verdict,
        resolved_gate=resolved_gate,
        resolved_loglik_eval=resolved_eval,
        best_loglik=best_loglik,
        best_chain=best_chain,
        n_chains=n_chains,
        n_good_chains=fs.n_good_chains if fs is not None else None,
        n_iter=n_iter,
        max_a_hat=_finite(diag.max_a_hat),
        max_a_hat_dynamics=_finite(diag.max_a_hat_dynamics),
        chain_init_source=fs.chain_init_source if fs is not None else None,
        chain_starts_kind=fs.chain_starts_kind if fs is not None else None,
        params=params,
        chain_evals=chain_evals,
        chain_logliks=chain_logliks,
        chain_logliks_error=chain_logliks_error,
        particle_health=particle_health,
        dt_check=_dt_check_model(fs.dt_check if fs is not None else None),
        cooling=_cooling_model(diag.cooling),
    )
