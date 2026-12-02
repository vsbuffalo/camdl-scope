"""IF2 diagnostics reader — pure, read-only access to camdl's IF2 artifacts.

An IF2 fit leaf on disk writes:

* ``diagnostics.tsv``: per-iteration log-likelihoods across chains, with
  post-hoc clean particle-filter ``loglik`` evaluated periodically (e.g. every
  10 iterations plus the final iteration; ``NA`` on intermediate rows) beside
  the in-run ``if2_perturbed_loglik``.
* ``chain_evaluations.tsv``: clean-PF re-evaluation of each chain's final
  candidate (``loglik``, ``se``, ``ess_mean``, ``ess_min``, ``ess_min_step``,
  ``n_neg_inf_incr``, and per-parameter values).
* ``fit_state.toml``: persisted convergence state (``tail_chain_agreement`` =
  per-parameter Â, ``initial_state_params``, ``resolved_gate``,
  ``resolved_loglik_eval``, ``dt_check``, chain init provenance). Note that
  NLopt leaves overload ``tail_chain_agreement`` for relative bound range, NOT
  Â, so :func:`read_fit_state` strictly requires ``method == "if2"``.
* ``summary.json``: ``camdl.fit-run-summary/v1`` carrying camdl's persisted
  ``gate_verdict``, ``ess_at_mle``, and ``max_chain_agreement``.
* ``mle_params.toml``: winning parameter estimate θ̂ and ``[provenance]``.

This module reads and combines those files without inventing convergence
thresholds or overriding camdl's persisted verdict.
"""

from __future__ import annotations

import json
import math
import re
import tomllib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import mle
from .state import RunMeta, RunState

# Boundary-hit tolerance relative to bound magnitude: |x - b| <= tol * (|b| + 1).
_BOUND_TOL = 1e-6


@dataclass(frozen=True)
class DtLadderEntry:
    dt: float
    loglik: float | None
    se: float | None


@dataclass(frozen=True)
class DtCheck:
    verdict: str
    ladder: tuple[DtLadderEntry, ...]
    leg1_delta_nats: float | None
    leg2_delta_nats: float | None
    threshold_nats: float | None
    threshold_se_aware_nats: float | None
    pf_se_inflation: bool
    notes: str


@dataclass(frozen=True)
class If2GateConfig:
    a_thresh: float | None
    decibans_thresh: float | None


@dataclass(frozen=True)
class If2EvalConfig:
    n_particles: int | None
    n_replicates: int | None
    combine: str | None


@dataclass(frozen=True)
class If2ChainEval:
    chain: int
    loglik: float | None
    se: float | None
    ess_mean: float | None
    ess_min: float | None
    ess_min_step: int | None
    n_neg_inf_incr: int | None


@dataclass(frozen=True)
class If2FitState:
    best_loglik: float | None
    best_chain: int | None
    n_chains: int | None
    n_good_chains: int | None
    tail_chain_agreement: dict[str, float | None]
    initial_state_params: tuple[str, ...]
    resolved_gate: If2GateConfig | None
    resolved_loglik_eval: If2EvalConfig | None
    chain_init_source: str | None
    chain_starts_kind: str | None
    dt_check: DtCheck | None
    chain_eval_ids: tuple[int, ...] = ()
    chain_eval_logliks: tuple[float | None, ...] = ()
    chain_eval_ses: tuple[float | None, ...] = ()


@dataclass(frozen=True)
class If2Summary:
    best_loglik: float | None
    best_chain: int | None
    max_chain_agreement: float | None
    gate_verdict: str | None
    ess_min: float | None
    ess_mean: float | None
    ess_min_step: int | None
    n_chains: int | None
    n_iter: int | None


@dataclass(frozen=True)
class If2ParamDiag:
    name: str
    symbol: str | None
    a_hat: float | None
    mle_value: float | None
    spread_lo: float | None
    spread_hi: float | None
    bounds: tuple[float, float] | None
    at_bound: bool
    is_initial_state: bool


@dataclass(frozen=True)
class If2CoolingSummary:
    clean_loglik: float | None
    perturbed_loglik: float | None
    bias_nats: float | None
    n_clean_evals: int


@dataclass(frozen=True)
class If2Diagnostics:
    fit_state: If2FitState | None
    summary: If2Summary | None
    chain_evals: tuple[If2ChainEval, ...]
    params: tuple[If2ParamDiag, ...]
    max_a_hat: float | None
    max_a_hat_dynamics: float | None
    gate_verdict: str | None
    cooling: If2CoolingSummary | None


# ---------------------------------------------------------------------------
# Scalar parsers
# ---------------------------------------------------------------------------


def _finite(x: object) -> float | None:
    if isinstance(x, bool) or x is None:
        return None
    try:
        f = float(x)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _float_keep_nonfinite(x: object) -> float | None:
    """Parse a numeric value into ``float`` while preserving ``nan``/``inf``.

    Returns ``None`` only when the value is absent or not numeric (including
    booleans). Used for ``tail_chain_agreement`` so non-finite Â values remain
    visible as ``nan``/``inf`` instead of silently turning into ``0.0`` or
    disappearing.
    """
    if isinstance(x, bool) or x is None:
        return None
    if isinstance(x, (int, float)):
        return float(x)
    if isinstance(x, str):
        s = x.strip()
        if not s or s.upper() == "NA":
            return None
        try:
            return float(s)
        except ValueError:
            return None
    return None


def _opt_int(x: object) -> int | None:
    if isinstance(x, bool) or x is None:
        return None
    if isinstance(x, int):
        return x
    if isinstance(x, float):
        return int(x) if math.isfinite(x) and x.is_integer() else None
    if isinstance(x, str):
        s = x.strip()
        if not s or s.upper() == "NA":
            return None
        try:
            return int(s)
        except ValueError:
            try:
                f = float(s)
            except ValueError:
                return None
            return int(f) if math.isfinite(f) and f.is_integer() else None
    return None


def _opt_nonneg_int(x: object) -> int | None:
    v = _opt_int(x)
    return v if v is not None and v >= 0 else None


def _opt_str(x: object) -> str | None:
    return x if isinstance(x, str) else None


def _snake(text: str) -> str | None:
    s = text.strip()
    if not s:
        return None
    s = re.sub(r"[-\s]+", "_", s)
    if s.isupper():
        return s.lower()
    s = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", s)
    return s.lower()


def _normalize_verdict(raw: object) -> str | None:
    """Normalize a serde-serialized ``GateVerdict`` into a clean snake_case string.

    Handles plain strings (``"pass"``, ``"Pass"``, ``"FailA"``, ``"fail_a"``),
    externally-tagged serde variants (``{"fail_a": ...}`` / ``{"FailA": ...}``),
    and internally-tagged dicts carrying ``verdict``/``kind``/``status``/``tag``.
    """
    if isinstance(raw, str):
        return _snake(raw)
    if isinstance(raw, dict):
        for key in ("verdict", "kind", "status", "tag"):
            val = raw.get(key)
            if isinstance(val, str):
                return _snake(val)
        if len(raw) == 1:
            sole_key = next(iter(raw))
            if isinstance(sole_key, str):
                return _snake(sole_key)
    return None


# ---------------------------------------------------------------------------
# Artifact readers
# ---------------------------------------------------------------------------


def read_clean_loglik_traces(seed_dir: Path) -> dict[int, tuple[list[int], list[float]]]:
    """Read post-hoc clean particle-filter ``loglik`` traces from ``diagnostics.tsv``.

    Skips ``#`` version comments and rows whose ``loglik`` is ``NA`` or
    non-finite. Returns ``{chain_id: (iters, logliks)}`` sorted by iteration
    ascending per chain.
    """
    path = seed_dir / "diagnostics.tsv"
    if not path.is_file():
        return {}
    by_chain: dict[int, list[tuple[int, float]]] = {}
    for row in mle.read_restart_rows(path, live=False):
        cid = _opt_int(row.get("chain"))
        it = _opt_int(row.get("iteration"))
        ll = _finite(row.get("loglik"))
        if cid is None or it is None or ll is None:
            continue
        by_chain.setdefault(cid, []).append((it, ll))

    out: dict[int, tuple[list[int], list[float]]] = {}
    for cid in sorted(by_chain):
        pts = sorted(by_chain[cid], key=lambda pair: pair[0])
        out[cid] = ([p[0] for p in pts], [p[1] for p in pts])
    return out


def read_chain_evals(seed_dir: Path) -> list[If2ChainEval]:
    """Read per-chain clean-PF evaluations from ``chain_evaluations.tsv``.

    Sorted by chain id ascending. Translates ``ess_min_step == -1`` (or any
    negative sentinel) to ``None`` and ``NA``/non-finite cells to ``None``.
    """
    path = seed_dir / "chain_evaluations.tsv"
    if not path.is_file():
        return []
    out: list[If2ChainEval] = []
    for row in mle.read_restart_rows(path, live=False):
        cid = _opt_int(row.get("chain"))
        if cid is None:
            continue
        out.append(
            If2ChainEval(
                chain=cid,
                loglik=_finite(row.get("loglik")),
                se=_finite(row.get("se")),
                ess_mean=_finite(row.get("ess_mean")),
                ess_min=_finite(row.get("ess_min")),
                ess_min_step=_opt_nonneg_int(row.get("ess_min_step")),
                n_neg_inf_incr=_opt_int(row.get("n_neg_inf_incr")),
            )
        )
    out.sort(key=lambda r: r.chain)
    return out


def _parse_dt_check(raw: object) -> DtCheck | None:
    if not isinstance(raw, dict):
        return None
    verdict_raw = raw.get("verdict")
    verdict = _snake(verdict_raw) if isinstance(verdict_raw, str) else ""
    ladder_entries: list[DtLadderEntry] = []
    raw_ladder = raw.get("ladder")
    if isinstance(raw_ladder, list):
        for item in raw_ladder:
            if not isinstance(item, dict):
                continue
            dt = _finite(item.get("dt"))
            if dt is None:
                continue
            ladder_entries.append(
                DtLadderEntry(
                    dt=dt,
                    loglik=_finite(item.get("loglik")),
                    se=_finite(item.get("se")),
                )
            )
    return DtCheck(
        verdict=verdict or "",
        ladder=tuple(ladder_entries),
        leg1_delta_nats=_finite(raw.get("leg1_delta_nats")),
        leg2_delta_nats=_finite(raw.get("leg2_delta_nats")),
        threshold_nats=_finite(raw.get("threshold_nats")),
        threshold_se_aware_nats=_finite(raw.get("threshold_se_aware_nats")),
        pf_se_inflation=raw.get("pf_se_inflation") is True,
        notes=raw.get("notes") if isinstance(raw.get("notes"), str) else "",
    )


def read_fit_state(seed_dir: Path) -> If2FitState | None:
    """Read an IF2 leaf's ``fit_state.toml``.

    Strictly checks ``method == "if2"`` before reading ``tail_chain_agreement``
    because NLopt leaves overload that table for relative bound range rather
    than Â. Returns ``None`` if absent, unreadable, corrupt, or non-IF2.
    """
    path = seed_dir / "fit_state.toml"
    if not path.is_file():
        return None
    try:
        obj = tomllib.loads(path.read_text())
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError):
        return None
    if not isinstance(obj, dict):
        return None
    method = obj.get("method")
    if not isinstance(method, str) or method.lower() != "if2":
        return None

    raw_tca = obj.get("tail_chain_agreement")
    tca: dict[str, float | None] = {}
    if isinstance(raw_tca, dict):
        for k, v in raw_tca.items():
            tca[str(k)] = _float_keep_nonfinite(v)

    raw_init = obj.get("initial_state_params")
    init_params = (
        tuple(p for p in raw_init if isinstance(p, str))
        if isinstance(raw_init, list)
        else ()
    )

    raw_gate = obj.get("resolved_gate")
    resolved_gate = (
        If2GateConfig(
            a_thresh=_finite(raw_gate.get("a_thresh")),
            decibans_thresh=_finite(raw_gate.get("decibans_thresh")),
        )
        if isinstance(raw_gate, dict)
        else None
    )

    raw_eval = obj.get("resolved_loglik_eval")
    resolved_eval = (
        If2EvalConfig(
            n_particles=_opt_int(raw_eval.get("n_particles")),
            n_replicates=_opt_int(raw_eval.get("n_replicates")),
            combine=_opt_str(raw_eval.get("combine")),
        )
        if isinstance(raw_eval, dict)
        else None
    )

    raw_eval_ids = obj.get("chain_eval_ids")
    eval_ids = (
        tuple(cid for x in raw_eval_ids if (cid := _opt_int(x)) is not None)
        if isinstance(raw_eval_ids, list)
        else ()
    )
    raw_eval_lls = obj.get("chain_eval_logliks")
    eval_lls = (
        tuple(_finite(x) for x in raw_eval_lls)
        if isinstance(raw_eval_lls, list)
        else ()
    )
    raw_eval_ses = obj.get("chain_eval_ses")
    eval_ses = (
        tuple(_finite(x) for x in raw_eval_ses)
        if isinstance(raw_eval_ses, list)
        else ()
    )

    return If2FitState(
        best_loglik=_finite(obj.get("best_loglik")),
        best_chain=_opt_int(obj.get("best_chain")),
        n_chains=_opt_int(obj.get("n_chains")),
        n_good_chains=_opt_int(obj.get("n_good_chains")),
        tail_chain_agreement=tca,
        initial_state_params=init_params,
        resolved_gate=resolved_gate,
        resolved_loglik_eval=resolved_eval,
        chain_init_source=_opt_str(obj.get("chain_init_source")),
        chain_starts_kind=_opt_str(obj.get("chain_starts_kind")),
        dt_check=_parse_dt_check(obj.get("dt_check")),
        chain_eval_ids=eval_ids,
        chain_eval_logliks=eval_lls,
        chain_eval_ses=eval_ses,
    )


def read_summary_json(seed_dir: Path) -> If2Summary | None:
    """Read IF2 summary fields from ``summary.json`` (``camdl.fit-run-summary/v1``).

    Extracts ``report.method_result`` only when ``method == "if2"``. Returns
    ``None`` when absent, corrupt, or from another method.
    """
    path = seed_dir / "summary.json"
    if not path.is_file():
        return None
    try:
        obj = json.loads(path.read_text())
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    if not isinstance(obj, dict):
        return None
    report = obj.get("report")
    if not isinstance(report, dict):
        return None
    mr = report.get("method_result")
    if not isinstance(mr, dict):
        return None
    method = mr.get("method")
    if not isinstance(method, str) or method.lower() != "if2":
        return None

    ess = mr.get("ess_at_mle")
    ess_dict = ess if isinstance(ess, dict) else {}

    return If2Summary(
        best_loglik=_finite(mr.get("best_loglik")),
        best_chain=_opt_int(mr.get("best_chain")),
        max_chain_agreement=_finite(mr.get("max_chain_agreement")),
        gate_verdict=_normalize_verdict(mr.get("gate_verdict")),
        ess_min=_finite(ess_dict.get("ess_min")),
        ess_mean=_finite(ess_dict.get("ess_mean")),
        ess_min_step=_opt_nonneg_int(ess_dict.get("ess_min_step")),
        n_chains=_opt_int(mr.get("n_chains")),
        n_iter=_opt_int(mr.get("n_iter")),
    )


# ---------------------------------------------------------------------------
# Cooling summary + combined diagnostics builder
# ---------------------------------------------------------------------------


def _read_cooling_summary(
    seed_dir: Path, best_chain: int | None
) -> If2CoolingSummary | None:
    """Compare final-iteration clean PF loglik vs perturbed loglik from ``diagnostics.tsv``."""
    path = seed_dir / "diagnostics.tsv"
    if not path.is_file():
        return None
    rows: list[tuple[int, int, float, float | None]] = []
    for row in mle.read_restart_rows(path, live=False):
        cid = _opt_int(row.get("chain"))
        it = _opt_int(row.get("iteration"))
        clean_ll = _finite(row.get("loglik"))
        if cid is None or it is None or clean_ll is None:
            continue
        pert_ll = _finite(row.get("if2_perturbed_loglik"))
        rows.append((cid, it, clean_ll, pert_ll))

    if not rows:
        return None

    n_clean_evals = len({r[1] for r in rows})

    if best_chain is not None:
        best_rows = [r for r in rows if r[0] == best_chain]
        if best_rows:
            _, _, clean_ll, pert_ll = max(best_rows, key=lambda r: r[1])
            bias = (clean_ll - pert_ll) if pert_ll is not None else None
            return If2CoolingSummary(
                clean_loglik=clean_ll,
                perturbed_loglik=pert_ll,
                bias_nats=bias,
                n_clean_evals=n_clean_evals,
            )

    last_iter = max(r[1] for r in rows)
    at_last = [r for r in rows if r[1] == last_iter]
    clean_ll = sum(r[2] for r in at_last) / len(at_last)
    pert_vals = [r[3] for r in at_last if r[3] is not None]
    pert_ll = (sum(pert_vals) / len(pert_vals)) if pert_vals else None
    bias = (clean_ll - pert_ll) if pert_ll is not None else None
    return If2CoolingSummary(
        clean_loglik=clean_ll,
        perturbed_loglik=pert_ll,
        bias_nats=bias,
        n_clean_evals=n_clean_evals,
    )


def _finite_bounds(rs: RunState, param: str) -> tuple[float, float] | None:
    prior = rs.priors.get(param)
    if prior is None or prior.bounds is None:
        return None
    lo, hi = prior.bounds
    if (
        isinstance(lo, (int, float))
        and isinstance(hi, (int, float))
        and not isinstance(lo, bool)
        and not isinstance(hi, bool)
        and math.isfinite(lo)
        and math.isfinite(hi)
    ):
        return (float(lo), float(hi))
    return None


def _is_at_bound(val: float | None, bounds: tuple[float, float] | None) -> bool:
    if val is None or not math.isfinite(val) or bounds is None:
        return False
    lo, hi = bounds
    tol_lo = _BOUND_TOL * (abs(lo) + 1.0)
    tol_hi = _BOUND_TOL * (abs(hi) + 1.0)
    return val <= lo + tol_lo or val >= hi - tol_hi


def _live_spread(rs: RunState, param: str) -> tuple[float | None, float | None]:
    """Spread across chains' latest finite trace values for ``param``."""
    latest: list[float] = []
    for buf in rs.chains.values():
        arr = buf.values.get(param)
        if arr is None or arr.size == 0:
            continue
        finite = arr[np.isfinite(arr)]
        if finite.size:
            latest.append(float(finite[-1]))
    if not latest:
        return (None, None)
    return (min(latest), max(latest))


def build_if2_diagnostics(
    leaf_dir: Path, meta: RunMeta, rs: RunState
) -> If2Diagnostics:
    """Assemble the complete read-only IF2 diagnostic view for one seed leaf."""
    fit_state = read_fit_state(leaf_dir)
    summary = read_summary_json(leaf_dir)
    evals = read_chain_evals(leaf_dir)

    if (
        not evals
        and fit_state is not None
        and fit_state.chain_eval_ids
        and len(fit_state.chain_eval_ids) == len(fit_state.chain_eval_logliks)
    ):
        ses = fit_state.chain_eval_ses
        evals = sorted(
            (
                If2ChainEval(
                    chain=cid,
                    loglik=ll,
                    se=ses[i] if i < len(ses) else None,
                    ess_mean=None,
                    ess_min=None,
                    ess_min_step=None,
                    n_neg_inf_incr=None,
                )
                for i, (cid, ll) in enumerate(
                    zip(fit_state.chain_eval_ids, fit_state.chain_eval_logliks)
                )
            ),
            key=lambda r: r.chain,
        )

    param_names = (
        list(meta.estimated)
        if meta.estimated
        else (list(fit_state.tail_chain_agreement.keys()) if fit_state else [])
    )
    mle_fit = mle.read_mle(leaf_dir, param_names)
    mle_by_param = {mp.name: mp for mp in mle_fit.params} if mle_fit is not None else {}

    init_set = set(fit_state.initial_state_params) if fit_state is not None else set()
    docs = getattr(meta, "docs", None)

    param_diags: list[If2ParamDiag] = []
    for name in param_names:
        mp = mle_by_param.get(name)
        mle_val = mp.value if mp is not None else None
        spread_lo = mp.restart_lo if mp is not None else None
        spread_hi = mp.restart_hi if mp is not None else None
        if spread_lo is None or spread_hi is None:
            live_lo, live_hi = _live_spread(rs, name)
            if spread_lo is None:
                spread_lo = live_lo
            if spread_hi is None:
                spread_hi = live_hi

        bounds = _finite_bounds(rs, name)
        doc = docs.for_param(name) if docs is not None else None
        a_hat = (
            fit_state.tail_chain_agreement.get(name)
            if fit_state is not None
            else None
        )
        param_diags.append(
            If2ParamDiag(
                name=name,
                symbol=doc.symbol if doc is not None else None,
                a_hat=a_hat,
                mle_value=mle_val,
                spread_lo=spread_lo,
                spread_hi=spread_hi,
                bounds=bounds,
                at_bound=_is_at_bound(mle_val, bounds),
                is_initial_state=name in init_set,
            )
        )

    max_a_hat: float | None = None
    max_a_hat_dynamics: float | None = None
    if fit_state is not None and fit_state.tail_chain_agreement:
        finite_all = [
            v
            for v in fit_state.tail_chain_agreement.values()
            if v is not None and math.isfinite(v)
        ]
        if finite_all:
            max_a_hat = max(finite_all)
        if fit_state.initial_state_params:
            finite_dyn = [
                v
                for k, v in fit_state.tail_chain_agreement.items()
                if k not in init_set and v is not None and math.isfinite(v)
            ]
            if finite_dyn:
                max_a_hat_dynamics = max(finite_dyn)
    elif summary is not None and summary.max_chain_agreement is not None:
        max_a_hat = summary.max_chain_agreement

    best_chain = (
        fit_state.best_chain
        if fit_state is not None and fit_state.best_chain is not None
        else (summary.best_chain if summary is not None else None)
    )
    if best_chain is None:
        finite_evals = [e for e in evals if e.loglik is not None]
        if finite_evals:
            best_chain = max(finite_evals, key=lambda e: (e.loglik or -math.inf, -e.chain)).chain

    cooling = _read_cooling_summary(leaf_dir, best_chain)
    gate_verdict = summary.gate_verdict if summary is not None else None

    return If2Diagnostics(
        fit_state=fit_state,
        summary=summary,
        chain_evals=tuple(evals),
        params=tuple(param_diags),
        max_a_hat=max_a_hat,
        max_a_hat_dynamics=max_a_hat_dynamics,
        gate_verdict=gate_verdict,
        cooling=cooling,
    )
