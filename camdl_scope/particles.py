"""Particle-filter health, per sampler.

The particle methods fail in different ways and expose different evidence, so
this reports different things for each rather than a lowest-common-denominator
table.

**PGAS** runs a conditional SMC sweep and keeps one conditioned path. Its
failure is a path that stops being replaced: the chain still moves in θ while
the latent trajectory is frozen, which looks like sampling and is not. The
evidence is the renewal rate, and — more usefully — *where* along the
trajectory renewal happens. camdl writes ``renewal_b0…b9``, renewal over each
tenth of the substeps; averaged over post-burn-in sweeps that profile is the
update-rate-against-time diagnostic Lindsten, Jordan and Schön (2014, JMLR
15:2145–2184, fig. 1) and Chopin and Singh (2015, Bernoulli 21:1855–1883)
recommend in place of any rule for choosing a particle count.

The ancestor-sampling counters say *why* a profile is flat, and the distinction
matters because the two causes have opposite fixes. Quoting camdl's own writer
(gh#718): ``as_opportunity`` "is how many substeps in the sweep drew an
ancestry, which is the only place an ancestor move is legal… a low renewal with
``as_opportunity`` near zero is a schedule with nowhere to renew, not a sampler
that will not." So: low renewal with opportunities available means the filter is
degenerate and wants more particles; low renewal with no opportunities means the
observation schedule leaves nowhere to move and more particles will not help.

**PMMH** stores no path, so none of the above exists. Its characteristic
failure is *sticking*: an unluckily-high log-likelihood estimate is accepted and
then nothing can beat it, so the chain freezes for a long run of rejections.
That is visible in the ``accepted`` column as the longest rejection run, which
is reported here alongside the plain acceptance rate — a healthy-looking 20%
acceptance can still hide a single stall covering a third of the chain.

**IF2** optimizes θ by iterated filtering and evaluates each chain's final
candidate with a clean particle filter at the end of the run, writing per-chain
``ess_min``, ``ess_mean``, ``ess_min_step``, and ``n_neg_inf_incr`` into
``chain_evaluations.tsv``.

Pure functions over a :class:`RunState`.
"""

from __future__ import annotations

import math
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import filter_ess as filter_ess_mod
from . import if2
from .state import RunState

#: camdl writes renewal in ten equal bins over the substeps (gh#688).
RENEWAL_BINS = 10
RENEWAL_BIN_COLUMNS = tuple(f"renewal_b{i}" for i in range(RENEWAL_BINS))


@dataclass(frozen=True)
class HealthStat:
    """One scalar, with the reading that makes it actionable."""

    key: str
    label: str
    value: float | None
    #: "" | "fraction" | "per sweep" | "sweeps". A ``fraction`` is a proportion
    #: in [0, 1]; the value stays native and the reader renders it as a percent,
    #: which is how a rate is read out loud.
    unit: str
    note: str
    #: Conventional healthy range. Always absent: a band would be a threshold of
    #: our own, and camdl's findings (``acceptance_rate_unhealthy``,
    #: ``low_trajectory_renewal``, ``degenerate_ancestor_sampling``) say when a
    #: value is unhealthy. These are numbers to read, not graded.
    band: tuple[float, float] | None = None
    #: Always ``none``: no status is assigned here (kept for the wire shape).
    severity: str = "none"


@dataclass(frozen=True)
class ParticleHealth:
    """What this fit's sampler exposes about its particle filter."""

    method: str  # "pgas" | "pmmh" | "if2" | "" (unknown)
    available: bool
    reason: str | None = None
    particles: int | None = None
    stats: list[HealthStat] = field(default_factory=list)
    #: Mean renewal in each tenth of the trajectory, post-warm-up, pooled over
    #: chains. Empty for PMMH and for PGAS runs predating gh#688.
    renewal_profile: list[float] = field(default_factory=list)
    #: Per-chain overall renewal, so one frozen chain is visible among healthy
    #: ones rather than averaged away.
    renewal_by_chain: dict[int, float] = field(default_factory=dict)
    #: Longest run of consecutive rejections, per chain (PMMH).
    longest_stall_by_chain: dict[int, int] = field(default_factory=dict)
    #: Per-chain minimum particle-filter ESS at clean-eval (IF2).
    ess_min_by_chain: dict[int, float] = field(default_factory=dict)
    #: Per-chain mean particle-filter ESS at clean-eval (IF2).
    ess_mean_by_chain: dict[int, float] = field(default_factory=dict)
    #: Time-indexed particle-filter ESS profile from ``filter_ess.tsv`` +
    #: summary ``filter_ess`` block (PGAS today; IF2/PMMH when emitted).
    filter_ess: filter_ess_mod.FilterEssProfile | None = None


def _pool(rs: RunState, col: str, cutoff: int) -> np.ndarray:
    """Post-warm-up values of ``col`` pooled over chains, finite only."""
    out: list[np.ndarray] = []
    for buf in rs.chains.values():
        arr = buf.aux.get(col)
        if arr is None or buf.iters.size == 0:
            continue
        n = min(buf.iters.size, arr.size)
        v = arr[:n][buf.iters[:n] >= cutoff]
        out.append(v[np.isfinite(v)])
    return np.concatenate(out) if out else np.empty(0)


def _per_chain_mean(rs: RunState, col: str, cutoff: int) -> dict[int, float]:
    out: dict[int, float] = {}
    for cid, buf in sorted(rs.chains.items()):
        arr = buf.aux.get(col)
        if arr is None or buf.iters.size == 0:
            continue
        n = min(buf.iters.size, arr.size)
        v = arr[:n][buf.iters[:n] >= cutoff]
        v = v[np.isfinite(v)]
        if v.size:
            out[cid] = float(v.mean())
    return out


def _longest_false_run(flags: np.ndarray) -> int:
    """Longest run of zeros — for ``accepted``, the longest stall."""
    best = cur = 0
    for x in flags:
        if x:
            cur = 0
        else:
            cur += 1
            best = max(best, cur)
    return best


def _mean_or_none(a: np.ndarray) -> float | None:
    return float(a.mean()) if a.size else None


def _read_filter_ess(
    rs: RunState,
    *,
    selected_chains: set[int] | None,
) -> filter_ess_mod.FilterEssProfile | None:
    leaf_raw = getattr(rs.meta, "leaf_dir", None)
    if leaf_raw is None:
        return None
    return filter_ess_mod.read_filter_ess(
        Path(leaf_raw), selected_chains=selected_chains
    )


def _pgas(
    rs: RunState,
    cutoff: int,
    particles: int | None,
    *,
    selected_chains: set[int] | None = None,
) -> ParticleHealth:
    renewal = _pool(rs, "trajectory_renewal", cutoff)
    as_accept = _pool(rs, "as_accept", cutoff)
    as_opp = _pool(rs, "as_opportunity", cutoff)
    as_prop = _pool(rs, "as_proposed", cutoff)

    stats: list[HealthStat] = []
    r = _mean_or_none(renewal)
    if r is not None:
        stats.append(
            HealthStat(
                key="trajectory_renewal",
                label="renewal",
                value=r,
                unit="fraction",
                note=(
                    "Fraction of the conditioned path replaced per sweep. Near "
                    "zero means the latent trajectory is frozen while θ keeps "
                    "moving — the chain looks like it is sampling and is not."
                ),
                # No conventional threshold exists; the cited work recommends
                # reading the PROFILE rather than testing a scalar, so this
                # carries no band on purpose.
                band=None,
            )
        )
    a = _mean_or_none(as_accept)
    if a is not None:
        stats.append(
            HealthStat(
                key="as_accept",
                label="ancestor accept",
                value=a,
                unit="fraction",
                note=(
                    "Of the ancestor moves proposed, the fraction the Metropolis "
                    "step accepted. Low with opportunities available is a "
                    "degenerate filter — the candidate ancestors are all worse "
                    "than the conditioned path."
                ),
            )
        )
    o = _mean_or_none(as_opp)
    if o is not None:
        stats.append(
            HealthStat(
                key="as_opportunity",
                label="ancestry draws",
                value=o,
                unit="per sweep",
                note=(
                    "Substeps per sweep that drew an ancestry — the only places "
                    "an ancestor move is legal, and the denominator behind the "
                    "proposals. Not the observation count. Near zero means the "
                    "schedule leaves nowhere to renew, so more particles will "
                    "not help."
                ),
            )
        )
    p = _mean_or_none(as_prop)
    if p is not None:
        stats.append(
            HealthStat(
                key="as_proposed",
                label="ancestor moves proposed",
                value=p,
                unit="per sweep",
                note="Ancestor moves offered per sweep, out of the ancestry draws.",
            )
        )
    if particles is not None:
        stats.append(
            HealthStat(
                key="particles",
                label="particles",
                value=float(particles),
                unit="",
                note=(
                    "Particle count per sweep, from the fit config. Raising it "
                    "helps a degenerate filter; it does not help a schedule "
                    "with no ancestry draws."
                ),
            )
        )

    profile: list[float] = []
    bins = [_pool(rs, c, cutoff) for c in RENEWAL_BIN_COLUMNS]
    if all(b.size for b in bins):
        profile = [float(b.mean()) for b in bins]

    fe = _read_filter_ess(rs, selected_chains=selected_chains)

    return ParticleHealth(
        method="pgas",
        available=bool(stats or profile or fe is not None),
        reason=(
            None
            if (stats or profile or fe is not None)
            else "this PGAS stage wrote no filter diagnostics."
        ),
        particles=particles if particles is not None else (fe.n_particles if fe else None),
        stats=stats,
        renewal_profile=profile,
        renewal_by_chain=_per_chain_mean(rs, "trajectory_renewal", cutoff),
        filter_ess=fe,
    )


def _pmmh(
    rs: RunState,
    cutoff: int,
    particles: int | None,
    *,
    selected_chains: set[int] | None = None,
) -> ParticleHealth:
    acc = _pool(rs, "accepted", cutoff)
    stats: list[HealthStat] = []
    stalls: dict[int, int] = {}
    for cid, buf in sorted(rs.chains.items()):
        arr = buf.aux.get("accepted")
        if arr is None or buf.iters.size == 0:
            continue
        n = min(buf.iters.size, arr.size)
        v = arr[:n][buf.iters[:n] >= cutoff]
        v = v[np.isfinite(v)]
        if v.size:
            stalls[cid] = _longest_false_run(v > 0)

    a = _mean_or_none(acc)
    if a is not None:
        stats.append(
            HealthStat(
                key="accepted",
                label="acceptance",
                value=a,
                unit="fraction",
                note=(
                    "Metropolis acceptance over retained draws. For PMMH this "
                    "is necessary but not sufficient: a healthy average can "
                    "hide a single long stall."
                ),
            )
        )
    if stalls:
        worst = max(stalls.values())
        stats.append(
            HealthStat(
                key="longest_stall",
                label="longest stall",
                value=float(worst),
                unit="sweeps",
                note=(
                    "Longest run of consecutive rejections in any chain. PMMH "
                    "sticks when an over-estimated log-likelihood is accepted "
                    "and nothing can beat it; a stall covering a large share of "
                    "the chain means the estimator variance is too high, which "
                    "is fixed with more particles, not more iterations."
                ),
            )
        )
    if particles is not None:
        stats.append(
            HealthStat(
                key="particles",
                label="particles",
                value=float(particles),
                unit="",
                note=(
                    "Particle count per likelihood evaluation, from the fit "
                    "config. The lever on estimator variance, and so on sticking."
                ),
            )
        )

    fe = _read_filter_ess(rs, selected_chains=selected_chains)

    return ParticleHealth(
        method="pmmh",
        available=bool(stats or fe is not None),
        reason=(
            None
            if (stats or fe is not None)
            else "this PMMH stage wrote no acceptance column."
        ),
        particles=particles if particles is not None else (fe.n_particles if fe else None),
        stats=stats,
        longest_stall_by_chain=stalls,
        filter_ess=fe,
    )


def _read_mle_provenance(leaf_dir: Path) -> dict[str, object]:
    """Read ``[provenance]`` from ``mle_params.toml`` when present, else ``{}``."""
    path = leaf_dir / "mle_params.toml"
    if not path.is_file():
        return {}
    try:
        obj = tomllib.loads(path.read_text())
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError):
        return {}
    prov = obj.get("provenance") if isinstance(obj, dict) else None
    return prov if isinstance(prov, dict) else {}


def _opt_int(x: object) -> int | None:
    if isinstance(x, bool) or x is None:
        return None
    if isinstance(x, int):
        return x
    if isinstance(x, float) and math.isfinite(x) and x.is_integer():
        return int(x)
    return None


def _if2(
    rs: RunState,
    particles: int | None,
    *,
    selected_chains: set[int] | None = None,
) -> ParticleHealth:
    leaf_raw = getattr(rs.meta, "leaf_dir", None)
    leaf_dir = Path(leaf_raw) if leaf_raw is not None else None

    evals: list[if2.If2ChainEval] = []
    fit_state: if2.If2FitState | None = None
    prov: dict[str, object] = {}
    if leaf_dir is not None:
        evals = if2.read_chain_evals(leaf_dir)
        fit_state = if2.read_fit_state(leaf_dir)
        prov = _read_mle_provenance(leaf_dir)

    eval_particles: int | None = None
    n_replicates: int | None = None
    if fit_state is not None and fit_state.resolved_loglik_eval is not None:
        eval_particles = fit_state.resolved_loglik_eval.n_particles
        n_replicates = fit_state.resolved_loglik_eval.n_replicates
    if eval_particles is None:
        eval_particles = _opt_int(prov.get("n_particles"))

    ess_min_by_chain = {
        e.chain: e.ess_min for e in evals if e.ess_min is not None
    }
    ess_mean_by_chain = {
        e.chain: e.ess_mean for e in evals if e.ess_mean is not None
    }

    stats: list[HealthStat] = []
    if evals:
        winner_cid = (
            fit_state.best_chain
            if fit_state is not None and fit_state.best_chain is not None
            else _opt_int(prov.get("chain"))
        )
        winner = (
            next((e for e in evals if e.chain == winner_cid), None)
            if winner_cid is not None
            else None
        )
        if winner is None:
            finite_evals = [e for e in evals if e.loglik is not None]
            if finite_evals:
                winner = max(
                    finite_evals, key=lambda e: (e.loglik or -math.inf, -e.chain)
                )
            else:
                winner = evals[0]

        ess_min_val = winner.ess_min
        if ess_min_val is None and ess_min_by_chain:
            ess_min_val = min(ess_min_by_chain.values())
        if ess_min_val is not None:
            stats.append(
                HealthStat(
                    key="ess_min",
                    label="min ESS at MLE",
                    value=float(ess_min_val),
                    unit="",
                    note=(
                        "Minimum particle-filter effective sample size across "
                        "observation steps at the clean-eval winning θ̂. Severe "
                        "drops signal weight collapse at an observation step."
                    ),
                )
            )

        ess_mean_val = winner.ess_mean
        if ess_mean_val is None and ess_mean_by_chain:
            ess_mean_val = sum(ess_mean_by_chain.values()) / len(ess_mean_by_chain)
        if ess_mean_val is not None:
            stats.append(
                HealthStat(
                    key="ess_mean",
                    label="mean ESS at MLE",
                    value=float(ess_mean_val),
                    unit="",
                    note=(
                        "Mean particle-filter effective sample size over "
                        "observation steps at the clean-eval winning θ̂."
                    ),
                )
            )

        ess_min_step_val = winner.ess_min_step
        if ess_min_step_val is None:
            step_candidates = [
                e for e in evals if e.ess_min_step is not None
            ]
            if step_candidates:
                worst = min(
                    step_candidates,
                    key=lambda e: (
                        e.ess_min if e.ess_min is not None else math.inf,
                        e.chain,
                    ),
                )
                ess_min_step_val = worst.ess_min_step
        if ess_min_step_val is not None:
            stats.append(
                HealthStat(
                    key="ess_min_step",
                    label="lowest ESS obs step",
                    value=float(ess_min_step_val),
                    unit="",
                    note=(
                        "0-based observation index where particle weight "
                        "collapse was worst during clean-eval at θ̂."
                    ),
                )
            )

        neg_inf_vals = [
            e.n_neg_inf_incr for e in evals if e.n_neg_inf_incr is not None
        ]
        if neg_inf_vals:
            stats.append(
                HealthStat(
                    key="n_neg_inf_incr",
                    label="−∞ obs increments",
                    value=float(sum(neg_inf_vals)),
                    unit="",
                    note=(
                        "Total observation increments with −∞ log-likelihood "
                        "across clean-eval chains (all particles received zero "
                        "likelihood weight at an observation)."
                    ),
                )
            )

    if eval_particles is not None:
        rep_note = (
            f" ({n_replicates} replicates)"
            if n_replicates is not None
            else ""
        )
        stats.append(
            HealthStat(
                key="eval_particles",
                label="eval particles",
                value=float(eval_particles),
                unit="",
                note=(
                    f"Particle count per clean-eval replicate{rep_note} used "
                    f"to score each chain's final θ̂."
                ),
            )
        )

    if particles is not None:
        stats.append(
            HealthStat(
                key="particles",
                label="IF2 swarm particles",
                value=float(particles),
                unit="",
                note=(
                    "In-run IF2 swarm particle count per iteration, from the "
                    "fit config."
                ),
            )
        )

    fe = _read_filter_ess(rs, selected_chains=selected_chains)

    return ParticleHealth(
        method="if2",
        available=bool(stats or fe is not None),
        reason=(
            None
            if (evals or fe is not None)
            else "IF2 particle filter ESS is written when clean-eval finishes at the end of the run."
        ),
        particles=(
            particles
            if particles is not None
            else (eval_particles if eval_particles is not None else (fe.n_particles if fe else None))
        ),
        stats=stats,
        ess_min_by_chain=ess_min_by_chain,
        ess_mean_by_chain=ess_mean_by_chain,
        filter_ess=fe,
    )


def particle_health(
    rs: RunState,
    cutoff: int,
    *,
    selected_chains: set[int] | None = None,
) -> ParticleHealth:
    """Filter health for whichever sampler ran, or a stated reason there is none."""
    meta = rs.meta
    algo = (getattr(meta, "algorithm", "") or "").lower()
    cfg = getattr(meta, "algorithm_config", {}) or {}
    raw = cfg.get("particles")
    particles = (
        int(raw)
        if isinstance(raw, (int, float)) and not isinstance(raw, bool)
        else None
    )

    if algo == "pgas":
        return _pgas(rs, cutoff, particles, selected_chains=selected_chains)
    # camdl's `mh` shares PMMH's chain machinery but scores the deterministic
    # ODE likelihood, so it has no particle filter to report on.
    if algo == "pmmh":
        return _pmmh(rs, cutoff, particles, selected_chains=selected_chains)
    if algo == "if2":
        return _if2(rs, particles, selected_chains=selected_chains)
    return ParticleHealth(
        method=algo,
        available=False,
        reason=(
            f"'{algo or 'this'}' is not a particle method — there is no filter "
            f"to report on."
        ),
        particles=particles,
    )
