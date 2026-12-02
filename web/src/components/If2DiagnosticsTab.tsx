/**
 * Convergence and filter diagnostics for an IF2 (iterated filtering) fit.
 *
 * Mirrors `DiagnosticsTab` for Bayesian runs, using camdl's persisted IF2
 * verdict, gate outcome, per-parameter tail agreement `Â`, particle-filter
 * health, per-chain log-likelihood comparison, clean-eval table, and
 * Richardson `dt`-halving check. Nothing here invents convergence thresholds:
 * `Â` highlighting is keyed strictly off camdl's persisted
 * `resolved_gate.a_thresh`, and verdicts/findings are shown as camdl wrote
 * them.
 */
import type { ReactNode } from 'react'
import type {
  DtCheckModel,
  If2ChainEvalModel,
  If2DiagnosticsResponse,
  If2ParamDiagModel,
  LeafRowModel,
} from '@/api/client'
import { useIf2Diagnostics } from '@/api/queries'
import { ChainLoglikTable } from '@/components/ChainLoglikTable'
import { ParticleHealth } from '@/components/ParticleHealth'
import { ForestSkeleton, MutedNotice } from '@/components/States'
import { Tex } from '@/components/Tex'
import { Card } from '@/components/ui/card'
import type { Calendar } from '@/lib/calendar'
import { statusChipClasses, statusTextClass } from '@/lib/convergence'
import { fmtRhat, fmtValue } from '@/lib/format'
import { cn } from '@/lib/utils'

/** Finding-line color keyed off camdl's severity. */
function severityClass(severity: string): string {
  if (severity === 'error') return 'text-danger'
  if (severity === 'warn') return 'text-warn'
  return 'text-good'
}

/** Styling for camdl's persisted IF2 gate verdict badge. */
function gateBadgeClasses(gateVerdict: string): string {
  if (gateVerdict === 'pass') {
    return 'bg-good-surface text-good border-good-line'
  }
  if (gateVerdict.startsWith('fail')) {
    return 'bg-danger-surface text-danger border-danger-line'
  }
  if (gateVerdict === 'incomplete') {
    return 'bg-warn-surface text-warn border-warn-line'
  }
  return 'bg-sunken text-muted border-line'
}

/** Map camdl's dt-check verdict string to the shared verdict chip status. */
function dtVerdictChipClasses(verdict: string): string {
  if (verdict === 'pass') return statusChipClasses('ok')
  if (verdict === 'marginal') return statusChipClasses('warn')
  if (verdict === 'fail') return statusChipClasses('error')
  return statusChipClasses('neutral')
}

/**
 * `Â` cell color keyed strictly off camdl's persisted `resolved_gate.a_thresh`.
 * Never invents a threshold when camdl did not persist one.
 */
function aHatClass(
  aHat: number | null | undefined,
  aHatText: string | null | undefined,
  aThresh: number | null | undefined,
  gateFailedA: boolean,
  isInitialState = false,
): string {
  if (aHat == null && aHatText == null) return 'text-faint'
  if (aThresh != null && aHat != null && aHat >= aThresh) {
    return gateFailedA && !isInitialState
      ? 'font-medium text-danger'
      : 'font-medium text-warn'
  }
  return 'text-body'
}

/** Log-likelihood to two decimals so small nat differences stay legible. */
function fmtLoglik(x: number | null | undefined): string {
  if (x == null || !Number.isFinite(x)) return '—'
  return x.toFixed(2)
}

/** Monte Carlo SE: two decimals, falling back to sig-figs below 0.01. */
function fmtSe(x: number | null | undefined): string {
  if (x == null || !Number.isFinite(x)) return '—'
  if (x > 0 && x < 0.01) return fmtValue(x)
  return x.toFixed(2)
}

/** Unsigned nat delta / threshold readout. */
function fmtNats(x: number | null | undefined): string {
  if (x == null || !Number.isFinite(x)) return '—'
  return `${x.toFixed(2)} nats`
}

/** Signed cooling gap (`+12.4 nats` / `−1.3 nats`). */
function fmtSignedNats(x: number | null | undefined): string {
  if (x == null || !Number.isFinite(x)) return '—'
  const sign = x >= 0 ? '+' : '−'
  return `${sign}${Math.abs(x).toFixed(1)} nats`
}

/** Compact ESS value matching `ParticleHealth`'s scalar formatting. */
function fmtEssVal(x: number | null | undefined): string {
  if (x == null || !Number.isFinite(x)) return '—'
  if (Math.abs(x) >= 1000) return Math.round(x).toLocaleString()
  if (Math.abs(x) >= 10) return x.toFixed(1)
  return x.toFixed(2).replace(/0+$/, '').replace(/\.$/, '')
}

/** Format chain initialization provenance when recorded by camdl. */
function formatProvenance(
  source: string | null | undefined,
  kind: string | null | undefined,
): string | null {
  if (source && kind) return `seeded from ${source} (${kind})`
  if (source) return `seeded from ${source}`
  if (kind) return `starts: ${kind}`
  return null
}

/** Small uppercase tracked section header, matching `DiagnosticsTab`. */
function SectionLabel({ children }: { children: ReactNode }) {
  return (
    <div className="border-b border-hairline px-3 py-2 text-[10px] font-medium uppercase tracking-wider text-faint">
      {children}
    </div>
  )
}

/** Every method leaf of the problem folder, shown only when there are ≥2 leaves. */
function LeafTable({ leaves }: { leaves: LeafRowModel[] }) {
  if (leaves.length <= 1) return null
  return (
    <table className="mt-2 w-full border-collapse font-mono text-[11px]">
      <thead>
        <tr className="text-left text-faint">
          <th className="py-0.5 pr-3 font-normal">method</th>
          <th className="py-0.5 pr-3 font-normal">leaf</th>
          <th className="py-0.5 pr-3 font-normal">status</th>
          <th className="py-0.5 font-normal">camdl&apos;s verdict</th>
        </tr>
      </thead>
      <tbody>
        {leaves.map((l) => (
          <tr key={l.leaf} className={l.is_open ? 'bg-sunken' : undefined}>
            <td className="py-0.5 pr-3 text-body">{l.method}</td>
            <td className="py-0.5 pr-3 text-faint">
              {l.leaf}
              {l.is_open ? ' (open)' : ''}
            </td>
            <td className="py-0.5 pr-3 text-muted">{l.status}</td>
            <td className={statusTextClass(l.verdict.status)}>{l.verdict.text}</td>
          </tr>
        ))}
      </tbody>
    </table>
  )
}

/** Section 1 — Verdict, gate badge, resolved config strip, leaves, findings. */
function VerdictSection({
  data,
  status,
}: {
  data: If2DiagnosticsResponse
  status?: string
}) {
  const live = status === 'running' || status === 'warming'
  const hasCamdlVerdict = !['running', 'failed', 'not_recorded', 'unreadable'].includes(
    data.verdict.kind,
  )
  const provenance = formatProvenance(data.chain_init_source, data.chain_starts_kind)
  const dropped =
    data.n_good_chains != null &&
    data.n_chains > 0 &&
    data.n_good_chains < data.n_chains
      ? data.n_chains - data.n_good_chains
      : 0

  const configParts: string[] = []
  if (data.resolved_gate) {
    const gParts: string[] = []
    if (data.resolved_gate.a_thresh != null) {
      gParts.push(`Â < ${fmtValue(data.resolved_gate.a_thresh)}`)
    }
    if (data.resolved_gate.decibans_thresh != null) {
      gParts.push(`ΔdB < ${fmtValue(data.resolved_gate.decibans_thresh)}`)
    }
    if (gParts.length > 0) configParts.push(`gate: ${gParts.join(', ')}`)
  }
  if (data.resolved_loglik_eval) {
    const ev = data.resolved_loglik_eval
    const repPart =
      ev.n_replicates != null && ev.n_particles != null
        ? `${ev.n_replicates}×${ev.n_particles.toLocaleString()} particles`
        : ev.n_particles != null
          ? `${ev.n_particles.toLocaleString()} particles`
          : ev.n_replicates != null
            ? `${ev.n_replicates} replicates`
            : null
    if (repPart || ev.combine) {
      const combinePart = ev.combine ? ` (${ev.combine})` : ''
      configParts.push(`clean eval: ${repPart ?? ''}${combinePart}`.trim())
    }
  }

  return (
    <div className="px-3 py-2.5">
      <div className="flex flex-wrap items-baseline justify-between gap-x-3 gap-y-1">
        <span className="font-mono text-[11px] text-muted">
          {hasCamdlVerdict && !live ? 'camdl · if2 verdict' : 'if2 · in progress'}
          {provenance && <span className="text-faint"> · {provenance}</span>}
        </span>
        <span
          className="font-mono text-[10px] uppercase tracking-wider text-faint"
          title="objective the diagnostics summarise"
        >
          marginal likelihood
        </span>
      </div>

      {dropped > 0 && (
        <div className="mt-1.5 rounded-sm border border-danger-line-strong bg-danger-surface px-2 py-1.5">
          <p className="font-mono text-[11px] font-medium text-danger-strong">
            {dropped} of {data.n_chains} chains dropped (PF degenerate / bad init)
          </p>
          <p className="mt-0.5 text-[11px] leading-snug text-danger-strong/80">
            Diagnostics and MLE below are computed from the {data.n_good_chains}{' '}
            surviving {data.n_good_chains === 1 ? 'chain' : 'chains'}.
          </p>
        </div>
      )}

      <div className="mt-1.5 flex flex-wrap items-center gap-2">
        <span
          className={cn(
            'inline-block rounded-sm border px-1.5 py-0.5 font-mono text-[11px] font-medium',
            statusChipClasses(data.verdict.status),
          )}
          title={data.verdict.error ?? undefined}
        >
          {data.verdict.text}
        </span>
        {data.gate_verdict && (
          <span
            className={cn(
              'inline-block rounded-sm border px-1.5 py-0.5 font-mono text-[11px] font-medium',
              gateBadgeClasses(data.gate_verdict),
            )}
            title="camdl IF2 convergence gate verdict"
          >
            gate: {data.gate_verdict}
          </span>
        )}
      </div>

      {configParts.length > 0 && (
        <p className="mt-1.5 font-mono text-[10px] text-faint">
          {configParts.join(' · ')}
        </p>
      )}

      <LeafTable leaves={data.leaves} />

      <div className="mt-1.5 space-y-1">
        {data.findings.length === 0 ? (
          <p className="text-xs text-muted">
            camdl has reported no findings for this run yet
          </p>
        ) : (
          data.findings.map((f, i) => (
            <p
              key={`${f.kind}:${i}`}
              className={cn('text-xs', severityClass(f.severity))}
            >
              <span className="mr-1 font-mono text-[10px] text-faint">
                [{f.kind}]
              </span>
              {f.headline}
              {f.chain_messages.length > 0 && (
                <span className="mt-0.5 block space-y-0.5 pl-3 text-[11px] leading-snug">
                  {f.chain_messages.map((m) => (
                    <span key={m.chain} className="block">
                      <span className="font-mono text-muted">c{m.chain}</span>{' '}
                      {m.message}
                    </span>
                  ))}
                </span>
              )}
            </p>
          ))
        )}
      </div>
    </div>
  )
}

/** One headline readout in the summary strip, matching `DiagnosticsTab`'s `Metric`. */
function HeadlineMetric({
  label,
  value,
  valueClass,
  suffix,
  title,
}: {
  label: string
  value: string
  valueClass?: string
  suffix?: string
  title?: string
}) {
  return (
    <span className="flex items-baseline gap-1.5" title={title}>
      <span className="font-mono text-[10px] uppercase tracking-wider text-faint">
        {label}
      </span>
      <span className={cn('font-mono text-xs tabular-nums', valueClass ?? 'text-ink-dim')}>
        {value}
      </span>
      {suffix && <span className="font-mono text-[10px] text-faint">{suffix}</span>}
    </span>
  )
}

/** Section 2 — Headline metrics strip (best logL, max Â, dynamics Â, cooling gap). */
function HeadlineStrip({ data }: { data: If2DiagnosticsResponse }) {
  const aThresh = data.resolved_gate?.a_thresh ?? null
  const gateFailedA =
    data.gate_verdict === 'fail_a' || data.gate_verdict === 'fail_both'
  const cooling = data.cooling
  const hasCooling = cooling != null && cooling.bias_nats != null

  if (
    data.best_loglik == null &&
    data.max_a_hat == null &&
    data.max_a_hat_dynamics == null &&
    !hasCooling
  ) {
    return null
  }

  const coolingTitle = hasCooling
    ? [
        'Final-iteration clean particle-filter log-likelihood minus perturbed IF2 log-likelihood.',
        cooling.clean_loglik != null && cooling.perturbed_loglik != null
          ? `clean ${fmtLoglik(cooling.clean_loglik)}, perturbed ${fmtLoglik(cooling.perturbed_loglik)} (${cooling.n_clean_evals} clean eval${cooling.n_clean_evals === 1 ? '' : 's'})`
          : null,
      ]
        .filter(Boolean)
        .join(' ')
    : undefined

  return (
    <div className="flex flex-wrap items-baseline gap-x-5 gap-y-1 border-t border-hairline px-3 py-2">
      <span className="text-[10px] font-medium uppercase tracking-wider text-faint">
        summary
      </span>
      {data.best_loglik != null && (
        <HeadlineMetric
          label="best logL"
          value={fmtLoglik(data.best_loglik)}
          suffix={data.best_chain != null ? `c${data.best_chain}` : undefined}
          title="Best clean-eval marginal log-likelihood across chains"
        />
      )}
      {data.max_a_hat != null && (
        <HeadlineMetric
          label="max Â"
          value={fmtRhat(data.max_a_hat)}
          valueClass={
            aThresh != null && data.max_a_hat >= aThresh
              ? gateFailedA
                ? 'font-medium text-danger'
                : 'font-medium text-warn'
              : 'text-ink-dim'
          }
          title="Maximum IF2 tail chain-agreement statistic Â across all parameters"
        />
      )}
      {data.max_a_hat_dynamics != null && (
        <HeadlineMetric
          label="max Â (dynamics)"
          value={fmtRhat(data.max_a_hat_dynamics)}
          valueClass={
            aThresh != null && data.max_a_hat_dynamics >= aThresh
              ? gateFailedA
                ? 'font-medium text-danger'
                : 'font-medium text-warn'
              : 'text-ink-dim'
          }
          title="Maximum Â across dynamics parameters (excluding perturb_only_at_t0 initial-state parameters)"
        />
      )}
      {hasCooling && (
        <HeadlineMetric
          label="cooling gap"
          value={`clean − perturbed = ${fmtSignedNats(cooling.bias_nats)}`}
          title={coolingTitle}
        />
      )}
    </div>
  )
}

/** Section 3 — Per-parameter convergence (`Â`) financial-register table. */
function ParamConvergenceTable({
  params,
  aThresh,
  gateFailedA,
}: {
  params: If2ParamDiagModel[]
  aThresh: number | null | undefined
  gateFailedA: boolean
}) {
  if (params.length === 0) return null
  return (
    <div className="border-t border-hairline">
      <SectionLabel>per-parameter convergence (Â)</SectionLabel>
      <div className="overflow-x-auto">
        <table className="w-full min-w-max border-collapse font-mono text-[11px] tabular-nums">
          <thead>
            <tr className="border-b border-line text-[9px] uppercase tracking-wider text-faint">
              <th className="px-3 py-1.5 text-left font-medium">parameter</th>
              <th
                className="px-3 py-1.5 text-right font-medium"
                title={
                  aThresh != null
                    ? `IF2 tail chain-agreement statistic (camdl gate threshold: ${fmtValue(aThresh)})`
                    : 'IF2 tail chain-agreement statistic (last half of iterations)'
                }
              >
                Â
              </th>
              <th className="px-3 py-1.5 text-right font-medium">MLE θ&#x0302;</th>
              <th className="px-3 py-1.5 text-right font-medium">chain spread</th>
              <th className="px-3 py-1.5 text-right font-medium">bounds</th>
            </tr>
          </thead>
          <tbody>
            {params.map((p) => {
              const hasSymbol = Boolean(p.symbol && p.symbol !== p.name)
              return (
                <tr
                  key={p.name}
                  className="border-b border-hairline last:border-b-0"
                >
                  <td className="whitespace-nowrap px-3 py-1.5 text-left">
                    {hasSymbol && (
                      <span className="font-semibold text-ink">
                        <Tex tex={p.symbol!} />{' '}
                      </span>
                    )}
                    <span className={hasSymbol ? 'text-faint' : 'text-ink'}>
                      {p.name}
                    </span>
                    {p.is_initial_state && (
                      <span
                        className="ml-1.5 inline-block rounded-sm border border-line bg-sunken px-1 py-px font-mono text-[9px] text-muted"
                        title="perturb_only_at_t0 initial-state parameter"
                      >
                        t₀
                      </span>
                    )}
                  </td>
                  <td
                    className={cn(
                      'px-3 py-1.5 text-right',
                      aHatClass(
                        p.a_hat,
                        p.a_hat_text,
                        aThresh,
                        gateFailedA,
                        p.is_initial_state,
                      ),
                    )}
                  >
                    {p.a_hat_text ?? fmtRhat(p.a_hat)}
                  </td>
                  <td className="px-3 py-1.5 text-right font-semibold text-ink">
                    {fmtValue(p.mle_value)}
                    {p.at_bound && (
                      <span
                        className="ml-1 font-normal text-warn"
                        title="at a parameter bound"
                      >
                        ⚠
                      </span>
                    )}
                  </td>
                  <td className="px-3 py-1.5 text-right text-muted">
                    {p.spread_lo != null && p.spread_hi != null
                      ? `[${fmtValue(p.spread_lo)}, ${fmtValue(p.spread_hi)}]`
                      : '—'}
                  </td>
                  <td className="px-3 py-1.5 text-right text-faint">
                    {p.bounds != null
                      ? `[${fmtValue(p.bounds[0])}, ${fmtValue(p.bounds[1])}]`
                      : '—'}
                  </td>
                </tr>
              )
            })}
          </tbody>
        </table>
      </div>
      <p className="border-t border-hairline px-3 py-2 font-mono text-[10px] leading-relaxed text-faint">
        Â is camdl&apos;s IF2 tail chain-agreement statistic (last half of
        iterations), distinct from MCMC R̂.{' '}
        <span className="text-muted">t₀</span> marks{' '}
        <span className="text-muted">perturb_only_at_t0</span> initial-state
        parameters.
      </p>
    </div>
  )
}

/** Section 6 — Clean-eval per-chain log-likelihood & ESS table. */
function CleanEvalTable({
  evals,
  bestChain,
}: {
  evals: If2ChainEvalModel[]
  bestChain: number | null | undefined
}) {
  if (evals.length === 0) return null
  return (
    <div className="border-t border-hairline">
      <SectionLabel>clean-eval per-chain table</SectionLabel>
      <div className="overflow-x-auto">
        <table className="w-full min-w-max border-collapse font-mono text-[11px] tabular-nums">
          <thead>
            <tr className="border-b border-line text-[9px] uppercase tracking-wider text-faint">
              <th className="px-3 py-1.5 text-left font-medium">chain</th>
              <th className="px-3 py-1.5 text-right font-medium">logL</th>
              <th className="px-3 py-1.5 text-right font-medium">± SE</th>
              <th className="px-3 py-1.5 text-right font-medium">ESS min</th>
              <th className="px-3 py-1.5 text-right font-medium">ESS mean</th>
              <th className="px-3 py-1.5 text-right font-medium">min ESS step</th>
              <th className="px-3 py-1.5 text-right font-medium">−∞ steps</th>
            </tr>
          </thead>
          <tbody>
            {evals.map((e) => {
              const isBest = bestChain != null && e.chain === bestChain
              const hasNegInf = e.n_neg_inf_incr != null && e.n_neg_inf_incr > 0
              return (
                <tr
                  key={e.chain}
                  className="border-b border-hairline last:border-b-0"
                >
                  <td className="px-3 py-1.5 text-left text-muted">
                    c{e.chain}
                    {isBest && (
                      <span
                        className="ml-1 text-danger"
                        title="best chain (reported θ̂)"
                      >
                        ★
                      </span>
                    )}
                  </td>
                  <td
                    className={cn(
                      'px-3 py-1.5 text-right',
                      isBest ? 'font-semibold text-ink' : 'text-body',
                    )}
                  >
                    {fmtLoglik(e.loglik)}
                  </td>
                  <td className="px-3 py-1.5 text-right text-muted">
                    {fmtSe(e.se)}
                  </td>
                  <td className="px-3 py-1.5 text-right text-body">
                    {fmtEssVal(e.ess_min)}
                  </td>
                  <td className="px-3 py-1.5 text-right text-body">
                    {fmtEssVal(e.ess_mean)}
                  </td>
                  <td className="px-3 py-1.5 text-right text-muted">
                    {e.ess_min_step != null ? e.ess_min_step.toLocaleString() : '—'}
                  </td>
                  <td
                    className={cn(
                      'px-3 py-1.5 text-right',
                      hasNegInf ? 'font-medium text-danger' : 'text-faint',
                    )}
                  >
                    {e.n_neg_inf_incr != null
                      ? e.n_neg_inf_incr.toLocaleString()
                      : '—'}
                  </td>
                </tr>
              )
            })}
          </tbody>
        </table>
      </div>
    </div>
  )
}

/** Section 7 — Discretization check (`dt_check`) Richardson halving ladder. */
function DtCheckSection({ dtCheck }: { dtCheck: DtCheckModel }) {
  return (
    <div className="border-t border-hairline">
      <SectionLabel>discretization check (dt halving)</SectionLabel>
      <div className="px-3 py-2.5">
        <div className="flex flex-wrap items-center gap-x-4 gap-y-1.5">
          <span
            className={cn(
              'inline-block rounded-sm border px-1.5 py-0.5 font-mono text-[11px] font-medium',
              dtVerdictChipClasses(dtCheck.verdict),
            )}
          >
            dt check: {dtCheck.verdict}
          </span>
          <HeadlineMetric
            label="leg 1 Δ"
            value={fmtNats(dtCheck.leg1_delta_nats)}
            title="Log-likelihood change on the first dt halving step"
          />
          <HeadlineMetric
            label="leg 2 Δ"
            value={fmtNats(dtCheck.leg2_delta_nats)}
            title="Log-likelihood change on the second dt halving step"
          />
          {(dtCheck.threshold_se_aware_nats != null ||
            dtCheck.threshold_nats != null) && (
            <HeadlineMetric
              label={
                dtCheck.threshold_se_aware_nats != null
                  ? 'threshold (SE-aware)'
                  : 'threshold'
              }
              value={fmtNats(
                dtCheck.threshold_se_aware_nats ?? dtCheck.threshold_nats,
              )}
              title={
                dtCheck.threshold_nats != null &&
                dtCheck.threshold_se_aware_nats != null
                  ? `Base threshold: ${fmtNats(dtCheck.threshold_nats)}; SE-aware threshold: ${fmtNats(dtCheck.threshold_se_aware_nats)}`
                  : 'Discretization convergence threshold'
              }
            />
          )}
        </div>

        {dtCheck.pf_se_inflation && (
          <div className="mt-2 rounded-sm border border-warn-line bg-warn-surface px-2 py-1.5">
            <p className="font-mono text-[11px] font-medium text-warn-strong">
              PF Monte Carlo SE inflation detected
            </p>
            <p className="mt-0.5 text-[11px] leading-snug text-warn-strong/80">
              Particle-filter standard error was large relative to the
              discretization threshold; camdl evaluated the legs against the
              SE-aware threshold.
            </p>
          </div>
        )}

        {dtCheck.notes && (
          <p className="mt-2 font-mono text-[11px] leading-relaxed text-muted">
            {dtCheck.notes}
          </p>
        )}
      </div>

      {dtCheck.ladder.length > 0 && (
        <div className="overflow-x-auto border-t border-hairline">
          <table className="w-full min-w-max border-collapse font-mono text-[11px] tabular-nums">
            <thead>
              <tr className="border-b border-line text-[9px] uppercase tracking-wider text-faint">
                <th className="px-3 py-1.5 text-left font-medium">dt</th>
                <th className="px-3 py-1.5 text-right font-medium">logL</th>
                <th className="px-3 py-1.5 text-right font-medium">± SE</th>
              </tr>
            </thead>
            <tbody>
              {dtCheck.ladder.map((entry) => (
                <tr
                  key={entry.dt}
                  className="border-b border-hairline last:border-b-0"
                >
                  <td className="px-3 py-1.5 text-left text-body">
                    {fmtValue(entry.dt)}
                  </td>
                  <td className="px-3 py-1.5 text-right text-ink">
                    {fmtLoglik(entry.loglik)}
                  </td>
                  <td className="px-3 py-1.5 text-right text-muted">
                    {fmtSe(entry.se)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  )
}

/**
 * IF2 Diagnostics tab — Bayesian-parity diagnostics register for iterated
 * filtering fits.
 */
export function If2DiagnosticsTab({
  runId,
  status,
  calendar,
}: {
  runId: string
  status?: string
  calendar?: Calendar | null
}) {
  const { data, isPending, isError, isPlaceholderData } = useIf2Diagnostics(
    runId,
    status,
  )

  const aThresh = data?.resolved_gate?.a_thresh ?? null
  const gateFailedA =
    data?.gate_verdict === 'fail_a' || data?.gate_verdict === 'fail_both'

  return (
    <div className="max-w-4xl">
      <Card
        className={cn(
          'overflow-hidden transition-opacity',
          isPlaceholderData && 'opacity-60',
        )}
      >
        {isPending && <ForestSkeleton />}

        {isError && (
          <MutedNotice
            bordered={false}
            title="Couldn't load IF2 diagnostics"
            detail="The backend returned an error for this IF2 run."
          />
        )}

        {data && (
          <>
            <VerdictSection data={data} status={status} />
            <HeadlineStrip data={data} />
            <ParamConvergenceTable
              params={data.params}
              aThresh={aThresh}
              gateFailedA={gateFailedA}
            />

            {data.particle_health && (
              <div className="border-t border-hairline">
                <SectionLabel>particle health</SectionLabel>
                <ParticleHealth health={data.particle_health} calendar={calendar} />
              </div>
            )}

            <div className="border-t border-hairline">
              <SectionLabel>
                per-chain log-likelihood · camdl&apos;s comparison
              </SectionLabel>
              <ChainLoglikTable
                record={data.chain_logliks}
                error={data.chain_logliks_error}
              />
            </div>

            <CleanEvalTable
              evals={data.chain_evals}
              bestChain={data.best_chain}
            />

            {data.dt_check != null && <DtCheckSection dtCheck={data.dt_check} />}
          </>
        )}
      </Card>
    </div>
  )
}
