import * as Plot from '@observablehq/plot'
import type { PriorPosteriorRow } from '@/api/client'
import { usePriorPosterior, usePriorPredictive, useRun } from '@/api/queries'
import { Figure } from '@/components/Figure'
import { Segmented } from '@/components/Segmented'
import { dayToDate } from '@/lib/calendar'
import { fmtTick } from '@/lib/format'
import { logYOptions } from '@/lib/plot-scale'
import { ForestSkeleton, MutedNotice } from '@/components/States'
import { WarmupControl } from '@/components/WarmupControl'
import { ChainSelect } from '@/components/ChainSelect'
import { includedChains, type ChainControls } from '@/lib/chains'
import { Card } from '@/components/ui/card'
import { fmtValue } from '@/lib/format'
import { loadJson, saveJson } from '@/lib/persist'
import { cn } from '@/lib/utils'
import { useState } from 'react'
import { ink, token } from '@/lib/theme'
import { Tex } from '@/components/Tex'

// Contraction below this means the data barely moved the parameter: the
// posterior is close to the prior restated, so any "estimate" is mostly an
// assumption. Above the high mark the likelihood is clearly in charge.
const CONTRACTION_WEAK = 0.1
const CONTRACTION_STRONG = 0.7
// |z| beyond this is prior/data tension worth reading: the posterior sits more
// than two prior SDs from where the prior was centred.
const Z_TENSION = 2
// Any appreciable posterior mass against a declared bound means the constraint
// is doing work the data should be doing.
const BOUND_PRESSURE = 0.01

/** Contraction colour: red when the data said nothing (or the posterior is
 *  wider than the prior), green when it clearly informed the parameter. */
function contractionClass(c: number | null | undefined): string {
  if (c == null) return 'text-faint'
  if (c < CONTRACTION_WEAK) return 'text-danger font-medium'
  if (c >= CONTRACTION_STRONG) return 'text-good'
  return 'text-body'
}

function zClass(z: number | null | undefined): string {
  if (z == null) return 'text-faint'
  return Math.abs(z) >= Z_TENSION ? 'text-warn font-medium' : 'text-body'
}

/** Which edge (if either) the posterior is piled against, at the flagging
 *  threshold. Naming the edge is the difference between "the box is too tight"
 *  and "the model is running away", which need opposite fixes. */
function pressedEdges(r: PriorPosteriorRow): { lo: boolean; hi: boolean } {
  return {
    lo: (r.bound_pressure_lo ?? 0) >= BOUND_PRESSURE,
    hi: (r.bound_pressure_hi ?? 0) >= BOUND_PRESSURE,
  }
}

/** ``against upper bound (24%)`` — the edge, and how much mass sits on it. */
function boundPhrase(r: PriorPosteriorRow): string {
  const { lo, hi } = pressedEdges(r)
  const pct = (x: number | null | undefined) => `${Math.round((x ?? 0) * 100)}%`
  if (lo && hi) return `against both bounds (${pct(r.bound_pressure)})`
  if (lo) return `against lower bound (${pct(r.bound_pressure_lo)})`
  if (hi) return `against upper bound (${pct(r.bound_pressure_hi)})`
  return `against its bound (${pct(r.bound_pressure)})`
}

/** How to read a row, in one phrase — the interpretation the numbers support,
 *  so a reader does not have to hold the thresholds in their head. */
function reading(r: PriorPosteriorRow): { text: string; tone: string } {
  // Before any threshold: a substituted prior makes contraction and z measure
  // the distance from a uniform on the box, so every phrase below would be a
  // statement about a prior the model does not declare.
  if (r.prior_unsupported)
    return { text: 'prior not modelled here', tone: 'text-warn' }
  if (r.contraction == null) return { text: 'no prior scale', tone: 'text-faint' }
  if (r.contraction < 0)
    return { text: 'posterior wider than prior', tone: 'text-danger' }
  if (r.contraction < CONTRACTION_WEAK)
    return { text: 'prior-dominated', tone: 'text-danger' }
  if ((r.bound_pressure ?? 0) >= BOUND_PRESSURE)
    return { text: boundPhrase(r), tone: 'text-warn' }
  if (r.z != null && Math.abs(r.z) >= Z_TENSION)
    return { text: 'moved off the prior', tone: 'text-warn' }
  if (r.contraction >= CONTRACTION_STRONG)
    return { text: 'data-informed', tone: 'text-good' }
  return { text: 'partly informed', tone: 'text-muted' }
}

/** The declared box, with whichever edge the draws are piled against picked out
 *  — so "against its bound" resolves to a number the reader can weigh the
 *  posterior median against, in the same row. */
function Bounds({ r }: { r: PriorPosteriorRow }) {
  if (r.bounds == null) return <span className="text-ghost">—</span>
  const [lo, hi] = r.bounds
  const { lo: loHot, hi: hiHot } = pressedEdges(r)
  const edge = (v: number, hot: boolean) => (
    <span className={hot ? 'text-warn font-medium' : 'text-muted'}>
      {fmtValue(v)}
    </span>
  )
  return (
    <span className="text-ghost">
      [{edge(lo, loHot)}, {edge(hi, hiHot)}]
    </span>
  )
}

/**
 * The prior → posterior half of a Bayesian workflow: what the data actually did
 * to each parameter.
 *
 * Deliberately a table, not a plot. The question here — "which parameters is
 * this fit actually estimating, and which are echoing my priors back at me?" —
 * is answered by three numbers per parameter, and reading eleven of them side
 * by side is faster than eleven overlaid densities. The Posterior tab already
 * draws the prior against the marginal where the shapes matter.
 */
/**
 * The prior predictive check: prior draws pushed through the observation model,
 * banded, with the data overlaid. The gate question is COVERAGE, not sharpness
 * — a prior band that cannot reach the observed series describes a world the
 * data rules out, and no amount of sampling fixes that.
 *
 * camdl writes no prior predictive of its own (camdl#711); this renders one
 * generated into the run directory, so the section is absent until it is.
 */
function PriorPredictivePanel({
  runId,
  streams,
  toDate,
}: {
  runId: string
  streams: string[]
  toDate: ((t: number) => Date) | null
}) {
  const [stream, setStream] = useState<string>()
  const active = stream && streams.includes(stream) ? stream : streams[0]
  const { data } = usePriorPredictive(runId, active)
  const [logY, setLogYState] = useState(() => loadJson('prior:pp-log-y', false))
  const setLogY = (v: boolean) => {
    setLogYState(v)
    saveJson('prior:pp-log-y', v)
  }

  return (
    <>
      <div className="flex flex-col gap-2 border-t border-line px-3 py-2">
        {streams.length > 1 && (
          <Segmented
            label="Stream"
            options={streams}
            value={active ?? ''}
            onChange={setStream}
          />
        )}
        <div className="flex flex-wrap items-baseline gap-x-3 gap-y-1">
          <span className="text-[10px] font-medium uppercase tracking-wider text-faint">
            Show
          </span>
          <label className="flex cursor-pointer items-center gap-1.5 font-mono text-xs">
            <input
              type="checkbox"
              checked={logY}
              onChange={() => setLogY(!logY)}
              className="size-3 accent-ink-dim"
            />
            <span className={logY ? 'text-ink' : 'text-muted'}>
              log y
            </span>
          </label>
        </div>
      </div>
      <Figure
        name={`prior-predictive-${active ?? ''}`}
        aria={`prior predictive ${active ?? ''}`}
        deps={[data, logY, toDate]}
        render={(el, width) => {
          const pred = [...(data?.predictive ?? [])].sort((a, b) => a.time - b.time)
          const obs = (data?.observed ?? []).filter(
            (o) => o.value != null && Number.isFinite(o.value),
          )
          if (pred.length === 0) {
            el.replaceChildren()
            return
          }
          const xOf = (d: { time: number }) => (toDate ? toDate(d.time) : d.time)
          const drawn: number[] = []
          for (const p of pred) drawn.push(p.q05, p.q25, p.q50, p.q75, p.q95)
          for (const o of obs) drawn.push(o.value as number)
          const node = Plot.plot({
            width,
            height: 260,
            marginTop: 10,
            marginBottom: toDate ? 34 : 24,
            marginLeft: 52,
            marginRight: 12,
            style: {
              background: 'transparent',
              color: token('muted'),
              fontSize: '10px',
              fontFamily: 'var(--font-mono)',
            },
            x: { label: null, tickSize: 2, tickPadding: 4, ticks: 6 },
            y: {
              label: null,
              tickSize: 2,
              tickPadding: 4,
              ticks: 5,
              tickFormat: (d: number) => fmtTick(d),
              grid: true,
              ...logYOptions(logY, drawn),
            },
            marks: [
              Plot.areaY(pred, {
                x: xOf,
                y1: 'q05',
                y2: 'q95',
                fill: PRIOR_INK,
                fillOpacity: 0.12,
              }),
              Plot.areaY(pred, {
                x: xOf,
                y1: 'q25',
                y2: 'q75',
                fill: PRIOR_INK,
                fillOpacity: 0.22,
              }),
              Plot.line(pred, { x: xOf, y: 'q50', stroke: PRIOR_INK, strokeWidth: 1.3 }),
              Plot.dot(obs, {
                x: xOf,
                y: 'value',
                fill: token('ink'),
                r: 2.5,
                stroke: token('surface'),
                strokeWidth: 0.5,
              }),
              Plot.ruleY([0], { stroke: token('line'), strokeWidth: 0.5 }),
            ],
          })
          el.replaceChildren(node)
        }}
      />
      <p className="px-3 pb-2 text-[10px] leading-snug text-faint">
        Band = prior predictive (50% / 90%), ● = observed. The check is whether
        the band <em>covers</em> the data: a prior that cannot produce what was
        seen will not be rescued by the likelihood, and one that covers
        everything imaginable has not constrained anything.
      </p>
    </>
  )
}

/** Prior ink — distinct from the posterior arms so the two checks never read as
 *  the same object. */
const PRIOR_INK = ink('mark-violet')

export function PriorTab({
  runId,
  chainIds,
  excludedChains,
  onToggleChain,
  onResetChains,
  onSetExcludedChains,
  deadChainIds,
  frozenChainIds,
  warmupPct,
  onWarmupPct,
  warmupDeclaredPct,
}: { runId: string } & ChainControls) {
  const chains = includedChains({ chainIds, excludedChains })
  const { data, isPending, isError } = usePriorPosterior(runId, warmupPct, chains)
  const run = useRun(runId)
  const priorStreams = run.data?.available_prior_streams ?? []
  const toDate = dayToDate(run.data?.calendar)
  const unsupported = (data?.rows ?? []).filter((r) => r.prior_unsupported)
  const rows = data?.rows ?? []
  // Two separate gaps, each with its own cause. A run inside its burn-in has no
  // post-warm-up draws. camdl stores the resolved priors (fit.meta.json's
  // resolved_priors) only when a run ends, so a running fit has none either.
  const noPosterior = rows.every((r) => r.post_mean == null)
  const noPriors = rows.every((r) => r.prior_label == null)
  const whyEmpty = [
    noPosterior && 'There are no post-warm-up draws yet.',
    noPriors &&
      (run.data?.status === 'done' || run.data?.status === 'failed'
        ? "This run's fit.meta.json records no resolved priors (camdl wrote it before it saved them)."
        : "camdl stores each parameter's resolved prior (resolved_priors in fit.meta.json) when the run ends, so none is recorded yet."),
  ].filter(Boolean).join(' ')

  return (
    <div className="max-w-4xl">
      <Card className="overflow-hidden">
        <WarmupControl
          value={warmupPct}
          declaredPct={warmupDeclaredPct}
          onChange={onWarmupPct}
          cutoff={data?.warmup_cutoff ?? null}
          nTail={data?.n_tail ?? null}
        />
        {chainIds.length > 1 && (
          <div className="border-t border-hairline px-3 py-2">
            <ChainSelect
              runId={runId}
              warmupPct={warmupPct}
              chainIds={chainIds}
              excluded={excludedChains}
              onToggle={onToggleChain}
              onReset={onResetChains}
              onSetExcluded={onSetExcludedChains}
              deadIds={deadChainIds}
              frozenIds={frozenChainIds}
            />
          </div>
        )}

        {priorStreams.length > 0 && (
          <PriorPredictivePanel
            runId={runId}
            streams={priorStreams}
            toDate={toDate}
          />
        )}

        {isPending && <ForestSkeleton rows={3} />}
        {isError && (
          <MutedNotice
            bordered={false}
            title="Couldn't load the prior comparison"
            detail="The backend returned an error for this run."
          />
        )}

        {data && noPosterior && noPriors && (
          <MutedNotice bordered={false} title="Nothing to compare yet" detail={whyEmpty} />
        )}

        {data && noPriors && !noPosterior && (
          <MutedNotice bordered={false} title="No priors recorded" detail={whyEmpty} />
        )}

        {data && !(noPosterior && noPriors) && unsupported.length > 0 && (
          <MutedNotice
            bordered={false}
            title={`${unsupported.length === 1 ? 'One prior is' : `${unsupported.length} priors are`} not modelled by this build`}
            detail={
              `${unsupported.map((r) => `${r.param} (${r.prior_unsupported})`).join(', ')} — ` +
              'read as a uniform on the declared bounds, because this viewer has no ' +
              'sampler for that family. A uniform on a box is almost always wider than ' +
              'the density the model declares inside it, so contraction is overstated ' +
              'and z is measured from the wrong centre on those rows. The bounds, the ' +
              'posterior columns and bound pressure are unaffected.'
            }
          />
        )}

        {data && !(noPosterior && noPriors) && (
          <>
            <div className="scroll-x-visible overflow-x-auto">
              <table className="w-full border-collapse font-mono text-[11px] tabular-nums">
                <thead>
                  <tr className="border-b border-line text-[9px] uppercase tracking-wider text-faint">
                    <th className="px-2 py-1.5 text-left font-medium">parameter</th>
                    <th className="px-2 py-1.5 text-left font-medium">prior</th>
                    <th className="px-2 py-1.5 text-right font-medium">bounds</th>
                    <th className="px-2 py-1.5 text-right font-medium">post median</th>
                    <th className="px-2 py-1.5 text-right font-medium">prior sd</th>
                    <th className="px-2 py-1.5 text-right font-medium">post sd</th>
                    <th className="px-2 py-1.5 text-right font-medium">contraction</th>
                    <th className="px-2 py-1.5 text-right font-medium">z</th>
                    <th className="px-2 py-1.5 text-left font-medium">reading</th>
                  </tr>
                </thead>
                <tbody>
                  {data.rows.map((r) => {
                    const read = reading(r)
                    return (
                      <tr key={r.param} className="border-t border-hairline">
                        <td className="px-2 py-1.5 text-left">
                          <span className="font-medium text-ink">
                            {r.symbol ? <Tex tex={r.symbol} /> : r.param}
                          </span>
                          {r.symbol && r.symbol !== r.param && (
                            <span className="ml-1.5 text-[10px] text-faint">
                              {r.param}
                            </span>
                          )}
                        </td>
                        <td
                          className={cn(
                            'px-2 py-1.5 text-left text-[10px]',
                            r.prior_unsupported ? 'text-warn' : 'text-muted',
                          )}
                        >
                          {r.prior_label ?? '—'}
                        </td>
                        <td className="whitespace-nowrap px-2 py-1.5 text-right text-[10px]">
                          <Bounds r={r} />
                        </td>
                        <td className="px-2 py-1.5 text-right text-body">
                          {r.post_median == null ? '—' : fmtValue(r.post_median)}
                        </td>
                        <td className="px-2 py-1.5 text-right text-muted">
                          {r.prior_sd == null ? '—' : fmtValue(r.prior_sd)}
                        </td>
                        <td className="px-2 py-1.5 text-right text-body">
                          {r.post_sd == null ? '—' : fmtValue(r.post_sd)}
                        </td>
                        <td
                          className={cn(
                            'px-2 py-1.5 text-right',
                            contractionClass(r.contraction),
                          )}
                        >
                          {r.contraction == null ? '—' : r.contraction.toFixed(2)}
                        </td>
                        <td className={cn('px-2 py-1.5 text-right', zClass(r.z))}>
                          {r.z == null ? '—' : r.z.toFixed(2)}
                        </td>
                        <td className={cn('px-2 py-1.5 text-left text-[10px]', read.tone)}>
                          {read.text}
                        </td>
                      </tr>
                    )
                  })}
                </tbody>
              </table>
            </div>
            <ul className="space-y-0.5 border-t border-hairline px-3 py-2 text-[10px] leading-snug text-faint">
              <li>
                <span className="text-body-dim">contraction</span> — 1 −
                (post sd / prior sd)². Near 1 the likelihood determines the
                parameter; near 0 the posterior is the prior restated, and the
                "estimate" is an assumption. Negative means the posterior came
                out wider than the prior, which is a modelling problem, not a
                result.
              </li>
              <li>
                <span className="text-body-dim">z</span> — how far the
                posterior mean sits from the prior mean, in prior standard
                deviations. Read it with contraction: large |z| with strong
                contraction is the data overruling the prior; large |z| with
                weak contraction is prior/data conflict with neither winning.
              </li>
              <li>
                <span className="text-body-dim">bounds</span> — the declared{' '}
                [lower, upper] box the parameter is constrained to, read against
                the posterior median beside it. A parameter flagged{' '}
                <span className="text-warn">against lower/upper bound</span>{' '}
                has that share of its draws within 1% of the highlighted limit:
                the constraint is doing the work, so its interval is not an
                estimate. Mass at the lower edge and mass at the upper edge call
                for opposite fixes, which is why the flag names the edge.
              </li>
            </ul>
          </>
        )}
      </Card>
    </div>
  )
}
