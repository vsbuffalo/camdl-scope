import { useEffect, useRef, useState } from 'react'
import * as Plot from '@observablehq/plot'
import type { MleRestart } from '@/api/client'
import { useMle } from '@/api/queries'
import { ForestSkeleton, MutedNotice } from '@/components/States'
import { Card } from '@/components/ui/card'
import { ChainLoglikTable } from '@/components/ChainLoglikTable'
import { MleRunNotes } from '@/components/MleRunNotes'
import { StartsParallel } from '@/components/StartsParallel'
import { StartsProgress } from '@/components/StartsProgress'
import { isLive, startsFinished } from '@/lib/mle'
import { fmtValue } from '@/lib/format'
import { cn } from '@/lib/utils'
import { ink, token } from '@/lib/theme'

const FAILED = -1e99
const BEST = ink('mark-red') // red-600 — the best start
const DOT = token('body-dim') // neutral-600 — a converged start
const AXIS = token('muted')
const MONO = 'var(--font-mono)'

/**
 * Multi-start diagnostics — the MLE analogue of R̂/ESS. The optimizer runs
 * independent local searches from several starting points (camdl's `chains`,
 * placed by its `starts` rule) and reports the best. It is only as trustworthy
 * as its starts: many converging to the same log-likelihood is confidence the
 * mode is real; a wide scatter (or mostly failures) means the reported θ̂ may be
 * one lucky — or unlucky — local optimum. Shows the converged starts on a
 * log-likelihood axis (best in red) and the full table of starts.
 *
 * While the optimizer runs, the table fills in as starts finish (camdl writes
 * them in completion order; they are shown best first).
 */
export function StartsTab({
  runId,
  status,
}: {
  runId: string
  status?: string
}) {
  const { data, isPending, isError } = useMle(runId, status)
  const live = isLive(status)
  const converged = (data?.restarts ?? []).filter((r) => r.loglik > FAILED)
  const best = converged.length ? Math.max(...converged.map((r) => r.loglik)) : 0
  const hasEvalTelemetry = (data?.restarts ?? []).some(
    (r) => r.se != null || r.ess_min != null || r.ess_mean != null,
  )
  const hasSeWhiskers = converged.some((r) => r.se != null && r.se > 0)

  return (
    <div className="max-w-4xl">
      <Card className="overflow-hidden">
        {isPending && <ForestSkeleton rows={4} />}
        {isError && (
          <MutedNotice
            bordered={false}
            title="Couldn't load the starts"
            detail="The backend returned an error for this MLE fit."
          />
        )}

        {data && (
          <>
            <MleRunNotes data={data} status={status} />
            <div className="border-b border-hairline px-3 py-2.5 font-mono text-[11px] text-muted">
              {data.provisional
                ? startsFinished(data)
                : `${data.n_restarts} starts`}{' '}
              ·{' '}
              {/* A start that ran out of evaluations did not fail, but it did
                  not converge either: count it apart. */}
              <span
                className={
                  data.n_restarts === 0
                    ? 'text-faint'
                    : data.n_converged - data.n_maxeval < data.n_restarts
                      ? 'text-warn'
                      : 'text-good'
                }
              >
                {data.n_converged - data.n_maxeval} converged
              </span>
              {data.n_converged < data.n_restarts && (
                <span className="text-faint">
                  {' '}
                  · {data.n_restarts - data.n_converged} failed
                </span>
              )}
              {data.n_maxeval > 0 && (
                <span className="text-warn">
                  {' '}
                  · {data.n_maxeval} at max_evals
                </span>
              )}
              {converged.length > 1 && (
                <span className="text-faint">
                  {' '}
                  · best logL{' '}
                  <span className="text-ink-dim">{fmtValue(best)}</span>,
                  spread{' '}
                  {fmtValue(best - Math.min(...converged.map((r) => r.loglik)))}
                </span>
              )}
            </div>

            {data.searches.length > 0 && (
              <div className="border-b border-hairline px-3 py-3">
                <div className="mb-1 text-[10px] font-medium uppercase tracking-wider text-faint">
                  how each search climbs
                </div>
                <StartsProgress
                  searches={data.searches}
                  restarts={data.restarts}
                  live={live}
                />
                <p className="mt-1 font-mono text-[10px] text-faint">
                  each search&apos;s best log-likelihood so far against its
                  evaluations, as a gap to the best any search has found (log
                  scale). Still rising at its last evaluation ⇒ its budget cut it
                  off; flat ⇒ it converged in practice, whatever NLopt&apos;s
                  status says. Red leads; blue is still running; a hollow amber
                  end stopped at max_evals; an open diamond is where a search
                  that started non-finite first found a finite value.
                </p>
              </div>
            )}

            {converged.length > 0 ? (
              <div className="px-3 py-3">
                <StartStrip starts={converged} best={best} />
                <p className="mt-1 font-mono text-[10px] text-faint">
                  each dot is where a start ended (failed starts are left out);
                  the red one is{' '}
                  {data.provisional ? 'the best so far' : 'the reported θ̂'}.
                  {hasSeWhiskers && (
                    <>
                      {' '}
                      Whiskers show ±2 SE of the clean-PF evaluation —
                      overlapping whiskers are consistent with Monte Carlo noise
                      rather than separate modes.
                    </>
                  )}{' '}
                  Scattered ⇒ multiple local optima. Tightly clustered ⇒ the
                  starts reach the same height, not necessarily the same point:
                  the plot below shows whether their parameters agree.
                </p>
                {converged.length > 1 && (
                  <div className="mt-3">
                    <div className="mb-1 text-[10px] font-medium uppercase tracking-wider text-faint">
                      do the starts agree on the parameters?
                    </div>
                    <StartsParallel starts={converged} params={data.params} />
                    <p className="mt-1 font-mono text-[10px] text-faint">
                      one axis per parameter, from its lower bound (bottom) to
                      its upper bound (top); one line per start through its
                      optimum. Lines pinching to a point ⇒ the starts agree on
                      that parameter; spread ⇒ they don&apos;t. Red is the best
                      start; the further a start&apos;s log-likelihood falls
                      below it, the fainter its line.
                    </p>
                  </div>
                )}
              </div>
            ) : data.n_restarts === 0 && data.searches.length > 0 ? null : data.n_restarts === 0 ? (
              <MutedNotice
                bordered={false}
                title="No start has finished yet"
                detail="Each start's optimum is added here as it finishes."
              />
            ) : (
              <MutedNotice
                bordered={false}
                title="No start converged"
                detail="Every start hit the failure sentinel — the optimizer never found a feasible optimum. The reported estimate, if any, is not trustworthy."
              />
            )}

            <div className="overflow-x-auto border-t border-hairline">
              <table className="w-full min-w-max border-collapse font-mono text-[11px] tabular-nums">
                <thead>
                  <tr className="border-b border-line text-[9px] uppercase tracking-wider text-faint">
                    <th className="px-3 py-1.5 text-left font-medium">start</th>
                    <th className="px-3 py-1.5 text-right font-medium">logL</th>
                    {hasEvalTelemetry ? (
                      <>
                        <th
                          className="px-3 py-1.5 text-right font-medium"
                          title="clean-PF Monte Carlo standard error"
                        >
                          ± SE
                        </th>
                        <th
                          className="px-3 py-1.5 text-right font-medium"
                          title="minimum effective sample size across time steps"
                        >
                          ESS min
                        </th>
                        <th
                          className="px-3 py-1.5 text-right font-medium"
                          title="mean effective sample size across time steps"
                        >
                          ESS mean
                        </th>
                        <th
                          className="px-3 py-1.5 text-right font-medium normal-case"
                          title="count of −∞ log-likelihood increments during clean evaluation"
                        >
                          −∞
                        </th>
                      </>
                    ) : (
                      <>
                        <th className="px-3 py-1.5 text-left font-medium">status</th>
                        <th className="px-3 py-1.5 text-right font-medium">evals</th>
                      </>
                    )}
                    {data.params.map((p) => (
                      <th
                        key={p.name}
                        className="px-3 py-1.5 text-right font-medium normal-case"
                      >
                        {p.name}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {data.restarts.map((r, i) => {
                    const failed = r.loglik <= FAILED
                    // Rows arrive best first; starts that converged to the same
                    // optimum tie, and only one of them is the point shown.
                    const isBest = i === 0 && !failed
                    return (
                      <tr
                        key={r.chain}
                        className="border-b border-hairline last:border-b-0"
                      >
                        <td className="px-3 py-1.5 text-left text-muted">
                          c{r.chain}
                          {isBest && (
                            <span
                              className="ml-1 text-danger"
                              title={data.provisional ? 'best so far' : 'reported θ̂'}
                            >
                              ★
                            </span>
                          )}
                        </td>
                        <td
                          className={cn(
                            'px-3 py-1.5 text-right',
                            failed
                              ? 'text-faint'
                              : isBest
                                ? 'font-semibold text-ink'
                                : 'text-body',
                          )}
                        >
                          {failed ? 'failed' : fmtValue(r.loglik)}
                        </td>
                        {hasEvalTelemetry ? (
                          <>
                            <td className="px-3 py-1.5 text-right text-muted">
                              {fmtValue(r.se)}
                            </td>
                            <td
                              className="px-3 py-1.5 text-right text-muted"
                              title={
                                r.ess_min_step != null
                                  ? `at step ${r.ess_min_step}`
                                  : undefined
                              }
                            >
                              {fmtValue(r.ess_min)}
                            </td>
                            <td className="px-3 py-1.5 text-right text-muted">
                              {fmtValue(r.ess_mean)}
                            </td>
                            <td
                              className={cn(
                                'px-3 py-1.5 text-right',
                                r.n_neg_inf_incr != null && r.n_neg_inf_incr > 0
                                  ? 'text-warn'
                                  : 'text-faint',
                              )}
                            >
                              {r.n_neg_inf_incr != null
                                ? r.n_neg_inf_incr.toLocaleString()
                                : '—'}
                            </td>
                          </>
                        ) : (
                          <>
                            <td
                              className={cn(
                                'px-3 py-1.5 text-left',
                                failed || r.hit_maxeval ? 'text-warn' : 'text-muted',
                              )}
                              title={
                                r.hit_maxeval
                                  ? 'stopped because its evaluation budget ran out, not because it converged'
                                  : undefined
                              }
                            >
                              {r.status}
                              {r.hit_maxeval && ' ⚠'}
                            </td>
                            <td className="px-3 py-1.5 text-right text-faint">
                              {r.n_evals.toLocaleString()}
                            </td>
                          </>
                        )}
                        {data.params.map((p) => (
                          <td
                            key={p.name}
                            className="px-3 py-1.5 text-right text-body"
                          >
                            {fmtValue(r.values?.[p.name] ?? null)}
                          </td>
                        ))}
                      </tr>
                    )
                  })}
                  {data.searches
                    .filter((t) => !t.finished)
                    .map((t) => (
                      <tr
                        key={`run-${t.chain}`}
                        className="border-b border-hairline last:border-b-0"
                      >
                        <td className="px-3 py-1.5 text-left text-muted">c{t.chain}</td>
                        <td
                          className="px-3 py-1.5 text-right italic text-body-dim"
                          title="best so far: a running search's log-likelihood can only rise"
                        >
                          {t.best_loglik != null ? `≥ ${fmtValue(t.best_loglik)}` : '—'}
                        </td>
                        {hasEvalTelemetry ? (
                          <td
                            colSpan={4}
                            className={cn(
                              'px-3 py-1.5 text-left',
                              live ? 'text-accent' : 'text-warn',
                            )}
                          >
                            {live ? 'running' : 'stopped'}
                          </td>
                        ) : (
                          <>
                            <td
                              className={cn(
                                'px-3 py-1.5 text-left',
                                live ? 'text-accent' : 'text-warn',
                              )}
                            >
                              {live ? 'running' : 'stopped'}
                            </td>
                            <td className="px-3 py-1.5 text-right text-faint">
                              {t.evals.toLocaleString()}
                            </td>
                          </>
                        )}
                        {data.params.map((p) => (
                          <td key={p.name} className="px-3 py-1.5 text-right text-faint" />
                        ))}
                      </tr>
                    ))}
                </tbody>
              </table>
            </div>

            {/* camdl writes this comparison with the finished fit, so a
                provisional fit has none yet — not an older leaf's absence.
                An nl-* optimizer never writes one (camdl sets
                chain_loglik_agreement to None: a start ends at one point, so
                there is no per-start mean to compare); only IF2 does. */}
            {!data.provisional &&
              (data.algorithm === 'if2' ||
                data.chain_logliks != null ||
                data.chain_logliks_error != null) && (
              <div className="border-t border-hairline">
                <div className="px-3 py-2 text-[10px] font-medium uppercase tracking-wider text-faint">
                  per-start log-likelihood · camdl&apos;s comparison
                </div>
                <ChainLoglikTable
                  record={data.chain_logliks}
                  error={data.chain_logliks_error}
                />
              </div>
            )}
          </>
        )}
      </Card>
    </div>
  )
}

/** A one-row strip of converged starts' logliks — self-measuring so it draws on
 *  first paint (incl. headless capture). */
function StartStrip({
  starts,
  best,
}: {
  starts: MleRestart[]
  best: number
}) {
  const ref = useRef<HTMLDivElement>(null)
  const [width, setWidth] = useState(0)

  useEffect(() => {
    const el = ref.current
    if (!el) return
    setWidth(Math.round(el.getBoundingClientRect().width))
    const ro = new ResizeObserver((entries) => {
      const w = entries[0]?.contentRect.width ?? 0
      if (w > 0) setWidth(Math.round(w))
    })
    ro.observe(el)
    return () => ro.disconnect()
  }, [])

  useEffect(() => {
    const el = ref.current
    if (!el || width <= 0) return
    const pts = starts.map((r) => ({
      loglik: r.loglik,
      se: r.se != null && r.se > 0 ? r.se : 0,
      best: r.loglik === best,
    }))
    const whiskers = pts.filter((d) => d.se > 0)
    // Starts that all ended at one height would give a zero-width axis; widen
    // it by half a unit each side so the one value is a labelled tick.
    const lo = Math.min(...pts.map((d) => d.loglik - 2 * d.se))
    const hi = Math.max(...pts.map((d) => d.loglik + 2 * d.se))
    const pad = hi > lo ? (hi - lo) * 0.04 : 0.5
    const node = Plot.plot({
      width,
      height: 56,
      marginTop: 8,
      marginBottom: 30,
      marginLeft: 10,
      marginRight: 10,
      style: { background: 'transparent', color: AXIS, fontSize: '10px', fontFamily: MONO },
      x: {
        label: 'log-likelihood at optimum →',
        labelAnchor: 'center',
        ticks: 5,
        tickSize: 3,
        tickFormat: (d: number) => fmtValue(d),
        domain: [lo - pad, hi + pad],
      },
      y: { axis: null, domain: [-1, 1] },
      marks: [
        // The axis baseline, so the ticks hang from a line.
        Plot.ruleY([-1], { stroke: token('line'), strokeWidth: 0.75 }),
        // Horizontal ±2·SE whiskers behind the dots for clean-PF evaluations.
        ...[whiskers.filter((d) => !d.best), whiskers.filter((d) => d.best)]
          .filter((group) => group.length > 0)
          .map((group) => {
            const isBestGroup = group[0]!.best
            return Plot.link(group, {
              x1: (d: (typeof pts)[number]) => d.loglik - 2 * d.se,
              x2: (d: (typeof pts)[number]) => d.loglik + 2 * d.se,
              y1: () => 0,
              y2: () => 0,
              stroke: isBestGroup ? BEST : DOT,
              strokeWidth: isBestGroup ? 2 : 1.5,
              strokeOpacity: isBestGroup ? 0.65 : 0.45,
            })
          }),
        // The best start is its own mark, after the rest: a radius channel
        // would make Plot draw the larger dot first, under the others.
        ...[pts.filter((d) => !d.best), pts.filter((d) => d.best)].map((group, i) =>
          Plot.dot(group, {
            x: 'loglik',
            y: () => 0,
            r: i === 1 ? 5 : 3.5,
            fill: i === 1 ? BEST : DOT,
            fillOpacity: 0.85,
            stroke: token('surface'),
            strokeWidth: 0.75,
          }),
        ),
      ],
    })
    el.replaceChildren(node)
    return () => {
      node.remove()
    }
  }, [starts, best, width])

  return <div ref={ref} className="w-full min-w-0" role="img" aria-label="log-likelihood of each start" />
}
