import { useIf2Progress, useMle } from '@/api/queries'
import { If2CurrentEstimates } from '@/components/If2CurrentEstimates'
import { MleRunNotes } from '@/components/MleRunNotes'
import { startsFinished } from '@/lib/mle'
import { ForestSkeleton, MutedNotice } from '@/components/States'
import { Card } from '@/components/ui/card'
import { fmtValue } from '@/lib/format'
import { Tex } from '@/components/Tex'

/**
 * The MLE point-estimate view: the optimized θ̂ per parameter, doc-labelled like
 * the posterior forest but showing a *point* — no marginal, since an
 * optimization fit has no distribution. The "converged spread" column is the
 * range of that coordinate across the starts that converged: tight ⇒
 * well-determined, wide ⇒ sloppy/multimodal (a cheap identifiability read).
 * A bound-pinned estimate (θ̂ at an edge) is flagged.
 *
 * While the optimizer runs, the point shown is the best finished start's, and
 * the header says so: it is provisional until camdl writes the estimate.
 */
export function EstimateTab({
  runId,
  status,
}: {
  runId: string
  status?: string
}) {
  const { data, isPending, isError } = useMle(runId, status)
  // An IF2 run streams each chain's search, so until camdl has evaluated every
  // chain its current estimates are shown from the traces.
  const if2InProgress =
    data?.algorithm === 'if2' &&
    data.provisional &&
    (data.n_expected == null || data.n_restarts < data.n_expected)
  const progress = useIf2Progress(runId, if2InProgress, status)
  const showProgress = if2InProgress && (progress.data?.chains.length ?? 0) > 0

  return (
    <div className="max-w-4xl">
      <Card className="overflow-hidden">
        {isPending && <ForestSkeleton rows={4} />}

        {isError && (
          <MutedNotice
            bordered={false}
            title="Couldn't load the estimate"
            detail="The backend returned an error for this MLE fit."
          />
        )}

        {showProgress && <If2CurrentEstimates progress={progress.data!} mle={data} />}

        {data && data.provisional && data.n_restarts === 0 && data.loglik == null && !showProgress && (
          <>
            <MleRunNotes data={data} status={status} />
            <MutedNotice
              bordered={false}
              title="No estimate yet"
              detail="The best finished start's point appears here as soon as the first start finishes."
            />
          </>
        )}

        {data && !(data.provisional && data.n_restarts === 0 && data.loglik == null) && (
          <>
            <MleRunNotes data={data} status={status} />
            <div className="flex flex-wrap items-baseline justify-between gap-x-3 gap-y-1 border-b border-hairline px-3 py-2.5">
              <span className="font-mono text-[11px] text-muted">
                {data.provisional
                  ? data.provisional_from_running
                    ? 'Best point so far of a running search'
                    : `Best of ${data.n_restarts} finished ${data.n_restarts === 1 ? 'start' : 'starts'} so far`
                  : 'MLE point estimate'}{' '}
                ·{' '}
                <span className="text-ink-dim">
                  logL {fmtValue(data.loglik)}
                  {data.loglik_sd != null && (
                    <span
                      className="text-muted"
                      title="clean-eval Monte Carlo standard error"
                    >
                      {' '}
                      ± {fmtValue(data.loglik_sd)}
                    </span>
                  )}
                </span>
                {data.ess_min != null && (
                  <span
                    className="text-faint"
                    title="minimum effective sample size across time steps during clean evaluation"
                  >
                    {' '}
                    · ESS min {fmtValue(data.ess_min)}
                  </span>
                )}
                {data.eval_particles != null && (
                  <span className="text-faint">
                    {' '}
                    · {data.eval_particles.toLocaleString()} eval particles
                  </span>
                )}
              </span>
              <span className="font-mono text-[10px] uppercase tracking-wider text-faint">
                {data.algorithm} / {data.backend} ·{' '}
                <span
                  className={
                    data.n_converged - data.n_maxeval < data.n_restarts
                      ? 'text-warn'
                      : ''
                  }
                >
                  {data.provisional
                    ? startsFinished(data)
                    : `${data.n_converged - data.n_maxeval}/${data.n_restarts} starts converged`}
                </span>
              </span>
            </div>

            <div className="overflow-x-auto">
              <table className="w-full min-w-max border-collapse font-mono text-[11px] tabular-nums">
                <thead>
                  <tr className="border-b border-line text-[9px] uppercase tracking-wider text-faint">
                    <th className="px-3 py-1.5 text-left font-medium">
                      parameter
                    </th>
                    <th className="px-3 py-1.5 text-right font-medium">
                      {data.provisional ? 'best so far' : <>MLE θ&#x0302;</>}
                    </th>
                    <th className="px-3 py-1.5 text-right font-medium">
                      converged spread
                    </th>
                    <th className="px-3 py-1.5 text-right font-medium">bounds</th>
                  </tr>
                </thead>
                <tbody>
                  {data.params.map((p) => {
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
                          <span
                            className={
                              hasSymbol ? 'text-faint' : 'text-ink'
                            }
                            title={p.description ?? undefined}
                          >
                            {p.name}
                          </span>
                        </td>
                        <td
                          className={
                            data.provisional
                              ? 'px-3 py-1.5 text-right text-body'
                              : 'px-3 py-1.5 text-right font-semibold text-ink'
                          }
                        >
                          {fmtValue(p.value)}
                          {p.at_bound && (
                            <span
                              className="ml-1 text-warn"
                              title="at a parameter bound"
                            >
                              ⚠
                            </span>
                          )}
                        </td>
                        <td className="px-3 py-1.5 text-right text-muted">
                          {p.restart_lo != null && p.restart_hi != null
                            ? `[${fmtValue(p.restart_lo)}, ${fmtValue(p.restart_hi)}]`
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

            {data.n_converged < data.n_restarts && (
              <p className="border-t border-hairline px-3 py-2 font-mono text-[10px] text-warn">
                {data.n_restarts - data.n_converged} of {data.n_restarts}{' '}
                starts failed — see the Starts tab. A point
                estimate from an unreliable optimization should be read with
                care.
              </p>
            )}
          </>
        )}
      </Card>
    </div>
  )
}
