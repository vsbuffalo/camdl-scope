import type { If2ProgressResponse, MleResponse } from '@/api/client'
import { chainColor } from '@/lib/colors'
import { fmtValue } from '@/lib/format'
import { Tex } from '@/components/Tex'

/**
 * Where a running IF2 fit stands, before camdl has evaluated its chains: one
 * row per chain, ranked by its recent perturbed log-likelihood, and each
 * parameter's current value on the leading chain with its range across chains.
 *
 * The log-likelihood is the in-run value under IF2's parameter perturbations,
 * so it is biased low and noisy; it ranks chains and shows how far apart they
 * are, and is not comparable with a clean evaluation or another model's.
 * camdl's clean evaluation of each chain replaces this as the chains finish.
 */
export function If2CurrentEstimates({
  progress,
  mle,
}: {
  progress: If2ProgressResponse
  mle: MleResponse | undefined
}) {
  const chains = progress.chains
  if (chains.length === 0) return null
  const leader = chains[0]!
  const evaluated = mle?.n_restarts ?? 0
  const total = mle?.n_expected ?? chains.length
  const docs = new Map((mle?.params ?? []).map((p) => [p.name, p] as const))

  return (
    <div className="border-b border-hairline">
      <div className="flex flex-wrap items-baseline justify-between gap-x-3 gap-y-1 border-b border-hairline px-3 py-2.5">
        <span className="font-mono text-[11px] text-muted">
          Current estimates · in progress
        </span>
        <span className="font-mono text-[11px] text-faint">
          {evaluated}/{total} chains evaluated by camdl
        </span>
      </div>
      <p className="bg-accent-surface px-3 py-1.5 text-[11px] leading-snug text-muted">
        Each chain&apos;s log-likelihood is the mean of its perturbed in-run value
        (if2_perturbed_loglik) over its last {progress.window} iterations, with the
        spread across them. It is biased low and noisy, so it ranks the chains and
        shows how far apart they are; it is not comparable with a clean evaluation
        or with another model. camdl&apos;s clean evaluation of each chain replaces
        it as the chains finish.
      </p>

      <div className="overflow-x-auto">
        <table className="w-full font-mono text-[11px] tabular-nums">
          <thead>
            <tr className="border-b border-hairline text-faint">
              <th className="px-3 py-1.5 text-left font-medium">chain</th>
              <th className="px-2 py-1.5 text-right font-medium">iteration</th>
              <th className="px-2 py-1.5 text-right font-medium">log-lik (recent)</th>
              <th className="px-2 py-1.5 text-right font-medium">± sd</th>
              <th className="px-3 py-1.5 text-right font-medium">behind leader</th>
            </tr>
          </thead>
          <tbody>
            {chains.map((c) => (
              <tr key={c.chain} className="border-b border-hairline last:border-b-0">
                <td className="px-3 py-1 text-left">
                  <span className="inline-flex items-center gap-1.5">
                    <span
                      className="inline-block h-2 w-3 rounded-[1px]"
                      style={{ background: chainColor(c.chain) }}
                    />
                    c{c.chain}
                  </span>
                </td>
                <td className="px-2 py-1 text-right text-muted">
                  {c.iteration + 1}
                  {progress.n_iterations != null && `/${progress.n_iterations}`}
                </td>
                <td className="px-2 py-1 text-right text-ink">{fmtLoglik(c.recent_mean)}</td>
                <td className="px-2 py-1 text-right text-muted">{fmtLoglik(c.recent_sd)}</td>
                <td className="px-3 py-1 text-right text-muted">
                  {c.behind_leader == null ? '—' : c.behind_leader === 0 ? 'leader' : `−${fmtLoglik(c.behind_leader)}`}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <div className="border-t border-hairline px-3 py-1.5 text-[10px] font-medium uppercase tracking-wider text-faint">
        parameters · current value on the leading chain (c{leader.chain}) and range across chains
      </div>
      <div className="overflow-x-auto">
        <table className="w-full font-mono text-[11px] tabular-nums">
          <thead>
            <tr className="border-b border-hairline text-faint">
              <th className="px-3 py-1.5 text-left font-medium">parameter</th>
              <th className="px-2 py-1.5 text-right font-medium">leader</th>
              <th className="px-3 py-1.5 text-right font-medium">range across chains</th>
            </tr>
          </thead>
          <tbody>
            {progress.params.map((p) => {
              const vals = chains
                .map((c) => c.estimates[p])
                .filter((v): v is number => v != null && Number.isFinite(v))
              const symbol = docs.get(p)?.symbol
              return (
                <tr key={p} className="border-b border-hairline last:border-b-0">
                  <td className="whitespace-nowrap px-3 py-1 text-left">
                    {symbol && (
                      <span className="font-semibold text-ink">
                        <Tex tex={symbol} />{' '}
                      </span>
                    )}
                    <span className={symbol ? 'text-faint' : 'text-ink'}>{p}</span>
                  </td>
                  <td className="px-2 py-1 text-right text-ink">
                    {fmtValue(leader.estimates[p] ?? null)}
                  </td>
                  <td className="px-3 py-1 text-right text-muted">
                    {vals.length > 0
                      ? `${fmtValue(Math.min(...vals))} – ${fmtValue(Math.max(...vals))}`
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

function fmtLoglik(x: number | null | undefined): string {
  return x == null ? '—' : x.toFixed(1)
}
