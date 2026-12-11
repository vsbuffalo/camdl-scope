import { useEffect, useMemo, useRef, useState } from 'react'
import * as Plot from '@observablehq/plot'
import type { TraceSeries } from '@/api/client'
import { useTraces } from '@/api/queries'
import { ChainSelect } from '@/components/ChainSelect'
import { PlotDownloadButton } from '@/components/PlotDownloadButton'
import { includedChains, type ChainControls } from '@/lib/chains'
import { WarmupControl } from '@/components/WarmupControl'
import { ForestSkeleton, MutedNotice } from '@/components/States'
import { Card } from '@/components/ui/card'
import { fmtTick } from '@/lib/format'
import { toggleInSet, usePersistedSet } from '@/lib/use-persisted'
import { cn } from '@/lib/utils'
import { chainColor } from '@/lib/colors'
import { token } from '@/lib/theme'

const PANEL_HEIGHT = 80
const X_AXIS_PAD = 16 // extra bottom margin on the last panel for its shared axis
const FRAME = token('line') // neutral-200 — hairline panel border
const AXIS = token('muted') // neutral-500 — tick labels
const MONO = 'var(--font-mono)'

// Auxiliary objective traces (Stan's lp__ and friends) that ride at the end of
// the trace list. Estimated-param panels are always shown; these are toggleable.
const OBJECTIVE_NAMES = new Set([
  'log_posterior',
  'log_likelihood',
  'if2_perturbed_loglik',
  'loglik',
])

type TracePoint = { iter: number; value: number; chain: number }

/**
 * One parameter's per-chain trace, drawn as overlaid lines coloured by chain.
 * Overlapping lines = mixed chains; separated lines = poor mixing. The burn-in
 * is trimmed server-side, so the x-domain auto-fits the returned (post-cutoff)
 * iterations and the y-scale rescales to the stationary part. Self-measuring
 * (seeded synchronously so it draws under headless capture). The x-axis is
 * drawn only on the last panel so the stack shares one bottom scale.
 */
function TracePanel({
  series,
  chainDomain,
  showXAxis,
}: {
  series: TraceSeries[]
  chainDomain: number[]
  showXAxis: boolean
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

    const points: TracePoint[] = []
    for (const s of series) {
      const n = Math.min(s.iters.length, s.values.length)
      for (let i = 0; i < n; i++) {
        const v = s.values[i]!
        if (Number.isFinite(v)) points.push({ iter: s.iters[i]!, value: v, chain: s.chain })
      }
    }

    const node = Plot.plot({
      width,
      height: PANEL_HEIGHT,
      marginTop: 4,
      marginBottom: showXAxis ? 4 + X_AXIS_PAD : 4,
      marginLeft: 46,
      marginRight: 8,
      style: {
        background: 'transparent',
        color: AXIS,
        fontSize: '9px',
        fontFamily: MONO,
      },
      x: showXAxis
        ? { label: null, ticks: 6, tickSize: 2, tickPadding: 3 }
        : { axis: null },
      y: {
        label: null,
        ticks: 2,
        tickSize: 2,
        tickPadding: 3,
        tickFormat: (d: number) => fmtTick(d),
      },
      color: {
        type: 'categorical',
        domain: chainDomain,
        range: chainDomain.map(chainColor),
      },
      marks: [
        Plot.line(points, {
          x: 'iter',
          y: 'value',
          z: 'chain',
          stroke: 'chain',
          strokeWidth: 0.6,
          strokeOpacity: 0.8,
        }),
        Plot.frame({ stroke: FRAME, strokeWidth: 0.5 }),
      ],
    })

    el.replaceChildren(node)
    return () => {
      node.remove()
    }
  }, [series, chainDomain, showXAxis, width])

  return (
    <div
      ref={ref}
      className="w-full min-w-0 overflow-x-auto"
      role="img"
      aria-label="parameter trace"
    />
  )
}

/**
 * Compact chain → colour legend for decoding the overlaid traces. Colours by
 * chain **id** (`chainColor`), matching the plot's id-keyed scale, the pair
 * scatter, and the chain selector — so a chain reads the same colour
 * everywhere and doesn't shift when others are filtered out.
 */
function ChainLegend({ chains }: { chains: number[] }) {
  return (
    <div className="flex flex-wrap items-center gap-x-3 gap-y-1 font-mono text-[10px] text-faint">
      <span className="uppercase tracking-wider">chains</span>
      {chains.map((c) => (
        <span key={c} className="flex items-center gap-1">
          <span
            className="inline-block h-2 w-3 rounded-[1px]"
            style={{ background: chainColor(c) }}
          />
          {c}
        </span>
      ))}
    </div>
  )
}

export function TracesTab({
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
  if2 = false,
}: { runId: string; if2?: boolean } & ChainControls) {
  const chains = includedChains({ chainIds, excludedChains })
  const { data, isPending, isError, isPlaceholderData } = useTraces(
    runId,
    warmupPct,
    chains,
  )

  const chainDomain = useMemo(() => {
    const set = new Set<number>()
    for (const t of data?.traces ?? [])
      for (const s of t.series) set.add(s.chain)
    return [...set].sort((a, b) => a - b)
  }, [data])

  // Objective panels (log_posterior / log_likelihood) default ON; the user can
  // toggle each off. We track the HIDDEN set so the default — empty — shows all.
  const [hiddenObjectives, setHiddenObjectives] = usePersistedSet<string>(
    'traces:hidden-objectives',
  )
  const toggleObjective = (name: string) =>
    setHiddenObjectives(toggleInSet(hiddenObjectives, name))

  const objectiveTraces = useMemo(
    () => data?.traces.filter((t) => OBJECTIVE_NAMES.has(t.param)) ?? [],
    [data],
  )
  // Estimated-param panels are always shown; objective panels are filtered by
  // their checkbox state.
  const visibleTraces = useMemo(
    () =>
      data?.traces.filter(
        (t) => !OBJECTIVE_NAMES.has(t.param) || !hiddenObjectives.has(t.param),
      ) ?? [],
    [data, hiddenObjectives],
  )

  // The legend + stacked trace panels are the PNG capture target.
  const figRef = useRef<HTMLDivElement>(null)

  return (
    <Card
      className={cn(
        'overflow-hidden transition-opacity',
        isPlaceholderData && 'opacity-60',
      )}
    >
      {if2 && (
        <p className="border-b border-hairline bg-accent-surface px-3 py-1.5 text-[11px] leading-snug text-muted">
          IF2 traces are the path of a cooling search, not posterior draws.{' '}
          <span className="font-mono">if2_perturbed_loglik</span> is the in-run perturbed
          value; <span className="font-mono">loglik</span> (when shown, from{' '}
          <span className="font-mono">diagnostics.tsv</span>) is the periodic clean
          particle-filter evaluation.
        </p>
      )}
      <WarmupControl
        value={warmupPct}
        declaredPct={warmupDeclaredPct}
        onChange={onWarmupPct}
        cutoff={data?.warmup_cutoff ?? null}
        nTail={null}
        noBurnIn={if2}
      />

      {chainIds.length > 1 && (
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
          if2={if2}
        />
      )}

      {!if2 && data?.all_warmup && (
        <p className="border-b border-hairline bg-accent-surface px-3 py-1.5 text-[11px] leading-snug text-muted">
          <span className="font-medium text-ink">Still in burn-in.</span> Every row so far is
          before the declared burn-in of {data.warmup_cutoff}, so all of them are warm-up: they are
          shown to watch the sampler settle, and none will count toward the posterior.
        </p>
      )}

      {isPending && <ForestSkeleton rows={4} />}

      {isError && (
        <MutedNotice
          bordered={false}
          title="Couldn't load the traces"
          detail={
            if2
              ? 'The backend returned an error for this run. It may still be starting up.'
              : 'The backend returned an error for this run. It may still be warming up.'
          }
        />
      )}

      {data && data.traces.length === 0 && (
        <MutedNotice
          bordered={false}
          title="No traces yet"
          detail={
            if2
              ? "This run hasn't produced iteration traces yet. Check back once iterations begin."
              : "This run hasn't produced iteration traces. Check back once it has sampled."
          }
        />
      )}

      {data && data.traces.length > 0 && (
        <>
          {objectiveTraces.length > 0 && (
            <div className="flex flex-wrap items-center gap-x-4 gap-y-1 border-b border-hairline px-3 py-2">
              <span className="text-[10px] font-medium uppercase tracking-wider text-faint">
                objectives
              </span>
              {objectiveTraces.map((t) => (
                <label
                  key={t.param}
                  className="flex cursor-pointer select-none items-center gap-1.5 font-mono text-[11px] text-body"
                >
                  <input
                    type="checkbox"
                    checked={!hiddenObjectives.has(t.param)}
                    onChange={() => toggleObjective(t.param)}
                    className="h-3 w-3 accent-body"
                  />
                  <span>{t.param}</span>
                </label>
              ))}
            </div>
          )}

          <div className="group/fig relative">
            <div ref={figRef} className="bg-surface">
              <div className="flex items-center justify-between gap-3 border-b border-hairline py-2 pl-3 pr-16">
                <span className="text-[10px] font-medium uppercase tracking-wider text-faint">
                  iteration traces ·{' '}
                  {if2 ? 'cooling' : data.all_warmup ? 'warm-up only' : 'mixing'}
                </span>
                <ChainLegend chains={chainDomain} />
              </div>
              <div>
                {visibleTraces.map((t, i) => (
                  <div
                    key={t.param}
                    className="border-b border-hairline px-3 py-1.5 last:border-b-0"
                  >
                    <div className="font-mono text-[10px] text-muted">
                      {t.param}
                    </div>
                    <TracePanel
                      series={t.series}
                      chainDomain={chainDomain}
                      showXAxis={i === visibleTraces.length - 1}
                    />
                  </div>
                ))}
              </div>
            </div>
            <PlotDownloadButton targetRef={figRef} name="traces" />
          </div>
        </>
      )}
    </Card>
  )
}
