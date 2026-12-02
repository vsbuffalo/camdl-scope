/**
 * Time-indexed particle-filter ESS profile (`filter_ess.tsv` + summary block).
 *
 * Pinpoints *which* observation times starve the particle filter — the
 * temporal counterpart to PGAS's binned renewal profile and IF2's scalar
 * `ess_min`. Shows the pooled mean ESS line, the min-to-mean sweep envelope,
 * optional per-chain overlays colored by chain ID, and camdl's persisted
 * `starved_below` threshold rule (never an invented threshold).
 *
 * Stream modes:
 * - `per_stream`: upstream `filter_ess.tsv` carried a `stream` column with
 *   counterfactual single-stream ESS; selecting a stream switches directly to
 *   that stream's series.
 * - `schedule_only`: `filter_ess.tsv` is joint-only, and observed stream
 *   schedules (`observed/<stream>.tsv`) matched onto observation times;
 *   selecting a stream highlights the stops where that stream was observed
 *   while keeping the joint curve muted in the background and explicitly
 *   labeling the values as joint ESS.
 * - `none`: single-stream or no observed schedule sidecars available.
 */
import { useEffect, useMemo, useRef, useState } from 'react'
import * as Plot from '@observablehq/plot'
import type { FilterEssModel, FilterEssPointModel } from '@/api/client'
import { PlotDownloadButton } from '@/components/PlotDownloadButton'
import { dayToDate, fmtModelDate, type Calendar } from '@/lib/calendar'
import { chainColor } from '@/lib/colors'
import { fmtTick } from '@/lib/format'
import { ink, token } from '@/lib/theme'
import { cn } from '@/lib/utils'

const INK = token('ink')
const MUTED = token('muted')
const FAINT = token('faint')
const FRAME = token('line')
const ACCENT = token('accent')
const STARVED_RED = ink('mark-red')
const SURFACE = token('surface')
const MONO = 'var(--font-mono)'

const CHART_H = 190

function fmtEssNum(v: number | null | undefined): string {
  if (v == null || !Number.isFinite(v)) return '—'
  if (v >= 1000) return Math.round(v).toLocaleString()
  if (v >= 10) return v.toFixed(1)
  return v.toFixed(2).replace(/0+$/, '').replace(/\.$/, '')
}

function fmtPct(v: number, nParticles: number): string {
  const pct = (v / nParticles) * 100
  if (pct > 0 && pct < 1) return `${pct.toFixed(2)}%`
  return `${pct.toFixed(1)}%`
}

type PlotDatum = {
  obs: number
  time: number
  x: number | Date
  meanPlot: number
  minPlot: number
  essMean: number
  essMin: number
  nSweeps: number
  starved: boolean
  activeStreams: string[]
  inSelectedStream: boolean
}

type ChainDatum = {
  chain: number
  x: number | Date
  meanPlot: number
}

function TogglePill({
  active,
  onClick,
  children,
  title,
}: {
  active: boolean
  onClick: () => void
  children: React.ReactNode
  title?: string
}) {
  return (
    <button
      type="button"
      onClick={onClick}
      title={title}
      aria-pressed={active}
      className={cn(
        'rounded-sm border px-1.5 py-0.5 font-mono text-[10px] transition-colors',
        active
          ? 'border-accent-line bg-accent-surface text-ink'
          : 'border-hairline bg-transparent text-faint hover:border-line hover:text-body',
      )}
    >
      {children}
    </button>
  )
}

export function FilterEssProfile({
  profile,
  calendar,
}: {
  profile: FilterEssModel
  calendar?: Calendar | null
}) {
  const ref = useRef<HTMLDivElement>(null)
  const [width, setWidth] = useState(0)
  const [logScale, setLogScale] = useState(true)
  const [asPercent, setAsPercent] = useState(false)
  const [showChains, setShowChains] = useState(false)
  const [selectedStream, setSelectedStream] = useState<string>('all')

  const effectiveStream =
    selectedStream !== 'all' && profile.streams.includes(selectedStream)
      ? selectedStream
      : 'all'

  const nParticles =
    profile.n_particles != null && profile.n_particles > 0
      ? profile.n_particles
      : null
  const usePercent = asPercent && nParticles != null

  const toDate = useMemo(() => dayToDate(calendar), [calendar])

  // Choose the active pooled + per-chain series based on stream mode.
  const activeSeries = useMemo(() => {
    if (
      profile.stream_ess_mode === 'per_stream' &&
      effectiveStream !== 'all' &&
      profile.by_stream[effectiveStream]
    ) {
      return profile.by_stream[effectiveStream]
    }
    return {
      pooled: profile.pooled,
      per_chain: profile.per_chain,
    }
  }, [profile, effectiveStream])

  const chainEntries = useMemo(
    () =>
      Object.entries(activeSeries.per_chain)
        .map(([k, pts]) => [Number(k), pts] as const)
        .filter(([cid, pts]) => Number.isFinite(cid) && pts.length > 0)
        .sort((a, b) => a[0] - b[0]),
    [activeSeries.per_chain],
  )

  const hasPerChain = chainEntries.length > 1
  const hasCurve = activeSeries.pooled.length > 0
  const starvedBelow = profile.starved_below ?? null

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
  }, [hasCurve])

  useEffect(() => {
    const el = ref.current
    if (!el || width <= 0 || !hasCurve) return

    const scaleVal = (v: number) =>
      usePercent && nParticles ? (v / nParticles) * 100 : v
    const logFloor = usePercent && nParticles ? (0.5 / nParticles) * 100 : 0.5
    const safePlot = (v: number) => {
      const sv = scaleVal(v)
      return logScale ? Math.max(sv, logFloor) : Math.max(sv, 0)
    }
    const toX = (t: number): number | Date => (toDate ? toDate(t) : t)

    const isScheduleFilter =
      profile.stream_ess_mode === 'schedule_only' && effectiveStream !== 'all'

    const rows: PlotDatum[] = activeSeries.pooled.map((p) => ({
      obs: p.obs,
      time: p.time,
      x: toX(p.time),
      meanPlot: safePlot(p.ess_mean),
      minPlot: safePlot(p.ess_min),
      essMean: p.ess_mean,
      essMin: p.ess_min,
      nSweeps: p.n_sweeps,
      starved: starvedBelow != null && p.ess_mean < starvedBelow,
      activeStreams: p.active_streams,
      inSelectedStream:
        !isScheduleFilter || p.active_streams.includes(effectiveStream),
    }))

    const chainRows: ChainDatum[] = []
    if (showChains && hasPerChain) {
      for (const [cid, pts] of chainEntries) {
        for (const p of pts) {
          chainRows.push({
            chain: cid,
            x: toX(p.time),
            meanPlot: safePlot(p.ess_mean),
          })
        }
      }
    }

    const thresholdPlot =
      starvedBelow != null ? safePlot(starvedBelow) : null
    const maxVal = Math.max(
      ...rows.map((r) => r.meanPlot),
      ...chainRows.map((c) => c.meanPlot),
      thresholdPlot ?? 0,
      usePercent ? 100 : (nParticles ?? 0),
    )
    const yMin = logScale
      ? Math.min(
          logFloor,
          ...rows.map((r) => r.minPlot),
          thresholdPlot != null ? thresholdPlot * 0.5 : Infinity,
        )
      : 0
    const yMax = maxVal > yMin ? maxVal * (logScale ? 1.15 : 1.05) : yMin + 1

    const marks: Plot.Markish[] = []

    // Faint red starvation zone below camdl's persisted threshold.
    if (thresholdPlot != null && thresholdPlot > yMin) {
      marks.push(
        Plot.rectY([{ y1: yMin, y2: thresholdPlot }], {
          y1: 'y1',
          y2: 'y2',
          fill: STARVED_RED,
          fillOpacity: 0.07,
        }),
        Plot.ruleY([thresholdPlot], {
          stroke: STARVED_RED,
          strokeWidth: 0.9,
          strokeDasharray: '3,3',
          strokeOpacity: 0.75,
        }),
      )
    }

    // Reference rule at full particle count (N or 100%).
    if (nParticles != null) {
      const cap = usePercent ? 100 : nParticles
      marks.push(
        Plot.ruleY([cap], {
          stroke: FRAME,
          strokeWidth: 0.75,
          strokeDasharray: '2,2',
        }),
      )
    }

    // Min-to-mean envelope across retained sweeps.
    if (rows.length > 1) {
      marks.push(
        Plot.areaY(rows, {
          x: 'x',
          y1: 'minPlot',
          y2: 'meanPlot',
          fill: isScheduleFilter ? FAINT : ACCENT,
          fillOpacity: isScheduleFilter ? 0.08 : 0.14,
        }),
      )
    }

    // Optional per-chain mean ESS overlay.
    if (chainRows.length > 0) {
      marks.push(
        Plot.lineY(chainRows, {
          x: 'x',
          y: 'meanPlot',
          z: 'chain',
          stroke: (d: ChainDatum) => chainColor(d.chain),
          strokeWidth: 1,
          strokeOpacity: 0.48,
        }),
      )
    }

    // Main pooled mean ESS line (muted when highlighting a stream schedule).
    if (rows.length > 1) {
      marks.push(
        Plot.lineY(rows, {
          x: 'x',
          y: 'meanPlot',
          stroke: isScheduleFilter ? FAINT : INK,
          strokeWidth: isScheduleFilter ? 1 : 1.5,
          strokeOpacity: isScheduleFilter ? 0.65 : 0.95,
        }),
      )
    }

    // When filtering by stream schedule, highlight stops where that stream is observed.
    if (isScheduleFilter) {
      const activeRows = rows.filter((r) => r.inSelectedStream)
      if (activeRows.length > 0) {
        marks.push(
          Plot.dot(activeRows, {
            x: 'x',
            y: 'meanPlot',
            r: 3,
            fill: (d: PlotDatum) => (d.starved ? STARVED_RED : ACCENT),
            stroke: SURFACE,
            strokeWidth: 0.75,
          }),
        )
      }
    } else {
      // Highlight starved points (below camdl's persisted threshold), or dots if few obs.
      const starvedRows = rows.filter((r) => r.starved)
      if (starvedRows.length > 0) {
        marks.push(
          Plot.dot(starvedRows, {
            x: 'x',
            y: 'meanPlot',
            r: 3,
            fill: STARVED_RED,
            stroke: SURFACE,
            strokeWidth: 0.75,
          }),
        )
      } else if (rows.length <= 24) {
        marks.push(
          Plot.dot(rows, {
            x: 'x',
            y: 'meanPlot',
            r: 2.2,
            fill: INK,
          }),
        )
      }
    }

    // Interactive nearest-x tooltip.
    const tipRows = isScheduleFilter
      ? rows.filter((r) => r.inSelectedStream)
      : rows
    if (tipRows.length > 0) {
      marks.push(
        Plot.tip(
          tipRows,
          Plot.pointerX({
            x: 'x',
            y: 'meanPlot',
            fill: SURFACE,
            stroke: FRAME,
            fontSize: 10,
            title: (d: PlotDatum) => {
              const tLabel = toDate
                ? fmtModelDate(toDate, d.time)
                : `t = ${fmtTick(d.time)}`
              const pctPart =
                nParticles != null ? ` (${fmtPct(d.essMean, nParticles)})` : ''
              const lines = [
                `obs #${d.obs} · ${tLabel}`,
                `mean ESS: ${fmtEssNum(d.essMean)}${pctPart}`,
                `min ESS: ${fmtEssNum(d.essMin)} (${d.nSweeps.toLocaleString()} sweeps)`,
              ]
              if (d.activeStreams.length > 0) {
                lines.push(`streams: ${d.activeStreams.join(', ')}`)
              }
              return lines.join('\n')
            },
          }),
        ),
      )
    }

    marks.push(Plot.frame({ stroke: FRAME, strokeWidth: 0.5 }))

    const node = Plot.plot({
      width,
      height: CHART_H,
      marginTop: 10,
      marginBottom: 24,
      marginLeft: 44,
      marginRight: 12,
      style: {
        background: 'transparent',
        color: MUTED,
        fontSize: '9px',
        fontFamily: MONO,
        overflow: 'visible',
      },
      x: {
        type: toDate ? 'utc' : 'linear',
        label: null,
        ticks: 6,
        tickSize: 2,
        tickPadding: 4,
        tickFormat: toDate ? undefined : (d: number) => fmtTick(d),
      },
      y: {
        type: logScale ? 'log' : 'linear',
        domain: [yMin, yMax],
        label: usePercent ? '% of N' : 'ESS',
        labelAnchor: 'top',
        labelOffset: 28,
        ticks: 5,
        tickSize: 2,
        tickPadding: 4,
        grid: true,
        tickFormat: (d: number) =>
          usePercent ? `${fmtTick(d)}%` : fmtTick(d),
      },
      marks,
    })

    el.replaceChildren(node)
    return () => {
      node.remove()
    }
  }, [
    activeSeries,
    chainEntries,
    effectiveStream,
    hasCurve,
    hasPerChain,
    logScale,
    nParticles,
    profile.stream_ess_mode,
    showChains,
    starvedBelow,
    toDate,
    usePercent,
    width,
  ])

  const formatTime = (t: number) =>
    toDate ? fmtModelDate(toDate, t) : fmtTick(t)

  // Worst rows: when in per_stream mode on a named stream, derive top 5 lowest
  // from that stream's pooled curve; when in schedule_only mode on a named
  // stream, filter to stops where that stream is observed.
  const worstRows: FilterEssPointModel[] = useMemo(() => {
    if (profile.stream_ess_mode === 'per_stream' && effectiveStream !== 'all') {
      const pts = activeSeries.pooled
      const base =
        starvedBelow != null
          ? pts.filter((p) => p.ess_mean < starvedBelow)
          : pts
      return [...base]
        .sort((a, b) => a.ess_mean - b.ess_mean || a.obs - b.obs)
        .slice(0, 5)
    }
    if (
      profile.stream_ess_mode === 'schedule_only' &&
      effectiveStream !== 'all'
    ) {
      const pts = activeSeries.pooled.filter((p) =>
        p.active_streams.includes(effectiveStream),
      )
      const base =
        starvedBelow != null
          ? pts.filter((p) => p.ess_mean < starvedBelow)
          : pts
      return [...base]
        .sort((a, b) => a.ess_mean - b.ess_mean || a.obs - b.obs)
        .slice(0, 5)
    }
    return profile.worst
  }, [activeSeries.pooled, effectiveStream, profile.stream_ess_mode, profile.worst, starvedBelow])

  const lowQLabel =
    profile.low_quantile != null
      ? `${Math.round(profile.low_quantile * 100)}% q`
      : '10% q'

  const showStreamColumn =
    profile.stream_ess_mode === 'schedule_only' &&
    worstRows.some((r) => r.active_streams.length > 0)

  const starvedClass =
    profile.n_starved == null
      ? 'text-body'
      : profile.n_starved > 0
        ? 'font-medium text-danger'
        : 'text-good'

  return (
    <div className="border-t border-hairline pt-2.5">
      <div className="flex flex-wrap items-baseline justify-between gap-x-3 gap-y-1">
        <div className="font-mono text-[10px] uppercase tracking-wider text-faint">
          filter ESS over observation time
          {profile.chains_filtered && (
            <span className="ml-1.5 normal-case tracking-normal text-warn">
              (selected chains)
            </span>
          )}
        </div>

        <div className="flex flex-wrap items-center gap-1.5">
          {hasCurve && (
            <>
              <TogglePill
                active={logScale}
                onClick={() => setLogScale((v) => !v)}
                title="Toggle logarithmic y-axis (highlights severe starvation dips)"
              >
                {logScale ? 'log y' : 'linear y'}
              </TogglePill>
              {nParticles != null && (
                <TogglePill
                  active={usePercent}
                  onClick={() => setAsPercent((v) => !v)}
                  title="Show ESS as percentage of particle count N"
                >
                  {usePercent ? '% of N' : 'ESS'}
                </TogglePill>
              )}
              {hasPerChain && (
                <TogglePill
                  active={showChains}
                  onClick={() => setShowChains((v) => !v)}
                  title="Overlay per-chain mean ESS lines"
                >
                  chains ({chainEntries.length})
                </TogglePill>
              )}
            </>
          )}
        </div>
      </div>

      {/* Summary strip — camdl's persisted filter_ess block numbers */}
      <div className="mt-1.5 flex flex-wrap items-baseline gap-x-4 gap-y-1 font-mono text-[10px] tabular-nums">
        {profile.n_starved != null && (
          <span
            title={
              starvedBelow != null
                ? `camdl starvation bar: mean ESS < ${fmtEssNum(starvedBelow)}${profile.starved_fraction != null ? ` (${Math.round(profile.starved_fraction * 100)}% of N)` : ''}`
                : undefined
            }
          >
            <span className="text-faint">starved </span>
            <span className={starvedClass}>
              {profile.n_starved} / {profile.n_obs}
            </span>
            {starvedBelow != null && (
              <span className="text-faint">
                {' '}
                (&lt; {fmtEssNum(starvedBelow)})
              </span>
            )}
          </span>
        )}
        {profile.mean_min != null && (
          <span>
            <span className="text-faint">min </span>
            <span className="text-ink">{fmtEssNum(profile.mean_min)}</span>
          </span>
        )}
        {profile.mean_low != null && (
          <span>
            <span className="text-faint">{lowQLabel} </span>
            <span className="text-body">{fmtEssNum(profile.mean_low)}</span>
          </span>
        )}
        {profile.mean_median != null && (
          <span>
            <span className="text-faint">median </span>
            <span className="text-body">{fmtEssNum(profile.mean_median)}</span>
          </span>
        )}
        {nParticles != null && (
          <span>
            <span className="text-faint">N </span>
            <span className="text-muted">{nParticles.toLocaleString()}</span>
          </span>
        )}
        {profile.n_sweeps != null && profile.n_sweeps > 0 && (
          <span>
            <span className="text-faint">sweeps </span>
            <span className="text-muted">
              {profile.n_sweeps.toLocaleString()}
            </span>
          </span>
        )}
      </div>

      {/* Stream pills (shown when per-stream ESS or observed stream schedules exist) */}
      {profile.streams.length > 0 && hasCurve && (
        <div className="mt-2 flex flex-wrap items-center gap-1.5">
          <span className="font-mono text-[9px] uppercase tracking-wider text-faint">
            {profile.stream_ess_mode === 'per_stream'
              ? 'stream ESS'
              : 'stream schedule'}
          </span>
          <TogglePill
            active={effectiveStream === 'all'}
            onClick={() => setSelectedStream('all')}
          >
            all (joint)
          </TogglePill>
          {profile.streams.map((s) => (
            <TogglePill
              key={s}
              active={effectiveStream === s}
              onClick={() => setSelectedStream(s)}
            >
              {s}
            </TogglePill>
          ))}
        </div>
      )}

      {/* Time-indexed Observable Plot chart */}
      {hasCurve && (
        <div className="group/fig relative mt-2">
          <div
            ref={ref}
            className="w-full min-w-0"
            role="img"
            aria-label="Particle filter ESS over observation time"
          />
          <PlotDownloadButton targetRef={ref} name="filter-ess-profile" />
        </div>
      )}

      {/* Legend / reading note */}
      <p className="mt-1 font-mono text-[10px] leading-relaxed text-muted">
        Solid line is pooled mean ESS across retained sweeps; shaded band shows
        the sweep-to-sweep minimum ESS.
        {starvedBelow != null && (
          <>
            {' '}
            Dashed red line is camdl&apos;s starvation bar ({fmtEssNum(starvedBelow)}
            {profile.starved_fraction != null
              ? `, ${Math.round(profile.starved_fraction * 100)}% of N`
              : ''}
            ).
          </>
        )}
        {profile.stream_ess_mode === 'schedule_only' &&
          effectiveStream !== 'all' && (
            <>
              {' '}
              Highlighted dots mark stops where{' '}
              <span className="text-body">{effectiveStream}</span> is observed
              (ESS values are joint across all streams scored at that stop;
              upstream <span className="text-body">filter_ess.tsv</span> does
              not separate co-occurring streams).
            </>
          )}
      </p>

      {/* Per-chain color legend when chains overlay is active */}
      {showChains && hasPerChain && (
        <div className="mt-1.5 flex flex-wrap items-center gap-x-3 gap-y-1 font-mono text-[10px]">
          {chainEntries.map(([cid]) => (
            <span key={cid} className="inline-flex items-center gap-1 text-muted">
              <span
                className="inline-block h-1.5 w-3 rounded-[1px]"
                style={{ backgroundColor: chainColor(cid) }}
              />
              c{cid}
            </span>
          ))}
        </div>
      )}

      {/* Worst starved observations table */}
      {worstRows.length > 0 && (
        <div className="mt-2.5">
          <div className="mb-1 font-mono text-[9px] uppercase tracking-wider text-faint">
            {starvedBelow != null && (profile.n_starved ?? 0) > 0
              ? 'worst starved observations'
              : 'lowest ESS observations'}
          </div>
          <div className="overflow-x-auto">
            <table className="w-full border-collapse font-mono text-[10px] tabular-nums">
              <thead>
                <tr className="border-b border-line text-[9px] uppercase tracking-wider text-faint">
                  <th className="py-1 pr-3 text-left font-medium">obs</th>
                  <th className="py-1 pr-3 text-left font-medium">
                    {toDate ? 'date' : 'time'}
                  </th>
                  <th className="py-1 pr-3 text-right font-medium">mean ESS</th>
                  {nParticles != null && (
                    <th className="py-1 pr-3 text-right font-medium">% of N</th>
                  )}
                  <th className="py-1 pr-3 text-right font-medium">min ESS</th>
                  <th className="py-1 pr-3 text-right font-medium">sweeps</th>
                  {showStreamColumn && (
                    <th className="py-1 text-left font-medium">streams</th>
                  )}
                </tr>
              </thead>
              <tbody>
                {worstRows.map((row) => {
                  const isStarved =
                    starvedBelow != null && row.ess_mean < starvedBelow
                  return (
                    <tr
                      key={row.obs}
                      className="border-b border-hairline last:border-b-0"
                    >
                      <td className="py-1 pr-3 text-left text-faint">
                        #{row.obs}
                      </td>
                      <td className="py-1 pr-3 text-left text-body">
                        {formatTime(row.time)}
                      </td>
                      <td
                        className={cn(
                          'py-1 pr-3 text-right',
                          isStarved ? 'font-medium text-danger' : 'text-ink',
                        )}
                      >
                        {fmtEssNum(row.ess_mean)}
                      </td>
                      {nParticles != null && (
                        <td className="py-1 pr-3 text-right text-muted">
                          {fmtPct(row.ess_mean, nParticles)}
                        </td>
                      )}
                      <td className="py-1 pr-3 text-right text-muted">
                        {fmtEssNum(row.ess_min)}
                      </td>
                      <td className="py-1 pr-3 text-right text-faint">
                        {row.n_sweeps.toLocaleString()}
                      </td>
                      {showStreamColumn && (
                        <td className="py-1 text-left text-muted">
                          {row.active_streams.length > 0
                            ? row.active_streams.join(', ')
                            : '—'}
                        </td>
                      )}
                    </tr>
                  )
                })}
              </tbody>
            </table>
          </div>
          {effectiveStream === 'all' &&
            profile.n_starved != null &&
            profile.n_starved > worstRows.length && (
              <p className="mt-1 font-mono text-[10px] text-faint">
                +{profile.n_starved - worstRows.length} more starved observations
                in <span className="text-muted">filter_ess.tsv</span>
              </p>
            )}
        </div>
      )}
    </div>
  )
}
