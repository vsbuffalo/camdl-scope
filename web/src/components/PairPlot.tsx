import { useEffect, useMemo, useRef, useState, type ReactNode } from 'react'
import * as Plot from '@observablehq/plot'
import type { DrawsResponse, PosteriorResponse } from '@/api/client'
import { PlotDownloadButton } from '@/components/PlotDownloadButton'
import { fmtTick } from '@/lib/format'
import { chainColor } from '@/lib/colors'
import { cn } from '@/lib/utils'
import { ink, token } from '@/lib/theme'
import { texToText } from '@/lib/tex'

// Cell sizing: square cells clamp between these so few params fill the width
// while many params shrink toward MIN and the grid scrolls.
const MIN_CELL = 72
const MAX_CELL = 200
const LABEL_W = 26 // px gutter for the left row labels (rotated vertical, so narrow)
const Y_AXIS_W = 42 // px strip down the left holding each row's value y-axis ticks
const X_AXIS_H = 24 // px strip along the bottom holding each column's value x-axis ticks

const FRAME = token('line') // neutral-200 — hairline cell border
const POST_BAR = token('body-dim') // neutral-600 — posterior marginal (primary, darker)
const PRIOR_FILL = token('line-strong') // neutral-300 — prior marginal (secondary, light)
const PRIOR_STROKE = token('faint') // neutral-400 — prior step outline
const MEDIAN = token('ink') // neutral-900
const SYMBOL = token('body-dim') // neutral-600 — in-cell symbol
// Divergence view: chain identity is dropped (one question at a time), so every
// clean draw is one dark grey and the divergent ones carry the only hue in the
// cell — nothing else in the corner plot competes with it.
const CLEAN_DOT = token('body-dim') // neutral-600
const DIVERGENT_DOT = ink('mark-orange') // orange-600

type Domain = [number, number] | undefined

type CellSpec =
  | {
      kind: 'scatter'
      x: number[]
      y: number[]
      chain: number[]
      /** Row-aligned with `x`/`y`: did this draw diverge? Empty when the
       *  sampler reports no divergences. */
      divergent: boolean[]
      /** Drop chain colour and split the cloud into clean vs divergent. */
      showDivergences: boolean
      xDomain: Domain
      yDomain: Domain
      xLog: boolean
      yLog: boolean
    }
  | {
      kind: 'diag'
      values: number[]
      /** Chain id per value, row-aligned with `values`. Empty when unavailable
       *  (the by-chain fill then falls back to a single-colour histogram). */
      chain: number[]
      priorDensity: { x: number[]; y: number[] } | null
      median: number | null
      symbol: string
      domain: Domain
      /** Subdivide each bar by the chains that contributed to it. */
      byChain: boolean
      /** Bin in log10 and draw the axis on a log scale. */
      log: boolean
    }

/** One stacked segment of a by-chain marginal bar. */
type ChainSegment = {
  x1: number
  x2: number
  y1: number
  y2: number
  chain: number
}

/**
 * Bin `values` and split each bar by chain, stacked.
 *
 * Bar heights stay in the same `proportion` units Plot's binX reducer produces
 * (count / total), so a by-chain bar is exactly as tall as the plain bar it
 * replaces and remains comparable to the prior curve drawn behind it. Within a
 * bar, each chain's segment is its share of that bin — which is the point: a
 * healthy set of chains contributes evenly to every bar, and a stuck chain
 * shows as one colour owning a region no other chain reaches.
 */
function chainSegments(
  values: number[],
  chain: number[],
  thresholds: number[],
): ChainSegment[] {
  const nb = thresholds.length - 1
  if (nb < 1 || values.length === 0) return []
  const lo = thresholds[0]!
  const hi = thresholds[nb]!
  // bin -> chain -> count, kept sparse; chain ids are camdl's, not indices.
  const bins = new Map<number, Map<number, number>>()
  let total = 0
  for (let i = 0; i < values.length; i++) {
    const v = values[i]!
    if (!Number.isFinite(v) || v < lo || v > hi) continue
    // Locate the bin from the edges themselves rather than a constant width —
    // log thresholds are geometrically spaced, and assuming uniform width
    // would pile almost every draw into the first bar.
    let b = 0
    while (b < nb - 1 && v >= thresholds[b + 1]!) b++
    const cid = chain[i] ?? 0
    let m = bins.get(b)
    if (!m) bins.set(b, (m = new Map()))
    m.set(cid, (m.get(cid) ?? 0) + 1)
    total++
  }
  if (total === 0) return []
  const out: ChainSegment[] = []
  for (const [b, m] of bins) {
    const x1 = thresholds[b]!
    const x2 = thresholds[b + 1]!
    let y = 0
    // Ascending chain order so the stack is in the same order in every bar —
    // otherwise a colour appears to move up and down across the histogram.
    for (const cid of [...m.keys()].sort((a, z) => a - z)) {
      const h = m.get(cid)! / total
      out.push({ x1, x2, y1: y, y2: y + h, chain: cid })
      y += h
    }
  }
  return out
}

function extent(xs: number[]): [number, number] {
  let lo = Infinity
  let hi = -Infinity
  for (const x of xs) {
    if (x < lo) lo = x
    if (x > hi) hi = x
  }
  return [lo, hi]
}

/** Evenly-spaced bin edges over a domain — shared by prior + posterior so the
 *  two histograms bin identically and their heights are directly comparable.
 *  On a log axis the edges are evenly spaced in log10, so bins are equal-width
 *  on screen; a linear-binned histogram under a log axis would put almost
 *  every draw in the first bar. */
function makeThresholds(
  [d0, d1]: [number, number],
  nbins: number,
  log = false,
): number[] {
  if (log && d0 > 0 && d1 > d0) {
    const l0 = Math.log10(d0)
    const step = (Math.log10(d1) - l0) / nbins
    return Array.from({ length: nbins + 1 }, (_, i) => 10 ** (l0 + step * i))
  }
  const step = (d1 - d0) / nbins
  return Array.from({ length: nbins + 1 }, (_, i) => d0 + step * i)
}

/** Round tick values (…1, 2, 5, 10…) inside a range — the ordinary linear
 *  choice, used below for the sub-decade case. */
function niceLinearTicks(d0: number, d1: number, count: number): number[] {
  const raw = (d1 - d0) / Math.max(1, count - 1)
  if (!(raw > 0)) return []
  const mag = 10 ** Math.floor(Math.log10(raw))
  const norm = raw / mag
  const step = (norm >= 5 ? 5 : norm >= 2 ? 2 : 1) * mag
  const out: number[] = []
  for (let v = Math.ceil(d0 / step) * step; v <= d1 + step * 1e-9; v += step) {
    out.push(Number(v.toPrecision(12))) // shed binary-accumulation crumbs
  }
  return out
}

/**
 * Tick values for a log axis, chosen to be READABLE at a 42px strip width.
 *
 * Two regimes, because one rule cannot serve both. Across many decades the
 * decade boundaries are the right ticks and their labels are short (`1e-8`).
 * Below one decade there is no decade boundary to land on — Plot's default
 * falls back to a crowd of unlabelled minor ticks — and spacing ticks evenly
 * in log space instead yields values like `0.000442` and `328`, whose labels
 * are too wide for the strip and get clipped. Inside a single decade a log
 * scale is nearly linear anyway, so ordinary round numbers are both accurate
 * and short. Sub-decade log axes are normal here, since the MODEL decides the
 * scale and a LogNormal parameter may still be tightly constrained.
 */
function logTicks([d0, d1]: [number, number], count: number): number[] {
  if (!(d0 > 0) || !(d1 > d0)) return []
  if (Math.log10(d1 / d0) < 1.5) return niceLinearTicks(d0, d1, count)
  const lo = Math.ceil(Math.log10(d0))
  const hi = Math.floor(Math.log10(d1))
  const decades: number[] = []
  for (let k = lo; k <= hi; k++) decades.push(10 ** k)
  if (decades.length <= count) return decades
  // Too many decades for the strip: keep every n-th so labels never collide.
  const stride = Math.ceil(decades.length / count)
  return decades.filter((_, i) => i % stride === 0)
}

/**
 * Convert an analytic prior density f(x) into the same `proportion` units the
 * posterior bars carry, so the two remain height-comparable.
 *
 * A bar's height is the probability mass in its bin, ≈ f(x)·Δx. With LINEAR
 * bins Δx is one constant. With LOG bins it is not: a bin at x spans
 * Δx = x·ln(10)·Δlog₁₀, so the same curve must be scaled by a factor that
 * grows with x. Using the constant width under a log axis would understate the
 * prior at the top of the range by orders of magnitude.
 */
function priorProportion(
  x: number,
  density: number,
  domain: [number, number],
  nbins: number,
  log: boolean,
): number {
  if (log && domain[0] > 0 && domain[1] > domain[0]) {
    const dlog = (Math.log10(domain[1]) - Math.log10(domain[0])) / nbins
    return density * x * Math.LN10 * dlog
  }
  return density * ((domain[1] - domain[0]) / nbins)
}

/** One corner-plot cell: a scatter (lower) or a marginal histogram (diagonal). */
function PairCell({
  spec,
  chainDomain,
  size,
}: {
  spec: CellSpec
  chainDomain: number[]
  size: number
}) {
  const ref = useRef<HTMLDivElement>(null)

  useEffect(() => {
    const el = ref.current
    if (!el || size <= 0) return

    const fontSize = Math.round(Math.max(9, Math.min(13, size / 14)))
    const base = {
      width: size,
      height: size,
      margin: 2,
      style: { background: 'transparent' as const },
      x: { axis: null },
      y: { axis: null },
    }

    let node: ReturnType<typeof Plot.plot>
    if (spec.kind === 'scatter') {
      // Divergence view: two indexed layers over the SAME thinned sample, so
      // the two clouds are drawn at one sampling rate and their relative
      // density is the sample's own. Divergences go on top — they are the
      // minority mark in a healthy fit and must not be buried by the bulk.
      const divergenceMarks = () => {
        const clean: number[] = []
        const diverged: number[] = []
        for (let i = 0; i < spec.x.length; i++) {
          ;(spec.divergent[i] ? diverged : clean).push(i)
        }
        // IDENTICAL radius and opacity for both layers. Any asymmetry would
        // make one cloud look denser than it is and break the only comparison
        // this view supports; at a high divergence rate a heavier orange
        // buries the clean cloud entirely, and hue alone is enough to separate
        // them when divergences are rare.
        const layer = (idx: number[], fill: string) =>
          Plot.dot(idx, {
            x: (d: number) => spec.x[d],
            y: (d: number) => spec.y[d],
            fill,
            r: 1.1,
            fillOpacity: 0.32,
            stroke: null,
          })
        return [layer(clean, CLEAN_DOT), layer(diverged, DIVERGENT_DOT)]
      }
      node = Plot.plot({
        ...base,
        x: { axis: null, domain: spec.xDomain, ...(spec.xLog && { type: 'log' }) },
        y: { axis: null, domain: spec.yDomain, ...(spec.yLog && { type: 'log' }) },
        color: {
          type: 'categorical',
          domain: chainDomain,
          range: chainDomain.map(chainColor),
        },
        marks: [
          ...(spec.showDivergences
            ? divergenceMarks()
            : [
                Plot.dot(spec.chain, {
                  x: (_d: number, i: number) => spec.x[i],
                  y: (_d: number, i: number) => spec.y[i],
                  fill: (d: number) => d,
                  r: 1.1,
                  fillOpacity: 0.25,
                  stroke: null,
                }),
              ]),
          Plot.frame({ stroke: FRAME, strokeWidth: 0.5 }),
        ],
      })
    } else {
      const domain = spec.domain
      // More room with bigger cells → a few more bins; clamp so it stays crisp.
      const nbins = Math.max(14, Math.min(28, Math.round(size / 9)))
      const marks: Plot.Markish[] = []

      if (domain) {
        const thresholds = makeThresholds(domain, nbins, spec.log)
        // Prior first (behind): the smooth ANALYTIC density, scaled into the
        // posterior's `proportion` units so heights are directly comparable. A
        // binned histogram of prior samples clipped to this window reads as
        // noise; the analytic curve is exact and smooth.
        const pc = spec.priorDensity
        if (pc && pc.x.length > 1) {
          const pts = pc.x
            .map((x, i) => ({
              x,
              y: priorProportion(x, pc.y[i] ?? 0, domain, nbins, spec.log),
            }))
            // A log axis cannot place a non-positive x; the prior curve is
            // sampled over the posterior's window and may reach below it.
            .filter((d) => !spec.log || d.x > 0)
          marks.push(
            Plot.areaY(pts, { x: 'x', y: 'y', fill: PRIOR_FILL, fillOpacity: 0.55 }),
            Plot.line(pts, {
              x: 'x',
              y: 'y',
              stroke: PRIOR_STROKE,
              strokeWidth: 0.75,
              strokeOpacity: 0.85,
            }),
          )
        }
        // Posterior on top. Same bins + `proportion` units either way ⇒ equal
        // bin width ⇒ proportion ∝ density, height-comparable to the prior.
        const segments =
          spec.byChain && spec.chain.length === spec.values.length
            ? chainSegments(spec.values, spec.chain, thresholds)
            : []
        if (segments.length > 0) {
          // Each bar split by the chains that built it — a stuck chain owns a
          // region alone instead of hiding inside a pooled bar.
          marks.push(
            Plot.rect(segments, {
              x1: 'x1',
              x2: 'x2',
              y1: 'y1',
              y2: 'y2',
              fill: (d: ChainSegment) => d.chain,
              fillOpacity: 0.9,
              insetLeft: 0.5,
              insetRight: 0.5,
            }),
          )
        } else {
          marks.push(
            Plot.rectY(
              spec.values,
              Plot.binX<Plot.RectYOptions>(
                { y: 'proportion' },
                {
                  x: (d: number) => d,
                  thresholds,
                  fill: POST_BAR,
                  fillOpacity: 0.82,
                  insetLeft: 0.5,
                  insetRight: 0.5,
                },
              ),
            ),
          )
        }
      }

      if (spec.median != null) {
        marks.push(Plot.ruleX([spec.median], { stroke: MEDIAN, strokeWidth: 1 }))
      }
      marks.push(
        Plot.text([spec.symbol], {
          frameAnchor: 'top-left',
          dx: 3,
          dy: 2,
          fill: SYMBOL,
          fontSize,
          fontWeight: 600,
        }),
        Plot.frame({ stroke: FRAME, strokeWidth: 0.5 }),
      )
      node = Plot.plot({
        ...base,
        x: { axis: null, domain, ...(spec.log && { type: 'log' }) },
        y: { axis: null },
        // Same chain→colour mapping the scatters use, so a colour means the
        // same chain everywhere in the corner plot.
        color: {
          type: 'categorical',
          domain: chainDomain,
          range: chainDomain.map(chainColor),
        },
        marks,
      })
    }

    el.replaceChildren(node)
    return () => {
      node.remove()
    }
  }, [spec, chainDomain, size])

  return <div style={{ width: size, height: size }} ref={ref} />
}

/**
 * A dedicated outer-edge axis strip: a single Observable Plot containing ONLY
 * an axis (no data marks), self-drawn into a ref like the cells. Living in its
 * own grid track keeps the data cells full-bleed and pixel-aligned — the strip
 * borrows the cells' `margin:2` on the shared axis so its ticks sit directly
 * under (x) or beside (y) the column/row's data.
 */
function AxisStrip({
  kind,
  domain,
  w,
  h,
  log = false,
}: {
  kind: 'x' | 'y'
  domain: [number, number] | undefined
  w: number
  h: number
  /** Match the cells' scale — a linear strip under log cells mislabels
   *  every tick. */
  log?: boolean
}) {
  const ref = useRef<HTMLDivElement>(null)

  useEffect(() => {
    const el = ref.current
    if (!el || w <= 0 || h <= 0 || !domain) return

    const style = {
      background: 'transparent' as const,
      color: token('muted'),
      fontSize: '9px',
      fontFamily: 'var(--font-mono)',
    }

    const node =
      kind === 'x'
        ? Plot.plot({
            width: w,
            height: h,
            marginLeft: 2,
            marginRight: 2,
            marginTop: 0,
            marginBottom: h - 4,
            style,
            x: {
              domain,
              ticks: 3,
              tickFormat: (d: number) => fmtTick(d),
              tickSize: 2,
              tickPadding: 3,
              label: null,
              ...(log && { type: 'log', ticks: logTicks(domain, 3) }),
            },
            y: { axis: null },
            marks: [],
          })
        : Plot.plot({
            width: w,
            height: h,
            marginTop: 2,
            marginBottom: 2,
            marginRight: 0,
            marginLeft: w - 4,
            style,
            y: {
              domain,
              ticks: 4,
              tickFormat: (d: number) => fmtTick(d),
              tickSize: 2,
              tickPadding: 3,
              label: null,
              ...(log && { type: 'log', ticks: logTicks(domain, 4) }),
            },
            x: { axis: null },
            marks: [],
          })

    el.replaceChildren(node)
    return () => {
      node.remove()
    }
  }, [kind, domain, w, h, log])

  return <div style={{ width: w, height: h }} ref={ref} />
}

/** x-limit mode: `posterior` fits each axis to the draws; `prior` widens it to
 *  the prior's breadth so the posterior reads as a spike inside the prior. */
export type PriorXlimMode = 'posterior' | 'prior'

/** Built-in blurbs for the objective aux columns — they carry no model `#'`
 *  docs, and what they mean (especially on a PGAS fit) is exactly the thing
 *  worth being reminded of. Model params use their own docs instead. */
const OBJECTIVE_DOCS: Record<string, string> = {
  log_posterior:
    'The sampler’s objective: log prior + log-likelihood. On a chain-binomial (PGAS) fit this is the COMPLETE-DATA log posterior — dominated by the latent-path mass, not the data fit; pair parameters against obs_ll for the data-fit signal.',
  log_likelihood: 'The model log-likelihood p(y | θ) (marginal — MH/ODE fits).',
  obs_ll:
    'Data-fit term of the complete-data likelihood: log p(y | path, θ). On a PGAS fit, this — not log_posterior — is the target that shows which parameter values fit the data.',
  transition_ll:
    'Latent-path term of the complete-data likelihood: log p(path | θ). Together with obs_ll it composes log_complete_data_ll.',
  log_complete_data_ll:
    'The complete-data log-likelihood log p(y, path | θ) — path-dominated; see obs_ll for the data-fit part.',
  if2_perturbed_loglik:
    'In-run particle-filter log-likelihood under IF2 parameter perturbations — biased low and noisy; compare against clean loglik to assess cooling.',
  loglik: 'Clean (unperturbed) particle-filter log-likelihood.',
}

interface PairPlotProps {
  draws: DrawsResponse
  posterior?: PosteriorResponse
  /** Ordered, already-filtered visible params (the selection, in estimated order). */
  params: string[]
  priorXlimMode?: PriorXlimMode
  /** Split each diagonal bar by the chains that contributed to it. */
  marginalsByChain?: boolean
  /** Colour the scatter by divergence instead of by chain. */
  showDivergences?: boolean
  /** Params to draw on a log axis — the effective set, after any override. */
  logParams?: string[]
  /** An IF2 run: diagonal histogram shows the cooling search trace, not a posterior. */
  if2?: boolean
}

/**
 * Corner plot over the SELECTED parameters: lower-triangle bivariate scatter
 * (colored by chain, doubling as a mixing check), diagonal marginals with a
 * prior overlay, upper triangle left blank by convention. Correlations are NOT
 * computed here — the stats stay in Python; this view shows the joint geometry
 * (ridges, identifiability, chain separation) the marginals alone can't. Cells
 * are sized to fill the container width and scroll only when they can't fit.
 */
export function PairPlot({
  draws,
  posterior,
  params,
  priorXlimMode = 'posterior',
  marginalsByChain = false,
  showDivergences = false,
  logParams,
  if2 = false,
}: PairPlotProps) {
  const n = params.length
  const logSet = useMemo(() => new Set(logParams ?? []), [logParams])
  const divergent = draws.divergent ?? []
  // Only claim the divergence view when the flags actually line up with the
  // draws; a stale/short array would silently mis-colour rows.
  const divergenceView =
    showDivergences && divergent.length === draws.chain.length

  const containerRef = useRef<HTMLDivElement>(null)
  // The full-width figure (legend + grid) is the PNG capture target — ref this,
  // not the scroll container, so a wide grid isn't clipped to the viewport.
  const figRef = useRef<HTMLDivElement>(null)
  const [containerWidth, setContainerWidth] = useState(0)

  // Measure the scroll container's visible width once on mount (seeded
  // synchronously so cells draw on first paint, incl. headless capture) and on
  // resize. One observer here drives every cell's size — cells don't self-measure.
  useEffect(() => {
    const el = containerRef.current
    if (!el) return
    const measure = () => {
      const w = Math.round(el.getBoundingClientRect().width)
      if (w > 0) setContainerWidth(w)
    }
    measure()
    const ro = new ResizeObserver(measure)
    ro.observe(el)
    return () => ro.disconnect()
  }, [])

  const cell = useMemo(() => {
    if (n < 1 || containerWidth <= 0) return MIN_CELL
    const avail = containerWidth - LABEL_W - Y_AXIS_W
    return Math.max(MIN_CELL, Math.min(MAX_CELL, Math.floor(avail / n)))
  }, [containerWidth, n])

  const chainDomain = useMemo(
    () => [...new Set(draws.chain)].sort((a, b) => a - b),
    [draws.chain],
  )

  const meta = useMemo(() => {
    const byName = new Map(
      (posterior?.params ?? []).map((p) => [p.name, p] as const),
    )
    // Where the sampler writes a complete-data split, log_posterior is the joint
    // (θ, path) density, not a likelihood; its row label says so, not only its
    // tooltip (camdl-scope#8).
    const completeData = (draws.objectives ?? []).includes('obs_ll')
    // The matrix draws labels as SVG text and tooltips, where KaTeX cannot go,
    // so a TeX symbol is shown as plain text (β for \beta).
    const symbolOf = (name: string) => {
      const tex = byName.get(name)?.symbol
      if (tex) return texToText(tex)
      return name === 'log_posterior' && completeData ? 'complete-data lp' : name
    }
    return params.map((name) => ({
      name,
      symbol: symbolOf(name),
      // An IF2 run's points are a cooling search: no posterior median to mark.
      median: if2 ? null : (byName.get(name)?.q50 ?? null),
      description: byName.get(name)?.description ?? OBJECTIVE_DOCS[name] ?? null,
      reference: byName.get(name)?.reference ?? null,
    }))
  }, [params, posterior, draws.objectives, if2])

  // Doc lookup: clicking a row label opens this variable's description strip
  // above the grid (click again, click another, or ✕ to change/close).
  const [infoParam, setInfoParam] = useState<string | null>(null)
  const info = infoParam ? meta.find((m) => m.name === infoParam) : undefined

  const anyPrior = useMemo(
    () => params.some((p) => (draws.prior_density?.[p]?.x.length ?? 0) > 1),
    [params, draws.prior_density],
  )

  // One domain per dimension, reused for that param's column-x, row-y, axis
  // strips, and diagonal — so every cell touching a param shares an axis. In
  // `prior` mode the domain widens to the prior curve's extent (its breadth),
  // so the posterior collapses to a spike inside the broad prior.
  const domainOf = useMemo(() => {
    const m = new Map<string, Domain>()
    for (const p of params) {
      const post = draws.draws[p] ?? []
      const [lo, hi] = extent(post)
      if (!Number.isFinite(lo) || !Number.isFinite(hi) || lo === hi) {
        m.set(p, undefined)
        continue
      }
      let d0 = lo
      let d1 = hi
      const pc = draws.prior_density?.[p]
      if (priorXlimMode === 'prior' && pc && pc.x.length > 1) {
        d0 = Math.min(d0, pc.x[0]!)
        d1 = Math.max(d1, pc.x[pc.x.length - 1]!)
      }
      if (logSet.has(p)) {
        // Widening to the prior can drag the lower edge to 0 or below (a
        // LogUniform's curve is sampled over the posterior's window), which a
        // log scale cannot place. Fall back to the positive extent, and pad
        // multiplicatively — an additive pad is meaningless across decades.
        if (d0 <= 0) d0 = lo > 0 ? lo : Math.min(...post.filter((v) => v > 0))
        if (!(d0 > 0) || !(d1 > d0)) {
          m.set(p, undefined)
          continue
        }
        m.set(p, [d0 * 0.9, d1 * 1.1])
        continue
      }
      const pad = (d1 - d0) * 0.04 || Math.abs(d0) * 0.04 || 1
      m.set(p, [d0 - pad, d1 + pad])
    }
    return m
  }, [params, draws, priorXlimMode, logSet])

  const labelFs = Math.round(Math.max(11, Math.min(15, cell / 13)))

  return (
    // ALWAYS mount this outer measuring block — even when n<2 — so the ref is
    // attached and the width is measured before the grid renders. (With cached
    // data the grid mounts only after the selection populates; an early return
    // here would let the measure effect run with no element and never re-fire,
    // stranding the grid at MIN_CELL on tab re-entry.) Measure the OUTER block,
    // not the inner overflow-x-auto box (which shrink-wraps to the grid).
    <div ref={containerRef} className="group/fig relative">
      {n < 2 ? (
        <p className="text-sm text-muted">
          The pair plot needs at least two selected parameters — open{' '}
          <span className="font-mono">⚙ params</span> to choose more.
        </p>
      ) : (
        <>
        {info && (
          <div className="mb-2 flex items-baseline gap-2 border border-line bg-sunken px-3 py-2">
            <span className="shrink-0 font-mono text-[12px] font-semibold text-ink">
              {info.symbol}
            </span>
            {info.symbol !== info.name && (
              <span className="shrink-0 font-mono text-[10px] text-faint">
                {info.name}
              </span>
            )}
            <span className="min-w-0 text-[12px] leading-snug text-body-dim">
              {info.description ?? (
                <span className="italic text-faint">
                  no description — add a{' '}
                  <span className="font-mono not-italic">{"#'"}</span> doc
                  comment above this parameter in the model
                </span>
              )}
              {info.reference && (
                <span className="ml-1.5 text-[11px] italic text-faint">
                  {info.reference}
                </span>
              )}
            </span>
            <button
              type="button"
              onClick={() => setInfoParam(null)}
              aria-label="close description"
              className="ml-auto shrink-0 font-mono text-[11px] text-faint transition-colors hover:text-body"
            >
              ✕
            </button>
          </div>
        )}
        <div className="relative">
          <div className="overflow-x-auto">
          <div ref={figRef} className="w-max bg-surface">
          {(anyPrior || divergenceView) && (
            <Legend prior={anyPrior} divergences={divergenceView} if2={if2} />
          )}
          <div
            className="grid gap-px"
            style={{
              width: 'max-content',
              gridTemplateColumns: `${LABEL_W}px ${Y_AXIS_W}px repeat(${n}, ${cell}px)`,
              gridTemplateRows: `repeat(${n}, ${cell}px) ${X_AXIS_H}px auto`,
            }}
          >
          {params.map((rowName, r) => (
            // One matrix row: left symbol gutter, value y-axis strip, then N cells.
            <Row key={rowName}>
              <button
                type="button"
                onClick={() =>
                  setInfoParam((cur) => (cur === rowName ? null : rowName))
                }
                aria-pressed={infoParam === rowName}
                className={cn(
                  'flex cursor-pointer items-center justify-center font-medium transition-colors',
                  infoParam === rowName
                    ? 'bg-raised text-ink'
                    : 'text-muted hover:text-ink',
                )}
                title={`${meta[r]!.symbol} — click for description`}
              >
                {/* rotate(-90deg) reads bottom-to-top (upright glyphs) — the
                    conventional y-axis direction; `sideways-lr` isn't in Chrome. */}
                <span
                  className="whitespace-nowrap"
                  style={{ fontSize: labelFs, transform: 'rotate(-90deg)' }}
                >
                  {meta[r]!.symbol}
                </span>
              </button>
              {/* y-axis value ticks for this row's data. Row 0 is a marginal
                  density (no meaningful value y-axis) → blank. */}
              {r === 0 ? (
                <div />
              ) : (
                <AxisStrip
                  kind="y"
                  domain={domainOf.get(params[r]!)}
                  w={Y_AXIS_W}
                  h={cell}
                  log={logSet.has(params[r]!)}
                />
              )}
              {params.map((colName, c) => {
                if (c > r) {
                  // Upper triangle — blank by convention.
                  return <div key={colName} />
                }
                if (c === r) {
                  return (
                    <PairCell
                      key={colName}
                      size={cell}
                      chainDomain={chainDomain}
                      spec={{
                        kind: 'diag',
                        values: draws.draws[rowName] ?? [],
                        chain: draws.chain,
                        priorDensity: draws.prior_density?.[rowName] ?? null,
                        median: meta[r]!.median,
                        symbol: meta[r]!.symbol,
                        domain: domainOf.get(rowName),
                        byChain: marginalsByChain,
                        log: logSet.has(rowName),
                      }}
                    />
                  )
                }
                return (
                  <PairCell
                    key={colName}
                    size={cell}
                    chainDomain={chainDomain}
                    spec={{
                      kind: 'scatter',
                      x: draws.draws[colName] ?? [],
                      y: draws.draws[rowName] ?? [],
                      chain: draws.chain,
                      divergent,
                      showDivergences: divergenceView,
                      xDomain: domainOf.get(colName),
                      yDomain: domainOf.get(rowName),
                      xLog: logSet.has(colName),
                      yLog: logSet.has(rowName),
                    }}
                  />
                )
              })}
            </Row>
          ))}

          {/* Value x-axis strip: empty label + y-axis corners, then ticks
              under each column (aligned to that column's data x-domain). */}
          <div />
          <div />
          {params.map((colName, c) => (
            <AxisStrip
              key={colName}
              kind="x"
              domain={domainOf.get(params[c]!)}
              w={cell}
              h={X_AXIS_H}
              log={logSet.has(params[c]!)}
            />
          ))}

          {/* Bottom edge: empty corners, then one symbol under each column. */}
          <div />
          <div />
          {params.map((colName, c) => (
            <div
              key={colName}
              className="flex items-start justify-center overflow-hidden pt-1 font-medium text-muted"
              style={{ fontSize: labelFs }}
            >
              <span className="max-w-full truncate" title={meta[c]!.symbol}>
                {meta[c]!.symbol}
              </span>
            </div>
          ))}
          </div>
          </div>
          </div>
          <PlotDownloadButton targetRef={figRef} name="pairplot" />
        </div>
        </>
      )}
    </div>
  )
}

/** Minimal mono legend: the two diagonal histograms, and — in the divergence
 *  view — what the two scatter colours mean. */
function Legend({
  prior,
  divergences,
  if2 = false,
}: {
  prior: boolean
  divergences: boolean
  if2?: boolean
}) {
  const dot = (color: string, opacity: number) => (
    <span
      className="inline-block size-2 rounded-full"
      style={{ background: color, opacity }}
    />
  )
  return (
    <div className="mb-2 flex flex-wrap items-center gap-x-3 gap-y-1 font-mono text-[10px] text-faint">
      {prior && (
        <>
          <span className="flex items-center gap-1.5">
            <span
              className="inline-block h-2 w-3 rounded-[1px]"
              style={{ background: POST_BAR, opacity: 0.82 }}
            />
            {if2 ? 'IF2 trace' : 'posterior'}
          </span>
          <span className="text-ghost">·</span>
          <span className="flex items-center gap-1.5">
            <span
              className="inline-block h-2 w-3 rounded-[1px] border"
              style={{
                background: PRIOR_FILL,
                borderColor: PRIOR_STROKE,
                opacity: 0.7,
              }}
            />
            prior
          </span>
        </>
      )}
      {prior && divergences && <span className="text-ghost">·</span>}
      {divergences && (
        <>
          <span className="flex items-center gap-1.5">
            {dot(CLEAN_DOT, 0.7)}
            clean draw
          </span>
          <span className="text-ghost">·</span>
          <span className="flex items-center gap-1.5">
            {dot(DIVERGENT_DOT, 0.7)}
            divergent
          </span>
        </>
      )}
    </div>
  )
}

/**
 * `display: contents` so each matrix row's children participate directly in the
 * parent grid (auto-flow places them left-to-right) while still grouping under
 * a stable React key.
 */
function Row({ children }: { children: ReactNode }) {
  return <div style={{ display: 'contents' }}>{children}</div>
}
