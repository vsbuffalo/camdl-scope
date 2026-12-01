import { useEffect, useRef, useState } from 'react'
import * as Plot from '@observablehq/plot'
import type { MleParam, MleRestart } from '@/api/client'
import { PlotDownloadButton } from '@/components/PlotDownloadButton'
import { fmtTick, fmtValue } from '@/lib/format'
import { ink, token } from '@/lib/theme'

const BEST = ink('mark-red')
const LINE = token('ink')
const AXIS = token('muted')
const RULE = token('line-strong')
const MONO = 'var(--font-mono)'

/** Pixel width of one character in the plot's 10px mono face. */
const CHAR_PX = 6.2
/** Axes are never closer than the widest bound label plus this gap. */
const AXIS_GAP_PX = 10
/** Longer parameter names are cut, with the whole name in the tooltip. */
const NAME_MAX_CHARS = 24
/** A name too wide to sit flat over its axis is set at this angle. */
const NAME_ANGLE_DEG = 40
/** The point scale's outer padding, in axis steps. */
const PAD_STEPS = 0.3
const PLOT_H = 240

/**
 * Where each start's optimum sits, parameter by parameter: one vertical axis
 * per parameter running from its lower bound (bottom) to its upper bound (top),
 * and one line per start through its value on every axis. Starts that agree on
 * a parameter pinch to one point on that axis; disagreement is a vertical
 * spread, read as a share of the search range. Lines that stay parallel between
 * two axes are starts trading one parameter against another along a ridge of
 * equal likelihood.
 *
 * A line's darkness is its log-likelihood: the best start is red, starts close
 * to it in log-likelihood are dark, and starts far below it fade, so a few
 * starts stuck in a poor basin do not hide the ones that matter. A parameter
 * without bounds is scaled to the range of the starts' values instead.
 */
export function StartsParallel({
  starts,
  params,
}: {
  /** Finished, non-failed starts. */
  starts: MleRestart[]
  params: MleParam[]
}) {
  const ref = useRef<HTMLDivElement>(null)
  // The card's width, measured on the scrolling box: the plot inside it can
  // be wider when many parameters need the room.
  const measure = useRef<HTMLDivElement>(null)
  const [width, setWidth] = useState(0)

  useEffect(() => {
    const el = measure.current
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
    if (!el || width <= 0 || starts.length === 0) return

    const bestLL = Math.max(...starts.map((s) => s.loglik))
    const best = starts.find((s) => s.loglik === bestLL)!
    // Each axis's range: the parameter's bounds, else the starts' own spread.
    const ranges = params.map((p): [number, number, boolean] => {
      if (p.bounds && p.bounds[1] > p.bounds[0]) return [p.bounds[0], p.bounds[1], true]
      const vs = starts.map((s) => s.values?.[p.name]).filter((v): v is number => v != null)
      const lo = Math.min(...vs)
      const hi = Math.max(...vs)
      return hi > lo ? [lo, hi, false] : [lo - 1, hi + 1, false]
    })
    // Darkness from the log-likelihood drop: full within 0.1 of the best,
    // fading on a log scale to faint at a drop of 100.
    const opacity = (drop: number) =>
      drop <= 0.1 ? 0.9 : Math.max(0.12, 0.9 - (0.78 * Math.log10(drop / 0.1)) / 3)

    type Pt = { start: string; param: string; y: number; v: number; drop: number; best: boolean }
    const rows: Pt[] = []
    // Worst first, so better lines draw on top.
    for (const s of [...starts].sort((a, b) => a.loglik - b.loglik)) {
      params.forEach((p, i) => {
        const v = s.values?.[p.name]
        if (v == null) return
        const [lo, hi] = ranges[i]!
        rows.push({
          start: `c${s.chain}`,
          param: p.name,
          y: (v - lo) / (hi - lo),
          v,
          drop: bestLL - s.loglik,
          best: s === best,
        })
      })
    }
    const others = rows.filter((r) => !r.best)
    const bestRows = rows.filter((r) => r.best)
    const names = params.map((p) => p.name)
    const tip = (r: Pt) =>
      `${r.start} · ${r.param} = ${fmtValue(r.v)}\n` +
      (r.best ? 'best start' : `logL ${fmtValue(r.drop)} below the best`)
    const ends = params.flatMap((p, i) => {
      const [lo, hi, bounded] = ranges[i]!
      return [
        { param: p.name, y: 0, label: bounded ? fmtTick(lo) : `${fmtTick(lo)} (min)` },
        { param: p.name, y: 1, label: bounded ? fmtTick(hi) : `${fmtTick(hi)} (max)` },
      ]
    })

    // Layout. Each axis carries its bounds centred above and below it, so axes
    // are spaced at least the widest bound apart; when that needs more room
    // than the card, the plot is wider than the card and scrolls. A name that
    // does not fit flat over its axis is angled, and the top and right margins
    // grow to hold the longest one.
    const shown = (name: string) =>
      name.length > NAME_MAX_CHARS ? `${name.slice(0, NAME_MAX_CHARS - 1)}…` : name
    const nameW = Math.max(...names.map((n) => shown(n).length)) * CHAR_PX
    const boundW = Math.max(...ends.map((e) => e.label.length)) * CHAR_PX
    const steps = Math.max(1, names.length - 1 + 2 * PAD_STEPS)
    const marginLeft = Math.max(28, boundW / 2 + 4)
    const flatRight = Math.max(28, boundW / 2 + 4)
    const minStep = boundW + AXIS_GAP_PX
    const fitWidth = (marginRight: number) =>
      Math.max(width, Math.ceil(marginLeft + marginRight + minStep * steps))
    const flatWidth = fitWidth(flatRight)
    const flat = nameW + AXIS_GAP_PX <= (flatWidth - marginLeft - flatRight) / steps
    const angle = (NAME_ANGLE_DEG * Math.PI) / 180
    const marginRight = flat ? flatRight : Math.max(flatRight, nameW * Math.cos(angle) + 4)
    const plotWidth = flat ? flatWidth : fitWidth(marginRight)
    const BOUND_ROW = 14
    const marginTop = BOUND_ROW + 4 + (flat ? 14 : nameW * Math.sin(angle) + 10)

    const node = Plot.plot({
      width: plotWidth,
      height: PLOT_H + marginTop - 22,
      marginTop,
      marginBottom: 8 + BOUND_ROW,
      marginLeft,
      marginRight,
      // maxWidth: Plot's default (100%) would shrink a plot wider than the
      // card, text and all, where it should scroll.
      style: { background: 'transparent', color: AXIS, fontSize: '10px', fontFamily: MONO, maxWidth: 'none' },
      x: { type: 'point', domain: names, axis: null, padding: PAD_STEPS },
      y: { domain: [0, 1], axis: null },
      opacity: { type: 'identity' },
      marks: [
        Plot.ruleX(names, { stroke: RULE, strokeWidth: 1 }),
        Plot.line(others, {
          x: 'param',
          y: 'y',
          z: 'start',
          stroke: LINE,
          strokeOpacity: (r: Pt) => opacity(r.drop),
          strokeWidth: 1.25,
        }),
        Plot.dot(others, {
          x: 'param',
          y: 'y',
          r: 2.5,
          fill: LINE,
          fillOpacity: (r: Pt) => opacity(r.drop),
          title: tip,
        }),
        Plot.line(bestRows, { x: 'param', y: 'y', stroke: BEST, strokeWidth: 2 }),
        Plot.dot(bestRows, { x: 'param', y: 'y', r: 3.5, fill: BEST, title: tip }),
        // Bounds: the upper above its axis, the lower below.
        ...([[1, -4, 'bottom'], [0, 4, 'top']] as const).map(([end, dy, lineAnchor]) =>
          Plot.text(
            ends.filter((e) => e.y === end),
            { x: 'param', y: 'y', text: 'label', dy, lineAnchor, textAnchor: 'middle', fill: AXIS },
          ),
        ),
        Plot.text(names, {
          x: (n: string) => n,
          frameAnchor: 'top',
          dy: -(BOUND_ROW + 4),
          lineAnchor: 'bottom',
          text: shown,
          title: (n: string) => n,
          textAnchor: flat ? 'middle' : 'start',
          rotate: flat ? 0 : -NAME_ANGLE_DEG,
          fill: token('ink-dim'),
        }),
      ],
    })
    el.replaceChildren(node)
    return () => {
      node.remove()
    }
  }, [starts, params, width])

  return (
    <div className="group/fig relative">
      <div
        ref={measure}
        className="w-full min-w-0 overflow-x-auto"
      >
        <div ref={ref} role="img" aria-label="each start's optimum per parameter" />
      </div>
      <PlotDownloadButton targetRef={ref} name="starts-parameters" />
    </div>
  )
}
