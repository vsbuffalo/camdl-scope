/**
 * Hide the lowest-likelihood draws from the pair plot.
 *
 * A handful of draws far down the likelihood surface (an excursion, the tail of
 * a transient) stretch every axis of the corner plot and squeeze the bulk of
 * the posterior into a corner. This drops the draws below a chosen percentile
 * of a log-likelihood column, pooled over the chains on screen.
 *
 * It is a display lens only. Removing low draws makes a posterior look tighter
 * than it is, so nothing here may feed a summary: R̂, ESS and the forest are
 * computed server-side on every draw, and the medians the pair plot overlays
 * come from that untrimmed summary.
 */
import type { components } from '@/api/types'

type DrawsResponse = components['schemas']['DrawsResponse']

/** Columns to rank draws by, most preferred first: the data-fit likelihood
 *  (`obs_ll`, a PGAS fit's term for the observations) before the full
 *  likelihood, before the posterior, before IF2's perturbed in-run value. */
export const TRIM_OBJECTIVES = [
  'obs_ll',
  'log_likelihood',
  'log_posterior',
  'if2_perturbed_loglik',
] as const

/** The percentages the stepper moves through. */
export const TRIM_STEPS = [0, 1, 2, 5, 10, 25] as const

export interface DrawTrim {
  /** The draws with the low rows removed; `draws` itself when nothing is cut. */
  draws: DrawsResponse
  /** The column the percentile is of, `null` when the draws carry none. */
  objective: string | null
  /** Draws below this value were hidden; `null` when nothing was cut. */
  cutoff: number | null
  nHidden: number
}

/** The `p`-th percentile (0–100) of `xs` by linear interpolation between
 *  order statistics (the R type-7 / numpy default definition). */
export function percentile(xs: number[], p: number): number {
  const s = [...xs].sort((a, b) => a - b)
  const h = (s.length - 1) * (p / 100)
  const lo = Math.floor(h)
  const hi = Math.min(lo + 1, s.length - 1)
  return s[lo] + (h - lo) * (s[hi] - s[lo])
}

export function trimLowDraws(draws: DrawsResponse, pct: number): DrawTrim {
  const objective =
    TRIM_OBJECTIVES.find((o) => draws.objectives.includes(o) && draws.draws[o]) ??
    null
  if (objective == null || pct <= 0 || draws.n_draws === 0) {
    return { draws, objective, cutoff: null, nHidden: 0 }
  }
  const score = draws.draws[objective]
  const cutoff = percentile(score, pct)
  const keep = score.map((v) => v >= cutoff)
  const nHidden = keep.filter((k) => !k).length
  if (nHidden === 0) return { draws, objective, cutoff, nHidden }

  const pick = <T,>(xs: T[]) => xs.filter((_, i) => keep[i])
  const columns = Object.fromEntries(
    Object.entries(draws.draws).map(([k, v]) => [k, pick(v)]),
  )
  // `divergent` is row-aligned only when it is the full length; an empty array
  // means the sampler reports no divergences and stays empty.
  const divergent =
    draws.divergent && draws.divergent.length === draws.chain.length
      ? pick(draws.divergent)
      : draws.divergent
  return {
    draws: {
      ...draws,
      n_draws: draws.n_draws - nHidden,
      chain: pick(draws.chain),
      draws: columns,
      divergent,
    },
    objective,
    cutoff,
    nHidden,
  }
}
