/**
 * Rank chains by how well they fit, so the worst can be dropped in one step.
 *
 * A chain stuck in a poor mode sits at a log-posterior far below the others,
 * and in the pair and trace plots it is an outlier that stretches every axis.
 * The score of a chain is the median of its objective trace (log-posterior,
 * else log-likelihood) over the final share of the iterations currently shown,
 * i.e. after the warm-up the viewer has chosen. The median rather than the mean
 * so one excursion does not move a chain's rank; the final share so an IF2
 * search, which starts low on every chain and climbs, is ranked by where it
 * ended rather than by where it began. This is a display heuristic for choosing
 * what to hide, not a convergence test: camdl's own per-chain comparison lives
 * on the Diagnostics tab.
 */
import type { components } from '@/api/types'

type ParamTrace = components['schemas']['ParamTrace']

/** Objective columns to rank by, most preferred first. IF2's clean `loglik` is
 *  preferred to its perturbed in-run value, which is biased low and noisy. */
export const RANKING_OBJECTIVES = [
  'log_posterior',
  'log_likelihood',
  'loglik',
  'if2_perturbed_loglik',
] as const

/** Share of each chain's shown trace, counted back from its last point, that
 *  the score is the median of. */
export const RANKING_TAIL_SHARE = 0.25

export interface ChainRanking {
  /** The objective column the scores are medians of. */
  objective: string
  /** Score per chain id; chains with no finite trace are absent. */
  scores: Map<number, number>
  /** Scored chain ids, lowest score first. Ties keep ascending chain id. */
  lowestFirst: number[]
}

function median(xs: number[]): number {
  const s = [...xs].sort((a, b) => a - b)
  const m = s.length >> 1
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2
}

function tailMedian(values: number[]): number | null {
  const finite = values.filter(Number.isFinite)
  if (finite.length === 0) return null
  const n = Math.max(1, Math.ceil(finite.length * RANKING_TAIL_SHARE))
  return median(finite.slice(finite.length - n))
}

/**
 * Score every chain present in `traces`. Uses the most preferred objective that
 * scores the most chains, so a sparse column (IF2's clean `loglik`, written
 * only periodically) does not leave chains unranked when a denser one covers
 * them. Returns `null` when no objective trace is present.
 */
export function rankChains(traces: ParamTrace[]): ChainRanking | null {
  let best: ChainRanking | null = null
  for (const objective of RANKING_OBJECTIVES) {
    const trace = traces.find((t) => t.param === objective)
    if (!trace) continue
    const scores = new Map<number, number>()
    for (const s of trace.series) {
      const score = tailMedian(s.values)
      if (score != null) scores.set(s.chain, score)
    }
    if (scores.size > (best?.scores.size ?? 0)) {
      const lowestFirst = [...scores.keys()].sort(
        (a, b) => scores.get(a)! - scores.get(b)! || a - b,
      )
      best = { objective, scores, lowestFirst }
    }
  }
  return best
}

/** The exclusion set that drops the `k` lowest-scoring chains, capped so at
 *  least one scored chain stays in. */
export function lowestK(ranking: ChainRanking, k: number): Set<number> {
  const n = Math.max(0, Math.min(k, ranking.lowestFirst.length - 1))
  return new Set(ranking.lowestFirst.slice(0, n))
}

/** `k` when `excluded` is exactly the `k` lowest chains, else `null` (the
 *  reader has hand-picked, or the ranking moved under a new warm-up). */
export function matchingK(
  ranking: ChainRanking,
  excluded: Set<number>,
): number | null {
  const k = excluded.size
  const want = lowestK(ranking, k)
  if (want.size !== k) return null
  for (const c of excluded) if (!want.has(c)) return null
  return k
}
