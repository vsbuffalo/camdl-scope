import { useQuery } from '@tanstack/react-query'
import type { WarmupSetting } from '@/lib/chains'
import { DEMO } from '@/lib/demo'
import { usePredictChoice } from '@/lib/predict-selection'
import {
  getCompare,
  getCompareCandidates,
  getDiagnostics,
  getIf2Diagnostics,
  getPriorPosterior,
  getPriorPredictive,
  getDraws,
  getPosterior,
  getPredictive,
  getProfile,
  getProfiles,
  getQuantityScalars,
  getQuantitySeries,
  getModelRender,
  getModelGraph,
  getRun,
  getRuns,
  getStore,
  getIf2Progress,
  getMle,
  getSims,
  getSimSeries,
  getSource,
  getTraces,
} from './client'

/** Query-key factory — keeps cache keys consistent across the app. */
export const qk = {
  runs: ['runs'] as const,
  store: ['store'] as const,
  run: (id: string) => ['run', id] as const,
  posterior: (id: string, warmupPct: WarmupSetting, chains: string) =>
    ['posterior', id, warmupPct, chains] as const,
  draws: (
    id: string,
    warmupPct: WarmupSetting,
    maxDraws: number,
    chains: string,
    keepBestPct: number,
  ) => ['draws', id, warmupPct, maxDraws, chains, keepBestPct] as const,
  source: (id: string) => ['source', id] as const,
  modelRender: (id: string) => ['model-render', id] as const,
  modelGraph: (id: string) => ['model-graph', id] as const,
  sims: ['sims'] as const,
  simSeries: (id: string, state: string, win: string) =>
    ['sim-series', id, state, win] as const,
  predictive: (id: string, stream: string, predict: string) =>
    ['predictive', id, stream, predict] as const,
  traces: (id: string, warmupPct: WarmupSetting, chains: string) =>
    ['traces', id, warmupPct, chains] as const,
  diagnostics: (id: string, warmupPct: WarmupSetting, chains: string) =>
    ['diagnostics', id, warmupPct, chains] as const,
  if2Diagnostics: (id: string, status: string) =>
    ['if2-diagnostics', id, status] as const,
  mle: (id: string, status: string) => ['mle', id, status] as const,
  if2Progress: (id: string, status: string) => ['if2-progress', id, status] as const,
  priorPosterior: (id: string, warmupPct: WarmupSetting, chains: string) =>
    ['prior-posterior', id, warmupPct, chains] as const,
}

/** Stable cache-key fragment for a chain include-list (`null` → all chains). */
function chainKey(chains: number[] | null | undefined): string {
  return chains && chains.length ? chains.join(',') : 'all'
}

/** List of runs for the selector.
 *
 * Polled fast enough that a just-launched fit shows up in the dropdown without
 * a reload — 30 s was long enough that reloading felt like the only way to see
 * one. The endpoint is built to be cheap for exactly this (a run *overview*,
 * not a parsed run state): 0.32 s warm over a 149-run store. */
export function useRuns() {
  return useQuery({
    queryKey: qk.runs,
    queryFn: getRuns,
    refetchInterval: DEMO ? false : 10_000,
  })
}

/** One run's detail (schema, findings). */
export function useRun(runId: string | undefined) {
  const id = runId ?? '∅'
  const [choice] = usePredictChoice(runId)
  // The plain detail lists the run's predicts and is read from its default
  // one. A stored choice is applied only while that list still has it, so a
  // predict deleted since it was picked falls back to the default rather than
  // 404ing the whole run.
  const base = useQuery({
    queryKey: qk.run(id),
    queryFn: () => getRun(runId as string),
    enabled: Boolean(runId),
  })
  const picked =
    choice != null &&
    choice !== base.data?.predict &&
    (base.data?.predicts ?? []).some((p) => p.key === choice)
      ? choice
      : null
  const other = useQuery({
    queryKey: [...qk.run(id), 'predict', picked ?? ''] as const,
    queryFn: () => getRun(runId as string, picked),
    enabled: Boolean(runId && picked),
    placeholderData: (prev) => prev,
  })
  if (!picked) return base
  // Until the picked predict's detail arrives, show the base detail rather
  // than nothing: only the predict-derived fields differ.
  return other.data ? other : { ...other, data: base.data }
}

/**
 * The key of the predict the viewer is showing for this run, once the run's
 * detail has said which one that is. `undefined` while it is still loading, so
 * predict-reading queries wait for it rather than fetch the default and then
 * refetch; `null` when the run has never been predicted.
 */
export function useShownPredict(runId: string | undefined): string | null | undefined {
  const run = useRun(runId)
  return run.data ? (run.data.predict ?? null) : undefined
}

/** The doc-labelled posterior summary — overlays, labels, and numbers.
 *  `chains` (an include-list, `null` = all) recomputes it on the retained
 *  chains, shared with the Pair / Traces / Diagnostics selection. */
export function usePosterior(
  runId: string | undefined,
  warmupPct: WarmupSetting,
  chains: number[] | null = null,
  enabled = true,
) {
  return useQuery({
    queryKey: qk.posterior(runId ?? '∅', warmupPct, chainKey(chains)),
    queryFn: () => getPosterior(runId as string, warmupPct, chains),
    enabled: Boolean(runId) && enabled,
    placeholderData: (prev) => prev,
  })
}

/**
 * Prequential model comparison over a set of runs (sorted key so selection
 * order doesn't thrash the cache). Disabled until ≥2 runs are chosen; a
 * `T_score` refusal still resolves (with `commensurable: false`), so only a
 * genuine backend error surfaces as `isError`.
 */
/** The Compare picker's candidates; refreshed like the run list. */
export function useCompareCandidates() {
  return useQuery({
    queryKey: ['compare-candidates'],
    queryFn: getCompareCandidates,
    refetchInterval: DEMO ? false : 10_000,
  })
}

export function useCompare(
  runIds: string[],
  opts: { baseline?: string; allowMismatchedHorizon?: boolean } = {},
) {
  const key = [...runIds].sort()
  return useQuery({
    queryKey: ['compare', key, opts.baseline ?? null, Boolean(opts.allowMismatchedHorizon)],
    queryFn: () => getCompare(runIds, opts),
    enabled: runIds.length >= 2,
    placeholderData: (prev) => prev,
  })
}

/**
 * Row-aligned posterior draws for the marginal densities and pair plot.
 * `maxDraws` defaults to the Posterior tab's cap; the Pair tab passes a
 * smaller one to keep the scatter panels light.
 */
export function useDraws(
  runId: string | undefined,
  warmupPct: WarmupSetting,
  maxDraws = 1200,
  chains: number[] | null = null,
  /** Keep only this share of the draws with the highest likelihood, ranked
   *  over the whole pool before thinning (a lens, not a posterior). */
  keepBestPct = 100,
) {
  return useQuery({
    queryKey: qk.draws(runId ?? '∅', warmupPct, maxDraws, chainKey(chains), keepBestPct),
    queryFn: () => getDraws(runId as string, warmupPct, maxDraws, chains, keepBestPct),
    enabled: Boolean(runId),
    placeholderData: (prev) => prev,
  })
}

/** All scalar generated quantities for a run (the quantities table). */
export function useQuantityScalars(runId: string | undefined) {
  const predict = useShownPredict(runId)
  return useQuery({
    queryKey: ['quantity-scalars', runId ?? '∅', predict ?? ''],
    queryFn: () => getQuantityScalars(runId as string, predict),
    enabled: Boolean(runId) && predict !== undefined,
    placeholderData: (prev) => prev,
  })
}

/** One series generated quantity's banded trajectory (a ribbon). */
export function useQuantitySeries(
  runId: string | undefined,
  name: string | undefined,
) {
  const predict = useShownPredict(runId)
  return useQuery({
    queryKey: ['quantity-series', runId ?? '∅', name ?? '∅', predict ?? ''],
    queryFn: () => getQuantitySeries(runId as string, name as string, predict),
    enabled: Boolean(runId && name) && predict !== undefined,
    placeholderData: (prev) => prev,
  })
}

/** An MLE fit's point estimate + the result of each start.
 *
 * While the optimizer runs, each start's result lands as it finishes, so the
 * query polls. `status` (the run's, from the run list) is part of the key: when
 * the run turns `done` the key changes and the finished estimate is fetched
 * once, rather than the last provisional answer staying on screen. */
export function useMle(runId: string | undefined, status?: string) {
  const live = status === 'running' || status === 'warming'
  return useQuery({
    queryKey: qk.mle(runId ?? '∅', status ?? ''),
    queryFn: () => getMle(runId as string),
    enabled: Boolean(runId),
    refetchInterval: !DEMO && live ? 5_000 : false,
    // Keep the provisional answer on screen across the status change, but never
    // another run's.
    placeholderData: (prev, prevQuery) =>
      prevQuery?.queryKey[1] === (runId ?? '∅') ? prev : undefined,
  })
}

/** A running IF2 fit's current estimates; polled while it runs. */
export function useIf2Progress(runId: string | undefined, enabled: boolean, status?: string) {
  const live = status === 'running' || status === 'warming'
  return useQuery({
    queryKey: qk.if2Progress(runId ?? '∅', status ?? ''),
    queryFn: () => getIf2Progress(runId as string),
    enabled: Boolean(runId) && enabled,
    refetchInterval: !DEMO && live ? 10_000 : false,
    placeholderData: (prev, prevQuery) =>
      prevQuery?.queryKey[1] === (runId ?? '∅') ? prev : undefined,
  })
}

/** IF2 convergence, gate, particle health, and dt-check diagnostics. */
export function useIf2Diagnostics(runId: string | undefined, status?: string) {
  const live = status === 'running' || status === 'warming'
  return useQuery({
    queryKey: qk.if2Diagnostics(runId ?? '∅', status ?? ''),
    queryFn: () => getIf2Diagnostics(runId as string),
    enabled: Boolean(runId),
    refetchInterval: !DEMO && live ? 5_000 : false,
    placeholderData: (prev, prevQuery) =>
      prevQuery?.queryKey[1] === (runId ?? '∅') ? prev : undefined,
  })
}

/** The fit's model + fit.toml sources, highlighted server-side. */
export function useSource(runId: string | undefined) {
  return useQuery({
    queryKey: qk.source(runId ?? '∅'),
    queryFn: () => getSource(runId as string),
    enabled: Boolean(runId),
  })
}

/** Structured model math for the rendered model view. Enabled only when the run
 * detail reports the artifact is present, so runs without it never 404. */
export function useModelRender(runId: string | undefined, enabled: boolean) {
  return useQuery({
    queryKey: qk.modelRender(runId ?? '∅'),
    queryFn: () => getModelRender(runId as string),
    enabled: Boolean(runId) && enabled,
  })
}

/** The compartmental flow graph for the Model tab's diagram. Enabled only when
 * the run detail reports the artifact is present, so runs without it never 404. */
export function useModelGraph(runId: string | undefined, enabled: boolean) {
  return useQuery({
    queryKey: qk.modelGraph(runId ?? '∅'),
    queryFn: () => getModelGraph(runId as string),
    enabled: Boolean(runId) && enabled,
  })
}

/** Every forward-simulation run (the `sims/` tree) for the Sims workspace. */
export function useSims() {
  return useQuery({ queryKey: qk.sims, queryFn: getSims })
}

/** A sim's compartment trajectory across its sweep members, optionally windowed
 * to `[tFrom, tTo]`. Disabled until a sim is chosen; keeps the previous series
 * while switching compartment/sim/window. */
export function useSimSeries(
  simId: string | undefined,
  state: string | undefined,
  window?: [number, number],
) {
  return useQuery({
    queryKey: qk.simSeries(simId ?? '∅', state ?? '', window ? window.join(':') : ''),
    queryFn: () => getSimSeries(simId as string, state, window),
    enabled: Boolean(simId),
    placeholderData: (prev) => prev,
  })
}

/**
 * One stream's posterior-predictive ribbons + observed series. Disabled until a
 * stream is chosen; 404s surface as `isError` (stream has no predictive yet).
 */
export function usePredictive(
  runId: string | undefined,
  stream: string | undefined,
) {
  const predict = useShownPredict(runId)
  return useQuery({
    queryKey: qk.predictive(runId ?? '∅', stream ?? '∅', predict ?? ''),
    queryFn: () => getPredictive(runId as string, stream as string, predict),
    enabled: Boolean(runId && stream) && predict !== undefined,
    placeholderData: (prev) => prev,
  })
}

/** Per-parameter, per-chain iteration traces for the trace grid. */
export function useTraces(
  runId: string | undefined,
  warmupPct: WarmupSetting,
  chains: number[] | null = null,
  enabled = true,
) {
  return useQuery({
    queryKey: qk.traces(runId ?? '∅', warmupPct, chainKey(chains)),
    queryFn: () => getTraces(runId as string, warmupPct, 600, chains),
    enabled: enabled && Boolean(runId),
    placeholderData: (prev) => prev,
  })
}

/**
 * Convergence diagnostics at a warm-up cutoff — the verdict (findings), the
 * per-parameter R̂/ESS table, per-chain mixing, and the MAP. Recomputes when the
 * cutoff moves, so it mirrors {@link usePosterior}'s warm-up dependence.
 */
/** One stream's prior predictive ribbon + observed overlay. Static per run, so
 *  it carries no warm-up/chain lens — prior draws are not chain output. */
export function usePriorPredictive(
  runId: string | undefined,
  stream: string | undefined,
) {
  const predict = useShownPredict(runId)
  return useQuery({
    queryKey: ['prior-predictive', runId ?? '∅', stream ?? '∅', predict ?? ''] as const,
    queryFn: () => getPriorPredictive(runId as string, stream as string, predict),
    enabled: Boolean(runId && stream) && predict !== undefined,
    placeholderData: (prev) => prev,
  })
}

/** Prior → posterior comparison (contraction, movement in prior SDs, bound
 *  pressure) over the retained draws — same warm-up/chain lens as the others. */
export function usePriorPosterior(
  runId: string | undefined,
  warmupPct: WarmupSetting,
  chains: number[] | null = null,
) {
  return useQuery({
    queryKey: qk.priorPosterior(runId ?? '∅', warmupPct, chainKey(chains)),
    queryFn: () => getPriorPosterior(runId as string, warmupPct, chains),
    enabled: Boolean(runId),
    placeholderData: (prev) => prev,
  })
}

export function useDiagnostics(
  runId: string | undefined,
  warmupPct: WarmupSetting,
  chains: number[] | null = null,
) {
  return useQuery({
    queryKey: qk.diagnostics(runId ?? '∅', warmupPct, chainKey(chains)),
    queryFn: () => getDiagnostics(runId as string, warmupPct, chains),
    enabled: Boolean(runId),
    placeholderData: (prev) => prev,
  })
}

/** List of profile-likelihood runs for the Profile selector. Refetches
 *  occasionally so a profile that finishes appears. */
export function useProfiles() {
  return useQuery({
    queryKey: ['profiles'],
    queryFn: getProfiles,
    // Fast enough that a just-launched profile shows in the header and the
    // selector without a reload; the endpoint is a directory walk.
    refetchInterval: DEMO ? false : 10_000,
  })
}

/** One profile (1D curve or 2D surface). Polls while running so the grid fills
 *  in live as camdl lands each new cell, and stops once finished. */
export function useProfile(baseId: string | undefined) {
  return useQuery({
    queryKey: ['profile', baseId ?? '∅'],
    queryFn: () => getProfile(baseId as string),
    enabled: Boolean(baseId),
    placeholderData: (prev) => prev,
    refetchInterval: (q) =>
      !DEMO && q.state.data?.status === 'running' ? 8_000 : false,
  })
}

/** Store disk usage. Polls while a walk is in flight so the progress counters
 *  advance, then backs off — a completed snapshot only changes on a rescan or
 *  when fits are written, neither of which is worth a tight loop over a number
 *  that took minutes to produce. */
export function useStore() {
  return useQuery({
    queryKey: qk.store,
    queryFn: getStore,
    refetchInterval: (q) =>
      q.state.data?.scan.state === 'scanning' ? 1_000 : 60_000,
  })
}
