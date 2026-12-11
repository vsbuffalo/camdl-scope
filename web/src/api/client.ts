import type { WarmupSetting } from '@/lib/chains'
import type { components } from './types'
import { DEMO } from '@/lib/demo'

/**
 * Typed wire aliases, derived from the OpenAPI-generated schemas so the
 * frontend and the FastAPI core share one source of truth. Never widen these
 * by hand — regenerate `types.ts` from the schema instead.
 */
export type RunSummary = components['schemas']['RunSummary']
export type RunDetail = components['schemas']['RunDetail']
export type RunCapabilities = components['schemas']['RunCapabilitiesModel']
export type FitFamily = RunSummary['fit_family']
export type PosteriorResponse = components['schemas']['PosteriorResponse']
export type ParamPosterior = components['schemas']['ParamPosterior']
export type DrawsResponse = components['schemas']['DrawsResponse']
/** Row-aligned posterior draws — the substrate for densities and the pair plot. */
export type Draws = DrawsResponse
export type StreamInfo = components['schemas']['StreamInfo']
export type DimensionInfo = components['schemas']['DimensionInfo']
export type FindingGroup = components['schemas']['FindingGroup']
export type VerdictModel = components['schemas']['VerdictModel']
export type LeafRowModel = components['schemas']['LeafRowModel']
export type SourceResponse = components['schemas']['SourceResponse']
export type SourceFile = components['schemas']['SourceFile']
export type ModelRender = components['schemas']['ModelRender']
export type ModelGraph = components['schemas']['ModelGraph']
export type GraphNode = components['schemas']['GraphNode']
export type GraphEdge = components['schemas']['GraphEdge']
export type GraphPlate = components['schemas']['GraphPlate']
export type GraphCoupling = components['schemas']['GraphCoupling']
export type SimSummary = components['schemas']['SimSummary']
export type SimSeriesResponse = components['schemas']['SimSeriesResponse']
export type SimMemberSeries = components['schemas']['SimMemberSeries']
export type SimBandPoint = components['schemas']['SimBandPoint']
export type StoreResponse = components['schemas']['StoreResponse']
export type StoreSnapshot = components['schemas']['StoreSnapshotModel']
export type StoreDirRow = components['schemas']['StoreDirRow']
export type StoreKindRow = components['schemas']['StoreKindRow']
export type StoreRunRow = components['schemas']['StoreRunRow']
export type StoreScanState = components['schemas']['StoreScanState']
export type PredictiveResponse = components['schemas']['PredictiveResponse']
export type PredictivePoint = components['schemas']['PredictivePoint']
export type ObservedPoint = components['schemas']['ObservedPoint']
export type TracesResponse = components['schemas']['TracesResponse']
export type ParamTrace = components['schemas']['ParamTrace']
export type TraceSeries = components['schemas']['TraceSeries']
export type DiagnosticsResponse = components['schemas']['DiagnosticsResponse']
export type ParamDiagnostic = components['schemas']['ParamDiagnostic']
export type RhatWithheldGroup = components['schemas']['RhatWithheldGroup']
export type ChainMixing = components['schemas']['ChainMixing']
export type SamplerPanel = components['schemas']['SamplerPanel']
export type PriorPosteriorResponse = components['schemas']['PriorPosteriorResponse']
export type PriorPosteriorRow = components['schemas']['PriorPosteriorRow']
export type CompareResponse = components['schemas']['CompareResponse']
export type MleSearch = components['schemas']['MleSearch']
export type CompareCandidates = components['schemas']['CompareCandidates']
export type CompareCandidate = components['schemas']['CompareCandidate']
export type CompareRow = components['schemas']['CompareRow']
export type QuantityInfo = components['schemas']['QuantityInfo']
export type QuantitySeriesResponse = components['schemas']['QuantitySeriesResponse']
export type QuantityBandPoint = components['schemas']['QuantityBandPoint']
export type QuantityScalarsResponse = components['schemas']['QuantityScalarsResponse']
export type QuantityScalarRow = components['schemas']['QuantityScalarRow']
export type MleResponse = components['schemas']['MleResponse']
export type If2ProgressResponse = components['schemas']['If2ProgressResponse']
export type If2DiagnosticsResponse = components['schemas']['If2DiagnosticsResponse']
export type If2ParamDiagModel = components['schemas']['If2ParamDiagModel']
export type If2ChainEvalModel = components['schemas']['If2ChainEvalModel']
export type DtCheckModel = components['schemas']['DtCheckModel']
export type MleParam = components['schemas']['MleParam']
export type MleRestart = components['schemas']['MleRestart']
export type ChainLoglikModel = components['schemas']['ChainLoglikModel']
export type FilterEssModel = components['schemas']['FilterEssModel']
export type FilterEssPointModel = components['schemas']['FilterEssPointModel']
export type FilterEssSeriesModel = components['schemas']['FilterEssSeriesModel']
export type ProfileSummary = components['schemas']['ProfileSummary']
export type ProfileResponse = components['schemas']['ProfileResponse']
export type ProfilePoint = components['schemas']['ProfilePoint']

/** The closed set of run lifecycle states the UI badges. */
export type RunStatus =
  | 'running'
  | 'warming'
  | 'done'
  | 'failed'
  | 'stalled'

/**
 * Static-demo mode (built with `VITE_DEMO=1`): there is no live backend, so an
 * `/api/...` request is rewritten to a pre-baked JSON file under `snap/`. Query
 * params are dropped — the snapshot captures each endpoint at its default state
 * (the demo build hides the controls that would vary them). The path is kept
 * *relative* so the demo works at any deploy subpath. See
 * `scripts/make_demo_snapshot.py`.
 */
function demoUrl(path: string): string {
  const noQuery = path.split('?')[0].replace(/^\//, '') // "api/runs/<id>/posterior"
  return `snap/${noQuery}.json`
}

async function getJson<T>(path: string): Promise<T> {
  const url = DEMO ? demoUrl(path) : path
  let res: Response
  try {
    res = await fetch(url, { headers: { Accept: 'application/json' } })
  } catch (cause) {
    // Network-level failure (backend down, DNS, CORS): surface a clear message
    // rather than a cryptic TypeError.
    throw new ApiError('backend not reachable', { cause })
  }
  if (!res.ok) {
    throw new ApiError(`request failed (HTTP ${res.status})`, { status: res.status })
  }
  return (await res.json()) as T
}

/**
 * The `&chains=` query suffix for the chain selector: a comma-separated
 * include-list of chain ids. `null`/empty → no filter (server defaults to all),
 * so unfiltered requests keep their clean URLs and cache keys.
 */
function chainsParam(chains: number[] | null | undefined): string {
  return chains && chains.length ? `&chains=${chains.join(',')}` : ''
}

/** A failed `/api` call, carrying an HTTP status when one was received. */
export class ApiError extends Error {
  readonly status?: number
  constructor(message: string, opts?: { status?: number; cause?: unknown }) {
    super(message, opts?.cause ? { cause: opts.cause } : undefined)
    this.name = 'ApiError'
    this.status = opts?.status
  }
}

/** Every discoverable run, newest first. */
export function getRuns(): Promise<RunSummary[]> {
  return getJson<RunSummary[]>('/api/runs')
}

/** One run's metadata, schema, and verdict. */
/**
 * `?predict=<key>` (or `&predict=`) selecting one `camdl predict` output of a run;
 * empty for the run's default. Never sent in demo mode: the snapshot holds only
 * the default predict.
 */
/** `warmup_pct=<n>&`, or nothing for the run's declared warm-up. */
function warmupParam(warmupPct: WarmupSetting): string {
  return warmupPct == null ? '' : `warmup_pct=${warmupPct}&`
}

function predictParam(predict: string | null | undefined, sep: '?' | '&' = '?'): string {
  return predict && !DEMO ? `${sep}predict=${encodeURIComponent(predict)}` : ''
}

export function getRun(runId: string, predict?: string | null): Promise<RunDetail> {
  return getJson<RunDetail>(`/api/runs/${encodeURIComponent(runId)}${predictParam(predict)}`)
}

/**
 * Doc-labelled posterior summary — the per-row overlay/label payload. `chains`
 * restricts the pool to an include-list of chain ids (drop stuck chains); the
 * quantiles and R̂/ESS then recompute on the retained chains.
 */
export function getPosterior(
  runId: string,
  warmupPct: WarmupSetting,
  chains: number[] | null = null,
): Promise<PosteriorResponse> {
  const id = encodeURIComponent(runId)
  return getJson<PosteriorResponse>(
    `/api/runs/${id}/posterior?${warmupParam(warmupPct)}${chainsParam(chains)}`,
  )
}

/**
 * Row-aligned post-warmup draws — feeds the marginal densities and the
 * pair/corner plot. `max_draws` is capped server-side; the default suits the
 * Posterior tab, while the Pair tab passes a smaller cap for scatter perf.
 */
export function getDraws(
  runId: string,
  warmupPct: WarmupSetting,
  maxDraws = 1200,
  chains: number[] | null = null,
  keepBestPct = 100,
): Promise<DrawsResponse> {
  const id = encodeURIComponent(runId)
  const best = keepBestPct < 100 ? `&keep_best_pct=${keepBestPct}` : ''
  return getJson<DrawsResponse>(
    `/api/runs/${id}/draws?${warmupParam(warmupPct)}max_draws=${maxDraws}${chainsParam(chains)}${best}`,
  )
}

/** A running IF2 fit's current estimates, from each chain's streamed trace. */
export function getIf2Progress(runId: string): Promise<If2ProgressResponse> {
  return getJson<If2ProgressResponse>(`/api/runs/${encodeURIComponent(runId)}/if2-progress`)
}

/** IF2 convergence, gate, particle-health, and dt-check diagnostics. */
export function getIf2Diagnostics(runId: string): Promise<If2DiagnosticsResponse> {
  return getJson<If2DiagnosticsResponse>(
    `/api/runs/${encodeURIComponent(runId)}/if2-diagnostics`,
  )
}

/** An MLE ('scout') fit's point estimate + the result of each start. */
export function getMle(runId: string): Promise<MleResponse> {
  return getJson<MleResponse>(`/api/runs/${encodeURIComponent(runId)}/mle`)
}

/**
 * The fit's sources: the `.camdl` model (the copy archived in the run leaf when
 * present, else read live from its recorded path) and the leaf-archived
 * `fit.toml`, both Pygments-highlighted server-side. Carries the token
 * stylesheet to inject once.
 */
export function getSource(runId: string): Promise<SourceResponse> {
  const id = encodeURIComponent(runId)
  return getJson<SourceResponse>(`/api/runs/${id}/source`)
}

/** Structured model math (`model.render.json`) for the rendered model view. 404s
 * when the run predates the artifact. */
export function getModelRender(runId: string): Promise<ModelRender> {
  const id = encodeURIComponent(runId)
  return getJson<ModelRender>(`/api/runs/${id}/model-render`)
}

/** The compartmental flow graph (`model.graph.json`) for the Model tab's
 * diagram. 404s when the run predates the artifact. */
export function getModelGraph(runId: string): Promise<ModelGraph> {
  const id = encodeURIComponent(runId)
  return getJson<ModelGraph>(`/api/runs/${id}/model-graph`)
}

/** Every forward-simulation run (the `sims/` tree). */
export function getSims(): Promise<SimSummary[]> {
  return getJson<SimSummary[]>('/api/sims')
}

/** A sim's compartment trajectory across its sweep members (members or band),
 * optionally windowed to [tFrom, tTo] (re-thinned within the window). */
export function getSimSeries(
  simId: string,
  state: string | undefined,
  window?: [number, number],
): Promise<SimSeriesResponse> {
  const id = encodeURIComponent(simId)
  const p = new URLSearchParams()
  if (state) p.set('state', state)
  if (window) {
    p.set('t_from', String(window[0]))
    p.set('t_to', String(window[1]))
  }
  const q = p.toString()
  return getJson<SimSeriesResponse>(`/api/sims/${id}/series${q ? `?${q}` : ''}`)
}

/**
 * One stream's posterior-predictive ribbons + observed series. 404s when the
 * stream has no predictive artifact (`camdl predict` hasn't run).
 */
export function getPredictive(
  runId: string,
  stream: string,
  predict?: string | null,
): Promise<PredictiveResponse> {
  const id = encodeURIComponent(runId)
  const s = encodeURIComponent(stream)
  return getJson<PredictiveResponse>(`/api/runs/${id}/predictive/${s}${predictParam(predict)}`)
}

/**
 * Per-parameter, per-chain iteration traces (thinned) for the trace grid — the
 * raw mixing view. `max_points` is capped server-side per chain.
 */
export function getTraces(
  runId: string,
  warmupPct: WarmupSetting,
  maxPoints = 600,
  chains: number[] | null = null,
): Promise<TracesResponse> {
  const id = encodeURIComponent(runId)
  return getJson<TracesResponse>(
    `/api/runs/${id}/traces?${warmupParam(warmupPct)}max_points=${maxPoints}${chainsParam(chains)}`,
  )
}

/**
 * Convergence diagnostics for the run at a given warm-up cutoff: camdl's
 * authoritative verdict (findings) and R̂/ESS where a stage summary exists, else
 * the watcher's live arviz estimate; plus per-chain mixing and the PMMH MAP.
 */
export function getPriorPredictive(
  runId: string,
  stream: string,
  predict?: string | null,
): Promise<PredictiveResponse> {
  const id = encodeURIComponent(runId)
  return getJson<PredictiveResponse>(
    `/api/runs/${id}/prior-predictive/${encodeURIComponent(stream)}${predictParam(predict)}`,
  )
}

export function getPriorPosterior(
  runId: string,
  warmupPct: WarmupSetting,
  chains: number[] | null = null,
): Promise<PriorPosteriorResponse> {
  const id = encodeURIComponent(runId)
  return getJson<PriorPosteriorResponse>(
    `/api/runs/${id}/prior-posterior?${warmupParam(warmupPct)}${chainsParam(chains)}`,
  )
}

export function getDiagnostics(
  runId: string,
  warmupPct: WarmupSetting,
  chains: number[] | null = null,
): Promise<DiagnosticsResponse> {
  const id = encodeURIComponent(runId)
  return getJson<DiagnosticsResponse>(
    `/api/runs/${id}/diagnostics?${warmupParam(warmupPct)}${chainsParam(chains)}`,
  )
}

/** Every scalar generated quantity for a run — the quantities table. */
export function getQuantityScalars(
  runId: string,
  predict?: string | null,
): Promise<QuantityScalarsResponse> {
  const id = encodeURIComponent(runId)
  return getJson<QuantityScalarsResponse>(
    `/api/runs/${id}/quantity-scalars${predictParam(predict)}`,
  )
}

/** One series generated quantity's banded trajectory (a ribbon). */
export function getQuantitySeries(
  runId: string,
  name: string,
  predict?: string | null,
): Promise<QuantitySeriesResponse> {
  const id = encodeURIComponent(runId)
  const n = encodeURIComponent(name)
  return getJson<QuantitySeriesResponse>(
    `/api/runs/${id}/quantity-series/${n}${predictParam(predict)}`,
  )
}

/**
 * Prequential model comparison (elpd / Δelpd / CRPS / PIT) over ≥2 runs that
 * carry a `prequential.json`, via the authoritative `camdl compare`. Optional
 * `baseline` run id; `allowMismatchedHorizon` acknowledges a `T_score` mismatch.
 */
/** Runs that can enter a comparison (they carry a `prequential.json`),
 *  including standalone particle-filter scoring runs the run list omits. */
export function getCompareCandidates(): Promise<CompareCandidates> {
  return getJson<CompareCandidates>('/api/compare/candidates')
}

export function getCompare(
  runIds: string[],
  opts: { baseline?: string; allowMismatchedHorizon?: boolean } = {},
): Promise<CompareResponse> {
  const params = new URLSearchParams()
  for (const id of runIds) params.append('runs', id)
  if (opts.baseline) params.set('baseline', opts.baseline)
  if (opts.allowMismatchedHorizon) params.set('allow_mismatched_horizon', 'true')
  return getJson<CompareResponse>(`/api/compare?${params.toString()}`)
}

/** Every profile-likelihood run under `profiles/` — the Profile selector list. */
export function getProfiles(): Promise<ProfileSummary[]> {
  return getJson<ProfileSummary[]>('/api/profiles')
}

/** One profile-likelihood curve: loglik vs the profiled value, MLE, and 95% CI. */
export function getProfile(baseId: string): Promise<ProfileResponse> {
  return getJson<ProfileResponse>(`/api/profiles/${encodeURIComponent(baseId)}`)
}

/** Disk usage and run inventory for the whole store family. Returns the last
 *  completed walk immediately and starts one in the background if there is
 *  none — a cold walk of a full store is minutes. */
export function getStore(): Promise<StoreResponse> {
  return getJson<StoreResponse>('/api/store')
}

/** Start a fresh walk. A no-op while one is already running; the previous
 *  snapshot keeps being served until the new one lands. */
export async function rescanStore(): Promise<StoreResponse> {
  let res: Response
  try {
    res = await fetch('/api/store/rescan', { method: 'POST' })
  } catch (cause) {
    throw new ApiError('backend not reachable', { cause })
  }
  // Typed like every other failure here, so a caller can tell a 404 (a server
  // older than this route) from a real scan error.
  if (!res.ok) {
    throw new ApiError(`rescan failed (HTTP ${res.status})`, { status: res.status })
  }
  return (await res.json()) as StoreResponse
}
