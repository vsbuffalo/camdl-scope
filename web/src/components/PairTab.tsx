import { useEffect, useMemo, useRef, useState } from 'react'
import { defaultPairObjectives } from '@/lib/pair-defaults'
import { useDraws, usePosterior, useRun } from '@/api/queries'
import { PairPlot, type PriorXlimMode } from '@/components/PairPlot'
import { PairSettings } from '@/components/PairSettings'
import { ChainSelect } from '@/components/ChainSelect'
import { includedChains, type ChainControls } from '@/lib/chains'
import { WarmupControl } from '@/components/WarmupControl'
import { ForestSkeleton, MutedNotice } from '@/components/States'
import { Card } from '@/components/ui/card'
import {
  stillValid,
  toggleInSet,
  usePersisted,
  usePersistedRunSelection,
} from '@/lib/use-persisted'
import { cn } from '@/lib/utils'

// Shares of the draws the "keep best" lens steps through, ranked by
// likelihood over every retained draw before thinning (see `_keep_best`).
// 99 and 98 shave off a few far-off outliers; 1 is the neighbourhood of the
// best draws the sampler found.
const KEEP_BEST_STEPS = [1, 2, 5, 10, 25, 50, 75, 90, 95, 98, 99, 100] as const

// Cap draws for the pair plot: ~N²/2 scatter panels × this many points, so keep
// it lighter than the Posterior tab to stay responsive.
const PAIR_MAX_DRAWS = 800

export function PairTab({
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
}: {
  runId: string
  /** An IF2 run: each point is one iteration of a chain's cooling search, so
   *  there is no warm-up to choose and no posterior summary to overlay. */
  if2?: boolean
} & ChainControls) {
  const [priorXlimMode, setPriorXlimMode] = usePersisted<PriorXlimMode>(
    'pair:xlim-mode',
    'posterior',
  )
  // Splitting each bar by chain makes a stuck chain — one colour owning a
  // region the others never visit — visible without leaving the tab, which a
  // pooled marginal cannot show. Off by default so the corner plot opens on the
  // posterior's shape rather than on a diagnostic; persisted once turned on.
  const [marginalsByChain, setMarginalsByChain] = usePersisted(
    'pair:marginals-by-chain',
    false,
  )
  // Divergences answer a different question from chain mixing, so the view
  // swaps rather than stacks: turning this on drops chain colour entirely and
  // recolours the scatter clean-vs-divergent. Off by default; persisted.
  const [showDivergences, setShowDivergences] = usePersisted(
    'pair:divergences',
    false,
  )
  // Each param is drawn on the scale its MODEL declares: a LogNormal /
  // LogUniform coordinate on log, everything else linear. This is the escape
  // hatch when you want to read them all the same way — it forces linear.
  const [forceLinear, setForceLinear] = usePersisted('pair:force-linear', false)
  // Share of the draws kept, best likelihood first, per run: a display lens
  // for when far-off draws squash the rest, or to look around the best point.
  const [keepBestPct, setKeepBestPct] = usePersisted<number>(
    `pair:keep-best:${runId}`,
    100,
  )
  const run = useRun(runId)
  const chains = includedChains({ chainIds, excludedChains })
  const draws = useDraws(runId, warmupPct, PAIR_MAX_DRAWS, chains, keepBestPct)
  // The posterior summary carries each param's `#'` docs (symbol, description,
  // reference), which every run needs, and the diagonal medians, which an IF2
  // run must not show (its points are a cooling search, not a posterior);
  // PairPlot drops the medians when `if2`.
  const posterior = usePosterior(runId, warmupPct, chains)

  const groups = run.data?.groups

  // Which params are plotted, and which objective columns join the grid as
  // extra rows. Both name things that exist only in THIS run, so they are
  // remembered per run and filtered on load against what the run still has —
  // choosing what to look at is work, and it should not be undone by visiting
  // another tab. Absent a stored choice, fall back to the run's recommended
  // set (scalars + hyperparams; family leaves hidden) once it arrives.
  const [storedSelection, setStoredSelection] = usePersistedRunSelection(
    runId,
    'pair:params',
  )
  const [storedTargets, setStoredTargets] = usePersistedRunSelection(
    runId,
    'pair:objectives',
  )
  const [selection, setSelectionState] = useState<Set<string>>(() => new Set())
  const [targets, setTargetsState] = useState<Set<string>>(() => new Set())
  const setSelection = (v: Set<string>) => {
    setSelectionState(v)
    setStoredSelection(v)
  }
  const setTargets = (v: Set<string>) => {
    setTargetsState(v)
    setStoredTargets(v)
  }
  const initedRun = useRef<string | null>(null)
  useEffect(() => {
    if (!groups || !draws.data || initedRun.current === runId) return
    const objs = draws.data.objectives ?? []
    const params = draws.data.params ?? []
    setSelectionState(
      stillValid(storedSelection, params) ?? new Set(groups.default_selection),
    )
    setTargetsState(
      stillValid(storedTargets, objs) ??
        new Set(defaultPairObjectives(objs)),
    )
    initedRun.current = runId
  }, [groups, draws.data, runId, storedSelection, storedTargets])

  const keepIdx = Math.max(
    0,
    KEEP_BEST_STEPS.indexOf(keepBestPct as (typeof KEEP_BEST_STEPS)[number]),
  )
  const stepKeep = (dir: 1 | -1) =>
    setKeepBestPct(
      KEEP_BEST_STEPS[Math.max(0, Math.min(KEEP_BEST_STEPS.length - 1, keepIdx + dir))],
    )
  const best = draws.data?.best ?? null
  // The lens needs a likelihood column to rank by; offer it only when the run
  // has one (the same preference order as the server's).
  const rankable = (draws.data?.objectives ?? []).some((o) =>
    ['obs_ll', 'log_likelihood', 'log_posterior', 'if2_perturbed_loglik'].includes(o),
  )

  const objectives = draws.data?.objectives ?? []
  // `null` means this sampler reports no divergence column at all — distinct
  // from 0, which means it reports one and nothing diverged.
  const nDivergent = draws.data?.n_divergent_draws ?? null
  const shownDivergent = useMemo(
    () => (draws.data?.divergent ?? []).filter(Boolean).length,
    [draws.data],
  )
  // Render the selected variables: estimated params first, then the checked
  // objective targets, in wire order. The pair plot handles objective columns
  // as ordinary variables.
  const visibleParams = useMemo(() => {
    if (!draws.data) return []
    return [
      ...draws.data.params.filter((p) => selection.has(p)),
      ...draws.data.objectives.filter((o) => targets.has(o)),
    ]
  }, [draws.data, selection, targets])

  // Only the derived-log params actually on screen — the control is pointless
  // (and its hint misleading) when none of them is selected.
  const derivedLog = useMemo(
    () => (draws.data?.log_scale ?? []).filter((p) => visibleParams.includes(p)),
    [draws.data, visibleParams],
  )
  const logParams = forceLinear ? [] : derivedLog

  // Any visible param carrying a prior curve → the breadth toggle is meaningful.
  const anyPrior = useMemo(
    () =>
      visibleParams.some(
        (p) => (draws.data?.prior_density?.[p]?.x.length ?? 0) > 1,
      ),
    [visibleParams, draws.data],
  )

  return (
    <Card
      className={cn(
        'overflow-hidden transition-opacity',
        draws.isPlaceholderData && 'opacity-60',
      )}
    >
      {if2 && (
        <p className="border-b border-hairline bg-accent-surface px-3 py-1.5 text-[11px] leading-snug text-muted">
          Each point is one iteration of one chain's IF2 search: the filter's mean
          of each parameter at that iteration. The cloud traces the path of a
          cooling search, so read it for where the chains go and whether they meet,
          not as a posterior or a confidence region. The log-likelihood available
          to pair against is the perturbed in-run value (if2_perturbed_loglik).
        </p>
      )}
      <WarmupControl
        value={warmupPct}
        declaredPct={warmupDeclaredPct}
        onChange={onWarmupPct}
        cutoff={if2 ? (draws.data?.warmup_cutoff ?? null) : (posterior.data?.warmup_cutoff ?? draws.data?.warmup_cutoff ?? null)}
        nTail={if2 ? null : (posterior.data?.n_tail ?? null)}
        noBurnIn={if2}
      />

      {!if2 && draws.data?.all_warmup && (
        <p className="border-t border-hairline bg-accent-surface px-3 py-1.5 text-[11px] leading-snug text-muted">
          <span className="font-medium text-ink">Still in burn-in.</span> These are warm-up draws,
          all before the declared burn-in of {draws.data.warmup_cutoff}: they show where the chains
          are and how they move, not the posterior.
        </p>
      )}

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

      {groups && (
        <PairSettings
          groups={groups}
          selection={selection}
          onChange={setSelection}
        />
      )}

      {/* Objective targets (log_posterior, obs_ll, …) join the grid as extra
          rows — their own control, not buried in the ⚙ params panel. On a PGAS
          fit log_posterior is the COMPLETE-DATA log posterior (path-dominated);
          obs_ll is the data-fit term to pair params against. */}
      {objectives.length > 0 && (
        <div className="flex flex-wrap items-baseline gap-x-3 gap-y-1 border-b border-hairline px-3 py-2">
          <span className="text-[10px] font-medium uppercase tracking-wider text-faint">
            Objectives
          </span>
          <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
            {objectives.map((name) => {
              const on = targets.has(name)
              return (
                <label
                  key={name}
                  className="flex cursor-pointer items-center gap-1.5 font-mono text-xs"
                >
                  <input
                    type="checkbox"
                    checked={on}
                    onChange={() =>
                      setTargets(new Set(toggleInSet(targets, name)))
                    }
                    className="size-3 accent-ink-dim"
                  />
                  <span className={on ? 'text-ink' : 'text-muted'}>
                    {name}
                  </span>
                </label>
              )
            })}
          </div>
        </div>
      )}

      {draws.isPending && <ForestSkeleton rows={3} />}

      {draws.isError && (
        <MutedNotice
          bordered={false}
          title={if2 ? "Couldn't load the iterations" : "Couldn't load the draws"}
          detail={
            if2
              ? 'The backend returned an error for this run. It may still be starting up.'
              : 'The backend returned an error for this run. It may still be warming up.'
          }
        />
      )}

      {draws.data && draws.data.n_draws === 0 && (
        <MutedNotice
          bordered={false}
          title={if2 ? 'No iterations yet' : 'No posterior draws yet'}
          detail={
            if2
              ? "This run hasn't recorded any iterations yet. Check back once the cooling search starts."
              : "This run hasn't produced post-warmup draws. Check back once it has sampled past the cutoff."
          }
        />
      )}

      {draws.data && draws.data.n_draws > 0 && (
        <div className="p-3">
          <div className="mb-2 flex flex-wrap items-center gap-x-4 gap-y-2">
            {anyPrior && (
              <div className="flex items-center gap-2">
                <span className="font-mono text-[10px] uppercase tracking-wide text-faint">
                  x-axis
                </span>
                <XlimToggle value={priorXlimMode} onChange={setPriorXlimMode} if2={if2} />
              </div>
            )}
            {(rankable || best) && (
              <div
                className="flex items-center gap-1 font-mono text-[11px] text-faint"
                title="keep only this share of the draws, highest likelihood first, ranked over every retained draw of the chains shown before thinning. Display only: R̂, ESS, the forest and the overlaid medians use every draw."
              >
                <span>keep best</span>
                <button
                  type="button"
                  aria-label="keep fewer, better draws"
                  disabled={keepIdx === 0}
                  onClick={() => stepKeep(-1)}
                  className="rounded-sm border border-line px-1.5 leading-4 text-body-dim transition-colors hover:bg-sunken disabled:opacity-40"
                >
                  −
                </button>
                <span className="w-9 text-center tabular-nums text-body">
                  {keepBestPct}%
                </span>
                <button
                  type="button"
                  aria-label="keep more draws"
                  disabled={keepIdx === KEEP_BEST_STEPS.length - 1}
                  onClick={() => stepKeep(1)}
                  className="rounded-sm border border-line px-1.5 leading-4 text-body-dim transition-colors hover:bg-sunken disabled:opacity-40"
                >
                  +
                </button>
                {best && (
                  <span className="text-warn">
                    {best.objective} ≥ {best.cutoff.toPrecision(6)}:{' '}
                    {best.n_kept.toLocaleString()} of {best.n_pool.toLocaleString()} draws
                    {best.n_distinct < best.n_kept && (
                      <>
                        {' '}
                        ({best.n_distinct.toLocaleString()} distinct
                        {best.n_distinct === 1 ? ' vector, repeated' : ''})
                      </>
                    )}
                    {best.n_kept > PAIR_MAX_DRAWS && (
                      <>, {draws.data.n_draws} plotted</>
                    )}
                  </span>
                )}
              </div>
            )}
            <label className="flex cursor-pointer items-center gap-1.5 font-mono text-[11px]">
              <input
                type="checkbox"
                checked={marginalsByChain}
                onChange={() => setMarginalsByChain(!marginalsByChain)}
                className="size-3 accent-ink-dim"
              />
              <span
                className={
                  marginalsByChain ? 'text-ink' : 'text-muted'
                }
              >
                marginals by chain
              </span>
            </label>
            {/* Log axes are derived, so this appears only when the derivation
                actually fired on a visible param — otherwise it would be a
                control with nothing to undo. */}
            {derivedLog.length > 0 && (
              <label className="flex cursor-pointer items-center gap-1.5 font-mono text-[11px]">
                <input
                  type="checkbox"
                  checked={forceLinear}
                  onChange={() => setForceLinear(!forceLinear)}
                  className="size-3 accent-ink-dim"
                />
                <span
                  className={forceLinear ? 'text-ink' : 'text-muted'}
                >
                  linear axes
                </span>
                {/* A count, not a list: the model scale applies to every
                    multiplicative coordinate, so naming them all would be a
                    paragraph on a wide fit. */}
                <span className="text-faint">
                  ({derivedLog.length} of {visibleParams.length} on log)
                </span>
              </label>
            )}
            {/* Only offered when the sampler actually reports divergences: an
                MH/ODE fit writes no such column, and an absent control is
                honest where an always-empty one would read as "none". */}
            {nDivergent != null && (
              <label className="flex cursor-pointer items-center gap-1.5 font-mono text-[11px]">
                <input
                  type="checkbox"
                  checked={showDivergences}
                  onChange={() => setShowDivergences(!showDivergences)}
                  className="size-3 accent-notice-solid"
                />
                <span
                  className={
                    showDivergences ? 'text-ink' : 'text-muted'
                  }
                >
                  divergences
                </span>
                <span className="text-faint">
                  ({nDivergent.toLocaleString()})
                </span>
              </label>
            )}
          </div>
          {showDivergences && nDivergent != null && (
            <p className="mb-2 text-[10px] leading-snug text-faint">
              {shownDivergent.toLocaleString()} of the{' '}
              {draws.data.n_draws.toLocaleString()} plotted draws diverged
              {draws.data.n_draws > 0 && (
                <> ({Math.round((100 * shownDivergent) / draws.data.n_draws)}%)</>
              )}
              ; {nDivergent.toLocaleString()} diverged across all retained draws.
              Both colours are thinned at the same rate, so their relative
              density is the sample's own — read whether the orange sits{' '}
              <em>somewhere the grey does not</em>, not how much of it there is.
            </p>
          )}
          <PairPlot
            draws={draws.data}
            posterior={posterior.data}
            params={visibleParams}
            priorXlimMode={priorXlimMode}
            marginalsByChain={marginalsByChain}
            showDivergences={showDivergences}
            logParams={logParams}
            if2={if2}
          />
        </div>
      )}
    </Card>
  )
}

/** Segmented control: fit each axis to the posterior (or IF2 trace), or widen
 *  it to show the prior's breadth (the posterior then reads as a spike inside
 *  the prior). */
function XlimToggle({
  value,
  onChange,
  if2 = false,
}: {
  value: PriorXlimMode
  onChange: (m: PriorXlimMode) => void
  if2?: boolean
}) {
  const opts: { v: PriorXlimMode; label: string }[] = [
    { v: 'posterior', label: if2 ? 'fit to trace' : 'fit to posterior' },
    { v: 'prior', label: 'show prior breadth' },
  ]
  return (
    <div className="inline-flex border border-line">
      {opts.map((o, i) => (
        <button
          key={o.v}
          type="button"
          onClick={() => onChange(o.v)}
          aria-pressed={value === o.v}
          className={cn(
            'px-2 py-0.5 font-mono text-[11px] transition-colors',
            i > 0 && 'border-l border-line',
            value === o.v
              ? 'bg-inverse text-on-inverse'
              : 'text-muted hover:text-ink-dim',
          )}
        >
          {o.label}
        </button>
      ))}
    </div>
  )
}
