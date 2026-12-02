import { useEffect, useMemo, useRef, useState } from 'react'
import { useQueryClient } from '@tanstack/react-query'
import type { FitFamily, RunDetail, RunSummary } from '@/api/client'
import { useRun, useRuns } from '@/api/queries'
import { RunBar } from '@/components/RunBar'
import { PosteriorTab } from '@/components/PosteriorTab'
import { PriorTab } from '@/components/PriorTab'
import { EstimateTab } from '@/components/EstimateTab'
import { StartsTab } from '@/components/StartsTab'
import { PairTab } from '@/components/PairTab'
import { PredictiveTab } from '@/components/PredictiveTab'
import { QuantitiesTab } from '@/components/QuantitiesTab'
import { TracesTab } from '@/components/TracesTab'
import { DiagnosticsTab } from '@/components/DiagnosticsTab'
import { If2DiagnosticsTab } from '@/components/If2DiagnosticsTab'
import { SourceTab } from '@/components/SourceTab'
import { ForestSkeleton, MutedNotice } from '@/components/States'
import { Card } from '@/components/ui/card'
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@/components/ui/tabs'
import { DEMO } from '@/lib/demo'
import { excludedChainsKey, loadJson, saveJson, warmupKey } from '@/lib/persist'
import {
  readDeepLink,
  resolveRunToken,
  writeDeepLink,
  type RunResolution,
} from '@/lib/deeplink'
import type { ChainControls, WarmupSetting } from '@/lib/chains'

/** Per-run queries whose contents grow while a fit is live (unlike static
 *  model/source artifacts or endpoints that carry their own refetchInterval). */
const LIVE_RUN_QUERY_KEYS = new Set([
  'run',
  'posterior',
  'draws',
  'traces',
  'diagnostics',
  'prior-posterior',
])

/** Map legacy tab names to their current values (`restarts` → `starts`). */
function normalizeTab(tab: string): string {
  return tab === 'restarts' ? 'starts' : tab
}

/** Remembered tab for a fit family, falling back to pre-family storage keys. */
function loadFamilyTab(family: FitFamily, fallback: string): string {
  const saved = loadJson<string | null>(`explore:tab:${family}`, null)
  if (saved) return normalizeTab(saved)
  const legacyKey = family === 'posterior' ? 'explore:tab' : 'explore:mle-tab'
  const legacy = loadJson<string | null>(legacyKey, null)
  return normalizeTab(legacy ?? fallback)
}

/** The chain and warm-up controls shared across tabs that read per-chain draws
 *  or traces (posterior fits and IF2's Traces/Pair tabs). Keyed per run via
 *  `<ResultsTabs key={run.run_id} />` so state initializes synchronously from
 *  localStorage on the first render of a new run with no stale-state flash. */
function useChainControls(
  run: RunSummary,
  detail: RunDetail | undefined,
  enabled: boolean,
): ChainControls {
  // Chain exclusion and warm-up are both properties of the RUN — a stuck chain
  // is stuck everywhere, and how much of a chain is burn-in is a fact about the
  // sampling, not about the view looking at it. Both are shared across the
  // Posterior / Prior / Pair / Traces / Diagnostics tabs and persisted per run,
  // so a cutoff chosen while reading the traces is the cutoff the forest and
  // the diagnostics then summarise. Held per tab, they disagreed silently: two
  // tabs reporting different R̂ for one fit, neither saying which draws it used.
  //
  // Use the run's REAL chain ids (camdl numbers from 0) — synthesizing ids
  // would mislabel the checkboxes whenever a chain is missing from the run, and
  // an id that is not a real chain could never match the include-list sent to
  // the backend.
  const chainIds = useMemo(
    () => (enabled ? [...run.chain_ids].sort((a, b) => a - b) : []),
    [enabled, run.chain_ids],
  )
  const [excludedChains, setExcludedChains] = useState<Set<number>>(() =>
    enabled
      ? new Set(loadJson(excludedChainsKey(run.run_id), [] as number[]))
      : new Set(),
  )
  const commitExcluded = (next: Set<number>) => {
    saveJson(excludedChainsKey(run.run_id), [...next])
    return next
  }
  const onToggleChain = (id: number) =>
    setExcludedChains((prev) => {
      const next = new Set(prev)
      if (next.has(id)) next.delete(id)
      else next.add(id)
      return commitExcluded(next)
    })
  const onResetChains = () => setExcludedChains(commitExcluded(new Set()))
  const onSetExcludedChains = (next: Set<number>) =>
    setExcludedChains(commitExcluded(new Set(next)))

  // `null` until the user moves the slider: the run's declared warm-up, which
  // is the cutoff camdl's own numbers use.
  const [warmupPct, setWarmupPct] = useState<WarmupSetting>(() =>
    enabled ? loadJson<WarmupSetting>(warmupKey(run.run_id), null) : null,
  )
  const onWarmupPct = (pct: WarmupSetting) => {
    saveJson(warmupKey(run.run_id), pct)
    setWarmupPct(pct)
  }

  return {
    chainIds,
    excludedChains,
    onToggleChain,
    onResetChains,
    onSetExcludedChains,
    deadChainIds: detail?.dead_chain_ids ?? [],
    frozenChainIds: detail?.frozen_chain_ids ?? [],
    warmupPct,
    onWarmupPct,
    warmupDeclaredPct: detail?.declared_warmup_pct ?? null,
  }
}

/** The single-fit tab grid — the inner navigation level of the Explore
 *  workspace. Driven by the run's backend-declared `capabilities` so posterior,
 *  IF2, and optimizer fits share one layout and reading order. */
function ResultsTabs({
  run,
  initialTab,
  linkFailed = false,
}: {
  run: RunSummary
  initialTab?: string
  linkFailed?: boolean
}) {
  const detail = useRun(run.run_id)
  const capabilities = detail.data?.capabilities ?? run.capabilities
  const family = detail.data?.fit_family ?? run.fit_family
  const isIf2 = family === 'if2'

  const needsChainControls =
    capabilities.traces ||
    capabilities.pair ||
    capabilities.posterior ||
    (capabilities.diagnostics && family === 'posterior')
  const chainProps = useChainControls(run, detail.data, needsChainControls)

  // Ordered as a fit is actually read: point/posterior estimates, multi-start
  // landscape, prior-to-posterior shift, joint geometry, iteration traces,
  // diagnostics, predict-derived outputs, then the model itself as reference.
  const tabs = useMemo(
    () => [
      ...(capabilities.posterior ? [{ value: 'posterior', label: 'Posterior' }] : []),
      ...(capabilities.estimate ? [{ value: 'estimate', label: 'Estimate' }] : []),
      ...(capabilities.starts ? [{ value: 'starts', label: 'Starts' }] : []),
      ...(capabilities.prior ? [{ value: 'prior', label: 'Prior' }] : []),
      ...(capabilities.pair ? [{ value: 'pair', label: 'Pair' }] : []),
      ...(capabilities.traces ? [{ value: 'traces', label: 'Traces' }] : []),
      ...(capabilities.diagnostics ? [{ value: 'diagnostics', label: 'Diagnostics' }] : []),
      ...(capabilities.predictive ? [{ value: 'predictive', label: 'Predictive' }] : []),
      ...(capabilities.quantities ? [{ value: 'quantities', label: 'Quantities' }] : []),
      ...(capabilities.model ? [{ value: 'source', label: 'Model' }] : []),
    ],
    [capabilities],
  )

  const defaultTab = tabs[0]?.value ?? 'source'

  // Persist tab choice per fit family; honour an explicit initial deep-link
  // `?tab=` on mount, and fall back cleanly when a stored tab isn't available
  // on this run so we never land on an empty panel.
  const [tab, setTab] = useState<string>(() =>
    initialTab ? normalizeTab(initialTab) : loadFamilyTab(family, defaultTab),
  )
  const activeTab = tabs.some((t) => t.value === tab) ? tab : defaultTab

  const onTab = (v: string) => {
    saveJson(`explore:tab:${family}`, v)
    writeDeepLink({ tab: v })
    setTab(v)
  }

  // Keep `?tab=` in sync with what is actually shown — e.g. switching from a
  // Bayesian `?tab=diagnostics` to an optimizer run rewrites `?tab=estimate`.
  // Wait for `detail` before overwriting `?tab=quantities`, since `quantities`
  // capability is only finalised once `RunDetail` arrives.
  useEffect(() => {
    if (linkFailed) return
    if (tab === 'quantities' && detail.isPending) return
    if (readDeepLink().tab !== activeTab) {
      writeDeepLink({ tab: activeTab })
    }
  }, [activeTab, linkFailed, tab, detail.isPending])

  return (
    <Tabs value={activeTab} onValueChange={onTab} className="w-full">
      <TabsList>
        {tabs.map((t) => (
          <TabsTrigger key={t.value} value={t.value}>
            {t.label}
          </TabsTrigger>
        ))}
      </TabsList>

      {capabilities.posterior && (
        <TabsContent value="posterior">
          <PosteriorTab runId={run.run_id} {...chainProps} />
        </TabsContent>
      )}
      {capabilities.estimate && (
        <TabsContent value="estimate">
          <EstimateTab runId={run.run_id} status={run.status} />
        </TabsContent>
      )}
      {capabilities.starts && (
        <TabsContent value="starts">
          <StartsTab runId={run.run_id} status={run.status} />
        </TabsContent>
      )}
      {capabilities.prior && (
        <TabsContent value="prior">
          <PriorTab runId={run.run_id} {...chainProps} />
        </TabsContent>
      )}
      {capabilities.pair && (
        <TabsContent value="pair">
          <PairTab runId={run.run_id} if2={isIf2} {...chainProps} />
        </TabsContent>
      )}
      {capabilities.traces && (
        <TabsContent value="traces">
          <TracesTab runId={run.run_id} if2={isIf2} {...chainProps} />
        </TabsContent>
      )}
      {capabilities.diagnostics && (
        <TabsContent value="diagnostics">
          {isIf2 ? (
            <If2DiagnosticsTab
              runId={run.run_id}
              status={run.status}
              calendar={detail.data?.calendar}
            />
          ) : (
            <DiagnosticsTab
              runId={run.run_id}
              calendar={detail.data?.calendar}
              {...chainProps}
            />
          )}
        </TabsContent>
      )}
      {capabilities.predictive && (
        <TabsContent value="predictive">
          <PredictiveTab runId={run.run_id} />
        </TabsContent>
      )}
      {capabilities.quantities && (
        <TabsContent value="quantities">
          <QuantitiesTab runId={run.run_id} />
        </TabsContent>
      )}
      {capabilities.model && (
        <TabsContent value="source">
          <SourceTab runId={run.run_id} />
        </TabsContent>
      )}
    </Tabs>
  )
}

/**
 * Explore one fit: a run selector + its identity ticker over the six-tab
 * single-fit viewer. Owns run discovery and selection — the Compare workspace
 * owns its own (multi-)selection independently.
 */
export function ExploreWorkspace() {
  const { data, isPending, isError } = useRuns()
  const runs = data ?? []

  // Where a page load lands, decided ONCE per mount and then frozen.
  //
  // Reloading is how a just-launched fit gets looked at, so a load opens the
  // newest still-sampling run — `runs` is sorted newest-first, so the first
  // live one IS the newest. Failing that it reopens whatever was last in view,
  // and failing that the newest run in the store.
  //
  // Frozen in a ref rather than recomputed, because `runs` is repolled: a fit
  // starting while someone is reading would otherwise move them off the run
  // they are on, taking its per-run warm-up and chain exclusions with it. The
  // jump is a load-time decision, never a live one.
  const lastViewed = useRef<string | undefined>(
    loadJson<string | undefined>('explore:run', undefined),
  )
  // A `?run=` token (and optional initial `?tab=`), frozen at mount for the
  // same reason as the landing choice: the URL is rewritten as the reader
  // navigates, so re-reading it later would make the link follow them instead
  // of the other way round.
  const linkToken = useRef<string | undefined>(readDeepLink().run)
  const linkTab = useRef<string | undefined>(readDeepLink().tab)
  // Picking a fit by hand answers a link that could not be followed.
  const [linkDismissed, setLinkDismissed] = useState(false)
  const linkResolution: RunResolution | null = useMemo(
    () =>
      linkToken.current && !linkDismissed && runs.length > 0
        ? resolveRunToken(linkToken.current, runs)
        : null,
    [runs, linkDismissed],
  )
  const linkFailed = linkResolution !== null && linkResolution.kind !== 'ok'

  const landing = useRef<string | undefined>(undefined)
  if (landing.current === undefined && runs.length > 0) {
    // A link naming a fit is an instruction, and it outranks every default —
    // including the newest live run, which is what a reload would otherwise
    // open. When the token resolves to nothing the landing falls through to the
    // usual choice, and the notice below says which link failed: quietly
    // opening a different fit than the link named is the one outcome the reader
    // could not detect.
    landing.current =
      (linkResolution?.kind === 'ok' ? linkResolution.runId : undefined) ??
      runs.find((r) => r.status === 'running' || r.status === 'warming')
        ?.run_id ??
      runs.find((r) => r.run_id === lastViewed.current)?.run_id ??
      // An id remembered from before its folder held several runs.
      runs.find((r) => r.folder === lastViewed.current && r.folder_default)?.run_id ??
      runs[0]?.run_id
  }

  // An explicit pick outranks the landing choice for the rest of the session,
  // and is dropped if that run leaves the store.
  const [pickedId, setPickedId] = useState<string | undefined>(undefined)
  const selectedId =
    pickedId && runs.some((r) => r.run_id === pickedId)
      ? pickedId
      : landing.current
  const selected = runs.find((r) => r.run_id === selectedId)

  // Persist whatever is actually in view — the landing choice counts. Writing
  // only on an explicit pick left storage holding the run auto-selected on the
  // very first visit, forever: the save was gated on the stored id differing
  // from the open one, which after a manual pick it never does.
  useEffect(() => {
    if (!selectedId) return
    lastViewed.current = selectedId
    saveJson('explore:run', selectedId)
    // Keep the address bar pointing at what is actually on screen, so the URL
    // is always the link to hand over — no "share" mode to remember to enter.
    //
    // Except while a link could not be followed: the fallback run is loaded but
    // deliberately not shown, and writing it here would leave the address bar
    // naming a fit the reader is not looking at — which is the one thing this
    // whole feature exists to prevent. The unresolved token stays in the URL, so
    // a reload reproduces the same message rather than quietly opening the
    // fallback.
    if (linkFailed) return
    writeDeepLink({ run: selectedId })
  }, [selectedId, linkFailed])

  // Live monitoring: while the open run is still sampling, refresh its data (and
  // the run list, for the progress blurb) on a short interval so the tabs track
  // the fit instead of freezing at load. Finished runs don't poll.
  const queryClient = useQueryClient()
  const liveId =
    selected && (selected.status === 'running' || selected.status === 'warming')
      ? selected.run_id
      : undefined
  useEffect(() => {
    if (DEMO || !liveId) return
    const t = setInterval(() => {
      if (typeof document !== 'undefined' && document.hidden) return
      queryClient.invalidateQueries({ queryKey: ['runs'] })
      queryClient.invalidateQueries({
        predicate: (q) =>
          Array.isArray(q.queryKey) &&
          typeof q.queryKey[0] === 'string' &&
          LIVE_RUN_QUERY_KEYS.has(q.queryKey[0]) &&
          q.queryKey[1] === liveId,
      })
    }, 5000)
    return () => clearInterval(t)
  }, [liveId, queryClient])

  return (
    <div>
      <RunBar
        runs={runs}
        value={selected?.run_id}
        onChange={(id) => {
          linkTab.current = undefined
          setLinkDismissed(true)
          setPickedId(id)
        }}
        loading={isPending}
        error={isError}
      />

      {isError ? (
        <MutedNotice
          title="Backend not reachable"
          detail="Couldn't reach /api. Is camdl-scope running and serving this store?"
        />
      ) : isPending ? (
        <Card className="overflow-hidden">
          <ForestSkeleton />
        </Card>
      ) : runs.length === 0 ? (
        <MutedNotice
          title="No runs found"
          detail="This store has no discoverable fits yet."
        />
      ) : linkFailed ? (
        <MutedNotice
          title={
            linkResolution?.kind === 'ambiguous'
              ? `"${linkToken.current}" matches ${linkResolution.matches.length} fits`
              : `No fit in this store matches "${linkToken.current}"`
          }
          detail={
            linkResolution?.kind === 'ambiguous'
              ? 'Add the hash to say which one — the run id under the selector is the exact form.'
              : 'It may have been pruned, or this watcher may be serving a different store. Pick a fit above.'
          }
        />
      ) : selected ? (
        <ResultsTabs
          key={selected.run_id}
          run={selected}
          initialTab={linkTab.current}
          linkFailed={linkFailed}
        />
      ) : null}
    </div>
  )
}
