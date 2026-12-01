import { useEffect, useMemo, useRef, useState } from 'react'
import { useQueryClient } from '@tanstack/react-query'
import type { RunSummary } from '@/api/client'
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
import { SourceTab } from '@/components/SourceTab'
import { ForestSkeleton, MutedNotice } from '@/components/States'
import { Card } from '@/components/ui/card'
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@/components/ui/tabs'
import { excludedChainsKey, loadJson, saveJson, warmupKey } from '@/lib/persist'
import {
  readDeepLink,
  resolveRunToken,
  writeDeepLink,
  type RunResolution,
} from '@/lib/deeplink'
import type { WarmupSetting } from '@/lib/chains'

/** The single-fit tab grid — the inner navigation level of the Explore
 *  workspace. Its tab set depends on the fit *kind*: a posterior (sampling) fit
 *  gets the forest/traces/diagnostics view; an MLE ('scout') fit gets the
 *  point-estimate + starts view. Both reuse the Source (and Quantities) tabs. */
function ResultsTabs({ run }: { run: RunSummary }) {
  return run.fit_kind === 'mle' ? (
    <MleTabs run={run} />
  ) : (
    <PosteriorTabs run={run} />
  )
}

const NO_CHAINS: Set<number> = new Set()
const noop = () => {}

/** MLE fit view: the point estimate and the multi-start diagnostic. */
/** IF2 has no warm-up and its chains are restarts, not replicates to exclude
 *  from a pool: the chain and warm-up controls the Bayesian tabs take stay
 *  inert for its Traces and Pair tabs. */
function if2ChainProps(run: RunSummary) {
  return {
    chainIds: [...run.chain_ids].sort((a, b) => a - b),
    excludedChains: NO_CHAINS,
    onToggleChain: noop,
    onResetChains: noop,
    onSetExcludedChains: noop,
    deadChainIds: [],
    frozenChainIds: [],
    warmupPct: null,
    onWarmupPct: noop,
    warmupDeclaredPct: null,
  }
}

function MleTabs({ run }: { run: RunSummary }) {
  const detail = useRun(run.run_id)
  const hasQuantities = (detail.data?.available_quantities?.length ?? 0) > 0

  const tabs = [
    { value: 'estimate', label: 'Estimate' },
    { value: 'starts', label: 'Starts' },
    ...(run.algorithm === 'if2'
      ? [
          { value: 'traces', label: 'Traces' },
          { value: 'pair', label: 'Pair' },
        ]
      : []),
    ...(hasQuantities ? [{ value: 'quantities', label: 'Quantities' }] : []),
    { value: 'source', label: 'Model' },
  ]
  // `restarts` is the tab's former name; links and saved choices made under it
  // open the Starts tab.
  const [tab, setTab] = useState<string>(() => {
    const t = readDeepLink().tab ?? loadJson('explore:mle-tab', 'estimate')
    return t === 'restarts' ? 'starts' : t
  })
  const activeTab = tabs.some((t) => t.value === tab) ? tab : 'estimate'
  const onTab = (v: string) => {
    saveJson('explore:mle-tab', v)
    writeDeepLink({ tab: v })
    setTab(v)
  }

  return (
    <Tabs value={activeTab} onValueChange={onTab} className="w-full">
      <TabsList>
        {tabs.map((t) => (
          <TabsTrigger key={t.value} value={t.value}>
            {t.label}
          </TabsTrigger>
        ))}
      </TabsList>
      <TabsContent value="estimate">
        <EstimateTab runId={run.run_id} status={run.status} />
      </TabsContent>
      <TabsContent value="starts">
        <StartsTab runId={run.run_id} status={run.status} />
      </TabsContent>
      {run.algorithm === 'if2' && (
        <>
          <TabsContent value="traces">
            <TracesTab runId={run.run_id} if2 {...if2ChainProps(run)} />
          </TabsContent>
          <TabsContent value="pair">
            <PairTab runId={run.run_id} if2 {...if2ChainProps(run)} />
          </TabsContent>
        </>
      )}
      {hasQuantities && (
        <TabsContent value="quantities">
          <QuantitiesTab runId={run.run_id} />
        </TabsContent>
      )}
      <TabsContent value="source">
        <SourceTab runId={run.run_id} />
      </TabsContent>
    </Tabs>
  )
}

/** Posterior (sampling) fit view: the forest, pair, traces, diagnostics tabs. */
function PosteriorTabs({ run }: { run: RunSummary }) {
  const detail = useRun(run.run_id)
  const hasQuantities =
    (detail.data?.available_quantities?.length ?? 0) > 0

  // Chain exclusion and warm-up are both properties of the RUN — a stuck chain
  // is stuck everywhere, and how much of a chain is burn-in is a fact about the
  // sampling, not about the view looking at it. Both are shared across the
  // Posterior / Prior / Pair / Traces / Diagnostics tabs and persisted per run,
  // so a cutoff chosen while reading the traces is the cutoff the forest and
  // the diagnostics then summarise. Held per tab, they disagreed silently: two
  // tabs reporting different R̂ for one fit, neither saying which draws it used.
  // Persisted per run and reloaded on a run switch, so a page reload (or coming
  // back to a run later) keeps the chains you dropped. `excluded` empty = all in.
  //
  // Use the run's REAL chain ids (camdl numbers from 0) — synthesizing ids
  // would mislabel the checkboxes whenever a chain is missing from the run, and
  // an id that is not a real chain could never match the include-list sent to
  // the backend.
  const chainIds = useMemo(
    () => [...run.chain_ids].sort((a, b) => a - b),
    [run.chain_ids],
  )
  const [excludedChains, setExcludedChains] = useState<Set<number>>(
    () => new Set(loadJson(excludedChainsKey(run.run_id), [] as number[])),
  )
  useEffect(() => {
    setExcludedChains(new Set(loadJson(excludedChainsKey(run.run_id), [] as number[])))
  }, [run.run_id])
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
    loadJson<WarmupSetting>(warmupKey(run.run_id), null),
  )
  useEffect(() => {
    setWarmupPct(loadJson<WarmupSetting>(warmupKey(run.run_id), null))
  }, [run.run_id])
  const onWarmupPct = (pct: WarmupSetting) => {
    saveJson(warmupKey(run.run_id), pct)
    setWarmupPct(pct)
  }

  const chainProps = {
    chainIds,
    excludedChains,
    onToggleChain,
    onResetChains,
    onSetExcludedChains,
    deadChainIds: detail.data?.dead_chain_ids ?? [],
    frozenChainIds: detail.data?.frozen_chain_ids ?? [],
    warmupPct,
    onWarmupPct,
    warmupDeclaredPct: detail.data?.declared_warmup_pct ?? null,
  }

  // Ordered as a fit is actually read: the estimates, what the data did to the
  // priors, how the parameters interact, what the chains did, whether any of it
  // can be trusted — then the predict-derived outputs, then the model itself as
  // the reference you drop back to.
  const tabs = [
    { value: 'posterior', label: 'Posterior' },
    { value: 'prior', label: 'Prior' },
    { value: 'pair', label: 'Pair' },
    { value: 'traces', label: 'Traces' },
    { value: 'diagnostics', label: 'Diagnostics' },
    { value: 'predictive', label: 'Predictive' },
    ...(hasQuantities ? [{ value: 'quantities', label: 'Quantities' }] : []),
    { value: 'source', label: 'Model' },
  ]

  // Persist the active tab across reloads, but fall back to Posterior if the
  // stored tab isn't available for this run (e.g. Quantities on a run without a
  // sidecar) so we never land on an empty panel.
  const [tab, setTab] = useState<string>(
    () => readDeepLink().tab ?? loadJson('explore:tab', 'posterior'),
  )
  const activeTab = tabs.some((t) => t.value === tab) ? tab : 'posterior'
  const onTab = (v: string) => {
    saveJson('explore:tab', v)
    writeDeepLink({ tab: v })
    setTab(v)
  }

  return (
    <Tabs value={activeTab} onValueChange={onTab} className="w-full">
      <TabsList>
        {tabs.map((tab) => (
          <TabsTrigger key={tab.value} value={tab.value}>
            {tab.label}
          </TabsTrigger>
        ))}
      </TabsList>

      <TabsContent value="posterior">
        <PosteriorTab runId={run.run_id} {...chainProps} />
      </TabsContent>
      <TabsContent value="prior">
        <PriorTab runId={run.run_id} {...chainProps} />
      </TabsContent>
      <TabsContent value="pair">
        <PairTab runId={run.run_id} {...chainProps} />
      </TabsContent>
      <TabsContent value="predictive">
        <PredictiveTab runId={run.run_id} />
      </TabsContent>
      {hasQuantities && (
        <TabsContent value="quantities">
          <QuantitiesTab runId={run.run_id} />
        </TabsContent>
      )}
      <TabsContent value="traces">
        <TracesTab runId={run.run_id} {...chainProps} />
      </TabsContent>
      <TabsContent value="diagnostics">
        <DiagnosticsTab runId={run.run_id} {...chainProps} />
      </TabsContent>
      <TabsContent value="source">
        <SourceTab runId={run.run_id} />
      </TabsContent>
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
  // A `?run=` token, frozen at mount for the same reason as the landing choice:
  // the URL is rewritten as the reader navigates, so re-reading it later would
  // make the link follow them instead of the other way round.
  const linkToken = useRef<string | undefined>(readDeepLink().run)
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
    if (!liveId) return
    const t = setInterval(() => {
      queryClient.invalidateQueries({ queryKey: ['runs'] })
      queryClient.invalidateQueries({
        predicate: (q) =>
          Array.isArray(q.queryKey) && q.queryKey.includes(liveId),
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
        <ResultsTabs run={selected} />
      ) : null}
    </div>
  )
}
