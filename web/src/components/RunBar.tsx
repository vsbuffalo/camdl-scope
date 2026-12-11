import { Fragment } from 'react'
import type { RunSummary } from '@/api/client'
import { useRun } from '@/api/queries'
import { CopyButton } from '@/components/CopyButton'
import { RunSelect } from '@/components/RunSelect'
import { StatusBadge } from '@/components/StatusBadge'
import { Link } from '@/components/ui/icons'
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
} from '@/components/ui/select'
import { runLink } from '@/lib/deeplink'
import { DEMO } from '@/lib/demo'
import { usePredictChoice } from '@/lib/predict-selection'

interface RunBarProps {
  runs: RunSummary[]
  value: string | undefined
  onChange: (runId: string) => void
  loading: boolean
  error: boolean
}

function RunArea({ runs, value, onChange, loading, error }: RunBarProps) {
  if (error) {
    return (
      <span className="font-mono text-[11px] text-faint">
        backend offline
      </span>
    )
  }
  if (loading) {
    return (
      <div className="h-8 w-full animate-pulse rounded-none bg-raised sm:w-[28rem]" />
    )
  }
  if (runs.length === 0) {
    return <span className="font-mono text-[11px] text-faint">no runs</span>
  }
  return <RunSelect runs={runs} value={value} onChange={onChange} />
}

/**
 * Sampler config keys the ticker already reports in another form — the
 * algorithm/backend pair and the chain count. Repeating them would only
 * lengthen the line.
 */
const CONFIG_ALREADY_SHOWN = new Set(['algorithm', 'backend', 'chains'])

/**
 * Digit-group an integer knob (`1200` → `1,200`). Non-integers are left as
 * written: an optimizer tolerance of `1e-6` would group to `0`.
 */
function formatConfigValue(v: string | number): string {
  if (typeof v !== 'number') return v
  return Number.isInteger(v) ? v.toLocaleString() : String(v)
}

/**
 * Dense monospace identity line — the "ticker" — reading the selected run's
 * identity and shape: `run_id · ALGO/BACKEND · N CHAINS · M PARAMS` plus a
 * status light. Flows and wraps on narrow screens so it never overflows.
 *
 * The sampler's static configuration follows, whatever camdl recorded for the
 * algorithm — a PGAS filter's particle count decides whether its trajectories
 * degenerate, so reading a fit means knowing it.
 */
function Ticker({ run }: { run: RunSummary }) {
  const sep = <span className="text-ghost">·</span>
  // Every tab already loads this run's detail, so this shares that cache entry.
  const config = useRun(run.run_id).data?.algorithm_config ?? {}
  const knobs = Object.entries(config).filter(
    ([key]) => !CONFIG_ALREADY_SHOWN.has(key),
  )
  return (
    <div className="flex flex-wrap items-center gap-x-2 gap-y-0.5 py-1.5 font-mono text-[11px] text-muted">
      <span className="inline-flex items-center gap-1">
        <span className="text-body">{run.run_id}</span>
        <CopyButton text={run.run_id} label="run id" />
        {/* The id identifies the fit; the link *opens* it. Both are worth a
            click, because they get pasted into different places — the id into a
            shell or a camdl command, the link into a message. */}
        <CopyButton
          text={runLink(run.run_id)}
          label="link to this fit"
          icon={<Link className="size-3" />}
        />
      </span>
      {sep}
      <span className="uppercase">
        {run.algorithm}/{run.backend}
      </span>
      {sep}
      {run.fit_family === 'optimizer' ? (
        run.n_chains > 0 ? (
          <span className="tabular-nums">{run.n_chains} STARTS</span>
        ) : (
          <span className="uppercase">MLE</span>
        )
      ) : (
        <span className="tabular-nums">{run.chain_census?.n_chains ?? run.n_chains} CHAINS</span>
      )}
      {sep}
      <span className="tabular-nums">{run.n_params} PARAMS</span>
      {knobs.map(([key, value]) => (
        <Fragment key={key}>
          {sep}
          <span className="uppercase tabular-nums">
            {formatConfigValue(value)} {key.replace(/_/g, ' ')}
          </span>
        </Fragment>
      ))}
    </div>
  )
}

/**
 * The run's status line, sitting above its progress bar. It carries information
 * beyond the badge only while a run is *live* (the heartbeat phase, a sweep
 * counter, a completion bar) or has *failed* / *stalled* (worth flagging). On a
 * clean `done` finish it would just echo the status already shown in the run
 * dropdown, so it's omitted — one status light, not two.
 */
type ChainCensus = NonNullable<RunSummary['chain_census']>

/** "≈45 min left" / "≈1.6 h left", from seconds. */
function etaText(seconds: number): string {
  const min = seconds / 60
  if (min < 1) return '<1 min left'
  if (min < 90) return `≈${Math.round(min)} min left`
  return `≈${(min / 60).toFixed(1)} h left`
}

/** camdl's drop reasons, in words, by the reason's leading word. An unknown
 *  kind is shown as camdl wrote it. */
const DROP_REASONS: Record<string, string> = {
  EssCollapsed: "particle filter's effective sample size collapsed",
}

/**
 * Progress of a fit of many chains, chain by chain: camdl's heartbeat `step`
 * is the iteration of whichever chain last reported, which on a 320-chain fit
 * reads "99 of 100" while a third of the chains have not started. The bar is
 * chain-iterations resolved over those planned, split by what resolved them —
 * finished chains, dropped chains (in full: what they ran and what they never
 * will), and the iterations running chains have done — so its filled length
 * is the percentage shown.
 */
function CensusBlurb({ run, c }: { run: RunSummary; c: ChainCensus }) {
  const live = run.status === 'running' || run.status === 'warming'
  const phase = live && run.progress?.phase ? run.progress.phase.replace(/_/g, '-') : null
  const total = c.n_chains
  const planned = total != null ? total * c.iterations : null
  const runningDone =
    planned != null && c.pct != null
      ? Math.max(0, (c.pct / 100) * planned - (c.n_finished + c.n_dropped) * c.iterations)
      : 0
  const share = (n: number) => (planned ? (100 * n) / planned : 0)
  const iterRange =
    c.running_iter_min != null && c.running_iter_max != null
      ? c.running_iter_min === c.running_iter_max
        ? `iter ${c.running_iter_min}`
        : `iters ${c.running_iter_min}–${c.running_iter_max}`
      : null
  const sep = <span className="text-ghost">·</span>
  return (
    <div className="py-1">
      <div className="flex flex-wrap items-center gap-x-2 gap-y-0.5 font-mono text-[11px] text-muted">
        <StatusBadge status={run.status} />
        {phase && (
          <>
            {sep}
            <span className="uppercase tracking-wide">{phase}</span>
          </>
        )}
        {sep}
        <span className="tabular-nums">
          <span className="text-body">{c.n_finished}</span> finished
        </span>
        {sep}
        <span className="tabular-nums" title={`each chain runs ${c.iterations} iterations; camdl reports a chain's iteration every few iterations`}>
          <span className="text-body">{c.n_running}</span> running
          {iterRange && <span className="text-faint"> ({iterRange} of {c.iterations})</span>}
        </span>
        {c.n_dropped > 0 && (
          <>
            {sep}
            <span className="tabular-nums text-danger-vivid">{c.n_dropped} dropped</span>
          </>
        )}
        {c.n_not_started != null && (
          <>
            {sep}
            <span className="tabular-nums">
              <span className="text-body">{c.n_not_started}</span> not started
            </span>
          </>
        )}
        {total != null && <span className="tabular-nums text-faint">of {total} chains</span>}
        {c.pct != null && <span className="tabular-nums text-faint">{c.pct}%</span>}
        {live && c.eta_seconds != null && (
          <span
            className="tabular-nums text-faint"
            title="remaining chain-iterations over the rate so far; assumes no more chains are dropped"
          >
            {etaText(c.eta_seconds)}
          </span>
        )}
      </div>
      {planned != null && (
        <div className="mt-1 flex h-1 w-full max-w-[22rem] overflow-hidden bg-raised">
          <div className="h-full bg-accent" style={{ width: `${share(c.n_finished * c.iterations)}%` }} />
          <div className="h-full bg-danger-vivid" style={{ width: `${share(c.n_dropped * c.iterations)}%` }} />
          <div className="h-full bg-accent opacity-40" style={{ width: `${share(runningDone)}%` }} />
        </div>
      )}
      {(c.dropped ?? []).map((g) => (
        <p key={g.kind} className="mt-1 font-mono text-[11px] text-muted" title={`camdl's reason, e.g.: ${g.example}`}>
          <span className="text-danger-vivid">{g.n} dropped</span> by camdl:{' '}
          <span className="text-body">{g.kind}</span>
          {DROP_REASONS[g.kind] && <> ({DROP_REASONS[g.kind]})</>}, after{' '}
          {g.reached_min === g.reached_max
            ? `iteration ${g.reached_min}`
            : `iterations ${g.reached_min}–${g.reached_max}`}
          {total != null && (
            <span className="text-faint"> · {Math.round((100 * g.n) / total)}% of chains</span>
          )}
        </p>
      ))}
    </div>
  )
}

function ProgressBlurb({ run }: { run: RunSummary }) {
  // Clean terminal state: the dropdown already shows `done`; don't repeat it.
  if (run.status === 'done') return null
  const census = run.chain_census
  if (census && (census.n_chains ?? census.n_finished + census.n_running + census.n_dropped) > 1)
    return <CensusBlurb run={run} c={census} />

  const p = run.progress
  const failed = run.status === 'failed' || p?.state === 'failed'
  const live = run.status === 'running' || run.status === 'warming'

  // Only a real heartbeat phase (burn-in / sampling) — never fall back to the
  // status, which would just echo the badge.
  const phase = live && p?.phase ? p.phase.replace(/_/g, '-') : null

  // Sweep-position fallback when there's no heartbeat pct: last stored sweep
  // against the configured total (clamped — max_iter is a raw sweep index).
  const sweepPct =
    run.max_iter != null && run.target_sweeps
      ? Math.min(100, Math.round((100 * run.max_iter) / run.target_sweeps))
      : null
  // An optimizer's heartbeat counts the evaluations of whichever start has got
  // furthest, against max_evals (camdl gh#900) — not how far the run has got:
  // starts that converge early never reach the budget, so a bar would sit low
  // until the run ends. Say what the number is and draw no bar; the Estimate and
  // Starts tabs say how many starts have finished.
  const optimizer = run.fit_family === 'optimizer'
  const pct = live && !optimizer ? (p?.pct ?? sweepPct) : null

  const counter =
    live && p?.step != null && p?.total != null
      ? optimizer
        ? `${p.step.toLocaleString()}/${p.total.toLocaleString()} evals (furthest start)`
        : `${p.step.toLocaleString()}/${p.total.toLocaleString()}`
      : live && run.max_iter != null && run.target_sweeps
        ? `${run.max_iter.toLocaleString()}/${run.target_sweeps.toLocaleString()}`
        : null

  return (
    <div className="py-1">
      <div className="flex flex-wrap items-center gap-x-2 gap-y-0.5 font-mono text-[11px] text-muted">
        <StatusBadge status={run.status} />
        {phase && (
          <>
            <span className="text-ghost">·</span>
            <span className="uppercase tracking-wide">{phase}</span>
          </>
        )}
        {counter && (
          <>
            <span className="text-ghost">·</span>
            <span className="tabular-nums">{counter}</span>
          </>
        )}
        {pct != null && (
          <span className="tabular-nums text-faint">{pct}%</span>
        )}
        {failed && p?.reason && (
          <>
            <span className="text-ghost">·</span>
            <span className="min-w-0 truncate text-danger-vivid">{p.reason}</span>
          </>
        )}
      </div>
      {pct != null && (
        <div className="mt-1 h-1 w-full max-w-[22rem] overflow-hidden bg-raised">
          <div
            className="h-full bg-accent transition-[width] duration-500"
            style={{ width: `${pct}%` }}
          />
        </div>
      )}
    </div>
  )
}

/**
 * A predict's requests (its folder's name before the hash: `all`,
 * `free_forward`, `one_step`, `forecast`) and its scalar options as camdl
 * recorded them, e.g. `forecast · n draws 200 · seed 1`. The `requests` list
 * itself is the folder name spelled out, and empty lists say nothing, so
 * neither is repeated.
 */
function predictLabel(p: { key: string; default: boolean; options: Record<string, unknown> }) {
  const requests = p.key.replace(/-[0-9a-f]+$/, '').replace(/_/g, '-')
  if (p.default) return `${requests} · default`
  const parts = Object.entries(p.options)
    .filter(([, v]) => v !== null && !(Array.isArray(v) && (v.length === 0 || typeof v[0] === 'object')))
    .map(([k, v]) => `${k.replace(/_/g, ' ')} ${Array.isArray(v) ? v.join(',') : String(v)}`)
  return [requests, ...parts].join(' · ')
}

/**
 * Which `camdl predict` output of this run the Predictive, Quantities and
 * Posterior tabs read. camdl keeps one per option set (gh#896), so a run
 * predicted again with `--horizon 60` has two, and neither overwrote the
 * other. Shown only when there is a choice to make.
 */
function PredictPicker({ runId }: { runId: string }) {
  const run = useRun(runId)
  const [, setChoice] = usePredictChoice(runId)
  const predicts = run.data?.predicts ?? []
  if (DEMO || predicts.length < 2) return null
  const shown = predicts.find((p) => p.key === run.data?.predict) ?? predicts[0]
  return (
    <div className="flex flex-wrap items-center gap-x-2 pb-1.5 font-mono text-[11px] text-muted">
      <span className="uppercase">predict</span>
      <Select
        value={shown.key}
        onValueChange={(k) => setChoice(predicts.find((p) => p.key === k)?.default ? null : k)}
      >
        <SelectTrigger className="w-auto min-w-0 max-w-full py-0.5 text-[11px]" aria-label="Select a predict">
          <span className="truncate">{predictLabel(shown)}</span>
        </SelectTrigger>
        <SelectContent>
          {predicts.map((p) => (
            <SelectItem key={p.key} value={p.key}>
              <span className="font-mono text-[12px]">
                {predictLabel(p)}
                <span className="ml-1.5 text-faint">{p.key}</span>
              </span>
            </SelectItem>
          ))}
        </SelectContent>
      </Select>
    </div>
  )
}

/**
 * The Explore workspace's selector bar: the run dropdown over its identity
 * ticker (and, for a live or failed run, a progress blurb). Lives in the
 * content column and is left-aligned with the panels below it.
 */
export function RunBar(props: RunBarProps) {
  const { runs, value } = props
  const selected = runs.find((r) => r.run_id === value)

  return (
    <div className="mb-4 border-b border-line pb-1">
      <div className="flex min-w-0 items-center py-1">
        <RunArea {...props} />
      </div>
      {selected && <Ticker run={selected} />}
      {selected && <PredictPicker runId={selected.run_id} />}
      {selected && <ProgressBlurb run={selected} />}
    </div>
  )
}
