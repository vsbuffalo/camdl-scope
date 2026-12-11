"""Pydantic wire models — the typed JSON contract the browser depends on.

These re-project the Python core's ADTs (``state.py`` / ``docs.py`` /
``schema.py``) onto the HTTP boundary. FastAPI turns them into the OpenAPI
schema, which ``openapi-typescript`` turns into ``web/src/api/types.ts`` — one
source of truth, typed on both ends. Nothing here computes anything: the routes
fill these in from numbers the core already produced (R̂, ESS, quantiles), so a
field carries a value, never a recipe for one.

Floats on the wire are always finite. R̂/ESS that the core could not estimate
arrive as ``None`` (not ``NaN``) because Starlette serializes with
``allow_nan=False``; the routes are responsible for that conversion.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

FitFamily = Literal["posterior", "if2", "optimizer"]
FitKind = Literal["posterior", "mle"]
RunStatus = Literal["running", "warming", "done", "failed", "stalled"]
VerdictStatus = Literal["ok", "warn", "error", "neutral"]


class RunCapabilitiesModel(BaseModel):
    """Which analytical views a run supports, derived from its ``fit_family``
    and discovered artifacts (predictions, derived quantities)."""

    posterior: bool = False
    prior: bool = False
    estimate: bool = False
    starts: bool = False
    traces: bool = False
    pair: bool = False
    diagnostics: bool = False
    predictive: bool = False
    quantities: bool = False
    model: bool = True


class VerdictModel(BaseModel):
    """camdl's verdict on a method leaf, as camdl persisted it. ``kind`` is
    camdl's tag (``converged``, ``not_converged``, ``unassessable``,
    ``not_assessed``, ``not_applicable``, ``chains_frozen``, ``gate_pass``, ``gate_fail``) or the
    state of a leaf with no report (``failed``, ``running``, ``not_recorded``,
    ``unreadable``). ``status`` (``ok`` | ``warn`` | ``error`` | ``neutral``) is
    the colour class of that kind and carries no threshold of ours; ``text`` is
    the words to show. ``max_rhat`` is camdl's worst R̂ as text, because it can
    be ``inf`` or ``NaN``."""

    kind: str
    status: VerdictStatus
    text: str
    max_rhat: str | None = None
    param: str | None = None
    band: str | None = None
    error: str | None = None
    #: ``chains_frozen`` only: the chains camdl names as having taken no step
    #: after burn-in.
    chains: list[int] = []


class LeafRowModel(BaseModel):
    """One method leaf of a problem folder (``leaf`` is its path under the
    folder) with its own status and verdict. Every leaf is listed — completed,
    running, failed — and ``is_open`` marks the one the dashboard is showing."""

    leaf: str
    method: str
    run_id: str | None = None
    status: str
    verdict: VerdictModel
    is_open: bool = False


class ParamPosterior(BaseModel):
    """One estimated coordinate, doc-labelled and summarized — the unit a forest
    plot draws: a point (``q50``) with an interval (``q05``…``q95``), a human
    label (``symbol`` / ``description`` / ``reference``), and its prior."""

    name: str
    symbol: str | None = None
    description: str | None = None
    reference: str | None = None
    source: str  # prior provenance: fit_toml | model_ir
    prior: str | None = None  # human-formatted prior, e.g. "LogNormal(μ=-0.6, σ=0.4)"
    # The family the model declared, when this build cannot draw it and read a
    # uniform on the bounds instead. Null on every prior that was honoured.
    prior_unsupported: str | None = None
    bounds: tuple[float, float] | None = None
    mean: float
    sd: float
    q05: float
    q25: float
    q50: float
    q75: float
    q95: float
    rhat: float | None = None
    ess: float | None = None
    #: ``NaN`` / ``inf`` / ``-inf`` when camdl's R̂ is non-finite (``rhat`` is
    #: then null); null otherwise.
    rhat_text: str | None = None
    #: Colour class of R̂ from camdl's findings and verdict: ``warn`` / ``error``
    #: where camdl flagged this parameter, else ``neutral`` (camdl raised
    #: nothing, which is not a certification).
    rhat_status: str = "neutral"
    #: camdl's reason it computed this R̂ but does not read it as a verdict
    #: (``point_start``, …); ``rhat`` then still holds the number.
    rhat_withheld: str | None = None
    # True for a pooled objective (log_posterior / log_likelihood) appended after
    # the estimated params — a fit summary, not an estimand, with no prior/docs.
    is_objective: bool = False


class PosteriorResponse(BaseModel):
    """Doc-labelled posterior summary for one run — what the first frontend
    screen (the forest plot) consumes. ``params`` is in the model's estimated
    order; empty when the run has no draws yet."""

    run_id: str
    # The slider's share, or None when the run's declared warm-up was used
    # (``warmup_cutoff`` then is that iteration).
    warmup_pct: int | None = None
    warmup_cutoff: int
    n_tail: int
    params: list[ParamPosterior]


class PriorCurve(BaseModel):
    """A smooth analytic prior density: ``y`` evaluated at grid ``x`` (same length)."""

    x: list[float]
    y: list[float]


class BestDrawsModel(BaseModel):
    """The best-draws lens on a draws response: only draws with ``objective``
    at or above ``cutoff`` (the ``100 - keep_pct`` percentile over the whole
    retained pool of ``n_pool`` draws) were kept, ``n_kept`` of them, before
    thinning. Ties at the cutoff are all kept, so ``n_kept`` can exceed
    ``keep_pct`` of ``n_pool``. A lens for the region around the best draws,
    not a posterior."""

    objective: str
    keep_pct: float
    cutoff: float
    n_pool: int
    n_kept: int
    #: Distinct parameter vectors among the kept draws (a rejecting sampler
    #: repeats its current draw, so this can be far below ``n_kept``).
    n_distinct: int


class DrawsResponse(BaseModel):
    """Row-aligned post-warmup posterior draws — the substrate for proper
    statistical graphics (marginal densities, the pair/corner plot). Row ``i`` is
    one joint sample: ``draws[param][i]`` for every param, drawn by chain
    ``chain[i]``. Pooled across chains and thinned to at most ``max_draws`` rows;
    every value is finite (non-finite rows are dropped to keep alignment)."""

    run_id: str
    # The slider's share, or None when the run's declared warm-up was used
    # (``warmup_cutoff`` then is that iteration).
    warmup_pct: int | None = None
    warmup_cutoff: int
    n_draws: int
    params: list[str]
    #: The run is still inside its declared burn-in: the rows are warm-up
    #: draws, returned so the sampler can be watched, and are not a posterior.
    all_warmup: bool = False
    # Objective columns (log_posterior / log_likelihood) present in the trace,
    # included row-aligned in `draws` so they can be paired against parameters
    # (Stan's lp__). Listed separately from `params` — they're diagnostics, not
    # estimated coordinates, and carry no prior.
    objectives: list[str] = []
    chain: list[int]
    draws: dict[str, list[float]]
    # Marginal prior samples per param (NOT row-aligned; truncated to bounds, may
    # be shorter/empty). Retained for compatibility; the diagonals now overlay
    # ``prior_density`` instead.
    prior: dict[str, list[float]] = {}
    # Smooth ANALYTIC prior density per param: ``{param: {x: [...], y: [...]}}``
    # over the param's posterior window — a clean curve for the pair-plot
    # diagonals (a binned histogram of clipped samples reads as noise).
    prior_density: dict[str, PriorCurve] = {}
    # Row-aligned with `chain`/`draws`: did row i record a divergent transition?
    # Thinned with everything else so the plotted divergent:clean ratio is the
    # sample's own honest ratio. Empty when the sampler reports no divergences.
    divergent: list[bool] = []
    # Params whose axes should be drawn on log10, derived from the declared
    # prior family AND the posterior's actual span (see `_log_scale_params`).
    # A display default the consumer may override, not a property of the draws.
    log_scale: list[str] = []
    # Divergent draws over ALL retained draws, before thinning — the true count,
    # which the thinned sample above will under-show for a run with only a few.
    # `None` means this sampler writes no divergence column at all (an MH/ODE
    # fit), a different statement from `0`; the consumer should then hide the
    # overlay control rather than claim a clean run.
    n_divergent_draws: int | None = None
    #: Set when ``keep_best_pct`` < 100 kept only the best draws by likelihood.
    best: BestDrawsModel | None = None


class StreamInfo(BaseModel):
    """One observation stream's structure (from the fit's ``schema``)."""

    name: str
    index_dims: list[str]
    value_kind: str | None = None
    likelihood: str | None = None


class DimensionInfo(BaseModel):
    """One indexing dimension and its ordered levels (from the fit's ``schema``)."""

    name: str
    levels: list[str]


class ChainMessage(BaseModel):
    chain: int
    message: str


class FindingGroup(BaseModel):
    """One ``kind`` of camdl diagnostic finding, collapsed to a single line."""

    kind: str
    severity: str
    headline: str
    params: list[str]
    #: camdl's own sentence per finding that names a chain (``chain_frozen``,
    #: ``chain_loglik_differs``), ascending by chain id.
    chain_messages: list[ChainMessage] = []


class ProgressInfo(BaseModel):
    """camdl's per-run progress heartbeat (``progress.json``). ``phase`` /
    ``step`` / ``total`` are present only while running; ``reason`` only on
    failure; ``pct`` is the derived completion fraction (0–100) when step/total
    are known. ``updated_at`` is unix seconds — its freshness is the liveness
    signal."""

    state: str
    phase: str | None = None
    step: int | None = None
    total: int | None = None
    pct: int | None = None
    reason: str | None = None
    updated_at: float | None = None


class DroppedGroupModel(BaseModel):
    """Chains camdl dropped for one kind of reason: ``kind`` is the reason's
    leading word (``EssCollapsed``), ``reached_min``/``reached_max`` the range
    of iterations the chains had reported before the drop, ``example`` camdl's
    full reason for one of them."""

    kind: str
    n: int
    reached_min: int
    reached_max: int
    example: str


class ChainCensusModel(BaseModel):
    """Where each chain of a live multi-chain fit stands, from its
    ``events.jsonl``. ``pct`` is chain-iterations resolved (run, or forfeited by
    a dropped chain) over those planned; ``eta_seconds`` the remaining
    chain-iterations over the rate so far, assuming no further drops.
    ``n_chains``, ``n_not_started`` and ``pct`` are null when the run declares
    no chain count."""

    n_chains: int | None = None
    iterations: int
    n_finished: int
    n_running: int
    running_iter_min: int | None = None
    running_iter_max: int | None = None
    n_dropped: int
    dropped: list[DroppedGroupModel] = []
    n_not_started: int | None = None
    pct: int | None = None
    eta_seconds: float | None = None


class RunSummary(BaseModel):
    """A run as it appears in the selector list — enough to identify, label, and
    badge it without fetching its draws."""

    run_id: str
    label: str
    # Which run of its problem folder this is. A folder holds every run of one
    # problem (one per fit seed; one per re-run under changed settings), and
    # each is its own entry; ``folder_default`` marks the one a bare folder
    # name opens. ``leaf`` is the run's directory under the folder
    # (``pmmh-83841c1b/seed_6-48b478e8``) and ``leaf_run_id`` camdl's run_id.
    folder: str
    folder_default: bool
    seed: int | None
    leaf: str
    leaf_run_id: str | None
    # The method directory (``pmmh-35a17c58``): one sampler configuration of
    # the problem. Runs sharing it are replicate seeds; runs in different method
    # directories were sampled differently and are listed as separate fits.
    # ``method_default`` marks the run ``<folder>~<method>`` opens.
    method: str
    method_default: bool
    # camdl's own label for this run, when it has one, and the label derived
    # from the config stem and algorithm. ``label`` is the first, else the second.
    user_label: str | None
    config_label: str
    model: str
    algorithm: str
    backend: str
    status: RunStatus
    # How the fit summarizes, and thus which display it gets: "posterior" (chains
    # → the forest/traces/diagnostics view) or "mle" (a point estimate → the
    # estimate/restarts view). Drives the kind-specific tab set in the UI.
    fit_kind: FitKind = "posterior"
    fit_family: FitFamily = "posterior"
    capabilities: RunCapabilitiesModel = Field(default_factory=RunCapabilitiesModel)
    n_chains: int
    # The run's actual chain ids, ascending (camdl numbers them from 1, not 0).
    # The authority for the chain selector so its labels/colours and its
    # include-list match the real chains — never synthesize 0..n-1.
    chain_ids: list[int]
    n_params: int
    has_docs: bool
    # camdl's live progress heartbeat, when present (burn-in/sweep step, or a
    # failure reason) — drives the live progress blurb in the Explore header.
    progress: ProgressInfo | None = None
    #: Chain-by-chain progress of a live multi-chain fit. Prefer it to
    #: ``progress``, whose ``step`` is one chain's iteration.
    chain_census: ChainCensusModel | None = None
    # Whether the run has a prequential.json (a pfilter score artifact) — the
    # gate for inclusion in the Compare workspace's model comparison.
    has_prequential: bool = False
    max_iter: int | None = None
    # Target total sweeps/iterations (from fit.toml). With ``max_iter`` this gives
    # a completion fraction for runs that emit no ``progress.json`` heartbeat —
    # the fallback behind the run bar's progress bar.
    target_sweeps: int | None = None
    updated_at: float


class ParamFamily(BaseModel):
    """An indexed parameter family — a base name expanded per stratum, e.g.
    ``k_raw`` → ``[k_raw_Bo, k_raw_Bombali, …]``. The UI toggles these as a group."""

    base: str
    members: list[str]


class ParamGroups(BaseModel):
    """Estimated coordinates partitioned for selection UIs: ungrouped ``scalars``
    plus indexed ``families`` (≥2 members). ``default_selection`` is the
    recommended visible set (scalars + hyperparameters; family leaves hidden) so
    a 20-parameter hierarchical fit doesn't open as a wall of panels."""

    scalars: list[str]
    families: list[ParamFamily]
    default_selection: list[str]


class QuantityInfo(BaseModel):
    """A generated quantity's identity + shape, from the manifest — enough to
    decide its rendering (``series`` → ribbon, ``scalar`` → table row) without
    reading its TSV. ``censorable`` flags a scalar whose reduction can fail to
    fire (a time-to-event), whose band is conditional on firing. ``unit`` is
    reserved upstream but currently always null."""

    name: str
    shape: str  # "series" | "scalar"
    source: str  # "state" | "observations" | "derived"
    index_dims: list[str]
    reduce: str | None = None
    unit: str | None = None
    censorable: bool = False
    # `#'` docs joined from the fit's docs.quantities, when the model carries them.
    symbol: str | None = None
    description: str | None = None
    reference: str | None = None


class Calendar(BaseModel):
    """The fit's time-axis calendar. A numeric ``time`` value maps to the date
    ``origin + time × days_per_unit`` days, so the viewer can render real dates
    instead of raw day-indices on every time axis (predictive ribbons, quantity
    trajectories). ``None`` on a fit that declares no calendar (relative time —
    the axis stays numeric)."""

    origin: str  # ISO date the time axis counts from, e.g. "1910-01-01"
    time_unit: str = "days"
    days_per_unit: float = 1.0


class PredictInfo(BaseModel):
    """One ``camdl fit predict`` output of the run shown. camdl writes one per
    run per option set (``predict/<run_id12>[-<opts8>]/``, gh#896), so a run
    predicted twice with different ``--horizon`` or ``--stream`` has two."""

    #: The directory name; pass it back as ``?predict=`` to read this one.
    key: str
    #: Predicted with camdl's default options.
    default: bool
    #: The predict options camdl recorded (``predictive.json`` ``options``),
    #: verbatim — the key set is camdl's.
    options: dict[str, Any] = {}


class RunDetail(BaseModel):
    """A run's metadata, schema, and verdict — everything but the draws."""

    run_id: str
    label: str
    model: str
    algorithm: str
    backend: str
    status: RunStatus
    fit_kind: FitKind = "posterior"  # "posterior" | "mle" — see RunSummary.fit_kind
    fit_family: FitFamily = "posterior"
    capabilities: RunCapabilitiesModel = Field(default_factory=RunCapabilitiesModel)
    n_chains: int
    #: Chains that produced no draws and never will (camdl's ``bad_init`` skip).
    #: Carried here as well as on the diagnostics response so any tab with a
    #: chain selector can mark them without fetching diagnostics — a dead chain
    #: is a fact about the run, not about a warm-up cutoff.
    dead_chain_ids: list[int] = []
    #: Chains camdl recorded as taking no step after burn-in (``frozen_chains``
    #: of the sampler summary). Empty both when none froze and when the leaf
    #: predates the field; the diagnostics response tells the two apart.
    frozen_chain_ids: list[int] = []
    max_iter: int | None = None
    target_sweeps: int | None = None
    # The warm-up the run declares (fit.toml ``burn_in``/``warmup``), as an
    # iteration and as a share of the iterations on disk: the default cutoff
    # for every warm-up-dependent view, because camdl's own numbers use it.
    declared_burn_in: int | None = None
    declared_warmup_pct: float | None = None
    estimated: list[str]
    groups: ParamGroups
    streams: list[StreamInfo]
    dimensions: list[DimensionInfo]
    findings: list[FindingGroup]
    # camdl's verdict on this leaf, and every method leaf of its folder.
    verdict: VerdictModel
    leaves: list[LeafRowModel] = []
    # Every predict of this run, the default-options one first; empty when it
    # was never predicted. ``predict`` is the key of the one the fields below
    # (streams, quantities, calendar) were read from.
    predicts: list[PredictInfo] = []
    predict: str | None = None
    available_streams: list[str]
    # Streams with a PRIOR predictive available. Empty unless one was generated
    # into the run dir — camdl writes none by default (camdl#711).
    available_prior_streams: list[str] = []
    # Generated quantities the fit's predict produced (manifest-driven, deduped to
    # logical quantities); empty when `camdl fit predict` was never run, or the
    # model has no quantities block.
    available_quantities: list[QuantityInfo] = []
    # The scenario set the predict overlaid (e.g. baseline / no_sia / strong_sia);
    # empty for a scenario-less (older) predict.
    quantity_scenarios: list[str] = []
    # The fit-level time calendar (origin epoch + unit) from the artifact
    # sidecar, so time axes render as dates. None for a relative-time fit.
    calendar: Calendar | None = None
    # Whether the run carries a ``model.render.json`` (structured model math) —
    # gates the Model tab's equations view. False for runs predating it.
    has_model_render: bool = False
    # Whether the run carries a ``model.graph.json`` (compartmental flow graph) —
    # gates the Model tab's diagram view. False for runs predating it.
    has_model_graph: bool = False
    # The sampler's static configuration exactly as camdl recorded it — e.g.
    # ``{"particles": 1200, "sweeps": 40000}`` for PGAS, ``{"iterations": …}``
    # for MH. The key set is the algorithm's, not ours: a new knob reaches the
    # UI without a schema change. Empty for runs predating the field.
    algorithm_config: dict[str, str | float | int] = {}


# --- Source tab --------------------------------------------------------------


class SourceFile(BaseModel):
    """One source artifact: syntax-highlighted ``html`` to render and raw
    ``text`` for the copy button. ``present`` is false when the file couldn't be
    read. ``origin`` records where the bytes came from: ``leaf`` = stored with
    the fit in the run store, which is the only source camdl keeps."""

    path: str | None = None
    present: bool
    origin: Literal["leaf"] | None = None
    html: str = ""
    text: str = ""


class SourceResponse(BaseModel):
    """The fit's sources, both stored with it: the problem's ``.camdl`` model
    and the run's ``fit.toml``. ``highlight_css`` is the Pygments token
    stylesheet to inject once."""

    run_id: str
    model: SourceFile
    model_identity: str | None = None
    fit_toml: SourceFile
    highlight_css: str


# --- Rendered model (model.render.json) --------------------------------------
# Every ``*_tex``/``symbol``/``rate`` string is a standalone KaTeX-renderable
# expression — the viewer renders leaves client-side and owns the layout.


class RenderDimension(BaseModel):
    """One indexing dimension of the model and its ordered levels."""

    name: str
    levels: list[str] = []


class RenderParameter(BaseModel):
    """A model parameter for the glossary: ``symbol`` is KaTeX (e.g. ``\\beta``);
    ``description`` is prose."""

    name: str
    symbol: str
    description: str | None = None


class RenderDefinition(BaseModel):
    """A named auxiliary definition, ``tex`` a full KaTeX expression
    (e.g. ``N = S + I + R``)."""

    name: str
    tex: str


class RenderTransition(BaseModel):
    """One reaction, kept split so the viewer chooses table vs inline-arrow:
    ``reactants``/``products`` are KaTeX state expressions, ``rate`` the KaTeX
    rate law."""

    name: str
    reactants: str
    products: str
    rate: str


class RenderDynamic(BaseModel):
    """One state's ODE, ``tex`` the full KaTeX expression
    (e.g. ``\\dot{S} = -\\frac{\\beta S I}{N}``)."""

    state: str
    tex: str


class ModelRender(BaseModel):
    """Structured model math for display (``model.render.json``). Every math
    string is KaTeX-safe; the viewer renders leaves and lays them out. Present
    for any run (fit or sim). Optional sections default to empty so the contract
    stays forward-compatible."""

    model: str
    mode: str
    states: list[str] = []
    dimensions: list[RenderDimension] = []
    parameters: list[RenderParameter] = []
    definitions: list[RenderDefinition] = []
    transitions: list[RenderTransition] = []
    dynamics: list[RenderDynamic] = []


# --- Model flow graph (model.graph.json) -------------------------------------
# A compartmental node-link diagram: base compartments + stratifying plates +
# transition edges (KaTeX rate) + mean-field couplings. Model-pure, so it is
# byte-identical across runs of the same model. The viewer lays it out; nothing
# here is derived server-side.


class GraphNode(BaseModel):
    """One base compartment. ``label`` is a KaTeX string (e.g. ``S_{naive}``);
    ``id`` is the plain identifier edges reference."""

    id: str
    label: str


class GraphPlate(BaseModel):
    """One stratifying dimension the compartments are replicated over (e.g.
    ``age`` with its ordered ``levels``). Drawn as an enclosing annotation, never
    one node per level — a stratified model can be thousands of cells."""

    name: str
    levels: list[str] = []


class GraphEdge(BaseModel):
    """One transition between compartments. ``rate`` is a KaTeX string.
    ``source``/``target`` are compartment ids; ``None`` marks an exogenous flow
    (``source=None`` → inflow/birth, ``target=None`` → outflow/death), and the
    literal ``"c"`` is the compartment iterator (applies to every node — a
    plate-family edge such as aging/death). ``advances`` names the plate an edge
    steps along (e.g. ``age``), else ``None``. ``reads_pool`` flags a rate that
    reads a mean-field aggregate (its couplings carry which pools)."""

    model_config = ConfigDict(populate_by_name=True)

    id: str
    # ``from`` is a Python keyword; expose the JSON key via alias, field is
    # ``source``. ``to`` is not reserved but paired with ``target`` for symmetry.
    source: str | None = Field(default=None, alias="from")
    target: str | None = Field(default=None, alias="to")
    rate: str = ""
    advances: str | None = None
    reads_pool: bool = False


class GraphCoupling(BaseModel):
    """A mean-field coupling: ``edge``'s rate reads the ``aggregate`` pool (its
    name, e.g. ``inf_vil``) summed ``over`` the listed plates."""

    edge: str
    aggregate: str
    over: list[str] = []


class ModelGraph(BaseModel):
    """The compartmental flow graph (``model.graph.json``) for the Model tab's
    diagram. Optional sections default to empty so the contract stays
    forward-compatible."""

    model_config = ConfigDict(populate_by_name=True)

    model: str
    nodes: list[GraphNode] = []
    plates: list[GraphPlate] = []
    edges: list[GraphEdge] = []
    couplings: list[GraphCoupling] = []


# --- Predictive tab ----------------------------------------------------------


class PredictivePoint(BaseModel):
    """One posterior-predictive ribbon point: quantiles at a time × stratum, for
    a given ``scenario`` × forecast ``horizon`` × ``treatment``. ``scenario`` is
    ``as_fitted`` for a scenario-less predict (and for the in-sample one_step
    rows, which are scenario-independent)."""

    time: float
    stratum: dict[str, str] = {}
    scenario: str = "as_fitted"
    horizon: str = ""
    treatment: str = ""
    q05: float
    q25: float
    q50: float
    q75: float
    q95: float


class ObservedPoint(BaseModel):
    """One observed value to overlay (``value`` is null where the series has a hole)."""

    time: float
    stratum: dict[str, str] = {}
    value: float | None = None


class PredictiveResponse(BaseModel):
    """One stream's posterior-predictive ribbons + observed series. The frontend
    facets by ``stratum`` and filters by ``horizon`` (e.g. free_forward). Time is
    dated via the fit-level ``RunDetail.calendar``.

    ``rhat_max`` / ``ess_min`` / ``n_draws`` surface the artifact's convergence
    channel (worst case across rows — normally constant): the Gelman–Rubin
    summary of the stage that produced the draws the predictive replays.
    ``None`` when the stage reported no summary (upstream ``NotAssessed``,
    e.g. a single-chain stage). Upstream reports the numbers only — the
    converged/marginal/unconverged judgment is the consumer's."""

    run_id: str
    stream: str
    index_dims: list[str]
    scenarios: list[str]
    horizons: list[str]
    treatments: list[str]
    rhat_max: float | None = None
    ess_min: float | None = None
    n_draws: int | None = None
    predictive: list[PredictivePoint]
    observed: list[ObservedPoint]


# --- Quantities tab ----------------------------------------------------------


class QuantityBandPoint(BaseModel):
    """One banded snapshot of a series quantity at a scenario × time × stratum.
    ``scenario`` is ``as_fitted`` for an old (scenario-less) sidecar."""

    scenario: str = "as_fitted"
    time: float
    stratum: dict[str, str] = {}
    q05: float
    q25: float
    q50: float
    q75: float
    q95: float


class QuantitySeriesResponse(BaseModel):
    """A series quantity's banded trajectory — the ribbon payload. Faceted by
    ``stratum`` and overlaid by ``scenario`` on the frontend."""

    run_id: str
    name: str
    index_dims: list[str]
    scenarios: list[str]
    points: list[QuantityBandPoint]


class QuantityScalarRow(BaseModel):
    """One banded scalar quantity (one row per scenario × stratum cell). A
    censorable scalar carries ``p_censored`` (fraction of draws where the event
    never fired); a fully-censored cell has ``q* = None`` (no band, only the
    count). ``scenario`` is ``as_fitted`` for an old (scenario-less) sidecar."""

    name: str
    scenario: str = "as_fitted"
    reduce: str | None = None
    source: str
    stratum: dict[str, str] = {}
    n_draws: int
    p_censored: float | None = None
    q05: float | None = None
    q25: float | None = None
    q50: float | None = None
    q75: float | None = None
    q95: float | None = None


class QuantityScalarsResponse(BaseModel):
    """Every scalar quantity, one row per scenario × stratum cell — the
    quantities table. ``scenarios`` is the distinct scenario set (``[]`` when the
    fit has no scenario axis)."""

    run_id: str
    scenarios: list[str]
    rows: list[QuantityScalarRow]


# --- Sims (forward simulations) ----------------------------------------------


class SimSummary(BaseModel):
    """A discoverable forward-simulation run (``sims/`` tree) for the run list.
    ``n_members`` is the sweep size (the overlay members)."""

    sim_id: str
    model: str
    n_members: int
    status: str
    updated_at: float


class SimMemberSeries(BaseModel):
    """One sweep member's trajectory of a compartment total: aligned
    ``time`` + ``value`` (summed over the compartment's strata), thinned."""

    member: str
    scenario: str
    time: list[float]
    value: list[float]


class SimBandPoint(BaseModel):
    """A quantile snapshot across the sweep members at one time — the ensemble
    ribbon for a large sweep."""

    time: float
    q05: float
    q25: float
    q50: float
    q75: float
    q95: float


class SimSeriesResponse(BaseModel):
    """A sim's compartment trajectory across its sweep members — the overlay
    payload. ``states`` lists the selectable compartments; ``state`` is the one
    returned. ``mode`` is ``members`` for a small sweep (each thinned trajectory
    in ``members``) or ``band`` for a large one (a quantile-across-members ribbon
    in ``band`` + a handful of sample ``members`` to toggle on). ``n_members`` is
    the full sweep size the band summarises. ``calendar`` dates the axis when
    known (else the axis is numeric model-time in days)."""

    sim_id: str
    model: str
    state: str
    states: list[str]
    mode: str = "members"
    n_members: int
    members: list[SimMemberSeries] = []
    band: list[SimBandPoint] = []
    calendar: Calendar | None = None
    # The sim's FULL time domain (independent of the requested window) — the
    # bounds for the window/zoom control. Series above are re-thinned within the
    # window so a zoomed view keeps full resolution.
    t_min: float = 0.0
    t_max: float = 0.0


# --- Traces tab --------------------------------------------------------------


class TraceSeries(BaseModel):
    """One chain's thinned trace for one parameter: aligned ``iters`` + ``values``."""

    chain: int
    iters: list[int]
    values: list[float]


class ParamTrace(BaseModel):
    """One parameter's per-chain traces (estimated coordinate, or an objective
    like ``log_posterior``)."""

    param: str
    series: list[TraceSeries]


class TracesResponse(BaseModel):
    """Per-parameter, per-chain iteration traces (thinned) for the trace grid —
    the raw mixing view. ``warmup_cutoff`` marks the retained-tail boundary."""

    run_id: str
    warmup_cutoff: int
    params: list[str]
    traces: list[ParamTrace]
    #: The run is still inside its declared burn-in, so every row is warm-up.
    #: The rows are then returned rather than trimmed (trimming would leave
    #: nothing to watch), and ``warmup_cutoff`` is the declared burn-in,
    #: ahead of the last row.
    all_warmup: bool = False


# --- Compare workspace -------------------------------------------------------


class CompareRow(BaseModel):
    """One model's prequential scores in a comparison, projected from ``camdl
    compare --format json``. Δ fields are ``None`` for the baseline row and when
    the models are not commensurable (``T_score`` mismatch). ``elpd`` is the
    summed out-of-sample log predictive density (higher = better); ``delta_elpd``
    is paired against the baseline with ``se_delta_elpd``; ``e_t = exp(Δelpd)`` is
    the terminal e-value / Bayes factor; ``evidence_label`` is the Jeffreys tier
    of ``delta_elpd_db`` (decibans)."""

    run_id: str
    label: str
    t_score: int
    elpd: float
    delta_elpd: float | None = None
    delta_elpd_db: float | None = None
    evidence_label: str | None = None
    e_t: float | None = None
    se_delta_elpd: float | None = None
    mean_crps: float | None = None
    delta_mean_crps: float | None = None
    pit_cov90: float | None = None
    is_baseline: bool = False
    # |Δelpd| > 2·se(Δ) — camdl's "the gap is real" rule of thumb.
    gap_is_real: bool = False
    # PIT 90%-coverage < 0.70 — the overconfidence flag.
    overconfident: bool = False


class CompareCandidate(BaseModel):
    """A run that can enter a comparison: it carries a ``prequential.json``.
    Either a listed run, or a standalone particle-filter scoring run, which the
    run list omits."""

    run_id: str
    label: str


class CompareCandidates(BaseModel):
    """The Compare picker's list, newest first, and how many listed runs carry
    no score artifact (shown as a count, not hidden)."""

    candidates: list[CompareCandidate]
    n_without_prequential: int


class CompareResponse(BaseModel):
    """A prequential model comparison. ``commensurable`` is false when the models
    were scored on different horizons (``T_score`` mismatch) — Δ columns are then
    meaningless and arrive ``None``. ``notes`` carries camdl's advisories (e.g.
    the in-sample / plug-in optimism caveat). ``missing_prequential`` lists
    requested runs that had no score artifact and were dropped. Rows are in
    camdl's order: ascending Δelpd, best-supported last."""

    baseline: str
    metrics: list[str]
    commensurable: bool
    notes: list[str] = []
    rows: list[CompareRow]
    missing_prequential: list[str] = []


# --- Diagnostics tab ---------------------------------------------------------


class TargetTermRow(BaseModel):
    """One additive term of the sampled target. ``share`` is
    ``Cov(term, total)/Var(total)`` over chain means and the shares sum to 1 —
    exact, because the terms sum to the total. ``range_nats`` is the readable
    magnitude and is deliberately NOT additive; the two disagree by design and
    the share is the one the bars carry."""

    key: str
    label: str
    note: str
    share: float
    range_nats: float
    sd_nats: float
    chain_means: list[float]


class StreamSpreadRow(BaseModel):
    """One observation stream's part of the data term's chain disagreement."""

    stream: str
    share: float
    range_nats: float
    chain_means: list[float]


class TargetDecompositionModel(BaseModel):
    """The sampled target split into obs / trajectory / initial-state / prior.

    ``reason`` carries WHY when unavailable, so the panel states the cause
    rather than rendering an empty chart. ``residual_max`` above
    ``residual_tol`` means the terms no longer reconcile — camdl grew a term
    this does not know about, which would otherwise be absorbed into the
    implied prior without anyone noticing."""

    available: bool
    reason: str | None = None
    chain_ids: list[int] = []
    terms: list[TargetTermRow] = []
    total_range: float = 0.0
    total_sd: float = 0.0
    residual_max: float = 0.0
    residual_tol: float = 0.0
    initial_state_derived: bool = False
    streams: list[StreamSpreadRow] = []


class CrossChainCompatModel(BaseModel):
    """Cross-chain path compatibility: ``M[i][j] = log p(x_j | θ_i)``.

    ``centred`` is ``M[i][j] − M[i][i]`` — raw log-densities are not comparable
    across rows, so only the centred form reads as "how many nats worse is
    chain j's path under chain i's parameters". Zero on the diagonal by
    construction; ``null`` where a cell was non-finite, so the UI can leave it
    blank instead of drawing a number nobody should trust.

    ``order`` is a permutation over these indices from clustering the
    symmetrised matrix — blocks of mutually compatible chains are the
    multimodality signal, and chain-id order scatters them.

    ``chains`` is authoritative for the chain count: chains refused at seeding
    are omitted here, so a 10x10 matrix on a 16-chain launch means six never
    started."""

    chains: list[int]
    centred: list[list[float | None]]
    order: list[int]
    terms: str
    #: Which draw the scored (θ, x) pairs come from. One sweep, not a posterior
    #: average, so the cells are a single realisation.
    draw: str = ""
    diagonal_dominance: float | None = None
    asymmetry: float | None = None
    #: Another chain's path scoring better than the row's own — that chain has
    #: not found its own mode. Rare, and the reason the scale must be diverging.
    has_positive_offdiagonal: bool = False
    n_nonfinite: int = 0


class HealthStatRow(BaseModel):
    """One particle-filter scalar with the reading that makes it actionable.
    ``band`` is absent where no conventional threshold is defensible — an
    invented band is worse than none."""

    key: str
    label: str
    value: float | None = None
    unit: str = ""
    note: str
    band: tuple[float, float] | None = None
    severity: str = "none"  # none | ok | warn


class FilterEssPointModel(BaseModel):
    """One observation step's filter ESS across retained sweeps."""

    obs: int
    time: float
    ess_mean: float
    ess_min: float
    n_sweeps: int
    #: Observed stream names active at this time stop (populated in
    #: ``schedule_only`` mode from ``observed/<stream>.tsv``).
    active_streams: list[str] = []


class FilterEssSeriesModel(BaseModel):
    """Pooled + per-chain filter ESS series for one stream."""

    pooled: list[FilterEssPointModel] = []
    per_chain: dict[str, list[FilterEssPointModel]] = {}


class FilterEssModel(BaseModel):
    """Time-indexed particle-filter ESS profile from ``filter_ess.tsv`` +
    camdl's persisted ``filter_ess`` summary block."""

    n_particles: int | None = None
    starved_fraction: float | None = None
    starved_below: float | None = None
    low_quantile: float | None = None
    n_obs: int = 0
    n_starved: int | None = None
    mean_min: float | None = None
    mean_low: float | None = None
    mean_median: float | None = None
    n_sweeps: int | None = None
    n_chains: int | None = None
    pooled: list[FilterEssPointModel] = []
    per_chain: dict[str, list[FilterEssPointModel]] = {}
    worst: list[FilterEssPointModel] = []
    stream_ess_mode: Literal["none", "schedule_only", "per_stream"] = "none"
    streams: list[str] = []
    by_stream: dict[str, FilterEssSeriesModel] = {}
    chains_filtered: bool = False


class ParticleHealthModel(BaseModel):
    """Filter health for whichever sampler ran.

    PGAS and PMMH expose different evidence and fail differently, so this is
    not a shared table: PGAS reports path renewal (including WHERE along the
    trajectory it happens) and the ancestor-sampling counters; PMMH, which
    stores no path, reports acceptance and the longest stall."""

    method: str
    available: bool
    reason: str | None = None
    particles: int | None = None
    stats: list[HealthStatRow] = []
    #: Mean renewal in each tenth of the trajectory. The update-rate-against-t
    #: profile; empty for PMMH and for PGAS runs predating the columns.
    renewal_profile: list[float] = []
    renewal_by_chain: dict[str, float] = {}
    longest_stall_by_chain: dict[str, int] = {}
    ess_min_by_chain: dict[str, float] = {}
    ess_mean_by_chain: dict[str, float] = {}
    filter_ess: FilterEssModel | None = None


class ParamDiagnostic(BaseModel):
    """One parameter's convergence/precision diagnostics. R̂ and combined ESS are
    camdl-authoritative when a stage summary exists, else the live arviz estimate;
    tail-ESS / MCSE / sep are the live estimate. ``ess_per_chain`` is camdl's
    per-chain breakdown (empty when unavailable). None where not estimable."""

    name: str
    symbol: str | None = None
    rhat: float | None = None
    ess_bulk: float | None = None
    ess_tail: float | None = None
    mcse: float | None = None
    mean: float
    sd: float
    sep: float | None = None
    ess_per_chain: list[float] = []
    #: ``NaN`` / ``inf`` / ``-inf`` where the value is non-finite (the number
    #: field is then null); null otherwise. See :attr:`ParamPosterior.rhat_text`.
    rhat_text: str | None = None
    ess_text: str | None = None
    rhat_status: str = "neutral"
    #: camdl's reason this parameter has no R-hat (``non_finite_rhat``, …).
    rhat_refused: str | None = None
    #: camdl's reason it computed this R̂ but does not read it as a verdict
    #: (``point_start``, …); ``rhat`` then still holds the number.
    rhat_withheld: str | None = None


class RhatWithheldGroup(BaseModel):
    """Parameters whose R̂ camdl withheld for one reason, with that reason's
    details, so the page can explain it once rather than per cell."""

    refusal: str
    params: list[str]
    n_chains: int | None = None
    #: The start rule camdl names, e.g. ``from_params build/starts/x.toml``.
    starts: str | None = None


class ChainMixing(BaseModel):
    """Per-chain mixing metric — MH/PMMH acceptance rate or PGAS trajectory
    renewal — with an optional healthy band ``(lo, hi)``.

    ``chains`` carries the chain id of each value, parallel to ``values``.
    camdl counts chains from 0 (``chain_0 …``) and a mixing series may cover a
    subset (chains still warming up contribute nothing), so a consumer must
    label from this list rather than from the array position."""

    label: str
    values: list[float]
    chains: list[int] = []
    band: tuple[float, float] | None = None


class PriorPosteriorRow(BaseModel):
    """One parameter's prior→posterior comparison — see
    :class:`camdl_scope.diagnostics.PriorPosterior` for what each number means
    and why a null is not a zero."""

    param: str
    symbol: str | None = None
    prior_label: str | None = None
    prior_mean: float | None = None
    prior_sd: float | None = None
    post_mean: float | None = None
    post_median: float | None = None
    post_sd: float | None = None
    contraction: float | None = None
    z: float | None = None
    bounds: tuple[float, float] | None = None
    bound_pressure: float | None = None
    bound_pressure_lo: float | None = None
    bound_pressure_hi: float | None = None
    # Non-null when the declared family was not drawable here: contraction and
    # z on this row are relative to a uniform on the bounds, not to the prior.
    prior_unsupported: str | None = None


class PriorPosteriorResponse(BaseModel):
    """The prior→posterior table for a run, over the retained draws.
    ``warmup_cutoff`` is the iteration the tail starts at, so the numbers can be
    read against the same warm-up lens the other tabs use."""

    run_id: str
    # The slider's share, or None when the run's declared warm-up was used
    # (``warmup_cutoff`` then is that iteration).
    warmup_pct: int | None = None
    warmup_cutoff: int
    n_tail: int
    rows: list[PriorPosteriorRow]


class PanelColumn(BaseModel):
    """One column of a sampler panel: the metric, what it means in one line,
    and its healthy band when the metric has a conventional one."""

    key: str
    label: str
    note: str | None = None
    band: tuple[float, float] | None = None
    #: True when the column is a proportion in [0, 1] and should be read as a
    #: percentage. Values and band stay in their native units on the wire; only
    #: the presentation changes, so nothing downstream has to know.
    is_fraction: bool = False


class SamplerPanel(BaseModel):
    """A chain × metric table of method-specific sampler diagnostics.

    Deliberately one shape for every sampler: PGAS's per-parameter block
    acceptance and the per-chain telemetry (divergences, step size, tree depth,
    trajectory renewal …) are both "a value per chain per column, some outside
    a healthy band". A new sampler adds rows and columns, never a new response
    type or a new component. ``rows`` are chain ids (counted from 0, as camdl names
    them); ``values[r][c]`` is null where a chain has no value for a column."""

    id: str
    title: str
    note: str | None = None
    rows: list[int]
    columns: list[PanelColumn]
    values: list[list[float | None]]


class ChainLoglikRow(BaseModel):
    """One chain of camdl's per-chain log-likelihood comparison. Numbers are
    text, to camdl's non-finite grammar (``NaN``, ``inf``); ``status`` is
    ``assessed`` (``diff`` in nats, chain minus the others, ``se``, ``z``,
    ``cutoff``, camdl's ``flagged``) or ``not_assessed`` (``reason``, and
    ``ess`` for too few effective draws)."""

    chain: int
    mean: str | None = None
    status: str
    diff: str | None = None
    se: str | None = None
    z: str | None = None
    cutoff: str | None = None
    flagged: bool | None = None
    reason: str | None = None
    ess: str | None = None


class ChainLoglikModel(BaseModel):
    """camdl's recorded comparison of each chain's mean log-likelihood with the
    others'. ``column`` is what the means are of; ``column_absent`` is camdl
    saying the traces carried none."""

    column: str
    column_absent: bool = False
    family_alpha: float | None = None
    min_ess: float | None = None
    chains: list[ChainLoglikRow]


class DiagnosticsResponse(BaseModel):
    """The full convergence picture for a run: camdl's verdict (findings), a
    per-parameter R̂/ESS table, per-chain mixing, and the PMMH MAP if present.
    ``source`` is ``camdl`` when an authoritative stage summary backs R̂/ESS, else
    ``live`` (the watcher's arviz estimate while a run is still sampling)."""

    run_id: str
    # The slider's share, or None when the run's declared warm-up was used
    # (``warmup_cutoff`` then is that iteration).
    warmup_pct: int | None = None
    warmup_cutoff: int
    # Which R-hat / ESS camdl's numbers are (see ChainSummary.stats_vintage):
    # "rank_bulk", "classic", or None when no camdl summary backs them (the
    # live estimate, which is arviz's rank-normalized R-hat and bulk-ESS).
    stats_vintage: str | None = None
    n_tail: int
    n_chains: int  # chains actually diagnosed (excludes any still warming up)
    n_chains_warming: int = 0  # chains dropped for lacking post-warm-up draws
    # Chains that produced NO draws at all. camdl skips a chain whose initial
    # complete-data log-posterior is non-finite (``bad_init``) and still
    # completes the run, so these are dead, not slow — a distinction the UI has
    # to make loudly, since half a fit's chains can be missing while the run
    # reports "done".
    n_chains_dead: int = 0
    dead_chain_ids: list[int] = []
    # camdl's record of chains that took no step after burn-in: the chain ids,
    # ``[]`` when camdl recorded that all moved, null when the leaf does not
    # record it (written before the field).
    frozen_chains: list[int] | None = None
    #: camdl's refusals to grade a computed R̂, one group per reason.
    rhat_withheld: list[RhatWithheldGroup] = []
    # camdl's per-chain log-likelihood comparison; null when the leaf does not
    # record one, ``chain_logliks_error`` when it does but this reader refused it.
    chain_logliks: ChainLoglikModel | None = None
    chain_logliks_error: str | None = None
    # Assessed parameters (finite R̂) with no ESS. Non-empty means the run's
    # efficiency is deliberately UNREPORTABLE rather than missing: the blank is
    # the diagnosis, and these are the parameters whose chains disagree.
    ess_unreportable: list[str] = []
    # Chain ids for the positional per-chain columns (``ParamDiagnostic
    # .ess_per_chain``), counted from 0 as camdl names them. Label from these, never
    # from the array index.
    chain_ids: list[int] = []
    # Method-specific diagnostics (per-parameter block acceptance, sampler
    # telemetry). Empty for a sampler that exposes none.
    sampler_panels: list[SamplerPanel] = []
    # Which additive term of the sampled target separates the chains. Always
    # present; `available` false (with a reason) for a sampler that writes no
    # complete-data split.
    decomposition: TargetDecompositionModel | None = None
    # Cross-chain path compatibility, when the stage wrote one (multi-chain
    # PGAS only — PMMH stores no path to score).
    cross_chain: CrossChainCompatModel | None = None
    # Particle-filter health, shaped by the sampler that ran.
    particle_health: ParticleHealthModel | None = None
    stage: str | None = None
    source: str
    logpost_label: str
    #: camdl's verdict on the open leaf, and every method leaf of its folder.
    verdict: VerdictModel
    leaves: list[LeafRowModel] = []
    findings: list[FindingGroup]
    params: list[ParamDiagnostic]
    mixing: ChainMixing | None = None
    map_loglik: float | None = None
    map_chain: int | None = None
    # Run-level, thinning-invariant efficiency, computed the way camdl's
    # ``fit summary`` reports it — from the authoritative stage summary, over the
    # slowest (min-ESS) parameter and all chains, independent of the viewer's
    # warm-up / chain selection. ``None`` while a fit is still live (no summary
    # yet) or when the primitive is unrecorded (older runs).
    ess_per_iter: float | None = None  # min_ess / (n_samples × thin) — algorithm quality
    ess_per_sec: float | None = None  # min_ess / wall_time_secs — runtime (hardware-dependent)


# --- Profile tab -------------------------------------------------------------


class MleParam(BaseModel):
    """One coordinate of an MLE fit: the point estimate plus its spread across the
    converged restarts (``restart_lo``/``restart_hi`` null when only one restart —
    or none — converged). Doc labels (``symbol`` etc.) join in from the model."""

    name: str
    symbol: str | None = None
    description: str | None = None
    reference: str | None = None
    bounds: tuple[float, float] | None = None
    value: float | None
    restart_lo: float | None = None
    restart_hi: float | None = None
    at_bound: bool = False


class MleRestart(BaseModel):
    """One multi-start restart's optimum: its log-likelihood (a huge-negative
    sentinel if it failed), the optimizer exit status, and evals spent."""

    chain: int
    loglik: float
    status: str
    n_evals: int
    #: The optimizer stopped because this start's ``max_evals`` budget ran out,
    #: so its optimum is where the budget ended, not a converged point.
    hit_maxeval: bool = False
    #: This start's optimum per estimated parameter (null: absent or non-finite).
    values: dict[str, float | None] = {}
    #: IF2 clean particle-filter evaluation telemetry (null for NLopt starts).
    se: float | None = None
    ess_mean: float | None = None
    ess_min: float | None = None
    ess_min_step: int | None = None
    n_neg_inf_incr: int | None = None


class MleSearch(BaseModel):
    """One optimiser search's progress, from camdl's live ``opt_trace.tsv``:
    its evaluation count, best log-likelihood so far (null if none finite
    yet), whether it has finished (it has a row in the start table), whether its
    first evaluation was non-finite, and its trace as ``[eval, best_loglik]``
    pairs (thinned to at most 400, keeping the last)."""

    chain: int
    evals: int
    best_loglik: float | None = None
    finished: bool
    started_nonfinite: bool
    trace: list[tuple[int, float | None]]


class MleResponse(BaseModel):
    """An MLE ('scout') fit: the point estimate θ̂ (``params``, estimated order),
    the optimum ``loglik``, and the multi-start ``restarts`` — the MLE analogue of
    convergence diagnostics (how many restarts found the mode vs failed).

    While the optimizer runs (or after it stopped before writing
    ``mle_params.toml``) the fit is ``provisional``: ``loglik`` and ``params``
    are the best finished start's row, not camdl's reported optimum, and
    ``restarts`` holds only the starts finished so far."""

    run_id: str
    label: str
    algorithm: str
    backend: str
    loglik: float | None = None
    n_restarts: int
    n_converged: int
    params: list[MleParam]
    restarts: list[MleRestart]
    #: True until camdl writes the point estimate (``mle_params.toml``).
    provisional: bool = False
    #: While provisional, the estimate is a running search's best point so far.
    provisional_from_running: bool = False
    #: Each search's live progress; empty when camdl wrote no ``opt_trace.tsv``.
    searches: list[MleSearch] = []
    #: Starts the run was configured with (run.json), when recorded. A hint:
    #: ``starts = "single"`` collapses a run to one start.
    n_expected: int | None = None
    #: Finished starts that stopped at ``max_evals``, and whether all did (the
    #: reported optimum is then where the best start's budget ran out).
    n_maxeval: int = 0
    all_maxeval: bool = False
    # IF2's comparison of each start's clean log-likelihood evaluation
    # (fit_state.toml); null when not recorded.
    chain_logliks: ChainLoglikModel | None = None
    chain_logliks_error: str | None = None
    #: Clean-evaluation provenance (IF2): MC standard error, evaluation particle
    #: count, and particle-filter ESS statistics at the winning θ̂.
    loglik_sd: float | None = None
    eval_particles: int | None = None
    ess_mean: float | None = None
    ess_min: float | None = None


class ProfileSummary(BaseModel):
    """One profile in the selector list: the inference problem and the
    parameter(s) it profiles (1 → a curve, 2 → a likelihood surface), plus its
    MLE cell — enough to identify and label without the full grid."""

    base_id: str
    label: str
    params: list[str]  # profiled param names, e.g. ["g"] or ["g", "Cscale"]
    method: str
    n_points: int
    mle_coords: list[float]  # MLE coordinate, one value per profiled param; [] if none yet
    #: running | stalled | done | failed | unknown — see ProfileResponse.status.
    status: str = "unknown"
    #: Starts finished / expected over the cells camdl's invocation record
    #: names; null when no record says what to expect.
    n_starts_finished: int | None = None
    n_starts_expected: int | None = None


class ProfilePoint(BaseModel):
    """One grid cell of a profile: the profiled ``coords`` (one value per param —
    length 1 for a curve, 2 for a surface) and the best optimized log-likelihood
    there (max over restarts). ``nuisance`` is the conditional MLE of the *other*
    params at this cell (optimized with the profiled coords held fixed); empty
    when the run wrote no per-cell parameter file."""

    coords: list[float]
    loglik: float
    n_starts: int
    nuisance: dict[str, float] = {}
    #: Starts this cell will have (n_starts × seeds of the invocations naming
    #: it); null when no invocation record names it.
    n_expected: int | None = None
    #: False while some of its starts have not finished: ``loglik`` is then
    #: the max over the starts so far, a lower bound that can only rise.
    complete: bool = True
    #: Max − min of the finished starts' log-likelihoods (failed starts
    #: excluded); null with fewer than two.
    loglik_spread: float | None = None


class ProfilePendingPoint(BaseModel):
    """A grid cell an invocation will run that has no finished start yet."""

    coords: list[float]
    n_expected: int


class ProfileResponse(BaseModel):
    """A profile likelihood over one param (a curve) or two (a surface).
    ``params`` gives the profiled names and fixes the dimensionality; each
    ``points`` cell carries ``coords`` of that length. The MLE is the argmax
    cell. ``ci_drop`` is the loglik drop for the 95% confidence set (½·χ²_df:
    1.92 for a CI, 3.00 for a 2D region). ``ci_lo``/``ci_hi`` are the 1D CI
    bracket (interpolated at the crossings, ``None`` on an unbracketed side, and
    always ``None`` for a 2D surface — a region, not an interval)."""

    base_id: str
    label: str
    params: list[str]
    method: str
    loglik_type: str
    points: list[ProfilePoint]
    #: Cells camdl's invocation record names that have no finished start yet.
    pending: list[ProfilePendingPoint] = []
    #: The MLE cell, from the complete cells when there are any (see
    #: ``provisional``); empty and null while no cell has finished.
    mle_coords: list[float]
    mle_loglik: float | None = None
    ci_level: float
    ci_drop: float
    ci_lo: float | None = None
    ci_hi: float | None = None
    #: ``running`` (an invocation's heartbeat is fresh) | ``stalled`` (its
    #: heartbeat stopped while running: killed partway) | ``done`` | ``failed``
    #: | ``unknown`` (camdl kept no invocation record: an older profile).
    status: str = "unknown"
    #: Cells the MLE and interval are computed from (the complete ones, when
    #: there are any). An interval needs two; with fewer, ``ci_lo``/``ci_hi``
    #: are null because nothing could be computed, not because the grid is open.
    n_estimate_points: int = 0
    #: The grid is incomplete (some cell pending or partial): the MLE and the
    #: interval are computed from the complete cells and may still move.
    provisional: bool = False
    n_starts_finished: int | None = None
    n_starts_expected: int | None = None
    #: The freshest invocation heartbeat, unix seconds; null without one.
    heartbeat_at: float | None = None


# --- Store workspace ---------------------------------------------------------


class StoreDirRow(BaseModel):
    """One part of the store: a build's kind directory
    (``0.1.0_de896b47c-8fd5625dd2f8/sim``) or one of the store's own entries
    (``.invocations``)."""

    name: str
    bytes: int
    alloc_bytes: int
    files: int
    dirs: int
    #: Whether this is a build's ``fit`` directory, the kind the app opens and
    #: the only one whose contents also appear in ``runs``.
    is_store: bool = False


class StoreKindRow(BaseModel):
    """One filename rolled up across the whole scan root. By NAME, not
    extension: a fits tree is 98% ``.tsv``, which locates nothing, while
    ``trace.tsv`` alone is ~64% of it."""

    name: str
    bytes: int
    alloc_bytes: int
    files: int


class StoreRunRow(BaseModel):
    """One directory under the watcher's own store. ``status`` is ``None`` when
    the directory is not a run the watcher can open — debris, and the reason
    this is a nullable field rather than an "unknown" string."""

    run_id: str
    bytes: int
    alloc_bytes: int
    files: int
    mtime: float
    status: str | None = None
    label: str | None = None


class StoreSnapshotModel(BaseModel):
    """A completed store walk. ``duration_s`` is how long it took, reported
    beside ``scanned_at`` because on a large tree it is minutes and the reader
    needs to know how expensive a refresh is before asking for one."""

    root: str
    store: str
    scanned_at: float
    duration_s: float
    #: Apparent size (st_size) — what the data costs to copy or ship.
    total_bytes: int
    #: Allocated size (st_blocks x 512) — what it occupies on this disk. On a
    #: tree of many small files the two diverge sharply, and the gap is the
    #: point: 5.1M sims files averaging 1.9 kB occupy ~5.3 kB each.
    total_alloc: int
    total_files: int
    total_dirs: int
    children: list[StoreDirRow] = []
    kinds: list[StoreKindRow] = []
    runs: list[StoreRunRow] = []
    status_counts: dict[str, int] = {}
    #: Directories under the store that are not openable runs.
    orphan_dirs: int = 0
    unreadable: int = 0


class StoreScanState(BaseModel):
    """Where the current walk has got to. ``state`` is idle / scanning / done /
    failed; the counters advance while ``scanning``."""

    state: str
    files: int = 0
    dirs: int = 0
    total_bytes: int = 0
    total_alloc: int = 0
    started_at: float | None = None
    error: str | None = None


class StoreResponse(BaseModel):
    """The store view. ``snapshot`` is ``None`` until the first walk finishes —
    a full ``results/`` tree takes minutes, so the UI shows ``scan`` progress
    rather than blocking a request on it."""

    #: The tree being measured. Known before any walk finishes, so the UI can
    #: say WHICH store it is scanning during the minutes it takes.
    root: str
    store: str
    scan: StoreScanState
    snapshot: StoreSnapshotModel | None = None


class If2ChainProgress(BaseModel):
    """Where one IF2 chain's search is now, from its streamed
    ``parameter_traces.tsv``. The log-likelihood is the perturbed in-run value
    (``if2_perturbed_loglik``), biased low and noisy, not camdl's clean
    evaluation of the chain."""

    chain: int
    #: The last iteration the chain has written.
    iteration: int
    #: Mean and standard deviation of the perturbed log-likelihood over the
    #: chain's last ``window`` iterations (fewer when it has written fewer).
    recent_mean: float | None = None
    recent_sd: float | None = None
    recent_n: int = 0
    #: ``recent_mean`` of the leading chain minus this chain's, so 0 for the
    #: leader and positive behind it.
    behind_leader: float | None = None
    #: Each parameter's filter mean at the chain's last iteration.
    estimates: dict[str, float] = {}


class If2ProgressResponse(BaseModel):
    """A running IF2 fit's current estimates: one row per chain, ranked by
    recent perturbed log-likelihood, leader first."""

    run_id: str
    window: int
    n_iterations: int | None = None
    params: list[str]
    chains: list[If2ChainProgress]


# --- IF2 diagnostics tab -----------------------------------------------------


class DtLadderEntryModel(BaseModel):
    """One step-size point of camdl's IF2 dt-sensitivity check ladder."""

    dt: float
    loglik: float | None = None
    se: float | None = None


class DtCheckModel(BaseModel):
    """camdl's dt-sensitivity check persisted in ``fit_state.toml``."""

    verdict: str
    ladder: list[DtLadderEntryModel] = []
    leg1_delta_nats: float | None = None
    leg2_delta_nats: float | None = None
    threshold_nats: float | None = None
    threshold_se_aware_nats: float | None = None
    pf_se_inflation: bool = False
    notes: str = ""


class If2GateConfigModel(BaseModel):
    """Resolved IF2 convergence gate thresholds recorded by camdl."""

    a_thresh: float | None = None
    decibans_thresh: float | None = None


class If2EvalConfigModel(BaseModel):
    """Resolved clean particle-filter evaluation configuration for IF2."""

    n_particles: int | None = None
    n_replicates: int | None = None
    combine: str | None = None


class If2ChainEvalModel(BaseModel):
    """One chain's final clean particle-filter evaluation."""

    chain: int
    loglik: float | None = None
    se: float | None = None
    ess_mean: float | None = None
    ess_min: float | None = None
    ess_min_step: int | None = None
    n_neg_inf_incr: int | None = None


class If2ParamDiagModel(BaseModel):
    """One parameter's IF2 convergence diagnostics: Â agreement, MLE value,
    cross-chain spread, finite bounds, boundary flag, and initial-state flag."""

    name: str
    symbol: str | None = None
    a_hat: float | None = None
    a_hat_text: str | None = None
    mle_value: float | None = None
    spread_lo: float | None = None
    spread_hi: float | None = None
    bounds: tuple[float, float] | None = None
    at_bound: bool = False
    is_initial_state: bool = False


class If2CoolingSummaryModel(BaseModel):
    """Final-iteration clean PF log-likelihood vs perturbed IF2 log-likelihood."""

    clean_loglik: float | None = None
    perturbed_loglik: float | None = None
    bias_nats: float | None = None
    n_clean_evals: int = 0


class If2DiagnosticsResponse(BaseModel):
    """IF2-specific diagnostics: camdl's persisted verdict, findings, gate
    configuration, per-parameter Â agreement, per-chain clean-PF evaluations,
    particle-filter health, dt-check ladder, and cooling bias summary."""

    run_id: str
    verdict: VerdictModel
    leaves: list[LeafRowModel] = []
    findings: list[FindingGroup] = []
    gate_verdict: str | None = None
    resolved_gate: If2GateConfigModel | None = None
    resolved_loglik_eval: If2EvalConfigModel | None = None
    best_loglik: float | None = None
    best_chain: int | None = None
    n_chains: int = 0
    n_good_chains: int | None = None
    n_iter: int | None = None
    max_a_hat: float | None = None
    max_a_hat_dynamics: float | None = None
    chain_init_source: str | None = None
    chain_starts_kind: str | None = None
    params: list[If2ParamDiagModel] = []
    chain_evals: list[If2ChainEvalModel] = []
    chain_logliks: ChainLoglikModel | None = None
    chain_logliks_error: str | None = None
    particle_health: ParticleHealthModel | None = None
    dt_check: DtCheckModel | None = None
    cooling: If2CoolingSummaryModel | None = None
