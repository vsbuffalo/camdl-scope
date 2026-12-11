"""Where every chain of a multi-chain fit stands: finished, running, dropped,
or not yet started.

camdl's run heartbeat (``progress.json``) carries one ``step`` of ``total``,
and for a fit of many chains that is the iteration of whichever chain last
reported, not how far the fit has got: a 320-chain IF2 fit a little past half
way reads "99 of 100". The per-chain record is in ``events.jsonl``:

* a ``progress`` event per chain every few iterations, with ``chain``,
  ``step`` and ``of`` (the iterations each chain runs);
* a ``finding`` of kind ``bad_init`` when camdl drops a chain, carrying
  ``chain_id`` and camdl's ``reason``. camdl uses that kind both for a chain
  rejected at its start and for one whose particle filter collapsed part-way
  through (an ``EssCollapsed`` reason at some observation window), so the
  iteration a dropped chain reached is taken from its last progress event,
  not from the finding's wording.

A chain with no event yet is counted as not started; one that has started but
not yet reported its first iteration is indistinguishable from it here.

The log of a large live fit grows to megabytes, and the run list is polled
every few seconds, so the census is a fold over the log read incrementally:
each call reads only the lines appended since the last.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from .store import _iso_seconds
from .verdict import EVENTS_SCHEMA, UnsupportedSchema


@dataclass(frozen=True)
class DroppedGroup:
    """Chains camdl dropped for one kind of reason."""

    #: The reason's leading word as camdl writes it, e.g. ``EssCollapsed``.
    kind: str
    n: int
    #: Range of the last iteration the dropped chains reported (0: none).
    reached_min: int
    reached_max: int
    #: camdl's full reason for one of the chains, as written.
    example: str


@dataclass(frozen=True)
class ChainCensus:
    """How far a multi-chain fit has got, chain by chain."""

    #: Chains the run declares (``method.toml`` ``chains``); ``None`` unknown.
    n_chains: int | None
    #: Iterations each chain runs (the progress events' ``of``).
    iterations: int
    n_finished: int
    #: Running chains and the last iteration each reported.
    running: dict[int, int]
    dropped: tuple[DroppedGroup, ...]
    n_dropped: int
    #: Chains with no event yet; ``None`` when the declared count is unknown.
    n_not_started: int | None
    #: Chain-iterations resolved over those planned, 0–100: run, or forfeited
    #: by a dropped chain (it will never run them). ``None`` without a
    #: declared chain count.
    pct: int | None
    #: Remaining chain-iterations over the rate so far, ``None`` when there is
    #: no rate yet. Assumes no further chain is dropped, so it is an upper
    #: bound at the rate so far.
    eta_seconds: float | None


@dataclass
class _Fold:
    """The running state of the fold over one ``events.jsonl``."""

    offset: int = 0
    iterations: int | None = None
    step: dict[int, int] = field(default_factory=dict)
    dropped: dict[int, str] = field(default_factory=dict)
    first_at: float | None = None
    last_at: float | None = None
    #: Chain-iterations reported across all chains, dropped ones included:
    #: the numerator of the rate.
    reported: int = 0

    def apply(self, ev: dict, at: float | None) -> None:
        kind = ev.get("event")
        if kind == "progress" and isinstance(ev.get("chain"), int):
            cid, step = ev["chain"], int(ev.get("step") or 0)
            if isinstance(ev.get("of"), int):
                self.iterations = ev["of"]
            prev = self.step.get(cid, 0)
            if step > prev:
                self.reported += step - prev
                self.step[cid] = step
            else:
                self.step.setdefault(cid, prev)
            if at is not None:
                self.first_at = at if self.first_at is None else self.first_at
                self.last_at = at
        elif kind == "finding":
            k = (ev.get("finding") or {}).get("kind") or {}
            if k.get("type") == "bad_init" and isinstance(k.get("chain_id"), int):
                self.dropped[k["chain_id"]] = str(k.get("reason") or "no reason recorded")


#: Folds by log path, so a poll reads only what was appended since the last.
_FOLDS: dict[Path, _Fold] = {}


def _read_new(path: Path) -> _Fold | None:
    """Advance the fold for ``path`` over its newly appended lines.

    Reads whole lines only: a final line without its newline is a write in
    progress and is left for the next call. A log shorter than the offset
    read so far has been replaced, and is folded again from the start."""
    try:
        size = path.stat().st_size
    except FileNotFoundError:
        _FOLDS.pop(path, None)
        return None
    fold = _FOLDS.get(path)
    if fold is None or size < fold.offset:
        fold = _FOLDS[path] = _Fold()
    if size == fold.offset:
        return fold
    with path.open("rb") as fh:
        fh.seek(fold.offset)
        chunk = fh.read(size - fold.offset)
    end = chunk.rfind(b"\n")
    if end < 0:
        return fold
    for raw in chunk[: end + 1].splitlines():
        if not raw.strip():
            continue
        line = json.loads(raw)
        if line.get("format") != 1 or not isinstance(line.get("event"), dict):
            raise UnsupportedSchema(f"{path}: not a store event line (format {line.get('format')!r})")
        ev = line["event"]
        if ev.get("schema") != EVENTS_SCHEMA:
            raise UnsupportedSchema(
                f"{path}: schema {ev.get('schema')!r}; camdl-scope reads {EVENTS_SCHEMA!r}"
            )
        fold.apply(ev, _iso_seconds(line.get("at")))
    fold.offset += end + 1
    return fold


_REASON_KIND = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def _group_dropped(fold: _Fold) -> tuple[DroppedGroup, ...]:
    groups: dict[str, list[tuple[int, str]]] = {}
    for cid, reason in sorted(fold.dropped.items()):
        m = _REASON_KIND.match(reason)
        groups.setdefault(m.group(0) if m else reason, []).append((fold.step.get(cid, 0), reason))
    return tuple(
        DroppedGroup(
            kind=kind, n=len(rows),
            reached_min=min(r for r, _ in rows), reached_max=max(r for r, _ in rows),
            example=rows[0][1],
        )
        for kind, rows in sorted(groups.items(), key=lambda kv: -len(kv[1]))
    )


def census_of(fold: _Fold, n_chains: int | None) -> ChainCensus | None:
    """The census a fold describes; ``None`` before any chain has reported an
    iteration (nothing to count against)."""
    if fold.iterations is None:
        return None
    n_iter = fold.iterations
    finished = {c for c, s in fold.step.items() if s >= n_iter and c not in fold.dropped}
    running = {
        c: s for c, s in fold.step.items() if c not in finished and c not in fold.dropped
    }
    seen = set(fold.step) | set(fold.dropped)
    n_not_started = max(0, n_chains - len(seen)) if n_chains is not None else None

    pct = eta = None
    remaining = sum(n_iter - s for s in running.values())
    if n_chains:
        # A dropped chain is resolved in full: the iterations it ran, and the
        # rest it will never run.
        resolved = n_iter * (len(finished) + len(fold.dropped)) + sum(running.values())
        pct = max(0, min(100, round(100 * resolved / (n_chains * n_iter))))
        remaining += n_iter * (n_not_started or 0)
    if fold.first_at is not None and fold.last_at is not None and fold.last_at > fold.first_at:
        rate = fold.reported / (fold.last_at - fold.first_at)
        if rate > 0:
            eta = remaining / rate
    return ChainCensus(
        n_chains=n_chains, iterations=n_iter, n_finished=len(finished),
        running=running, dropped=_group_dropped(fold), n_dropped=len(fold.dropped),
        n_not_started=n_not_started, pct=pct, eta_seconds=eta,
    )


def read_census(leaf: Path, n_chains: int | None) -> ChainCensus | None:
    """The chain census of the fit in ``leaf``, from its ``events.jsonl``;
    ``None`` when there is no log or no chain has reported yet."""
    fold = _read_new(leaf / "events.jsonl")
    return census_of(fold, n_chains) if fold is not None else None
