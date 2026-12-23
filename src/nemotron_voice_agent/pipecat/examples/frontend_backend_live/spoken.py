# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What the voice said: each line, what it told the caller about a delegation, and how much of it played."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Collection, Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Protocol
from weakref import WeakKeyDictionary


def transcript_results(results: Iterable[dict]) -> list[dict]:
    """Omit private task references from playback transcripts."""
    return [{key: value for key, value in result.items() if key != "task_ref"} for result in results]


class LineKind(StrEnum):
    """What a line is, for the traces: what a line does follows from what it carries, never from its kind."""

    REPLY = "reply"
    LEAD_IN = "lead_in"
    RESULT = "result"
    COMMENTARY = "commentary"
    STATUS = "status"
    NOTICE = "notice"


class Outcome(StrEnum):
    """How a finished line settled."""

    HEARD = "heard"
    SYNTHESIS_FAILED = "synthesis_failed"
    PLAYBACK_FAILED = "playback_failed"
    CUT = "cut"
    NOT_HEARD = "not_heard"


@dataclass(eq=False)
class Line:
    """One line the voice said: one response of the talker."""

    kind: LineKind
    text: str
    delegation_ids: tuple[str, ...] = ()
    items: tuple[Any, ...] = ()
    results: bool = False
    tells: tuple[str, ...] = ()
    again: bool = True
    number: int = 0
    outcome: Outcome | None = None
    heard: str = ""
    audio_started: bool = False
    retried: bool = False
    work_refs: frozenset[str] = field(default_factory=frozenset, kw_only=True)
    work_tells: frozenset[str] = field(default_factory=frozenset, kw_only=True)
    item_ends: tuple[tuple[int, tuple[Any, ...]], ...] = field(default=(), kw_only=True)
    publication_items: tuple[dict, ...] = field(default=(), kw_only=True)
    handoff_request: tuple[tuple[int, str], ...] = field(default=(), kw_only=True)
    confirmed_items: frozenset[Any] = field(default_factory=frozenset, kw_only=True)
    streaming: bool = field(default=False, kw_only=True)
    writer_turn: int | None = field(default=None, kw_only=True)
    audio_complete: bool = field(default=False, init=False)
    _audio_prefix_end: int | None = field(default=None, init=False)

    @property
    def playback_state(self) -> str:
        """Project the final outcome or the current state before settlement."""
        if self.outcome is None:
            return "playing" if self.audio_started else "handed"
        return self.outcome.value

    @property
    def fully_played(self) -> bool:
        """Whether all the words of the line played."""
        if self.writer_turn is not None:
            return False
        if self.audio_complete and self.outcome in (None, Outcome.HEARD):
            return True
        return self.outcome is Outcome.HEARD and self.heard.split() == self.text.split()

    @property
    def played_prefix_end(self) -> int | None:
        """Locate the played prefix in the original line, where result boundaries are measured."""
        if self._audio_prefix_end is not None:
            return self._audio_prefix_end
        return len(self.heard) if self.text.startswith(self.heard) else None

    def record_audio(self, sentences: Sequence[tuple[str, bool]]) -> None:
        """Record the played prefix and confirm sections using sentence-level audio evidence."""
        cursor = 0
        missing = []
        for words, played in sentences:
            remaining = self.text[cursor:]
            start = cursor + len(remaining) - len(remaining.lstrip())
            words = words.strip()
            if not words or not self.text.startswith(words, start):
                break
            cursor = start + len(words)
            if not played:
                missing.append((start, cursor))
        self._audio_prefix_end = missing[0][0] if missing else cursor or None
        completed = set()
        start = 0
        for end, items in self.item_ends:
            if end <= cursor and not any(begin < end and start < stop for begin, stop in missing):
                completed.update(items)
            start = end
        self.confirmed_items = frozenset(completed)


@dataclass(frozen=True)
class Playback:
    """Lines awaiting the assistant aggregator's transcript for one playback boundary."""

    line: Line
    outcome: Outcome
    dropped: tuple[Line, ...] = ()
    sentences: tuple[tuple[str, bool], ...] = ()


class Settled(Protocol):
    """What the voice does when a line settles."""

    def heard(self, line: Line) -> None:
        """Note that the caller heard ``line``'s recorded words."""

    def not_heard(self, line: Line, *, audio_exhausted: bool = False) -> None:
        """Note that nobody heard ``line`` and whether its audio attempts finished silently."""

    def say_again(self, line: Line) -> None:
        """Say ``line`` once more: it produced no audio."""


class SpokenLines:
    """The lines of one call in flight, settled by their playout, and what each delegation told."""

    def __init__(
        self, settled: Settled, *, observe: Callable[..., None], audio_recorded: Callable[[Line], None] | None = None
    ):
        """Report each settled line to ``settled``."""
        self.settled, self.observe = settled, observe
        self.audio_recorded = audio_recorded
        self.lines: dict[int, Line] = {}
        self.told: dict[str, list[Line]] = {}
        self.work_told: dict[str, list[Line]] = {}
        self._work_cutoffs: dict[str, int] = {}
        self._inherit_through: dict[str, int] = {}
        self._predecessor_items: dict[str, frozenset[str]] = {}
        self._delegation_cutoffs: dict[str, int] = {}
        self._bindings: dict[str, set[str]] = {}
        self._line_work: WeakKeyDictionary[Line, set[str]] = WeakKeyDictionary()
        self._orders: WeakKeyDictionary[Line, int] = WeakKeyDictionary()
        self._sequence = 0
        self._finishing: dict[int, Line] = {}
        self.presentations: deque[Line] = deque(maxlen=64)

    def handed(self, line: Line) -> None:
        """Note that ``line`` went to speech as response ``line.number``."""
        self.register(line)
        self.lines[line.number] = line
        self.observe("line.handed", line=line.number, line_kind=line.kind.value)

    def in_flight(self) -> bool:
        """Return whether a line is handed and not settled."""
        return bool(self.lines or self._finishing)

    def in_flight_lines(self) -> Iterator[Line]:
        """Return lines whose playback evidence has not settled."""
        yield from self.lines.values()
        yield from self._finishing.values()

    def export_attachment(self, flights: list[Line]) -> tuple[dict, Iterator[tuple[int, dict]]]:
        """Keep scope cutoffs with playback rows, ordered by retention priority."""
        return {
            "presentation_sequence": self._sequence,
            "presentation_cutoffs": dict(self._work_cutoffs),
            "continuation_playback": dict(self._inherit_through),
            "delegation_cutoffs": dict(self._delegation_cutoffs),
        }, self._attachment_rows(flights)

    def _attachment_rows(self, flights: list[Line]) -> Iterator[tuple[int, dict]]:
        recent = dict.fromkeys([*self.presentations, *flights])
        work_index: dict[Line, list[str]] = {}
        delegation_index: dict[Line, list[str]] = {}
        for reference, lines in self.work_told.items():
            for line in lines:
                if self._eligible(line, reference):
                    work_index.setdefault(line, []).append(reference)
        for reference, lines in self.told.items():
            for line in lines:
                if self.delegation_eligible(line, reference):
                    delegation_index.setdefault(line, []).append(reference)
        indexed = sorted(dict.fromkeys([*work_index, *delegation_index]), key=self._orders.__getitem__)
        older = [line for line in indexed if line not in recent]
        order = {line: index for index, line in enumerate([*older, *recent])}
        for line in dict.fromkeys([*reversed(flights), *reversed(indexed), *reversed(recent)]):
            row = self.presentation(line)
            if line not in recent:
                row["indexed_only"] = True
            if line in work_index:
                row["work_told"] = sorted(work_index[line])
            told = sorted(delegation_index.get(line, ()))
            if told != row["context_delegation_ids"]:
                row["told"] = told
            yield order[line], row

    def restore_attachment(self, snapshot: dict, work_refs: Iterable[str]) -> None:
        """Restore playback evidence after work ownership is known, without resuming audio."""
        self._sequence = max(self._sequence, snapshot.get("presentation_sequence", 0))
        self._work_cutoffs.update(snapshot.get("presentation_cutoffs", {}))
        self._inherit_through.update(snapshot.get("continuation_playback", {}))
        self._delegation_cutoffs.update(snapshot.get("delegation_cutoffs", {}))
        work_refs = frozenset(work_refs)
        for row in snapshot.get("presentations", ()):
            refs = work_refs.intersection(row.get("context_work_refs", row["work_refs"]))
            line = Line(
                LineKind(row.get("kind", "result")),
                row["text"],
                delegation_ids=tuple(row.get("delegation_ids", ())),
                number=row["line_id"],
                outcome=None if row["state"] in ("handed", "playing") else Outcome(row["state"]),
                heard=row["recorded_sentence_prefix"],
                audio_started=row["audio_started"],
                work_refs=frozenset(row["work_refs"]),
                publication_items=tuple(row.get("results", ())),
            )
            self._orders[line] = row.get("sequence", 0)
            self._line_work[line] = set(refs)
            if not row.get("indexed_only"):
                self.presentations.append(line)
            for reference in row.get("work_told", ()):
                if reference in refs and self._eligible(line, reference):
                    self.work_told.setdefault(reference, []).append(line)
            for reference in row.get("told", row.get("context_delegation_ids", row.get("delegation_ids", ()))):
                self.told.setdefault(reference, []).append(line)

    def heard_handoff(
        self, text: str, delegation_id: str, branch_ref: str | None, request: tuple[tuple[int, str], ...]
    ) -> bool:
        """Match an entire played handoff for the same request and work scope."""
        if not request:
            return False
        refs = (branch_ref,) if branch_ref is not None else ()
        work_refs = frozenset(refs)
        return any(
            line.kind is LineKind.LEAD_IN
            and line.delegation_ids == (delegation_id,)
            and self._work_refs(line) == work_refs
            and line.handoff_request == request
            and line.fully_played
            and line.text == text
            for line in self.context_lines(() if refs else (delegation_id,), refs)
        )

    def register(self, line: Line) -> None:
        """Remember creation order before a queued line can be superseded; do not alter its playback state."""
        if line not in self._orders:
            self._sequence += 1
            self._orders[line] = self._sequence
        if not line.work_tells:
            for delegation_id in line.tells:
                self._line_work.setdefault(line, set()).update(self._bindings.get(delegation_id, ()))
        if self._predecessor_items:
            publications = self._publication_ids(line)
            for branch_ref, selected in self._predecessor_items.items():
                if publications and publications <= selected and self._eligible(line, branch_ref):
                    self._associate(line, branch_ref)

    def bind_work(self, branch_ref: str, delegation_id: str) -> None:
        """Associate actual unscoped lead-ins with a host-known branch, without rewriting the Line."""
        self._bindings.setdefault(delegation_id, set()).add(branch_ref)
        for line in tuple(self._orders):
            if not line.work_tells and delegation_id in line.tells:
                self._associate(line, branch_ref)
        self._prune_work_scopes()

    def _associate(self, line: Line, branch_ref: str) -> None:
        self._line_work.setdefault(line, set()).add(branch_ref)
        if line.heard and self._eligible(line, branch_ref):
            rows = self.work_told.setdefault(branch_ref, [])
            if line not in rows:
                rows.append(line)

    def _prune_work_scopes(self) -> None:
        """Keep cutoff guards only while a remembered line or active association can still reference them."""
        reachable = set(self.work_told)
        for refs in self._bindings.values():
            reachable.update(refs)
        for line in self._orders:
            reachable.update(self._work_refs(line))
        self._work_cutoffs = {ref: cutoff for ref, cutoff in self._work_cutoffs.items() if ref in reachable}
        sources = set(self.told)
        for line in self._orders:
            sources.update((*line.tells, *line.delegation_ids))
        self._delegation_cutoffs = {ref: cutoff for ref, cutoff in self._delegation_cutoffs.items() if ref in sources}

    def retain_continuations(self, branches: Collection[str]) -> None:
        """Keep handover boundaries only for retained work branches."""
        self._inherit_through = {ref: cut for ref, cut in self._inherit_through.items() if ref in branches}
        self._predecessor_items = {ref: items for ref, items in self._predecessor_items.items() if ref in branches}

    def inherit_work(
        self, branch_ref: str, predecessors: Collection[str], *, predecessor_items: Collection[str] = ()
    ) -> None:
        """Carry the exact predecessor's existing lines, including ones still in flight."""
        through = self._inherit_through.setdefault(branch_ref, self._sequence)
        if predecessor_items and self._work_cutoffs.get(branch_ref, -1) < through:
            self._predecessor_items[branch_ref] = frozenset(predecessor_items)
        for line, order in tuple(self._orders.items()):
            if not self._eligible(line, branch_ref):
                continue
            matches = self._work_refs(line).intersection(predecessors)
            if order <= through and any(self._eligible(line, ref) for ref in matches):
                self._associate(line, branch_ref)
            elif selected := self._predecessor_items.get(branch_ref):
                publications = self._publication_ids(line)
                if publications and publications <= selected:
                    self._associate(line, branch_ref)

    @staticmethod
    def _publication_ids(line: Line) -> frozenset[str]:
        return frozenset(item.said.item_id for item in line.items if hasattr(item, "said")) or frozenset(
            item["item_id"] for item in line.publication_items
        )

    def _work_refs(self, line: Line) -> frozenset[str]:
        return line.work_refs | line.work_tells | frozenset(self._line_work.get(line, ()))

    def _eligible(self, line: Line, branch_ref: str) -> bool:
        return self._orders.get(line, 0) > self._work_cutoffs.get(branch_ref, 0)

    def delegation_eligible(self, line: Line, delegation_id: str) -> bool:
        """Keep delegation evidence only while it survives both request and branch consumption."""
        refs = self._work_refs(line)
        return self._orders.get(line, 0) > self._delegation_cutoffs.get(delegation_id, 0) and (
            not refs or any(self._eligible(line, ref) for ref in refs)
        )

    def context_lines(self, delegation_ids: Sequence[str], work_refs: Sequence[str]) -> tuple[Line, ...]:
        """Return relevant playback lines in their original order."""
        selected: set[Line] = set()
        candidates = [*self.presentations, *self.in_flight_lines()]
        for delegation_id in delegation_ids:
            candidates.extend(self.told.get(delegation_id, ()))
        for reference in work_refs:
            candidates.extend(self.work_told.get(reference, ()))
        for line in candidates:
            branch_match = any(ref in self._work_refs(line) and self._eligible(line, ref) for ref in work_refs)
            source_match = any(
                (ref in (*line.tells, *line.delegation_ids) or line in self.told.get(ref, ()))
                and self.delegation_eligible(line, ref)
                for ref in delegation_ids
            )
            if branch_match or source_match:
                selected.add(line)
        return tuple(sorted(selected, key=lambda item: self._orders.get(item, 0)))

    def context_stamp(self, delegation_ids: Sequence[str], work_refs: Sequence[str]) -> tuple:
        """Invalidate wording for material playback loss, not normal queued-to-completed advancement."""
        loss = {Outcome.CUT, Outcome.NOT_HEARD, Outcome.SYNTHESIS_FAILED, Outcome.PLAYBACK_FAILED}
        return tuple(
            (
                line.number,
                line.text,
                line.heard if line.outcome in loss or line.outcome is Outcome.HEARD and not line.fully_played else None,
                line.outcome in loss,
            )
            for line in self.context_lines(delegation_ids, work_refs)
        )

    def awaiting_result_playback(self, delegation_ids: Sequence[str], work_refs: Sequence[str]) -> bool:
        """Whether earlier results in this context still await their playback record."""
        predecessor_items = {item for ref in work_refs for item in self._predecessor_items.get(ref, ())}
        return any(line.results and line.outcome is None for line in self.context_lines(delegation_ids, work_refs)) or (
            bool(predecessor_items)
            and any(self._publication_ids(line).intersection(predecessor_items) for line in self.in_flight_lines())
        )

    def presentation(self, line: Line) -> dict:
        """Record the words that played and identify individually attributable publications."""
        blended = {item for _, items in line.item_ends if len(items) > 1 for item in items}
        if line.writer_turn is not None and len(line.items) > 1:
            blended.update(line.items)
        results = []
        for item in line.items:
            if not hasattr(item, "said") or item in blended:
                continue
            result = {"delegation_id": item.said.delegation_id, "item_id": item.said.item_id}
            if item.said.attribution is not None:
                result["branch_ref"] = item.said.attribution.branch_ref
                if item.said.attribution.task_ref is not None:
                    result["task_ref"] = item.said.attribution.task_ref
            results.append(result)
        return {
            "line_id": line.number,
            "sequence": self._orders.get(line, 0),
            "kind": line.kind.value,
            "state": line.playback_state,
            "text": line.text,
            "recorded_sentence_prefix": line.heard,
            "audio_started": line.audio_started,
            "complete_conveyance": line.fully_played,
            "work_refs": sorted(line.work_refs),
            "context_work_refs": sorted(self._work_refs(line)),
            "delegation_ids": list(line.delegation_ids),
            "context_delegation_ids": sorted(
                set(line.delegation_ids) | {reference for reference, rows in self.told.items() if line in rows}
            ),
            "results": results or list(line.publication_items),
        }

    def forget_work(self, branch_ref: str) -> None:
        """Consume only this branch's prior context; in-flight old progress cannot reappear when it settles."""
        self._work_cutoffs[branch_ref] = self._sequence
        self._predecessor_items.pop(branch_ref, None)
        self.work_told.pop(branch_ref, None)
        for delegation_id, lines in tuple(self.told.items()):
            retained = [line for line in lines if self._work_refs(line) != frozenset((branch_ref,))]
            if retained:
                self.told[delegation_id] = retained
            else:
                self.told.pop(delegation_id, None)
        for delegation_id, refs in tuple(self._bindings.items()):
            refs.discard(branch_ref)
            if not refs:
                self._bindings.pop(delegation_id)
        self._prune_work_scopes()

    def forget(self, delegation_id: str) -> None:
        """Forget what the caller heard about a delegation: worded into its result, or it ended."""
        self.told.pop(delegation_id, None)
        self._delegation_cutoffs[delegation_id] = self._sequence

    def carry_told(self, delegation_id: str, taker: str) -> None:
        """Move what the caller heard about a delegation to the front of ``taker``'s, which took over its work."""
        earlier = list(self.told.pop(delegation_id, ()))
        for line in self.in_flight_lines():
            if delegation_id in (*line.tells, *line.delegation_ids) and line not in earlier:
                earlier.append(line)
        if earlier:
            self.told[taker] = earlier + [line for line in self.told.get(taker, ()) if line not in earlier]

    def started(self, number: int) -> None:
        """Note response ``number``'s first audio."""
        line = self.lines.get(number)
        if line is not None and not line.audio_started:
            line.audio_started = True
            note = getattr(self.settled, "audio_started", None)
            if callable(note):
                note(line)

    def record_sentences(self, number: int, sentences: Sequence[tuple[str, bool]]) -> None:
        """Record transport-confirmed words before the assistant turn settles."""
        line = self.lines.get(number)
        if line is None:
            return
        line.record_audio(sentences)
        prefix = line.text[: line.played_prefix_end or 0].strip()
        self._record_prefix(line, prefix)

    def finish_stream(self, line: Line) -> None:
        """Check the finalized wording against the words already confirmed by playback."""
        line.streaming = False
        self._record_prefix(line, line.heard)

    def _record_prefix(self, line: Line, prefix: str) -> None:
        complete = bool(prefix and prefix == line.text.strip() and not line.streaming)
        if prefix and (prefix != line.heard or complete != line.audio_complete):
            line.heard = prefix
            line.audio_complete = complete
            if self.audio_recorded is not None:
                self.audio_recorded(line)

    def ended(self, number: int, *, outcome: Outcome = Outcome.HEARD, retryable: bool = False) -> Playback | None:
        """Take a finished response off the output and wait for its aggregator transcript."""
        line = self.lines.get(number)
        if line is None:
            return None
        if not line.audio_started:
            if outcome is not Outcome.PLAYBACK_FAILED:
                self._silent(line)
                return None
            if retryable and self._retry_silent(line):
                return None
        self._finishing[number] = self.lines.pop(number)
        return Playback(line, outcome)

    def cut(self, number: int | None, *, newest: int | None = None) -> Playback | None:
        """Drop the lines the talker started before the interruption that reached the output.

        ``number`` heads the playout; when its audio played, the lines settle once the aggregator reports what played.
        """
        mark = newest if newest is not None else max(self.lines, default=0)
        lines = {each: self.lines.pop(each) for each in list(self.lines) if each <= mark}
        playing = lines.get(number) if number is not None else None
        if playing is not None and not playing.audio_started:
            playing = None
        if playing is None:
            for line in lines.values():
                self._settle(line, Outcome.NOT_HEARD)
            return None
        self._finishing.update(lines)
        outcome = Outcome.HEARD if playing.audio_complete else Outcome.CUT
        return Playback(playing, outcome, tuple(line for line in lines.values() if line is not playing))

    def played(self, playback: Playback, transcript: str) -> bool:
        """Settle each line once using the words recorded by Pipecat for its boundary."""
        played = playback.line
        if self._finishing.get(played.number) is not played:
            return False
        for line in sorted((played, *playback.dropped), key=lambda each: each.number):
            self._finishing.pop(line.number)
            if line is played:
                outcome = playback.outcome
                if not line.audio_complete or outcome is not Outcome.HEARD:
                    words = transcript.split()
                    if words != line.heard.split()[: len(words)]:
                        line.heard = transcript
                if outcome in (Outcome.CUT, Outcome.SYNTHESIS_FAILED, Outcome.PLAYBACK_FAILED):
                    line.record_audio(playback.sentences)
                self._settle(line, outcome)
            else:
                self._settle(line, Outcome.NOT_HEARD)
        return True

    def _silent(self, line: Line) -> None:
        """Say ``line``, which produced no audio, once more, or settle it as not heard."""
        if not self._retry_silent(line):
            self._settle(line, Outcome.NOT_HEARD, audio_exhausted=True)

    def _retry_silent(self, line: Line) -> bool:
        if not line.again or line.retried:
            return False
        line.retried = True
        self.lines.pop(line.number, None)
        self.observe("line.retried", line=line.number)
        self.settled.say_again(line)
        return True

    def _settle(self, line: Line, outcome: Outcome, *, audio_exhausted: bool = False) -> None:
        self.lines.pop(line.number, None)
        if outcome is Outcome.HEARD and line.writer_turn is not None:
            outcome = Outcome.CUT
        line.outcome = outcome
        if line not in self.presentations:
            self.presentations.append(line)
        self.observe(
            "line.settled",
            line=line.number,
            line_kind=line.kind.value,
            outcome=outcome.value,
            audio_started=line.audio_started,
            recorded_sentence_prefix=line.heard,
        )
        if outcome is Outcome.NOT_HEARD:
            self.settled.not_heard(line, audio_exhausted=audio_exhausted)
            return
        for delegation_id in line.tells:
            self.told.setdefault(delegation_id, []).append(line)
        for branch_ref in self._work_refs(line):
            if self._eligible(line, branch_ref):
                self.work_told.setdefault(branch_ref, []).append(line)
        self._prune_work_scopes()
        self.settled.heard(line)
