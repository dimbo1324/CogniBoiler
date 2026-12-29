"""The watch over a running unit: from observations to a diagnosis that does not flicker.

Every ten seconds of plant time the last minute is judged. One suspicious minute is noise; the
finding needs several in a row, and it is dropped only after several calm ones. The watch
stands by while the unit starts or is off load (`insight.readiness`) and where the model has
never been, and it calls itself blind when an instrument has failed: a frozen reading agrees
with nothing, and every conclusion from it would be wrong.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from enum import StrEnum

import numpy as np

from insight.model import HEALTHY, DiagnosisModel, Judgement
from insight.observation import Observation
from insight.readiness import LoadGate
from insight.signals import SIGNALS, as_matrix
from insight.windows import MIN_ROWS, WINDOW_S, Window, summarize

JUDGE_EVERY_S = 10.0
# Telemetry that skips more plant time than this has a hole; the window starts over.
MAX_GAP_S = 15.0
# A finding is dropped once the suspicion stays below this for as many windows as raised it.
CALM_SUSPICION = 0.1
# The name of a finding follows the mean of this many last judgements.
NAMING_WINDOWS = 6
MAX_EVIDENCE = 3
MAX_CANDIDATES = 3
# A signal is worth naming as evidence from this many healthy standard deviations on.
NOTABLE_DEVIATION = 2.0


class State(StrEnum):
    """What the watch can say about the unit."""

    STANDBY = "standby"
    BLIND = "blind"
    HEALTHY = "healthy"
    SUSPECTED = "suspected"


@dataclass(frozen=True)
class Evidence:
    """One signal that led to a finding."""

    signal: str
    #: In healthy standard deviations; the sign says above or below.
    deviation: float
    text: str


@dataclass(frozen=True)
class Candidate:
    """A fault the model considers, with its probability."""

    label: str
    probability: float


@dataclass(frozen=True)
class Diagnosis:
    """What the watch says at one moment of plant time."""

    state: State
    run_id: int
    scenario: str
    time_s: float
    #: Why the watch stands by or is blind; empty otherwise.
    reason: str = ""
    suspicion: float | None = None
    label: str | None = None
    confidence: float | None = None
    #: Plant time at which the finding was first raised.
    since_s: float | None = None
    evidence: tuple[Evidence, ...] = ()
    candidates: tuple[Candidate, ...] = ()


class Monitor:
    """Feeds one run of observations to the model and keeps the finding steady."""

    def __init__(self, model: DiagnosisModel) -> None:
        self._model = model
        self._rows: deque[Observation] = deque()
        self._run_id: int | None = None
        self._next_judgement_s = 0.0
        self._gate = LoadGate()
        self._recent: deque[Judgement] = deque(maxlen=NAMING_WINDOWS)
        self._suspicious = 0
        self._calm = 0
        self._since_s: float | None = None

    def update(self, observation: Observation) -> Diagnosis | None:
        """Take one observation; a diagnosis every `JUDGE_EVERY_S` of plant time."""
        last = self._rows[-1] if self._rows else None
        if observation.run_id != self._run_id or (
            last is not None and observation.time_s < last.time_s
        ):
            self._start_over(observation)
        elif last is not None and observation.time_s - last.time_s > MAX_GAP_S:
            self._rows.clear()
        elif last is not None and observation.time_s == last.time_s:
            # The plant publishes a moment again when a fault is set or cleared: the flows are
            # already those of the next second, the level is still what the old flows made it.
            return None
        self._rows.append(observation)
        while observation.time_s - self._rows[0].time_s > WINDOW_S:
            self._rows.popleft()

        if observation.time_s < self._next_judgement_s:
            return None
        self._next_judgement_s = observation.time_s + JUDGE_EVERY_S
        return self._judge(observation)

    def _start_over(self, observation: Observation) -> None:
        self._run_id = observation.run_id
        self._rows.clear()
        self._next_judgement_s = observation.time_s
        self._gate = LoadGate()
        self._forget()

    def _forget(self) -> None:
        self._recent.clear()
        self._suspicious = self._calm = 0
        self._since_s = None

    def _judge(self, now: Observation) -> Diagnosis:
        failed = sorted({name for row in self._rows for name in row.failed})
        if failed:
            self._forget()
            return self._say(State.BLIND, now, f"failed instrument: {', '.join(failed)}")
        covered = now.time_s - self._rows[0].time_s
        if covered < WINDOW_S - JUDGE_EVERY_S / 2 or len(self._rows) < MIN_ROWS:
            return self._say(State.STANDBY, now, "collecting the first minute of readings")
        window = summarize(
            np.array([row.time_s for row in self._rows]),
            as_matrix([row.values for row in self._rows]),
        )
        reason = self._gate.reason_to_wait(now.time_s, window)
        if not reason and not self._model.knows(window):
            reason = "the unit runs where the model has never been"
        if reason:
            self._forget()
            return self._say(State.STANDBY, now, reason)
        return self._conclude(now, window)

    def _conclude(self, now: Observation, window: Window) -> Diagnosis:
        judgement = self._model.judge(window)
        self._recent.append(judgement)
        self._suspicious = (
            self._suspicious + 1 if judgement.suspicion > self._model.threshold else 0
        )
        self._calm = self._calm + 1 if judgement.suspicion < CALM_SUSPICION else 0
        if self._since_s is None and self._suspicious >= self._model.persistence:
            self._since_s = now.time_s
        elif self._since_s is not None and self._calm >= self._model.persistence:
            self._since_s = None
        if self._since_s is None:
            return Diagnosis(
                state=State.HEALTHY,
                run_id=now.run_id,
                scenario=now.scenario,
                time_s=now.time_s,
                suspicion=judgement.suspicion,
            )
        return self._name(now, self._since_s, judgement)

    def _name(self, now: Observation, since_s: float, judgement: Judgement) -> Diagnosis:
        """The finding with its most likely name, over the last judgements together."""
        heard = list(self._recent)
        share = {
            label: sum(j.probabilities[label] for j in heard) / len(heard)
            for label in self._model.labels
            if label != HEALTHY
        }
        total = sum(share.values())
        ranked = sorted(share.items(), key=lambda item: item[1], reverse=True)
        label = ranked[0][0]
        return Diagnosis(
            state=State.SUSPECTED,
            run_id=now.run_id,
            scenario=now.scenario,
            time_s=now.time_s,
            suspicion=judgement.suspicion,
            label=label,
            confidence=ranked[0][1] / total,
            since_s=since_s,
            evidence=self._evidence(label, judgement),
            candidates=tuple(
                Candidate(name, value / total) for name, value in ranked[:MAX_CANDIDATES]
            ),
        )

    def _evidence(self, label: str, judgement: Judgement) -> tuple[Evidence, ...]:
        support = self._model.support(label, judgement.deviations)
        words = {signal.name: signal for signal in SIGNALS}
        speaking = sorted(
            (
                name
                for name, weight in support.items()
                if weight > 0.0 and abs(judgement.deviations[name]) >= NOTABLE_DEVIATION
            ),
            key=lambda name: support[name],
            reverse=True,
        )
        return tuple(
            Evidence(
                signal=name,
                deviation=judgement.deviations[name],
                text=words[name].high if judgement.deviations[name] > 0 else words[name].low,
            )
            for name in speaking[:MAX_EVIDENCE]
        )

    @staticmethod
    def _say(state: State, now: Observation, reason: str) -> Diagnosis:
        return Diagnosis(
            state=state,
            run_id=now.run_id,
            scenario=now.scenario,
            time_s=now.time_s,
            reason=reason,
        )
