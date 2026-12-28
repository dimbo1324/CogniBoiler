"""The honest test: unseen episodes through the very watch that runs in the service.

Nothing is judged window by window here. Every episode is played to `insight.monitor.Monitor`
reading by reading, and what counts is what an operator would have seen: how soon a finding
came up after the fault, what it was called, how soon it went away after the repair, and
whether one came up without a fault. The PLC's own alarms on the same episodes are the
yardstick.
"""

from __future__ import annotations

import statistics
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

from insight.model import DiagnosisModel
from insight.monitor import JUDGE_EVERY_S, Diagnosis, Monitor, State
from insight.observation import Observation

from ml.diagnosis.episodes import FAULTS, Episode
from ml.diagnosis.training import RECOVERY_S

SECONDS_PER_HOUR = 3600.0
# The name is read twice: when the operator first looks at the finding, and when the slower
# consequences of the fault have shown.
FIRST_LOOK_S = 30.0
SECOND_LOOK_S = 300.0
# One test episode in this many is played with every second message lost.
THINNED_ONE_IN = 4


@dataclass(frozen=True)
class Outcome:
    """What the watch said about one episode."""

    episode: Episode
    found_s: float | None
    first_name: str | None
    last_name: str | None
    #: Plant time from the repair to the moment the finding was dropped.
    all_clear_s: float | None
    false_alarm: bool
    healthy_s: float

    @property
    def label(self) -> str:
        return self.episode.plan.label

    @property
    def delay_s(self) -> float | None:
        if self.found_s is None or self.episode.onset_s is None:
            return None
        return self.found_s - self.episode.onset_s


def watch(model: DiagnosisModel, episode: Episode) -> list[Diagnosis]:
    """Everything the watch says while the episode plays."""
    monitor = Monitor(model)
    step = 2 if episode.plan.seed % THINNED_ONE_IN == 0 else 1
    said = []
    for time_s, row in zip(episode.times_s[::step], episode.rows[::step], strict=True):
        observation = Observation(
            run_id=1, scenario="", time_s=float(time_s), values=tuple(map(float, row))
        )
        diagnosis = monitor.update(observation)
        if diagnosis is not None:
            said.append(diagnosis)
    return said


def score(model: DiagnosisModel, episode: Episode) -> Outcome:
    """One episode, as somebody at the console would have seen it."""
    end = float("inf")
    onset = end if episode.onset_s is None else episode.onset_s
    repaired = end if episode.repaired_s is None else episode.repaired_s
    said = watch(model, episode)

    during = [d for d in said if onset < d.time_s <= repaired and d.state is State.SUSPECTED]
    found = during[0].time_s if during else None

    def name_after(delay_s: float) -> str | None:
        heard = [d.label for d in during if found is not None and d.time_s <= found + delay_s]
        return heard[-1] if heard else None

    quiet = [d.time_s for d in said if d.time_s > repaired and d.state is not State.SUSPECTED]
    calm = [d for d in said if d.time_s <= onset or d.time_s > repaired + RECOVERY_S]
    return Outcome(
        episode=episode,
        found_s=found,
        first_name=name_after(FIRST_LOOK_S),
        last_name=name_after(SECOND_LOOK_S),
        all_clear_s=quiet[0] - repaired if quiet and found is not None else None,
        # A finding of the fault that lingers after the repair is late, not false.
        false_alarm=any(
            d.since_s is not None and not onset < d.since_s <= repaired + RECOVERY_S for d in calm
        ),
        healthy_s=JUDGE_EVERY_S * sum(d.state in (State.HEALTHY, State.SUSPECTED) for d in calm),
    )


def _median(values: Iterable[float | None]) -> float | None:
    known = [value for value in values if value is not None]
    return round(statistics.median(known), 1) if known else None


def _plc_delay(outcome: Outcome) -> float | None:
    episode = outcome.episode
    if episode.alarm_s is None or episode.onset_s is None:
        return None
    return episode.alarm_s - episode.onset_s


def _figures(outcomes: Sequence[Outcome]) -> dict[str, Any]:
    """What the page says about these faults."""
    found = [o for o in outcomes if o.found_s is not None]
    alarmed = [o for o in outcomes if o.episode.alarm_s is not None]
    return {
        "episodes": len(outcomes),
        "found": len(found),
        "named_at_first": sum(o.first_name == o.label for o in found),
        "named": sum(o.last_name == o.label for o in found),
        "median_delay_s": _median(o.delay_s for o in found),
        "plc_alarms": len(alarmed),
        "median_plc_delay_s": _median(map(_plc_delay, alarmed)),
    }


def scorecard(model: DiagnosisModel, episodes: Sequence[Episode]) -> dict[str, Any]:
    """The figures of the report, over all faults and for each kind."""
    outcomes = [score(model, episode) for episode in episodes]
    faulty = [o for o in outcomes if o.episode.onset_s is not None]
    kinds = []
    for label in FAULTS:
        mine = [o for o in faulty if o.label == label]
        if mine:
            mistaken = {o.first_name for o in mine if o.first_name not in (None, label)}
            kinds.append(
                {"label": label, **_figures(mine), "taken_for": sorted(map(str, mistaken))}
            )
    return {
        **_figures(faulty),
        "earlier_than_plc": sum(
            o.found_s is not None and (o.episode.alarm_s is None or o.found_s < o.episode.alarm_s)
            for o in faulty
        ),
        "median_all_clear_s": _median(o.all_clear_s for o in faulty),
        "false_alarms": sum(o.false_alarm for o in outcomes),
        "healthy_hours": round(sum(o.healthy_s for o in outcomes) / SECONDS_PER_HOUR, 1),
        "kinds": kinds,
    }
