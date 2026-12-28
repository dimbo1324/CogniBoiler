"""Fitting, on data made so that the right answer is known in advance."""

from __future__ import annotations

import numpy as np
import pytest
from insight.model import HEALTHY
from insight.observation import CHANNELS
from insight.signals import SIGNAL_NAMES
from insight.windows import MOTION

from ml.diagnosis.episodes import Episode, Plan
from ml.diagnosis.training import (
    LABELS,
    MIN_SCATTER,
    PERSISTENCE,
    RECOVERY_S,
    Windows,
    cut,
    fit,
    named,
    suspicions,
    with_threshold,
)

WINDOWS_EACH = 60
# The healthy baseline has 66 terms to find; real sets hold tens of thousands of windows.
HEALTHY_WINDOWS = 1200
SIGNALS = len(SIGNAL_NAMES)


def windows(seed: int) -> Windows:
    """Every fault pushes a pair of signals of its own; a healthy unit only scatters."""
    draw = np.random.default_rng(seed)
    counts = [HEALTHY_WINDOWS if label == HEALTHY else WINDOWS_EACH for label in LABELS]
    labels = np.repeat(np.array(LABELS), counts)
    count = len(labels)
    points = np.column_stack(
        [
            draw.uniform(0.5, 1.0, count),
            draw.uniform(0.95, 1.02, count),
            draw.uniform(0.6, 2.5, count),
            draw.uniform(-20.0, 10.0, count),
        ]
    )
    signals = 0.01 * draw.standard_normal((count, SIGNALS))
    # The healthy value of a signal moves with the load; the baseline has to learn that.
    signals[:, 9] += 0.2 + 0.7 * points[:, 0]
    for index, label in enumerate(LABELS):
        if label != HEALTHY:
            rows = labels == label
            # There are more faults than signals: the later ones push the other way.
            push = 0.15 if index < SIGNALS else -0.15
            signals[rows, index % SIGNALS] += push
            signals[rows, (index + 5) % SIGNALS] += push
    return Windows(
        signals=signals,
        points=points,
        motions=np.zeros((count, len(MOTION))),
        labels=labels,
        episode=np.arange(count) // 10,
    )


@pytest.fixture(scope="module")
def model():
    return fit(windows(1))


def test_the_signatures_name_what_they_have_not_seen(model) -> None:
    unseen = windows(2)
    level = suspicions(model, unseen)
    healthy = unseen.labels == HEALTHY
    assert level[healthy].max() < level[~healthy].min()


def test_the_fit_stands_at_the_optimum(model) -> None:
    """A Newton fit that stopped early would depend on where it started."""
    again = fit(windows(1))
    assert np.array_equal(model.weights, again.weights)
    # At the optimum the penalised weights of all labels balance out signal by signal.
    assert model.weights.sum(axis=0) == pytest.approx(np.zeros(2 * SIGNALS), abs=1e-6)


def test_a_perfect_positioner_is_not_believed(model) -> None:
    for name, least in MIN_SCATTER.items():
        assert model.scatter[SIGNAL_NAMES.index(name)] >= least


def caution(model) -> float:
    return float(model.bias[model.labels.index(HEALTHY)])


def test_a_finding_means_more_likely_than_not(model) -> None:
    ready = with_threshold(model, windows(3))
    assert (ready.threshold, ready.persistence) == (0.5, PERSISTENCE)
    unseen = windows(4)
    assert suspicions(ready, unseen)[unseen.labels == HEALTHY].max() < 0.5


def test_a_restless_healthy_unit_makes_the_model_cautious(model) -> None:
    calm, restless = windows(3), windows(3)
    rows = np.flatnonzero(restless.labels == HEALTHY)[:10]
    restless.signals[rows] = windows(3).signals[restless.labels == LABELS[3]][:10]
    assert caution(with_threshold(model, restless)) > caution(with_threshold(model, calm))


def test_the_version_follows_the_numbers(model) -> None:
    one = named(with_threshold(model, windows(3)), "2026-12-28")
    assert one.version.startswith("2026-12-28-")
    assert one.version == named(with_threshold(model, windows(3)), "2026-12-28").version
    assert one.version != named(model, "2026-12-28").version


class TestCut:
    def episode(
        self,
        kind: str,
        onset: float | None,
        steam: float = 200.0,
        repaired: float | None = None,
    ) -> Episode:
        """Five minutes that never change; only the plan says what they are."""
        row = np.ones(len(CHANNELS))
        row[CHANNELS.index("steam_flow")] = steam
        row[CHANNELS.index("steam_temp")] = 811.0
        row[CHANNELS.index("drum_pressure")] = 140.0e5
        times = np.arange(1.0, 301.0)
        rows = np.tile(row, (300, 1))
        return Episode(Plan(kind, 1), times, rows, onset, repaired, None, None)

    def test_a_window_with_a_little_of_the_fault_belongs_to_nobody(self) -> None:
        found = cut([self.episode("steam_leak", 100.0)])
        assert (found.labels == HEALTHY).sum() == 5  # ends at 60, 70, 80, 90, 100
        assert (found.labels == "steam_leak").sum() == 17  # ends at 140 ... 300
        assert len(found.labels) == 22

    def test_after_the_repair_the_unit_recovers_and_is_healthy_again(self) -> None:
        # The first whole minute ends after the repair, so nothing of the fault is left.
        found = cut([self.episode("steam_leak", 10.0, repaired=30.0)])
        assert set(found.labels) == {HEALTHY}
        assert len(found.labels) == 1 + int(300 - 30 - RECOVERY_S) // 10

    def test_a_unit_off_load_teaches_nothing(self) -> None:
        found = cut([self.episode(HEALTHY, None, steam=20.0), self.episode(HEALTHY, None)])
        assert set(found.episode) == {1}
