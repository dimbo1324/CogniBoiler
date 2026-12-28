"""One minute of observations, summed up in the numbers the model judges.

A single reading scatters; the mean of a minute does not. While the unit moves, heat and water
are being stored or given back, so a window also says how fast it moves: a healthy unit on a
ramp must not look like a faulty one at rest.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from insight.observation import CHANNELS
from insight.signals import (
    DRUM_WATER_KG_PER_M,
    OPERATING_POINT,
    RATED_STEAM_KG_S,
    SIGNAL_NAMES,
    Matrix,
    operating_point,
    signals,
)

WINDOW_S = 60.0
# At high simulation speed telemetry may skip steps; fewer rows than this say too little.
MIN_ROWS = 20

# What stores something while it changes: heat in metal and water, water in the drum.
MOTION: tuple[str, ...] = ("steam_load", "pressure", "steam_temp", "power", "fuel", "level")

_LEVEL = CHANNELS.index("drum_level")
_STEAM_LOAD = OPERATING_POINT.index("steam_load")


@dataclass(frozen=True)
class Window:
    """A minute of the unit: its signals, where it runs and how fast it moves."""

    signals: Matrix
    #: In the order of `OPERATING_POINT`.
    point: Matrix
    #: Change over the window, in the order of `MOTION`.
    motion: Matrix
    #: Lowest steam load of the minute: a trip shows here at once, in the mean a minute later.
    least_steam: float


def summarize(times_s: Matrix, rows: Matrix) -> Window:
    """Sum up observations `rows` taken at `times_s`; they need not be evenly spaced."""
    values, points = signals(rows), operating_point(rows)
    centred = times_s - times_s.mean()
    slope = centred / (centred @ centred)
    mean = _mean_beside(slope, times_s)

    moving = np.column_stack(
        [
            points[:, _STEAM_LOAD],
            points[:, OPERATING_POINT.index("pressure")],
            points[:, OPERATING_POINT.index("steam_temp")],
            values[:, SIGNAL_NAMES.index("power_from_steam")],
            values[:, SIGNAL_NAMES.index("fuel_for_load")],
            rows[:, _LEVEL],
        ]
    )
    per_second = slope @ (moving - moving.mean(axis=0))

    means = mean @ values
    # Water that raises the level is in the drum, not lost: it belongs to the balance.
    stored_kg_s = DRUM_WATER_KG_PER_M * per_second[MOTION.index("level")]
    means[SIGNAL_NAMES.index("drum_water_balance")] -= stored_kg_s / RATED_STEAM_KG_S
    return Window(
        signals=means,
        point=mean @ points,
        motion=per_second * WINDOW_S,
        least_steam=float(points[:, _STEAM_LOAD].min()),
    )


def _mean_beside(slope: Matrix, times_s: Matrix) -> Matrix:
    """Weights of the mean that describes the same minute as a least-squares slope.

    What flows in less what flows out is the rate at which the store fills. Summed by parts,
    the fitted slope of the store is a mean of that rate, only not a plain one: the middle of
    the minute counts most. With these weights the two agree whatever happened within the
    minute; with a plain mean they agree only while nothing changes.
    """
    after = np.cumsum(slope[::-1])[::-1]
    return np.concatenate([[0.0], np.diff(times_s) * after[1:]])
