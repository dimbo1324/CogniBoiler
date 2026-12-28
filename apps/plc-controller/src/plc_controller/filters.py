"""Input filters: what a slow loop sees of an instrument that scatters.

A real transmitter scatters by a fraction of a percent from one reading to the next. A
proportional loop hands that straight to its valve, which then trembles all day and wears out.
A first-order filter in front of the loop takes the tremble away and costs a lag, so its time
constant stays well below the time the loop itself needs. Protection never reads through one:
an interlock acts on the reading as it comes.
"""

from __future__ import annotations


class InputFilter:
    """A first-order lag that starts at the first reading it sees."""

    def __init__(self, time_constant_s: float) -> None:
        self._time_constant_s = time_constant_s
        self._value: float | None = None

    @property
    def value(self) -> float | None:
        """The last filtered reading, None before the first one."""
        return self._value

    def reset(self) -> None:
        """Forget the past: the next reading is taken as it is."""
        self._value = None

    def step(self, reading: float, dt: float) -> float:
        """Take one reading, `dt` seconds after the last, and return the filtered one."""
        if self._value is None:
            self._value = reading
        else:
            self._value += (reading - self._value) * dt / (self._time_constant_s + dt)
        return self._value
