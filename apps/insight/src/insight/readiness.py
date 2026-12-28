"""When the unit may be judged at all: on load, and warmed through after a start.

A start is healthy and looks like nothing the baseline knows: metal and water take up heat,
the steam is cold, valves move a lot. The model would call it a fault. So after every start
the watch waits until the main steam has reached its temperature and five minutes more. A unit
that is found on load with hot steam has nothing to wait for.
"""

from __future__ import annotations

from insight.signals import OPERATING_POINT
from insight.windows import Window

# Steam flow, as a fraction of rated, from which the unit counts as running.
ON_LOAD = 0.45
# Main steam this close to rated is up to temperature; an engineer may well set it lower.
WARM_STEAM_MARGIN_K = 25.0
SETTLING_S = 300.0
# A cold unit needs about forty minutes on load; an instrument that reads low must not
# keep the watch waiting for ever.
LONGEST_WARM_UP_S = 3600.0

_STEAM_TEMP = OPERATING_POINT.index("steam_temp")


class LoadGate:
    """Follows the unit window by window and says why it cannot be judged yet."""

    def __init__(self) -> None:
        self._on_load_since: float | None = None
        self._warm_since: float | None = None
        self._start_seen = False

    def reason_to_wait(self, time_s: float, window: Window) -> str:
        """Why the window ending at `time_s` must not be judged; empty when it may be."""
        if window.least_steam < ON_LOAD:
            self._on_load_since = self._warm_since = None
            self._start_seen = True
            return "the unit is not on load"
        if self._on_load_since is None:
            self._on_load_since = time_s
        if self._warm_since is None:
            warm = window.point[_STEAM_TEMP] >= -WARM_STEAM_MARGIN_K
            if not warm and time_s - self._on_load_since < LONGEST_WARM_UP_S:
                return "the steam is not up to temperature yet"
            self._warm_since = time_s
        if self._start_seen and time_s - self._warm_since < SETTLING_S:
            return "the unit is settling after its start"
        return ""
