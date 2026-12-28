"""The memory of a latched trip, which outlives the process.

A real PLC keeps its trip latch in retentive memory: losing power does not reset the unit.
Here the cause of the trip lives in one small file for as long as the E-Stop is latched,
and a reset removes it. A PLC that starts and finds the file comes up latched, holds the
unit and waits for a person.

The memory fails towards the safe side. A file that cannot be read counts as a latched
trip of unknown cause, because forgetting a trip must never look like a healthy unit. A
file that cannot be written never delays or prevents the trip: the latch stands in the
running PLC, and every scan tries again.
"""

from __future__ import annotations

import json
import logging
import math
import os
from pathlib import Path

from cogniboiler_runtime import now_ms

from plc_controller.safety_limits import SafetyAction, SafetyEvent, SafetyLevel

logger = logging.getLogger(__name__)

LATCH_FILE_NAME: str = "estop-latch.json"

# The cause a PLC reports when its memory says "tripped" but not why.
UNREADABLE_MEMORY: str = "latch_memory"


class LatchMemory:
    """One file that exists while the E-Stop is latched."""

    def __init__(self, directory: Path) -> None:
        self._path = directory / LATCH_FILE_NAME
        self._failing = False

    @property
    def path(self) -> Path:
        return self._path

    def recall(self) -> SafetyEvent | None:
        """The trip that was latched when the PLC last stopped, or None."""
        try:
            text = self._path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return None
        except (OSError, UnicodeDecodeError) as exc:
            return self._unknown_cause(exc)
        try:
            return _decode(text)
        except (ValueError, TypeError, KeyError) as exc:
            return self._unknown_cause(exc)

    def remember(self, event: SafetyEvent) -> bool:
        """Write the latched trip down; False if the file could not be written."""
        partial = self._path.with_suffix(".partial")
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            with partial.open("w", encoding="utf-8") as file:
                file.write(_encode(event))
                file.flush()
                os.fsync(file.fileno())
            os.replace(partial, self._path)
        except OSError as exc:
            if not self._failing:
                logger.warning(
                    "The latched trip could not be written to %s: %s. The latch holds "
                    "while this PLC runs, but a restart would lose it; every scan "
                    "tries again",
                    self._path,
                    exc,
                )
            self._failing = True
            return False
        self._failing = False
        return True

    def forget(self) -> None:
        """Remove the latched trip after a reset."""
        try:
            self._path.unlink(missing_ok=True)
        except OSError as exc:
            logger.warning(
                "The reset trip could not be removed from %s: %s. After a restart the "
                "PLC will come up latched and need another reset",
                self._path,
                exc,
            )

    def _unknown_cause(self, reason: Exception) -> SafetyEvent:
        logger.warning(
            "The trip memory %s cannot be read (%s): the PLC starts latched",
            self._path,
            reason,
        )
        return _event(UNREADABLE_MEMORY, 1.0, 1.0, now_ms())


def _event(
    parameter: str, value: float, threshold: float, timestamp_ms: int
) -> SafetyEvent:
    return SafetyEvent(
        timestamp_ms=timestamp_ms,
        parameter=parameter,
        value=value,
        threshold=threshold,
        level=SafetyLevel.TRIP,
        action=SafetyAction.EMERGENCY_STOP,
    )


def _encode(event: SafetyEvent) -> str:
    # `allow_nan` stays on: a trip caused by a reading that is not a number must be
    # remembered as well, and Python reads its own NaN back.
    return json.dumps(
        {
            "parameter": event.parameter,
            "value": event.value,
            "threshold": event.threshold,
            "timestamp_ms": event.timestamp_ms,
        }
    )


def _decode(text: str) -> SafetyEvent:
    stored = json.loads(text)
    parameter = stored["parameter"]
    if not isinstance(parameter, str) or not parameter:
        raise ValueError("no parameter")
    threshold = float(stored["threshold"])
    if math.isnan(threshold):
        raise ValueError("no threshold")
    return _event(
        parameter, float(stored["value"]), threshold, int(stored["timestamp_ms"])
    )
