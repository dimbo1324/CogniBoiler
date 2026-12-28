"""The diagnosis service as the gateway knows it: whether it is there, and its last word.

The service is optional, so its absence is a state to show and never an error. Presence comes
from its retained availability topic; while the gateway itself has no broker, it knows
nothing about the service and says "not available".
"""

from __future__ import annotations

from dataclasses import asdict

from cogniboiler_runtime.contracts import ContractError, DiagnosisMessage

from api_gateway.schemas.insights import DiagnosisResponse, InsightResponse

_PRESENCE = {b"online": True, b"offline": False}


class InsightState:
    """Fed by the realtime source, read by the REST route and the live channel."""

    def __init__(self) -> None:
        self._online = False
        self._diagnosis: DiagnosisResponse | None = None

    def heard(self, message: DiagnosisMessage) -> None:
        self._diagnosis = DiagnosisResponse.model_validate(asdict(message))

    def presence(self, payload: bytes) -> None:
        online = _PRESENCE.get(payload.strip().lower())
        if online is None:
            raise ContractError("availability is neither online nor offline")
        self._online = online

    def lost_sight(self) -> None:
        """The broker is out of reach: whatever was known about the service is old."""
        self._online = False

    @property
    def view(self) -> InsightResponse:
        """The last word stands only while the service does."""
        return InsightResponse(
            available=self._online, diagnosis=self._diagnosis if self._online else None
        )
