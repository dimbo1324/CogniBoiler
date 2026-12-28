"""From a diagnosis to the message on `insights/diagnosis`: words added, plant time to clock."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from cogniboiler_runtime.contracts import (
    DiagnosisCandidate,
    DiagnosisEvidence,
    DiagnosisMessage,
)

from insight.advice import advise
from insight.monitor import Diagnosis


def to_message(
    diagnosis: Diagnosis, model: Mapping[str, Any], *, since_ms: int | None, now_ms: int
) -> DiagnosisMessage:
    """The contract message of one diagnosis; `since_ms` is when its finding came up."""
    words = advise(diagnosis.label) if diagnosis.label is not None else None
    return DiagnosisMessage(
        state=diagnosis.state.value,
        reason=diagnosis.reason,
        suspicion=_rounded(diagnosis.suspicion),
        label=diagnosis.label,
        title=words.title if words else None,
        advice=words.check if words else None,
        confidence=_rounded(diagnosis.confidence),
        since_ms=since_ms,
        evidence=tuple(
            DiagnosisEvidence(item.signal, round(item.deviation, 1), item.text)
            for item in diagnosis.evidence
        ),
        candidates=tuple(
            DiagnosisCandidate(item.label, advise(item.label).title, round(item.probability, 3))
            for item in diagnosis.candidates
        ),
        model=model,
        run_id=diagnosis.run_id,
        scenario=diagnosis.scenario,
        simulation_time_s=diagnosis.time_s,
        timestamp_ms=now_ms,
    )


def _rounded(value: float | None) -> float | None:
    return None if value is None else round(value, 3)
