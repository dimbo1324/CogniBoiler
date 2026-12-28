"""Schemas of the early diagnosis: what the unit looks like, and why.

The diagnosis is advice from a service the platform can do without. `available` says whether
that service is there; everything else on these pages may be missing.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

DiagnosisStateName = Literal["standby", "blind", "healthy", "suspected"]


class EvidenceResponse(BaseModel):
    """One comparison of readings that speaks for the finding."""

    signal: str
    deviation: float = Field(
        ..., description="In standard deviations of a healthy unit; the sign says which way."
    )
    text: str = Field(..., description="The deviation in words.")


class CandidateResponse(BaseModel):
    """A fault the finding may be."""

    label: str
    title: str
    probability: float = Field(..., description="Share of the suspicion, 0..1.")


class ModelCardResponse(BaseModel):
    """Which model speaks, and how it did on episodes it had never seen."""

    version: str
    episodes: int | None = Field(default=None, description="Faults in the test.")
    found: int | None = None
    named: int | None = Field(default=None, description="Found and called by the right name.")
    median_delay_s: float | None = Field(
        default=None, description="From the fault to the finding, in plant time."
    )
    false_alarms: int | None = None
    healthy_hours: float | None = Field(
        default=None, description="Healthy running the false alarms were counted over."
    )


class DiagnosisResponse(BaseModel):
    """What the diagnosis service makes of the unit right now. Nothing acts on it."""

    state: DiagnosisStateName = Field(
        ...,
        description=(
            "standby: nothing to judge yet, see `reason`; blind: an instrument has failed; "
            "healthy; suspected: something is wrong, see `title` and `evidence`."
        ),
    )
    reason: str
    suspicion: float | None = Field(..., description="How sure the model is of a fault, 0..1.")
    label: str | None
    title: str | None = Field(..., description="The most likely fault in words.")
    advice: str | None = Field(..., description="What to look at first.")
    confidence: float | None = Field(..., description="Share of the most likely fault, 0..1.")
    since_ms: int | None = Field(..., description="When the finding came up [UTC epoch ms].")
    evidence: list[EvidenceResponse]
    candidates: list[CandidateResponse]
    model: ModelCardResponse
    run_id: int
    scenario: str
    simulation_time_s: float
    timestamp_ms: int


class InsightResponse(BaseModel):
    """The diagnosis service and its last word."""

    available: bool = Field(..., description="Whether the diagnosis service is connected.")
    diagnosis: DiagnosisResponse | None


class FindingResponse(BaseModel):
    """One finding from the history: from when to when, and what it was called."""

    since_ms: int = Field(..., description="When it came up [UTC epoch ms].")
    last_seen_ms: int = Field(..., description="When it was last confirmed [UTC epoch ms].")
    label: str
    title: str
    confidence: float
    evidence: str
    run_id: int
    scenario: str
