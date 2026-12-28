"""Prometheus metrics of the diagnosis service: what it judged and what it thinks."""

from __future__ import annotations

from prometheus_client import Counter, Gauge, Histogram

JUDGEMENTS = Counter(
    "insight_judgements_total", "Minutes of telemetry judged, by the state they led to.", ["state"]
)
FINDINGS = Counter("insight_findings_total", "Findings raised, by fault.", ["label"])
SUSPICION = Gauge("insight_suspicion", "How sure the model is that something is wrong, 0..1.")
JUDGE_SECONDS = Histogram(
    "insight_judge_seconds",
    "Time to take in one observation, judgements included.",
    buckets=(0.0001, 0.00025, 0.0005, 0.001, 0.0025, 0.005, 0.01, 0.05),
)
UNUSABLE = Counter("insight_unusable_messages_total", "Telemetry that could not be read.")
