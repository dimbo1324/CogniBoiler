"""Early diagnosis: the current one, and the findings of the past.

Read-only by design. The diagnosis service has no way to the plant and these routes offer
none: what to do about a finding is decided by a person, through the PLC routes.
"""

from __future__ import annotations

from functools import partial
from typing import Any

from cogniboiler_runtime import MILLISECONDS_PER_DAY, now_ms
from fastapi import APIRouter, Query, Request

from api_gateway.auth.rbac import ViewerUser
from api_gateway.insight_state import InsightState
from api_gateway.limits import MAX_EPOCH_MS
from api_gateway.problems import UPSTREAM_RESPONSES, historian_call
from api_gateway.routers.history import resolve_range
from api_gateway.schemas.insights import FindingResponse, InsightResponse
from api_gateway.upstreams import HistorianClient

router = APIRouter(prefix="/api/v1/insights", tags=["insights"])


@router.get("", response_model=InsightResponse)
async def current_diagnosis(request: Request, _: ViewerUser) -> InsightResponse:
    """What the early diagnosis makes of the unit; `available` is false without the service."""
    state: InsightState = request.app.state.insight_state
    return state.view


@router.get("/findings", response_model=list[FindingResponse], responses=UPSTREAM_RESPONSES)
async def past_findings(
    _: ViewerUser,
    historian: HistorianClient,
    start_ms: int | None = Query(default=None, ge=0, le=MAX_EPOCH_MS, description="[UTC epoch ms]"),
    end_ms: int | None = Query(default=None, ge=0, le=MAX_EPOCH_MS, description="[UTC epoch ms]"),
    limit: int = Query(default=50, ge=1, le=500),
) -> list[FindingResponse]:
    """Findings raised in a range (the last day by default), newest first."""
    end = end_ms if end_ms is not None else now_ms()
    start, end = resolve_range(
        start_ms if start_ms is not None else max(end - MILLISECONDS_PER_DAY, 0), end
    )
    async with historian_call():
        rows = await historian.run(
            partial(historian.fetch_findings, start_ms=start, end_ms=end, limit=limit)
        )
    return [_finding(row) for row in rows]


def _finding(row: dict[str, Any]) -> FindingResponse:
    since_ms = int(row["timestamp_ms"])
    label = str(row.get("label") or "")
    return FindingResponse(
        since_ms=since_ms,
        last_seen_ms=int(row.get("last_seen_ms") or since_ms),
        label=label,
        title=str(row.get("title") or label),
        confidence=float(row.get("confidence") or 0.0),
        evidence=str(row.get("evidence") or ""),
        run_id=int(row.get("run_id") or 0),
        scenario=str(row.get("scenario") or ""),
    )
