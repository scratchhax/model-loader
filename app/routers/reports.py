"""The Reports tab: every statistic that used to live on the Router tab, plus the model
breakdown neither of them had.

v2 moved the statistics HERE and left the Router tab its controls (per-engine defaults,
backend pinning, auto-switch, recording). The arithmetic lives in app.reports so it stays
testable; this module is routes and template context only.

Like the Router tab's routes these write nothing but this instance's own comparison settings
(headline model, electricity price, rig cost), so /reports/ joins /router/ in the read-only
guard's exemption list in main.py.
"""

from __future__ import annotations

import asyncio

from fastapi import APIRouter, Form, Request
from fastapi.responses import HTMLResponse, RedirectResponse

from .. import api_compare, db, reports, router_api
from ..web import templates

router = APIRouter()


def _page_context(range: str, since: float) -> dict:
    """Everything reports.html renders, built in one place.

    The history queries and the chart geometry are blocking sqlite reads over potentially
    months of rows, so the caller runs this in a thread (the Overview's half-second poll is
    served by the same process).
    """
    totals = router_api.totals(since)
    return {
        "ranges": reports.RANGES,
        "range": range,
        "range_label": reports.range_label(range),
        "totals": totals,
        "compare": api_compare.compare(since, totals),
        "charts": reports.charts(router_api.series(since)),
        "conversations": reports.conversations(since),
        "rows": reports.rows(since),
        "by_model": reports.by_engine_model(since),
        "retention": router_api.retention_state(),
    }


@router.get("/reports", response_class=HTMLResponse)
async def reports_page(request: Request, range: str = "7d") -> HTMLResponse:
    if range not in {k for k, _l, _s in reports.RANGES}:
        range = "7d"
    since = reports.since_for(range)
    ctx = await asyncio.to_thread(_page_context, range, since)
    return templates.TemplateResponse("reports.html", {"request": request, **ctx})


@router.get("/reports/conversation/{conv}", response_class=HTMLResponse)
def conversation(request: Request, conv: str) -> HTMLResponse:
    return templates.TemplateResponse("router_conversation.html", {
        "request": request, "conv": conv, "turns": reports.turns(conv),
        "retention": router_api.retention_state(),
    })


@router.get("/router/conversation/{conv}")
def conversation_redirect(conv: str) -> RedirectResponse:
    """The v1 URL. v2 moved the history to Reports; bookmarks keep working."""
    return RedirectResponse(f"/reports/conversation/{conv}", status_code=308)


@router.post("/reports/compare", response_class=HTMLResponse)
def compare(request: Request, range: str = Form("7d"), headline: str = Form(""),
            kwh_price: str = Form(""), rig_cost: str = Form("")) -> HTMLResponse:
    """Save the comparison's headline model, electricity price and rig cost; re-render the panel.

    All three are this instance's own settings and drive nothing on the host, so the route sits
    with the read-only exemption like the rest of /reports/.
    """
    if headline and any(m["key"] == headline for m in api_compare.MODELS):
        db.set_setting("router.compare_headline", headline)
    if kwh_price.strip():
        try:
            v = float(kwh_price.strip().lstrip("$"))
            if 0 <= v < 10:
                db.set_setting("router.kwh_price", f"{v:g}")
        except ValueError:
            pass
    if rig_cost.strip():
        try:
            v = float(rig_cost.strip().lstrip("$").replace(",", ""))
            if 0 <= v < 1e7:
                db.set_setting("router.rig_cost", f"{v:.2f}")
        except ValueError:
            pass
    if range not in {k for k, _l, _s in reports.RANGES}:
        range = "7d"
    since = reports.since_for(range)
    totals = router_api.totals(since)
    return templates.TemplateResponse("_api_compare.html", {
        "request": request, "range": range, "range_label": reports.range_label(range),
        "compare": api_compare.compare(since, totals)})
