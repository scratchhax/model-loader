"""The Router tab: per-engine routing controls — pin, what runs next, auto-switch, recording.

The STATISTICS moved to Reports in v2 (app.reports + /reports): totals, charts, the cost
comparison, conversations and the request history. What stays here is what changes the box's
behaviour; what stays worth reading after the fact lives on one page.
"""

from __future__ import annotations

import asyncio

from fastapi import APIRouter, Form, Request
from fastapi.responses import HTMLResponse, RedirectResponse

from .. import db, engine_controls, router_api
from ..config import settings
from ..web import templates, _form_note, _toast

router = APIRouter()


# ===================================================================== Router
#
# These routes are exempt from the read-only guard (see main._READONLY_ALLOW): they write only to this
# instance's own database and drive nothing on the host - no container, no models.ini, no engine.


@router.get("/router", response_class=HTMLResponse)
async def router_page(request: Request, range: str = "") -> HTMLResponse:
    # v1's range picker lived on this tab's own URL (/router?range=7d); v2 moved the stats to
    # Reports, so a bookmarked window keeps working - the stats land where they now live.
    if range:
        return RedirectResponse(f"/reports?range={range}", status_code=308)
    # Discovery is async; everything after it (docker listings, install configs on disk) is
    # blocking, so it runs in a thread. On the event loop it stalled every other request this
    # process serves, the Overview's half-second poll included.
    bs, _by_model = await router_api._live_map()
    ctx = await asyncio.to_thread(_router_page_context, bs)
    return templates.TemplateResponse("router.html", {"request": request, **ctx})


def _router_page_context(bs: list[dict]) -> dict:
    return {
        **engine_controls.rows_context(bs),
        "backends": bs,
        "recording": db.get_setting("router.record", "1") != "0",
        "port": settings.router_port,
    }


@router.post("/router/default", response_class=HTMLResponse)
def router_set_default(engine: str = Form(...), model: str = Form("")) -> HTMLResponse:
    if engine not in router_api.ENGINES:
        return _form_note(False, f"unknown engine {engine!r}")
    db.set_setting(f"router.default.{engine}", model.strip())
    if engine == "strata" and model.strip():
        # For Strata the value is an INSTALL TAG, because that is the unit you can choose - the
        # loaded model cannot be changed without a restart. Applying it means writing the same
        # pin file the Strata tab writes, which a read-only instance must not do: two instances
        # driving the same engine is how this setup produced crash loops.
        from . import strata as strata_router
        tag = model.strip()
        # The same pair and folder the Strata tab's own button writes: a finished download that
        # Strata has not set up yet needs its folder, or setup would download it all again.
        sel = strata_router.selection_for_tag(tag)
        if sel is None:
            return _form_note(False, f"{tag} is still downloading; it can be chosen when it finishes")
        fam, mdl, gguf_dir = sel
        if settings.router_readonly:
            return _form_note(True, f"{tag} recorded as the Strata default. This instance is "
                                    f"read-only, so apply it from the live Model Loader's "
                                    f"Strata page ({fam} / {mdl})", label="noted, not applied")
        ok, msg = strata_router.apply_selection(fam, mdl, gguf_dir)
        return _form_note(ok, msg + ("; restart Strata to apply" if ok else ""),
                          label="saved, applies on next start")
    return _form_note(True, f"{engine} now defaults to {model or '(none)'}")


@router.post("/router/backend", response_class=HTMLResponse)
def router_set_backend(engine: str = Form(...), backend: str = Form("")) -> HTMLResponse:
    """Pin an engine's traffic to one container, or clear it back to automatic."""
    if engine not in router_api.ENGINES:
        return _form_note(False, f"unknown engine {engine!r}")
    db.set_setting(f"router.backend.{engine}", backend.strip())
    return _form_note(True, f"{engine} pinned to {backend}" if backend.strip()
                      else f"{engine} back to automatic (CPU last, purpose-named servers after the "
                           f"general router)")


@router.post("/router/recording", response_class=HTMLResponse)
def router_set_recording(request: Request, on: str = Form("1")) -> HTMLResponse:
    """The kill switch. Off, the router still routes but writes nothing.

    It exists so that if accounting ever misbehaves - a lock, a slow write, a bad migration -
    turning it off is one click rather than editing config and restarting under pressure, while
    inference keeps working.
    """
    db.set_setting("router.record", "1" if on == "1" else "0")
    return templates.TemplateResponse("_recording_toggle.html", {
        "request": request, "recording": db.get_setting("router.record", "1") != "0"})


@router.post("/router/autoswitch", response_class=HTMLResponse)
def router_set_autoswitch(request: Request, engine: str = Form(...), on: str = Form("")) -> HTMLResponse:
    """Let a request for `engine` hand it the cards, instead of being refused.

    Per engine and off by default, because this is the one control here that moves hardware on
    its own: turning it on means a client picking a name in a model dropdown can stop the engine
    somebody else is using. The guards live in router_api.may_autoswitch() - it refuses while
    anything is in flight on the other engine, and for a settle period after the last switch -
    but the decision to allow it at all is this switch, and it is yours.
    """
    if engine not in router_api.ENGINES:
        return _toast(False, f"unknown engine {engine}")
    db.set_setting(f"router.autoswitch.{engine}", "1" if on == "1" else "")
    # The switch itself, re-rendered in its new state - not a "Saved" chip, which replaced the
    # control and left nothing to click until a reload.
    return templates.TemplateResponse("_autoswitch_toggle.html", {
        "request": request, "e": engine, "on": router_api.autoswitch_enabled(engine),
        "dwell": int(router_api.dwell_s())})
