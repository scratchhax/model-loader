"""The gufo engine settings pages: edit each container's compose `command:` and recreate.

Multiple gufo containers are configured in the engines YAML file
 (`settings.gufo_engines_file`, default /gufo-compose/engines.yaml): container name -> compose
path (container side). Each page edits one container's compose `command:`.

Apply is ASYNCHRONOUS: the POST writes the compose file and returns at once; a background task
does recreate -> health-poll -> restore-on-failure. The page shows a "recreating" banner that
polls /engines/gufo/status, which HX-Redirects back when the job finishes. All blocking docker
SDK work runs in threads so the event loop (and the rest of the UI) stays responsive.
"""
from __future__ import annotations

import asyncio
import shlex
import time
from pathlib import Path
from urllib.parse import quote

import httpx
from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse, Response

from .. import db, gufo_config, gufo_recreate, services
from ..config import settings
from ..web import _toast, templates

router = APIRouter()

_MAX_BACKUPS = 10
_READY_TIMEOUT_S = 420.0          # a cold gufo load can take minutes (engine_registry)
_POLL_S = 3.0

# container name -> {"status": "running"|"done"|"error", "msg": ...}
_APPLY_JOBS: dict[str, dict] = {}

_STATUS_RUNNING_HTML = (
    '<div id="gufo-apply-status" class="mt-4 rounded-md bg-amber-50 dark:bg-amber-950/20 '
    'text-amber-800 dark:text-amber-300 px-4 py-3 text-sm" '
    'hx-get="/engines/gufo/status?container={name}" hx-trigger="every 3s" hx-swap="outerHTML">'
    'Recreating <span class="font-mono">{name}</span> &hellip; the model is reloading. '
    'This page refreshes itself when the engine is ready.</div>'
)


def _engines() -> dict[str, Path]:
    return settings.gufo_engines()


def _default_engine() -> str:
    return next(iter(_engines()), "gufo-engine")


def _compose_path(name: str) -> Path:
    return _engines()[name]


def _backup_dir() -> Path:
    # The compose files are single-file mounts, so their directories are not writable for
    # siblings; backups live in the app's own data dir (always persistent, always writable).
    d = Path(settings.data_dir)
    d.mkdir(parents=True, exist_ok=True)
    return d


def _port_of(cmd: str) -> int:
    toks = cmd.split()
    for i, t in enumerate(toks):
        if t in ("--port", "-p") and i + 1 < len(toks):
            try:
                return int(toks[i + 1])
            except ValueError:
                pass
    return 8080


def _wait_ready(name: str, port: int, timeout: float = _READY_TIMEOUT_S) -> bool:
    host = services.backend_host(name)
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            r = httpx.get(f"http://{host}:{port}/v1/models", timeout=3.0)
            if r.status_code == 200:
                return True
        except httpx.HTTPError:
            pass
        time.sleep(_POLL_S)
    return False


def _active_engines() -> list[str]:
    client = services._docker_client()
    if client is None:
        return []
    try:
        containers = client.containers.list(
            filters={"label": "ai-lab.engine=gufo"})
    except Exception:
        return []
    return sorted(container.name for container in containers)


def _live_served(name: str, port: int) -> list[str]:
    """Model ids the running gufo reports right now (drift detection); [] if unreachable."""
    try:
        r = httpx.get(f"http://{services.backend_host(name)}:{port}/v1/models", timeout=2.0)
        if r.status_code == 200:
            return [m.get("id", "") for m in (r.json().get("data") or [])]
    except (httpx.HTTPError, ValueError):
        pass
    return []


def _container_cmd(name: str) -> str:
    """The command the running container was created with ("" if unreachable)."""
    if not name:
        return ""
    try:
        client = services._docker_client()
        if client is None:
            return ""
        c = client.containers.get(name)
        return " ".join(c.attrs.get("Config", {}).get("Cmd") or [])
    except Exception:  # noqa: BLE001 - a missing container must not take the page down
        return ""


def _backups(name: str) -> list[tuple[str, str]]:
    out = []
    for p in sorted(_backup_dir().glob(f"{name}-compose.bak.*"), reverse=True)[:_MAX_BACKUPS]:
        try:
            out.append((p.name, p.stat().st_size))
        except OSError:
            pass
    return out


def _backup(name: str, text: str) -> str:
    p = _backup_dir() / f"{name}-compose.bak.{time.strftime('%Y%m%d-%H%M%S')}"
    p.write_text(text, encoding="utf-8")
    olds = sorted(_backup_dir().glob(f"{name}-compose.bak.*"), reverse=True)[_MAX_BACKUPS:]
    for p2 in olds:
        try:
            p2.unlink()
        except OSError:
            pass
    return p.name


def _model_options() -> list[dict]:
    try:
        snap = services.snapshot_models_dir()
    except Exception:  # noqa: BLE001 - a missing store must not take the page down
        return []
    out = []
    for e in getattr(snap, "ggufs", []) or []:
        if getattr(e, "is_companion", False):
            continue
        rel = getattr(e, "first_shard_rel", "")
        if not rel:
            continue
        out.append({"value": f"/models/{rel}", "label": e.display_name, "size": e.human_size})
    return out


def _context(request: Request, flash: dict | None, name: str, applying: str = "") -> dict:
    engines = _engines()
    active_engines = _active_engines()
    if name not in engines:
        name = next((engine for engine in active_engines if engine in engines),
                    next(iter(engines), ""))
    compose_path = engines.get(name)
    try:
        if compose_path is None:
            raise gufo_config.GufoConfigError("no gufo engines configured in engines.yaml")
        text = gufo_config.read_text(compose_path)
        cmd = gufo_config.extract_command(text)
        cfg = gufo_config.parse_command(cmd)
        error = ""
    except gufo_config.GufoConfigError as e:
        text, cmd, cfg, error = "", "", gufo_config.GufoConfig(), str(e)
    port = _port_of(cmd)
    live_cmd = _container_cmd(name)
    stale = bool(live_cmd) and " ".join(shlex.split(cmd)) != " ".join(shlex.split(live_cmd))
    return {
        "request": request,
        "engines": engines,
        "compose_path": str(compose_path) if compose_path else "",
        "container": name,
        "applying": applying,
        "engine_label": gufo_recreate.ENGINE_LABEL,
        "cfg": cfg,
        "typed": cfg.as_dict(),
        "extras": cfg.extras,
        "models": _model_options(),
        "in_use": cfg.model,
        "live_served": _live_served(name, port) if name else [],
        "cmd": cmd,
        "live_cmd": live_cmd,
        "stale": stale,
        "backups": _backups(name) if name else [],
        "error": error,
        "flash": flash,
        "single_container_mode": db.gufo_single_container_mode(),
        "active_engines": active_engines,
    }


def _flash_from(qs: dict) -> dict | None:
    if qs.get("stopped"):
        return {"ok": True, "msg": f"Applied to {qs.get('saved', '')}. Stopped: {qs['stopped']}."}
    if qs.get("saved"):
        return {"ok": True, "msg": f"Applied to {qs['saved']}."}
    if qs.get("noop"):
        return {"ok": True, "msg": "No changes — nothing to apply."}
    if qs.get("err"):
        return {"ok": False, "msg": qs["err"]}
    return None


async def _apply_background(name: str, compose_path: Path, text: str, cur_cmd: str,
                            new_cmd: str, bak: str) -> None:
    """Recreate + health-poll in the background; restore the backup on any failure."""
    try:
        client = services._docker_client()
        if client is None:
            raise gufo_recreate.GufoRecreateError("docker socket unavailable")
        await asyncio.to_thread(gufo_recreate.recreate, client, name, new_cmd,
                                engine_label="gufo")
        ready = await asyncio.to_thread(_wait_ready, name, _port_of(new_cmd))
        if not ready:
            raise gufo_recreate.GufoRecreateError("engine did not become ready in time")
        stopped = []
        if await asyncio.to_thread(db.gufo_single_container_mode):
            stopped = await asyncio.to_thread(gufo_recreate.stop_others, client, name,
                                              engine_label="gufo")
        _APPLY_JOBS[name] = {"status": "done", "stopped": stopped}
    except Exception as e:  # noqa: BLE001
        await asyncio.to_thread(_restore, compose_path, text, name, cur_cmd)
        _APPLY_JOBS[name] = {"status": "error",
                             "msg": f"recreate failed ({e}); compose reverted from {bak}"}


@router.get("/engines/gufo", response_class=HTMLResponse)
async def gufo_page(request: Request, container: str = "", saved: str = "", noop: str = "",
                    err: str = "", applying: str = "", stopped: str = "") -> HTMLResponse:
    flash = _flash_from({"saved": saved, "noop": noop, "err": err, "stopped": stopped})
    ctx = await asyncio.to_thread(_context, request, flash, container, applying)
    return templates.TemplateResponse("gufo.html", ctx)


@router.get("/engines/gufo/status", response_class=HTMLResponse)
async def gufo_status(container: str = "") -> Response:
    """Poll target for the applying banner: running snippet, or HX-Redirect when finished."""
    name = container or _default_engine()
    job = _APPLY_JOBS.get(name)
    if job is None:
        # No job (page reload after a server restart): drop the banner.
        return Response(status_code=200,
                        headers={"HX-Redirect": f"/engines/gufo?container={quote(name)}"})
    if job["status"] == "running":
        return HTMLResponse(_STATUS_RUNNING_HTML.format(name=name))
    _APPLY_JOBS.pop(name, None)
    if job["status"] == "done":
        stopped = quote(",".join(job.get("stopped") or []))
        suffix = f"&stopped={stopped}" if stopped else ""
        return Response(status_code=200, headers={
            "HX-Redirect": f"/engines/gufo?container={quote(name)}&saved={quote(name)}{suffix}"})
    return Response(status_code=200, headers={
        "HX-Redirect": f"/engines/gufo?container={quote(name)}&err={quote(job['msg'])}"})


@router.post("/engines/gufo/single-mode", response_class=HTMLResponse)
async def gufo_single_mode(request: Request) -> HTMLResponse:
    form = await request.form()
    enabled = form.get("enabled") == "1"
    try:
        await asyncio.to_thread(db.set_gufo_single_container_mode, enabled)
    except Exception as e:  # noqa: BLE001
        return _toast(False, f"could not save setting: {e}")
    return _toast(True, f"Single container mode {'on' if enabled else 'off'}.")


@router.post("/engines/gufo/apply", response_class=HTMLResponse)
async def gufo_apply(request: Request) -> Response:
    form = await request.form()
    name = str(form.get("container") or _default_engine())
    try:
        compose_path = _compose_path(name)
    except KeyError:
        return _redirect(err=f"unknown gufo container {name!r}", container=name)
    try:
        text = gufo_config.read_text(compose_path)
        cur_cmd = gufo_config.extract_command(text)
        cfg0 = gufo_config.parse_command(cur_cmd)
    except gufo_config.GufoConfigError as e:
        return _redirect(err=str(e), container=name)

    prefix = (form.get("prefix") or cfg0.prefix).strip() or cfg0.prefix
    cfg = gufo_config.GufoConfig(prefix=prefix)
    for f in gufo_config.TYPED_ORDER:
        setattr(cfg, f, (form.get(f"f_{f}") or "").strip())
    flags = form.getlist("extra_flag")
    vals = form.getlist("extra_value")
    cfg.extras = [[fl.strip(), (vals[i].strip() or None)] for i, fl in enumerate(flags) if fl.strip()]

    if not cfg.model:
        return _redirect(err="model is required", container=name)

    new_cmd = gufo_config.render_command(cfg)
    if new_cmd == cur_cmd:
        return _redirect(noop="1", container=name)

    # Backup, then rewrite compose IN PLACE (single-file mount: same inode, never rename).
    bak = _backup(name, text)
    new_text = gufo_config.replace_compose_command(text, new_cmd)
    try:
        gufo_config.write_text_inplace(compose_path, new_text)
    except gufo_config.GufoConfigError as e:
        return _redirect(err=f"compose write failed: {e}", container=name)

    # Hand off to the background task and answer at once; the banner polls /status.
    _APPLY_JOBS[name] = {"status": "running"}
    asyncio.create_task(_apply_background(name, compose_path, text, cur_cmd, new_cmd, bak))
    return _redirect(applying=name, container=name)


def _restore(compose_path: Path, text: str, name: str, old_cmd: str) -> None:
    try:
        gufo_config.write_text_inplace(compose_path, text)
    except gufo_config.GufoConfigError:
        pass
    client = services._docker_client()
    if client is None:
        return
    try:
        gufo_recreate.recreate(client, name, old_cmd, engine_label="gufo")
    except Exception:  # noqa: BLE001 - best effort
        pass


def _redirect(saved: str = "", noop: str = "", err: str = "", container: str = "",
              applying: str = "") -> Response:
    q = []
    if container:
        q.append("container=" + quote(container))
    if saved:
        q.append("saved=" + quote(saved))
    if noop:
        q.append("noop=1")
    if err:
        q.append("err=" + quote(err))
    if applying:
        q.append("applying=" + quote(applying))
    return Response(status_code=200, headers={"HX-Redirect": "/engines/gufo" + ("?" + "&".join(q) if q else "")})
