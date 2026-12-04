from __future__ import annotations

import html
import re
from pathlib import Path

import httpx
from fastapi import APIRouter, Form, Request
from fastapi.responses import HTMLResponse, Response

from .. import autoconfig, db, downloader, hf
from ..downloader import manager
from ..web import templates, _blocked_chip, _form_note, _toast, _QUEUED_CHIP

router = APIRouter()




def _model_stem(filename: str) -> str:
    """Basename minus .gguf extension. Used as the subdir name for one-dir-per-model layout."""
    b = Path(filename).name
    return b[:-5] if b.lower().endswith(".gguf") else b


def _dest_for_main(main_filename: str) -> tuple[str, str]:
    """(subdir, dest_filename) for a MAIN model file. Subdir = filename stem."""
    stem = _model_stem(main_filename)
    return stem, f"{stem}/{Path(main_filename).name}"


def _dest_for_companion(main_stem: str, companion_filename: str) -> str:
    """Place a companion file (mmproj, tokenizer.model, chat_template) inside the main model's subdir."""
    return f"{main_stem}/{Path(companion_filename).name}"


# A draft head is cheap by construction: running it beside the target has to be nearly free.
# The heads seen in practice are 60 MB to 1.4 GB and at most ~8% of their target (Qwen3.8-27B's
# Q4_0 head beside its 16.5 GB UD-Q4_K_M). A file over either bound is a model, not a head.
_HEAD_MAX_BYTES = 2 * 1024 ** 3
_HEAD_MAX_FRACTION = 0.20


def _quantless_tokens(stem: str) -> list[str]:
    """Lowercased name tokens with every quant tag removed (Q4_K_M, IQ1_M, BF16 ...)."""
    bare = hf._QUANT_RE.sub(" ", stem)
    return [t for t in re.split(r"[-_.\s]+", bare.lower()) if t]


def _is_sibling_quant(head_name: str, main_name: str) -> bool:
    """True when `head_name` is another quant of the main model with the MTP layers kept in.

    SyndicateLabs/GLM-5.3-Flash-CYBERSECURITY-GGUF ships `...-IQ1_M-MTP.gguf` (101 GB) beside
    `...-IQ3_M.gguf`: the main model's name, a quant tag and an MTP token. A real head names the
    head itself, with MTP leading (`mtp-Qwen3.8-27B-Q4_0.gguf`), and is not matched here.
    """
    head_stem, main_stem = _model_stem(head_name), _model_stem(main_name)
    if not hf._QUANT_RE.search(head_stem):
        return False
    head = _quantless_tokens(head_stem)
    if not head or head[0] in ("mtp", "draft"):
        return False
    head = [t for t in head if t not in ("mtp", "draft")]
    return head == _quantless_tokens(main_stem)


def _mmproj_companion(files: list):
    """The ONE vision projector to queue beside a main GGUF, or None.

    Repos commonly ship the same projector in several precisions (Unsloth: BF16, F16 and F32,
    0.9-1.8 GB each), and only one is ever used: autoconfig._find_mmproj takes the smallest
    in the model's folder, first by name on a tie. Queuing all of them (as this did up to four)
    downloaded 2.7 GB nobody would load for Qwen4-35B-A3B. Pick exactly what autoconfig will,
    so the file on disk is the file in models.ini. A file with no known size sorts last.
    """
    projs = [f for f in files
             if "mmproj" in Path(f.path).name.lower() and Path(f.path).name.lower().endswith(".gguf")]
    if not projs:
        return None
    return min(projs, key=lambda f: (0, f.size, Path(f.path).name) if f.size else (1, 0, Path(f.path).name))


def _draft_head(files: list, main_path: str, main_size: int):
    """The smallest file in the repo that is plausibly a draft head for `main_path`, or None.

    The name is not enough: some repos use `-MTP` for full quants that carry the MTP layers. A
    head must have a known size, stay under _HEAD_MAX_BYTES and under _HEAD_MAX_FRACTION of the
    main file, and must not be another quant of the main model.
    """
    main_name = Path(main_path).name
    heads = []
    for f in files:
        name = Path(f.path).name
        if (f.path == main_path or not name.lower().endswith(".gguf")
                or "mmproj" in name.lower() or not f.size):
            continue
        if not autoconfig._looks_like_draft(name, f.size):
            continue
        if f.size >= _HEAD_MAX_BYTES:
            continue
        if main_size and f.size >= main_size * _HEAD_MAX_FRACTION:
            continue
        if _is_sibling_quant(name, main_name):
            continue
        heads.append(f)
    return min(heads, key=lambda f: f.size) if heads else None


async def _foreign_repo(repo_id: str, main_path: str) -> str:
    """Why a download from this repo is refused, or "". Checked server-side as well as hidden
    in the page, so a stale page or a hand-made request can't queue a file llama.cpp won't load.
    An unreadable header (network, gated) is not a verdict and never blocks."""
    return autoconfig.foreign_gguf_reason(await hf.gguf_header(repo_id, main_path))


@router.post("/download", response_class=HTMLResponse)
async def download_single(repo_id: str = Form(...), path: str = Form(...), size: int = Form(0)) -> HTMLResponse:
    base = Path(path).name
    if base.lower().endswith(".gguf") and "mmproj" not in base.lower():
        reason = await _foreign_repo(repo_id, path)
        if reason:
            return _blocked_chip(reason)
    if "mmproj" in base.lower():
        # Standalone mmproj download: put in a subdir named after its own stem
        stem = _model_stem(base)
        filename = f"{stem}/{base}"
        manager.enqueue(repo_id=repo_id, hf_path=path, filename=filename, total_bytes=size)
        return HTMLResponse(_QUEUED_CHIP.format(label="Queued", title=f"Queued {filename} — see Downloads"))

    # Main GGUF: subdir = stem. Companions from the same repo are queued alongside it.
    main_stem, filename = _dest_for_main(base)
    manager.enqueue(repo_id=repo_id, hf_path=path, filename=filename, total_bytes=size)
    extras = 0
    try:
        detail = await hf.repo_detail(repo_id)
        proj = _mmproj_companion(detail.files)
        if proj:
            manager.enqueue(
                repo_id=repo_id,
                hf_path=proj.path,
                filename=_dest_for_companion(main_stem, Path(proj.path).name),
                total_bytes=proj.size,
            )
            extras += 1

        # A speculative-decoding head, when the repo ships one for this model. Only the
        # SMALLEST is taken: repos commonly publish BF16/F16/Q8_0/Q4_0 of the same head, they
        # are 60-170 MB, they sit in VRAM all session, and draft quality below Q8 barely moves
        # the acceptance rate.
        #
        # A head from the model's own repo is trained against it, and llama.cpp drives it
        # through draft-mtp; a generic community draft paired with an unrelated model is what
        # segfaults llama-server. Autoconfig still only PROPOSES enabling it.
        main_size = size or next((f.size for f in detail.files if f.path == path), 0)
        head = _draft_head(detail.files, path, main_size)
        if head:
            manager.enqueue(
                repo_id=repo_id,
                hf_path=head.path,
                filename=_dest_for_companion(main_stem, Path(head.path).name),
                total_bytes=head.size,
            )
            extras += 1
    except httpx.HTTPError:
        pass  # non-fatal — companions can be fetched manually later

    label = "Queued" if not extras else f"Queued (+ {extras} companion)"
    return HTMLResponse(_QUEUED_CHIP.format(label=label, title=f"Queued {filename}" + (f" and {extras} companion file(s)" if extras else "")))


@router.post("/download/multi", response_class=HTMLResponse)
async def download_multi(repo_id: str = Form(...), shard_base: str = Form(...)) -> HTMLResponse:
    try:
        detail = await hf.repo_detail(repo_id)
    except httpx.HTTPError as e:
        return _blocked_chip(str(e), "HF error")
    shards = sorted((f for f in detail.files if f.shard_base == shard_base),
                    key=lambda f: (f.shard_index or 0, f.path))
    if shards:
        reason = await _foreign_repo(repo_id, shards[0].path)
        if reason:
            return _blocked_chip(reason)
    # All shards + companion mmproj go into the same subdir named after the shard base.
    subdir = Path(shard_base).stem  # strip .gguf
    count = 0
    mmproj_count = 0
    for f in detail.files:
        if f.shard_base == shard_base:
            base = Path(f.path).name
            manager.enqueue(repo_id=repo_id, hf_path=f.path, filename=f"{subdir}/{base}", total_bytes=f.size)
            count += 1
    # The one projector autoconfig will use, into the same subdir (see _mmproj_companion).
    proj = _mmproj_companion(detail.files)
    if proj:
        manager.enqueue(repo_id=repo_id, hf_path=proj.path,
                        filename=_dest_for_companion(subdir, Path(proj.path).name), total_bytes=proj.size)
        mmproj_count = 1
    label = f"Queued {count} shards"
    if mmproj_count:
        label += f" + {mmproj_count} mmproj"
    return HTMLResponse(_QUEUED_CHIP.format(label=label, title=f"Queued {count} shards + {mmproj_count} companion files from {repo_id} into subdir '{subdir}/'"))


@router.post("/download/url", response_class=HTMLResponse)
async def download_url(url: str = Form(...), filename: str = Form("")) -> HTMLResponse:
    url = url.strip()
    if not (url.startswith("http://") or url.startswith("https://")):
        return _toast(False, "URL must start with http:// or https://", fail="")
    if not filename.strip():
        from urllib.parse import urlparse, unquote
        p = urlparse(url).path
        filename = unquote(p.rsplit("/", 1)[-1]) if p else ""
    filename = filename.strip()
    if not filename:
        return _toast(False, "could not derive a filename; set one explicitly", fail="")
    if "/" in filename or ".." in filename:
        return _toast(False, "filename must be a plain basename", fail="")

    if filename.lower().endswith(".gguf") and "mmproj" not in filename.lower():
        reason = autoconfig.foreign_gguf_reason(await hf.url_gguf_header(url))
        if reason:
            return _toast(False, f"Not queued. {reason}", fail="")

    total = 0
    try:
        async with httpx.AsyncClient(timeout=10.0, follow_redirects=True) as client:
            r = await client.head(url)
            if r.status_code < 400:
                total = int(r.headers.get("content-length") or 0)
    except httpx.HTTPError:
        pass  # size will be filled in during download

    # URL imports also get their own subdir (per-filename-stem, so main + optional mmproj coexist if named right)
    stem = _model_stem(filename)
    final_filename = f"{stem}/{filename}"
    manager.enqueue_url(url=url, filename=final_filename, total_bytes=total)
    return HTMLResponse(
        f'<div class="rounded-md bg-emerald-50 dark:bg-emerald-950/40 text-emerald-700 dark:text-emerald-300 px-3 py-2 text-sm">'
        f'Queued <span class="font-mono">{html.escape(filename)}</span>. See progress below.</div>'
    )


@router.get("/downloads", response_class=HTMLResponse)
def downloads_page(request: Request) -> HTMLResponse:
    return templates.TemplateResponse("downloads.html", {
        "request": request, "jobs": manager.snapshot(),
        "streams": downloader.streams_per_file(), "files": downloader.files_at_once(),
        "max_streams": downloader.PARALLEL_CHUNKS, "max_files": downloader.MAX_FILES_AT_ONCE})


@router.post("/downloads/limits", response_class=HTMLResponse)
def downloads_limits(streams: int = Form(1), files: int = Form(1)) -> HTMLResponse:
    """How hard downloads may pull: range streams per file, and files at once. Both default to
    one; see downloader.STREAMS_KEY for why."""
    s = max(1, min(streams, downloader.PARALLEL_CHUNKS))
    f = max(1, min(files, downloader.MAX_FILES_AT_ONCE))
    db.set_setting(downloader.STREAMS_KEY, str(s))
    db.set_setting(downloader.FILES_KEY, str(f))
    return _form_note(True, f"{s} stream{'s' if s > 1 else ''} per file, {f} file{'s' if f > 1 else ''} "
                            f"at once; up to {s * f} connections",
                      label=f"saved: up to {s * f} connection{'s' if s * f > 1 else ''}")


@router.get("/downloads/rows", response_class=HTMLResponse)
def downloads_rows(request: Request) -> HTMLResponse:
    return templates.TemplateResponse("_download_rows.html", {"request": request, "jobs": manager.snapshot()})


@router.post("/downloads/{job_id}/cancel")
def downloads_cancel(job_id: str) -> Response:
    manager.cancel(job_id)
    return Response(status_code=204)


@router.post("/downloads/clear", response_class=HTMLResponse)
def downloads_clear(request: Request) -> HTMLResponse:
    manager.clear_finished()
    return templates.TemplateResponse("_download_rows.html", {"request": request, "jobs": manager.snapshot()})
