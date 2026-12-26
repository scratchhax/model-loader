from __future__ import annotations

import asyncio
import os
import shutil

import httpx
from fastapi import APIRouter, Form, Request
from fastapi.responses import HTMLResponse, RedirectResponse

from .. import engine_controls, hf, services, strata_models
from ..config import settings
from ..downloader import manager
from ..fit import _preset_estimates
from ..utils import human_bytes
from ..web import templates, _blocked_chip, _form_note, _QUEUED_CHIP

router = APIRouter()


# ===================================================================== Strata models
#
# The Strata half of Search. Its results are a separate VIEW rather than rows mixed into the
# llama list because the two engines disagree about what a model is: llama takes any GGUF file,
# Strata takes a complete shard set of one architecture in one quantization format and prepares
# an expert pack from it. Mixing them into one result list would mean most rows carry a "not for
# this engine" badge, which is noise, not information.

STRATA_CONTAINER = os.environ.get("STRATA_CONTAINER", "strata")
STRATA_ENV_FILE = os.environ.get("STRATA_ENV_PATH", "/strata/strata.env")
# None: wherever the running deployment's /data is (strata.live_data_dir), so the 0.2 volume
# (./strata/data2) is found without configuration. STRATA_DATA_DIR pins it.
STRATA_DATA = os.environ.get("STRATA_DATA_DIR") or None


def _not_set_up(tiers, inst: dict) -> dict:
    """Installs Strata has not set up (yet, or again): fresh downloads, then stranded packs."""
    out = strata_models.downloaded_installs(set(inst))
    out.update(strata_models.stranded_installs(tiers, set(inst) | set(out)))
    return out


def _strata_state() -> dict:
    """Catalog, what is installed, and which pairs still have a free pack name."""
    tiers = strata_models.catalog(STRATA_CONTAINER)
    inst = strata_models.installed(STRATA_DATA)
    sel = strata_models.read_selection(STRATA_ENV_FILE)
    prov = strata_models.provenance()
    for tag, d in inst.items():
        d["about"] = strata_models.describe_install(tag, prov)
        # A launcher family's install (Qwen4, Inkling) is not in the catalog, so the row's button
        # cannot take its pair from tier_by_tag; the tag is the only record of it.
        d["launcher"] = strata_models.launcher_pair(tag)
    launcher = strata_models.launcher_catalog(STRATA_CONTAINER)
    return {
        "launcher": launcher,
        "launcher_have": strata_models.launcher_downloaded(launcher, STRATA_DATA) if launcher else {},
        # The user's own builds of a launcher family (an abliterated Glimmer), each in a
        # folder of its own that "Use next start" passes as GGUF_DIR.
        "launcher_variants": strata_models.launcher_variants(launcher, STRATA_DATA) if launcher else {},
        "tiers": tiers,
        "installed": inst,
        "downloaded": _not_set_up(tiers, inst),
        "free": {t.install_tag for t in strata_models.free_slots(set(inst), tiers)},
        # A slot's family and tier come from the catalog, not from splitting its tag: Gyro's tags
        # (gyro-gyro-s) and any future family would be guessed wrong.
        "tier_by_tag": {t.install_tag: t for t in tiers},
        "selection": sel,
        "engine_up": bool(tiers),
        # {install_tag: repo} so a search row can say whether the slot it wants is held by THIS
        # repo (already installed) or by a different one (genuinely taken).
        "slot_repo": {t: (v.get("repo") or "") for t, v in prov.items()},
        # Which repos anything was installed FROM, independent of the catalog. Deriving this by
        # matching installed tags against catalog tiers looked equivalent and is not: the
        # catalog comes from the RUNNING engine, so rolling the engine back can drop a tier
        # that an installed pack still uses (0.1.40.2 has no swift/IQ3_S; 0.1.43 added it).
        # The pack still runs, so "you have this" must not stop being true because the engine
        # changed underneath it.
        "installed_repos": {(v.get("repo") or "") for v in prov.values() if v.get("repo")},
        # Tuning applies to the model that will RUN next, which is the one the selection names -
        # not whatever happens to be loaded, because a change made now lands on the next start.
        "tuning_tag": _strata_selected_tag(sel),
        "next_label": strata_models.install_label(
            strata_models.describe_install(_strata_selected_tag(sel), prov)) if _strata_selected_tag(sel) else "",
        "tunables": strata_models.TUNABLES,
    }


def _strata_selected_tag(sel: dict) -> str:
    """The install tag the pin file's FAMILY/MODEL names — the same tag the entry point builds."""
    fam, mod = (sel.get("FAMILY") or "").strip(), (sel.get("MODEL") or "").strip()
    if not mod:
        return ""
    prefix = "" if fam in ("", "qwen") else f"{fam}-"
    return f"{prefix}{mod.lower()}"


def selection_for_tag(tag: str) -> tuple[str, str, str] | None:
    """(family, model, gguf_dir) to start the pack or download named by its install tag.

    The engine row's dropdown offers installs by tag, and used to turn one back into a family and
    tier by splitting its prefix, with no folder. That guessed Gyro wrong (gyro-gyro-s) and could
    not start a download Strata has not set up yet: with no GGUF_DIR its setup would fetch the
    family's own files again instead of using the ones here. A not-set-up download answers with
    its folder; an installed pack with its catalog pair and no folder (its run config has one);
    None while a download is still running.
    """
    tag = (tag or "").strip()
    tiers = strata_models.catalog(STRATA_CONTAINER)
    inst = strata_models.installed(STRATA_DATA)
    if tag not in inst:
        d = _not_set_up(tiers, inst).get(tag)
        if d is not None:
            return (d["family"], d["model"], d["gguf_dir"]) if d.get("complete") else None
    t = next((t for t in tiers if t.install_tag == tag), None)
    if t is not None:
        return t.family, t.model, ""
    lp = strata_models.launcher_pair(tag)
    if lp is not None:
        return lp[0], lp[1], ""
    # Engine stopped (no catalog) or rolled back past this tier: the install's own record, then
    # the slot name, which is right for every family but Gyro.
    p = strata_models.provenance().get(tag) or {}
    if p.get("family") and p.get("model"):
        return p["family"], p["model"], ""
    for fam in ("unsloth", "swift", "coder", "gyro"):
        if tag.startswith(fam + "-"):
            return fam, tag[len(fam) + 1:].upper(), ""
    return "qwen", tag.upper(), ""


def apply_selection(family: str, model: str, gguf_dir: str = "") -> tuple[bool, str]:
    """Write the next start's pair (and folder) where Strata reads it, from either control."""
    ok, msg = strata_models.set_selection(STRATA_ENV_FILE, family, model, gguf_dir)
    if not ok:
        return ok, msg
    # A launcher family (Qwen4, Inkling) needs its own settings, or the start inherits the
    # Flash-Next ones in strata.env and stops; the wrapper reads this file after strata.env.
    env_path, written = strata_models.ensure_model_env(os.path.dirname(STRATA_ENV_FILE), family, model)
    if env_path:
        msg += (f"; wrote its settings to model-env/{os.path.basename(env_path)}" if written
                else f"; its settings: model-env/{os.path.basename(env_path)}")
    # A hash-pinned family's shards in ./models: hash them now and leave setup's finish marks,
    # because Strata cannot write there and would otherwise re-hash them on every start.
    root = strata_models._PATH_VIEWS[0][0]
    if gguf_dir.startswith(root):
        tier = next((t for t in strata_models.catalog(STRATA_CONTAINER)
                     if t.family == family and t.model == model), None)
        if tier is not None and tier.pins:
            strata_models.mark_in_background(settings.models_dir / gguf_dir[len(root):], tier.pins)
    return ok, msg


@router.post("/strata/tuning", response_class=HTMLResponse)
def strata_tuning(install_tag: str = Form(...), flag: str = Form(...),
                  value: str = Form(...)) -> HTMLResponse:
    ok, msg = strata_models.set_tunable(install_tag, flag, value, STRATA_CONTAINER, STRATA_DATA)
    return _form_note(ok, msg, label="saved, applies on next start")


@router.get("/engines/strata", response_class=HTMLResponse)
async def strata_models_page(request: Request) -> HTMLResponse:
    # _strata_state reads the catalog with a docker exec and strata_metrics is a blocking HTTP
    # call; both go to a thread so this page cannot stall the process's other requests.
    st = await asyncio.to_thread(_strata_state)
    owners = [d["about"]["owner"] for d in st["installed"].values() if d["about"]["owner"]]
    try:
        avatars = await hf.owner_avatars(owners) if owners else {}
    except httpx.HTTPError:
        avatars = {}      # an icon is decoration; never fail the page for one
    metrics = await asyncio.to_thread(services.strata_metrics, STRATA_CONTAINER)
    st["tuning"] = (await asyncio.to_thread(strata_models.tuning_state, st["tuning_tag"], metrics, STRATA_DATA)
                    if st["tuning_tag"] else {})
    st["engine_running"] = metrics is not None
    st.update(await engine_controls.rows_context_async())
    return templates.TemplateResponse("strata_models.html",
                                      {"request": request, "query": "", "avatars": avatars, **st})


@router.get("/strata/search/results", response_class=HTMLResponse)
async def strata_search_results(request: Request, q: str = "") -> HTMLResponse:
    """Kept so an existing link or bookmark still works; the page itself now searches through
    /search?engine=strata, so there is one search box in the app rather than two."""
    return await _strata_results_response(request, q)


@router.get("/strata/models", response_class=HTMLResponse, include_in_schema=False)
def strata_models_v1_redirect() -> RedirectResponse:
    """v1's Strata page URL: in v2 the engine's management lives under the Engines umbrella.
    The action endpoints (/strata/install, /strata/select, /strata/tuning) keep their URLs -
    they are what the page's forms post to, not navigation."""
    return RedirectResponse("/engines/strata", status_code=308)


async def _strata_results_response(request: Request, q: str = "",
                                   sort: str = "downloads", limit: int = 25) -> HTMLResponse:
    """HF search, with every repo classified against the engine's catalog.

    Repos that match nothing are kept and shown as refused WITH THE REASON - behind one
    collapsed line, not as full rows (see _strata_results.html). Hiding them entirely would
    be worse: the common case is a Qwen3.8-Flash-Next repo in a quantization Strata cannot
    read, and a user who searched for it deserves to be told that rather than shown an empty
    page that looks like a broken search.

    An empty query searches the one architecture the engine serves, because that is the only
    search this filter can answer; `browsed` lets the page say so instead of looking like it
    ignored the search box. `sort` and `limit` are the Search page's controls and apply here
    too - they used to be silently ignored on this path.
    """
    st = await asyncio.to_thread(_strata_state)
    error: str | None = None
    rows: list[dict] = []
    avatars: dict[str, str] = {}
    if not st["engine_up"]:
        error = ("The Strata container is not running, so its model catalog cannot be read. "
                 "Start Strata from the overview and search again.")
    else:
        try:
            found = await hf.search_models(q.strip() or "Qwen3.8-Flash-Next",
                                           limit=limit, sort=sort)

            # Classifying a repo needs its FILE LIST, which is a second request per result, and
            # done one at a time that is the whole latency of this page: 25 repos x ~0.5 s was
            # ~13 s of mostly-idle waiting. They are independent, so they go together.
            #
            # Bounded, not unbounded: a bare gather would open 25 simultaneous connections to
            # the Hub per keystroke-driven search, which is how an app earns a 429 and then
            # shows nothing at all. Eight keeps it one round of waiting without being rude.
            sem = asyncio.Semaphore(8)

            async def _detail(m):
                async with sem:
                    try:
                        return m, await hf.repo_detail(m.id)
                    except httpx.HTTPError:
                        return m, None

            # Order is the Hub's relevance order, and gather preserves it. Sorting by
            # installability instead was tempting and wrong: it would bury the repo someone
            # searched for by name under whatever happens to be installable.
            for m, detail in await asyncio.gather(*(_detail(m) for m in found)):
                if detail is None:
                    continue
                files = [{"path": f.path, "size": f.size} for f in detail.files]
                matches = strata_models.classify_repo(files, st["tiers"], repo_id=m.id)
                rows.append({"repo": m, "matches": matches,
                             "reason": "" if matches else _strata_refusal(files)})
            # Owner avatars, the same call and the same cache the llama search uses, so a repo
            # looks like itself on both pages instead of like two different things.
            avatars = await hf.owner_avatars([r["repo"].id.split("/", 1)[0] for r in rows])
        except httpx.HTTPStatusError as e:
            error = f"HF returned HTTP {e.response.status_code}"
        except httpx.HTTPError as e:
            error = f"network error: {e}"
    return templates.TemplateResponse("_strata_results.html", {
        "request": request, "rows": rows, "error": error, "avatars": avatars,
        "installed_repos": st["installed_repos"], "browsed": not q.strip(),
    })


@router.get("/strata/search/repo/{repo_id:path}", response_class=HTMLResponse)
async def strata_repo_detail(request: Request, repo_id: str) -> HTMLResponse:
    """The expansion half of a Strata search row - the same lazy shape as llama's.

    The row decides installable-vs-refused up front (that is what the whole Strata path pays
    the per-repo file list for); the DETAIL is fetched only for the repo the user actually
    expanded, exactly like /search/repo/{id} does for llama. The fragment is the llama one -
    grouped files, sizes, fit verdicts, context estimates - with an Install button where llama
    has Download, because installing a tier is what this engine does with a repo.

    The inline expansion this replaced could not carry any of the header-derived detail: the
    streams verdict and the context estimates need the GGUF header, and the row build does not
    fetch that for every result. Paying it here, once, for the one repo being looked at, is
    what makes the two engines' rows look and behave alike.
    """
    st = await asyncio.to_thread(_strata_state)
    error: str = ""
    gated: str = ""
    groups: list[dict] = []
    if not st["engine_up"]:
        error = ("The Strata container is not running, so this repo cannot be classified. "
                 "Start Strata from the overview and try again.")
    else:
        try:
            detail = await hf.repo_detail(repo_id)
            files = [{"path": f.path, "size": f.size} for f in detail.files]
            matches = strata_models.classify_repo(files, st["tiers"], repo_id=repo_id)
            if not matches:
                error = _strata_refusal(files)
            else:
                # The header probe, the llama route's: one range-fetch of a single GGUF answers
                # MoE-vs-dense (the streams verdict) and the context estimates for every tier at
                # once - those fields are properties of the model, identical across its quants.
                probe = next((f for f in detail.files
                              if f.path.lower().endswith(".gguf")
                              and "mmproj" not in f.path.lower()), None)
                mmproj_sizes = [f.size for f in detail.files
                                if "mmproj" in f.path.lower()]
                mmproj_gb = (min(mmproj_sizes) / (1024 ** 3)) if mmproj_sizes else 0.0
                summary = None
                if probe:
                    summary = await hf.gguf_header(repo_id, probe.path)
                    # A gated repo lists its files publicly but refuses the weights, so
                    # estimates would silently vanish with no explanation. Surface the reason.
                    gated = hf.gated_reason(repo_id) if not summary else ""
                for m in matches:
                    t = m.tier
                    holder = st["slot_repo"].get(t.install_tag, "")
                    taken = t.install_tag in st["installed"]
                    groups.append({
                        # The tier's name is this engine's shard_base: the thing picked.
                        "shard_base": t.model,
                        "shard_total": len(m.files) if len(m.files) > 1 else None,
                        "total_size_h": human_bytes(m.total_bytes),
                        "total_size": m.total_bytes,
                        "quant": None,  # the tier name already IS the quantisation
                        "files": [{"path": f["src"], "size": f["size"],
                                   "size_h": human_bytes(f["size"]), "quant": None}
                                  for f in m.files],
                        "fit_chips": services.vram_fit_chips(m.total_bytes, summary),
                        "estimates": _preset_estimates(summary, m.total_bytes, mmproj_gb),
                        "native_ctx": ((summary or {}).get("model") or {}).get("context_length") or 0,
                        "warnings": m.warnings,
                        "install": {"family": t.family, "model": t.model,
                                    "mine": taken and holder == repo_id,
                                    "taken": taken and holder != repo_id,
                                    "holder": holder.split("/", 1)[0] if holder else ""},
                    })
        except httpx.HTTPStatusError as e:
            error = f"HF returned HTTP {e.response.status_code} for {repo_id}"
        except httpx.HTTPError as e:
            error = f"network error: {e}"
    return templates.TemplateResponse("_repo_files.html", {
        "request": request, "repo_id": repo_id, "groups": groups, "error": error or None,
        "gated": gated, "foreign": "", "engine": "strata",
    })


def _strata_refusal(files: list[dict]) -> str:
    """Why a repo matched nothing — named precisely, because "unsupported" teaches nothing."""
    names = [f["path"].rsplit("/", 1)[-1].lower() for f in files if f["path"].lower().endswith(".gguf")]
    if not names:
        return "no GGUF files"
    if not any(strata_models.ARCH_MARKER in n for n in names):
        return "not Qwen3.8-Flash-Next — Strata serves only that architecture"
    if not any(strata_models.GSQ_MARKER in n for n in names):
        return ("Qwen3.8-Flash-Next, but neither GSQ-RCO quantized nor the exact files of a family "
                "Strata pins by hash. Unsloth's and Gyro's own repos install; so does any tier "
                "from the Catalog on the Strata page")
    return "GSQ-RCO, but no complete shard set for a quant tier this engine lists"


_CANT_INSTALL = "Can&rsquo;t install"

# Left free on the models volume after a download: a full disk breaks every other writer on it.
_DISK_SPARE_BYTES = 20 * 1024**3


async def _fill_sizes_and_hashes(match: strata_models.RepoMatch, repo_id: str) -> str:
    """Sizes and content hashes for every file `match` will fetch, or why it must not be fetched.

    Hashes first because without them every reuse check degrades to "same size", which is not
    good enough to act on (see plan_install). Each file is asked of its own repo at its own
    revision: the catalog recipe fetches from a pinned commit, and the vision encoder comes from a
    different repo than the shards. A pinned file whose Hub hash disagrees with the pin is refused
    HERE: setup would reject it after the download, and delete it.
    """
    groups: dict[tuple[str, str], list[dict]] = {}
    for f in list(match.files) + ([match.mmproj] if match.mmproj else []):
        groups.setdefault((f.get("repo") or repo_id, f.get("rev") or "main"), []).append(f)
    for (repo, rev), fs in groups.items():
        if any(not f["size"] for f in fs):
            try:
                detail = await hf.repo_detail(repo, rev)
            except httpx.HTTPError as e:
                return f"cannot read {repo}: {e}"
            sizes = {x.path: x.size for x in detail.files}
            for f in fs:
                if not f["size"]:
                    if f["src"] not in sizes:
                        return f"{repo} has no {f['src']} at the commit Strata uses"
                    f["size"] = sizes[f["src"]]
        etags = await strata_models.fetch_etags(repo, [f["src"] for f in fs], rev)
        for f in fs:
            got = etags.get(f["src"], "")
            if f.get("pinned"):
                if got and got != f["sha"]:
                    return (f"the Hub's {f['dst']} does not match the SHA-256 Strata pins for it, "
                            "so setup would reject it")
            else:
                f["sha"] = got
    return ""


@router.post("/strata/install", response_class=HTMLResponse)
async def strata_install(repo_id: str = Form(...), family: str = Form(...),
                         model: str = Form(...)) -> HTMLResponse:
    """Plan the install, place what we already have, and queue only what is missing."""
    st = await asyncio.to_thread(_strata_state)
    tier = next((t for t in st["tiers"] if t.family == family and t.model == model), None)
    if tier is None:
        return _blocked_chip("that family/tier is not in the engine's catalog", _CANT_INSTALL)
    if tier.install_tag in st["installed"]:
        return _blocked_chip(f"{tier.install_tag} is already installed; remove it first", _CANT_INSTALL)

    subdir = f"strata-{repo_id.split('/')[-1]}-{model}"
    if any(j.status in ("queued", "downloading", "verifying") and j.filename.startswith(subdir + "/")
           for j in manager.snapshot()):
        return _blocked_chip(f"{tier.install_tag} is already downloading", _CANT_INSTALL)

    # The family's OWN repo installs from the engine's recipe (catalog_match): setup's file names,
    # at setup's pinned commit, checked against setup's hashes. That is the only way into a
    # hash-pinned family, and the right way into any family's own repo. A mirror is classified.
    own = repo_id.lower() == (tier.canonical_repo or "").lower()
    match = strata_models.catalog_match(tier) if own else None
    if match is None:
        if tier.hash_pinned:
            return _blocked_chip(f"{tier.family} files are hash-pinned; only {tier.canonical_repo or 'its own repo'} "
                                 "can satisfy them", _CANT_INSTALL)
        try:
            detail = await hf.repo_detail(repo_id)
        except httpx.HTTPError as e:
            return _blocked_chip(f"cannot read {repo_id}: {e}", _CANT_INSTALL)
        files = [{"path": f.path, "size": f.size} for f in detail.files]
        match = next((m for m in strata_models.classify_repo(files, [tier], repo_id=repo_id)), None)
        if match is None:
            return _blocked_chip("this repo no longer matches that tier", _CANT_INSTALL)

    why = await _fill_sizes_and_hashes(match, repo_id)
    if why:
        return _blocked_chip(why, _CANT_INSTALL)

    plan = await asyncio.to_thread(strata_models.plan_install, match,
                                   str(settings.models_dir), subdir)
    # Refuse up front rather than fill the disk 100 GB in. Reused files cost nothing.
    free = await asyncio.to_thread(lambda: shutil.disk_usage(str(settings.models_dir)).free)
    if plan["fetch_bytes"] > free - _DISK_SPARE_BYTES:
        return _blocked_chip(f"needs {human_bytes(plan['fetch_bytes'])} and the models volume has "
                             f"{human_bytes(free)} free", _CANT_INSTALL)
    await asyncio.to_thread(strata_models.materialize_reuse, plan)

    for f in plan["fetch"]:
        manager.enqueue(repo_id=f.get("repo") or repo_id, hf_path=f["src"],
                        filename=f"{subdir}/{f['dst']}", total_bytes=f["size"],
                        revision=f.get("rev") or "main")

    # Recorded at QUEUE time, not on completion: the slot is spoken for from here on, and a
    # download that is interrupted still leaves files whose origin someone will need to know.
    strata_models.record_provenance(tier.install_tag, repo_id, family, model,
                                   tier.canonical_repo, subdir=subdir,
                                   files=[f["dst"] for f in match.files]
                                   + ([match.mmproj["dst"]] if match.mmproj else []))

    saved = plan["saved_bytes"]
    note = f", reusing {human_bytes(saved)} already on disk" if saved else ""
    return HTMLResponse(_QUEUED_CHIP.format(
        label=f"Queued {human_bytes(plan['fetch_bytes'])}",
        title=f"{len(plan['fetch'])} file(s) queued into {subdir}{note}"))


@router.post("/strata/select", response_class=HTMLResponse)
def strata_select(family: str = Form(...), model: str = Form(...),
                  gguf_dir: str = Form("")) -> HTMLResponse:
    """Point the next Strata start at an installed pair. Takes effect on restart, not now."""
    ok, msg = apply_selection(family, model, gguf_dir)
    if not ok:
        return _form_note(False, msg)
    resp = _form_note(True, msg + "; restart Strata to apply", label="saved, applies on next start")
    resp.headers["HX-Refresh"] = "true"
    return resp
