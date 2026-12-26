"""The one Search page: an engine filter over the same Hub query, not two search boxes.

v2 kept the pre-existing filter and finished the consolidation: the nav says Search (the page
serves both engines), and a choice of llama.cpp means llama.cpp - the "Strata?" name hint is
for the any-engine view, where it is a question worth asking.
"""
from __future__ import annotations

from app import hf
from tests.test_routes_smoke import web  # noqa: F401 - the fixture: real app, empty box

# A repo whose NAME suggests Strata can run it: both markers, so the any-engine view hints.
STRATAISH = "unsloth/Qwen3.8-Flash-Next-GSQ-RCO"


def _stub_search(monkeypatch, repo_id):
    async def one(query="", limit=30, sort="downloads"):
        return [hf.HfModel(id=repo_id, downloads=1, likes=0, last_modified="",
                           pipeline_tag=None, tags=["gguf"], gguf_count=1)]
    monkeypatch.setattr(hf, "search_models", one)


def test_any_engine_marks_strata_suggesting_repos(web, monkeypatch):
    _stub_search(monkeypatch, STRATAISH)
    html = web.get("/search/results").text
    assert "Strata?" in html


def test_llama_filter_drops_the_strata_hint(web, monkeypatch):
    # Choosing llama.cpp means llama.cpp: the chip pointing at the other engine is noise.
    _stub_search(monkeypatch, STRATAISH)
    html = web.get("/search/results?engine=llama").text
    assert STRATAISH in html and "Strata?" not in html


def test_strata_filter_classifies_instead_of_hinting(web):
    # engine=strata takes the per-repo file-list path; on the empty box the engine is down and
    # the page says so, rather than showing name hints.
    html = web.get("/search/results?engine=strata").text
    assert "Strata?" not in html
    assert "Strata container is not running" in html


def test_the_nav_says_search(web):
    # One search box for both engines, so the tab is named for what it does, not for one hub.
    html = web.get("/").text
    assert 'data-nav-key="search"' in html and ">Search</a>" in html
    assert "Search HF" not in html


# ------------------------------------------------- what the strata filter's rows look like

def _stub_strata_search(monkeypatch, installed=None, slot_repo=None):
    """Strata up, with one installable repo (the hash-pinned Unsloth family) and one refused.

    The refused repo holds no Qwen3.8-Flash-Next file, so the engine's classification - not a
    name hint - decides it: it can never match a tier, whatever the Hub returns for it.
    `installed`/`slot_repo` override the slot state the expansion's button vocabulary reads.
    """
    from tests.test_strata_catalog_install import NAMES, REPO, unsloth
    from app.routers import strata as rs

    tiers = [unsloth()]
    monkeypatch.setattr(rs, "_strata_state", lambda: {
        "tiers": tiers, "installed": installed or {}, "downloaded": {},
        "free": {t.install_tag for t in tiers},
        "tier_by_tag": {t.install_tag: t for t in tiers},
        "engine_up": bool(tiers), "slot_repo": slot_repo or {}, "installed_repos": set(),
    })

    async def one(query="", limit=30, sort="downloads"):
        return [hf.HfModel(id=REPO, downloads=9, likes=1, last_modified="",
                           pipeline_tag=None, tags=["gguf"], gguf_count=4),
                hf.HfModel(id="someone/Qwen-Other-Quants", downloads=5, likes=0,
                           last_modified="", pipeline_tag=None, tags=["gguf"], gguf_count=1)][:limit]

    async def detail(repo_id, revision="main"):
        if repo_id == REPO:
            files = [hf.HfFile(path=f"UD-Q4_K_XL/{n}", size=100, quant=None,
                               shard_base="", shard_index=None, shard_total=None)
                     for n in NAMES]
        else:
            files = [hf.HfFile(path="Qwen-Other-Q4_K_M.gguf", size=50, quant=None,
                               shard_base="", shard_index=None, shard_total=None)]
        return hf.HfRepoDetail(id=repo_id, files=files, readme_snippet=None)

    monkeypatch.setattr(hf, "search_models", one)
    monkeypatch.setattr(hf, "repo_detail", detail)


async def _fake_header(repo_id, path):
    """A GGUF header good enough for the fit verdicts: an MoE of the architecture Strata runs."""
    return {"model": {"context_length": 262144, "expert_count": 128},
            "arch": "qwen3.8-flash-next"}


def test_strata_refusals_collapse_behind_one_line(web, monkeypatch):
    # Strata serves one architecture in pinned quants, so most of the Hub's copies of it are
    # refused. They used to be full-size rows: on an empty search most of the list was dead
    # weight and a page that is mostly "no" reads as a broken search. They keep their place,
    # their reasons and their links - behind one collapsed line.
    _stub_strata_search(monkeypatch)
    html = web.get("/search/results?engine=strata").text
    # The installable row keeps the Search page's expand affordance - and now the llama row's
    # MECHANISM too: the detail lazy-loads from /strata/search/repo/{id}, so the row itself
    # carries no install form. The fragment does, once fetched (see below).
    assert "Show quants" in html
    assert 'hx-get="/strata/search/repo/unsloth/Qwen3.8-Flash-Next-GGUF"' in html
    assert 'hx-post="/strata/install"' not in html
    # The refusal is still on the page, with its reason - but as one collapsed line, not a row.
    assert "1 repo is not installable on Strata" in html
    assert "Show the reasons" in html
    assert "someone/Qwen-Other-Quants" in html
    assert "not Qwen3.8-Flash-Next" in html


def test_strata_search_honours_sort_and_limit(web, monkeypatch):
    # The sort dropdown and the page's limit used to be ignored on this path - it hardcoded
    # both. The controls are the Search page's, so they apply to both engines.
    _stub_strata_search(monkeypatch)
    seen: dict = {}

    async def rec(query="", limit=30, sort="downloads"):
        seen.update(query=query, limit=limit, sort=sort)
        return []

    monkeypatch.setattr(hf, "search_models", rec)
    r = web.get("/search/results?engine=strata&q=gemma&sort=trendingScore&limit=7")
    assert r.status_code == 200
    assert seen == {"query": "gemma", "limit": 7, "sort": "trendingScore"}


def test_empty_strata_search_says_what_it_searched(web, monkeypatch):
    # An empty box on the Strata filter searches the one architecture the engine serves.
    # Without the line the page reads as if it ignored the search box.
    _stub_strata_search(monkeypatch)
    assert "Strata serves one architecture" in web.get("/search/results?engine=strata").text
    assert "Strata serves one architecture" not in \
        web.get("/search/results?engine=strata&q=gemma").text


def test_a_search_where_nothing_is_installable_says_so(web, monkeypatch):
    # Every repo refused: not an empty list that looks like a failed search, but the count and
    # the collapsed reasons.
    _stub_strata_search(monkeypatch)

    async def only_refused(query="", limit=30, sort="downloads"):
        return [hf.HfModel(id="someone/Qwen-Other-Quants", downloads=5, likes=0,
                           last_modified="", pipeline_tag=None, tags=["gguf"], gguf_count=1)]

    monkeypatch.setattr(hf, "search_models", only_refused)
    html = web.get("/search/results?engine=strata&q=zzz-no-match").text
    assert "None of the 1 repo is installable on Strata" in html
    assert "1 repo is not installable on Strata" in html
    assert "Show quants" not in html


def test_strata_row_expansion_is_the_lama_shape(web, monkeypatch):
    # The universal row: both engines lazy-load the expansion from an endpoint and render it
    # with the SAME fragment. Strata's carries an Install button where llama has Download -
    # and the header-derived detail (fit verdict, context estimates, shard breakdown) that
    # made the llama view worth opening. The old inline chips could not carry any of it:
    # the row build does not fetch the GGUF header for every result.
    from tests.test_strata_catalog_install import REPO
    _stub_strata_search(monkeypatch)
    monkeypatch.setattr(hf, "gguf_header", _fake_header)
    # Deterministic machine verdicts: the empty box has no backends, so the real chips are [].
    monkeypatch.setattr("app.services.vram_fit_chips",
                        lambda size, summary=None: [
                            {"name": "strata", "vram_gb": 24.0, "verdict": "fits",
                             "ratio_pct": 50}])
    monkeypatch.setattr("app.routers.strata._preset_estimates",
                        lambda summary, size, mmproj=0.0: [
                            {"key": "balanced", "label": "Balanced", "ctx": 32768, "ctx_h": "32K",
                             "gpu_layers": 40, "total_layers": 48, "speed_pct": 90,
                             "offload": False}])
    html = web.get(f"/strata/search/repo/{REPO}").text
    assert "UD-Q4_K_XL" in html                  # the tier's name heads the group
    assert "4 shards" in html                    # the shard count, as the llama groups show
    assert "00001-of-00004" in html              # the shard breakdown
    assert "strata (24.0G)" in html              # the machine verdict
    assert "est. context" in html and "32K" in html   # the context estimate
    assert 'hx-post="/strata/install"' in html   # Install where llama has Download
    assert 'name="repo_id" value="unsloth/Qwen3.8-Flash-Next-GGUF"' in html
    assert 'name="family" value="unsloth"' in html
    assert 'name="model" value="UD-Q4_K_XL"' in html


def test_strata_expansion_says_who_holds_the_slot(web, monkeypatch):
    # The slot vocabulary the inline chips carried, kept in the universal fragment: "installed"
    # (YOU put this repo there) and "slot held by X" (somebody else did) are opposite facts and
    # get opposite words - and neither offers an install form.
    from tests.test_strata_catalog_install import REPO, unsloth
    tag = unsloth().install_tag
    monkeypatch.setattr(hf, "gguf_header", _fake_header)

    _stub_strata_search(monkeypatch, installed={tag: "any"}, slot_repo={tag: "other/repo"})
    html = web.get(f"/strata/search/repo/{REPO}").text
    assert "slot held by other" in html
    assert 'hx-post="/strata/install"' not in html

    _stub_strata_search(monkeypatch, installed={tag: "any"}, slot_repo={tag: REPO})
    html = web.get(f"/strata/search/repo/{REPO}").text
    assert "installed" in html
    assert 'hx-post="/strata/install"' not in html


def test_strata_expansion_answers_with_a_reason_not_an_empty_fragment(web, monkeypatch):
    # The endpoint refuses the way the row does: engine down says so; a repo that classifies
    # to nothing carries its refusal reason, not a blank expansion.
    from tests.test_strata_catalog_install import REPO
    from app.routers import strata as rs

    monkeypatch.setattr(rs, "_strata_state", lambda: {
        "tiers": [], "installed": {}, "downloaded": {}, "free": set(), "tier_by_tag": {},
        "engine_up": False, "slot_repo": {}, "installed_repos": set()})
    assert "not running" in web.get(f"/strata/search/repo/{REPO}").text

    _stub_strata_search(monkeypatch)
    html = web.get("/strata/search/repo/someone/Qwen-Other-Quants").text
    assert "not Qwen3.8-Flash-Next" in html
