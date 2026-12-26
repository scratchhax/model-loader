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

def _stub_strata_search(monkeypatch):
    """Strata up, with one installable repo (the hash-pinned Unsloth family) and one refused.

    The refused repo holds no Qwen3.8-Flash-Next file, so the engine's classification - not a
    name hint - decides it: it can never match a tier, whatever the Hub returns for it.
    """
    from tests.test_strata_catalog_install import NAMES, REPO, unsloth
    from app.routers import strata as rs

    tiers = [unsloth()]
    monkeypatch.setattr(rs, "_strata_state", lambda: {
        "tiers": tiers, "installed": {}, "downloaded": {},
        "free": {t.install_tag for t in tiers},
        "tier_by_tag": {t.install_tag: t for t in tiers},
        "engine_up": bool(tiers), "slot_repo": {}, "installed_repos": set(),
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


def test_strata_refusals_collapse_behind_one_line(web, monkeypatch):
    # Strata serves one architecture in pinned quants, so most of the Hub's copies of it are
    # refused. They used to be full-size rows: on an empty search most of the list was dead
    # weight and a page that is mostly "no" reads as a broken search. They keep their place,
    # their reasons and their links - behind one collapsed line.
    _stub_strata_search(monkeypatch)
    html = web.get("/search/results?engine=strata").text
    # The installable row keeps the Search page's expand affordance and its install form.
    assert "Show quants" in html
    assert html.count('hx-post="/strata/install"') == 1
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
