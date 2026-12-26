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
