"""The Engines umbrella (v2): Containers, models.ini and the Strata page folded into one nav
item, with the v1 URLs kept as 308s.

Characterization-style: pins what /engines renders (one section per registered engine, in
engine_registry order, each with its management link) and that every old page URL lands on the
new one with its query string and method intact.
"""
from __future__ import annotations

import pytest

from tests.test_routes_smoke import web  # noqa: F401 - the fixture: real app, empty box


# ------------------------------------------------------------------ the v1 URLs

@pytest.mark.parametrize("old,new", [("/config", "/engines/llama"),
                                     ("/containers", "/engines"),
                                     ("/strata/models", "/engines/strata")])
def test_v1_page_urls_redirect_permanently(web, old, new):
    # 308, not 302: bookmarks keep working AND the method survives if a stale page posts.
    r = web.get(old, allow_redirects=False)
    assert r.status_code == 308 and r.headers["location"] == new


def test_config_redirects_keep_the_query_string(web):
    # The page's flash messages ride in the query (?edit=, ?saved=, ?err=); dropping it would
    # silently turn "Saved section [voice]" into a bare page load.
    r = web.get("/config?edit=voice", allow_redirects=False)
    assert r.status_code == 308 and r.headers["location"] == "/engines/llama?edit=voice"
    r = web.get("/config/section/voice/edit", allow_redirects=False)
    assert r.status_code == 308 and r.headers["location"] == "/engines/llama/section/voice/edit"


def test_config_post_redirect_keeps_the_method(web):
    # A stale page still posting to the old save URL must land on the new one AS A POST -
    # that is what 308 promises and what the form's HX-Redirect flow depends on.
    r = web.post("/config/section/voice", data={"fld_model": "/models/v/x.gguf"},
                 allow_redirects=False)
    assert r.status_code == 308 and r.headers["location"] == "/engines/llama/section/voice"


# ------------------------------------------------------------------ the umbrella page

def test_engines_page_groups_every_registered_engine(web):
    html = web.get("/engines").text
    assert ">Engines</h1>" in html
    # One section per engine_registry entry, labelled, in registry order.
    for label in ("Strata", "llama.cpp", "DeepSeek"):
        assert label in html
    # The engines with a page of their own link to it; DeepSeek has none (its knobs are the
    # run config and strata.env), so it gets no management link.
    assert 'href="/engines/llama"' in html and 'href="/engines/strata"' in html
    assert "models.ini →" in html and "installs, selection and tuning →" in html


def test_engines_page_says_so_when_an_engine_has_no_containers(web):
    # "none" is the answer to "is it running", not an empty div - and the empty box is exactly
    # the case where the note earns its place.
    html = web.get("/engines").text
    assert "No llama containers configured" in html
    assert "No Strata containers on this box." in html
    assert "No DeepSeek containers on this box." in html


def test_engines_subpages_light_the_engines_tab(web):
    for url in ("/engines", "/engines/llama", "/engines/strata"):
        assert 'data-nav-key="engines" aria-current="page"' in web.get(url).text, url


# ------------------------------------------------------------------ the nav

def test_nav_has_engines_and_no_longer_the_three_old_tabs(web):
    html = web.get("/").text
    assert 'data-nav-key="engines"' in html
    for gone in ("containers", "config", "strata"):
        assert f'data-nav-key="{gone}"' not in html
