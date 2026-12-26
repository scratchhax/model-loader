"""The ambient-glass pass: every page wears the aurora, panels are glass, and the page's
weather follows the hero's state.

Pins the mechanism, not the pixels: the aurora layer exists in base.html (so EVERY page that
extends it gets the weather for free), the hero carries data-box-state - the one source of
truth the box-state script copies onto <html> - and the card surfaces say ml-glass instead
of an opaque background. An empty box renders the idle state, which is also what every page
but the overview shows.
"""
from __future__ import annotations

import pytest
from test_routes_smoke import web  # noqa: F401 - the shared empty-box fixture

PAGES = ["/", "/models", "/search", "/engines", "/reports", "/settings"]


@pytest.mark.parametrize("url", PAGES)
def test_every_page_carries_the_aurora_and_the_glass_vocabulary(web, url):
    r = web.get(url)
    assert r.status_code == 200
    # The layer itself, the two drifting blobs and the two state washes.
    assert 'id="ml-aurora"' in r.text
    assert "ml-aurora-sky" in r.text and "ml-aurora-amber" in r.text
    # The glass surface class and its dark counterpart are defined in the page CSS.
    assert ".ml-glass" in r.text and ".dark .ml-glass" in r.text
    # The state keys and the reduced-motion opt-out ride along.
    assert 'html[data-box-state="generating"]' in r.text
    # The wash's intensity is the box's: --ml-activity scales it, so the weather moves
    # with live throughput rather than flipping on a state word.
    assert "var(--ml-activity" in r.text
    assert "prefers-reduced-motion" in r.text


def test_the_header_and_box_bar_let_the_weather_through(web):
    r = web.get("/")
    # The sticky header blurs harder than before, and the box-bar strip is translucent:
    # both existed to hide what scrolled past, now they sit ON the aurora instead.
    assert "backdrop-blur-xl" in r.text
    assert "bg-slate-50/70" in r.text and "dark:bg-slate-950/70" in r.text


def test_the_hero_exposes_its_state_as_the_page_weather(web):
    r = web.get("/hero")
    assert r.status_code == 200
    # An empty box has nothing serving: the one state an empty box can show is idle,
    # and the hero panel is the element that carries it.
    assert 'id="hero-panel" data-box-state="idle"' in r.text
    # An empty box serves nothing, so the activity the wash scales with is zero.
    assert 'data-activity="0.0"' in r.text
    # The script that copies it onto <html> ships with the fragment, so it runs on the
    # first render AND after every 500 ms poll swap.
    assert "dataset.boxState" in r.text
    assert "--ml-activity" in r.text


def test_the_hero_panel_and_cards_are_glass_not_stickers(web):
    assert "ml-glass" in web.get("/hero").text
    r = web.get("/cards")
    assert r.status_code == 200
    assert "ml-glass" in r.text
    # The opaque card surface is gone from the overview's panels: nothing on the page
    # says bg-white dark:bg-slate-950 any more (the header keeps a translucent white,
    # which is a different string).
    assert "bg-white dark:bg-slate-950" not in r.text


def test_no_page_hardcodes_the_old_opaque_card_surface(web):
    for url in PAGES:
        assert "bg-white dark:bg-slate-900" not in web.get(url).text, url
        assert "bg-white dark:bg-slate-950" not in web.get(url).text, url