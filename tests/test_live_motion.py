"""The overview's continuous motion and heat colouring.

Charts are drawn in the browser (_live.html) from /api/v1/series and must survive the panels'
HTMX swaps; rings and bars move linearly over their panel's poll interval; levels against a
ceiling are coloured on the heat ramp, tenants keep their kind colours.

The machine diagram (_machine.html) runs on the same clock and frame loop: its script patches the
readings from /machine/data and nothing in it is ever swapped.
"""

from __future__ import annotations

import json
import re

from app import gpu_activity as ga
from app import hw
from app.routers import overview
from app.web import HEAT_STOPS, heat, templates

from test_gpu_activity import ACTIVE, DONE, LLM, _wire
from test_routes_smoke import web  # noqa: F401 - the shared empty-box fixture


class TestHeat:
    def test_the_ends_and_the_stops(self):
        assert heat(0) == "rgb(71,85,105)"          # slate: idle
        assert heat(0.35) == "rgb(99,102,241)"      # indigo
        assert heat(0.65) == "rgb(192,132,252)"     # violet
        assert heat(1) == "rgb(251,146,60)"         # orange: at the ceiling

    def test_it_clamps_and_tolerates_nothing(self):
        assert heat(-3) == heat(0) and heat(7) == heat(1)
        assert heat(None) == heat(0) and heat("x") == heat(0)

    def test_between_two_stops_it_blends(self):
        # Halfway from indigo (99,102,241) to violet (192,132,252).
        r, g, b = map(int, re.findall(r"\d+", heat(0.5)))
        assert (r, g) == (146, 117) and b in (246, 247)

    def test_the_browser_gets_the_same_stops(self):
        assert templates.env.globals["heat_stops"] == [[f, list(c)] for f, c in HEAT_STOPS]


def _machine_html(monkeypatch, comfy=None):
    _wire(monkeypatch, comfy=comfy)
    return templates.env.get_template("_machine.html").render(m=overview._machine_payload(LLM))


class TestMachine:
    def test_it_runs_on_the_pages_own_clock_and_frame_loop(self, monkeypatch):
        html = _machine_html(monkeypatch)
        # One loop for the page: the diagram hooks _live.html's instead of starting another.
        assert "window.mlLive" in html and "live.onFrame(frame)" in html
        assert "requestAnimationFrame" not in html
        page = templates.env.get_template("_live.html").render()
        for name in ("heatColor", "count", "glide", "onFrame", "flow", "redraw"):
            assert re.search(rf"window\.mlLive = \{{.*?\b{name}\b", page, re.S), name

    def test_nothing_is_swapped_by_htmx(self, monkeypatch):
        html = _machine_html(monkeypatch)
        assert 'fetch("/machine/data"' in html and "hx-get" not in html.split("<script")[0]

    def test_its_charts_are_live_charts(self, monkeypatch):
        html = _machine_html(monkeypatch)
        specs = [json.loads(x) for x in re.findall(r"data-live-chart='([^']+)'", html)]
        assert [(s["src"], s.get("key")) for s in specs] == [
            ("flow", "disk"), ("flow", "net"), ("load", None), ("power", None), ("temp", None)]
        # Traffic has no ceiling to be drawn against, so its scale has a floor: a trickle on an
        # idle box must not fill the chart.
        assert all(s["floor"] > 0 for s in specs if s["src"] == "flow")

    def test_the_stage_has_its_height_before_the_script_runs(self, monkeypatch):
        html = _machine_html(monkeypatch)
        # The stylesheet and the script's two-card layout agree, so the page below never jumps.
        css = int(re.search(r"\.mc-stage \{[^}]*height: (\d+)px", html).group(1))
        tile = int(re.search(r"TILE_H = (\d+)", html).group(1))
        floor = int(re.search(r"Math\.max\((\d+), 34 \+ n \* TILE_H\)", html).group(1))
        assert css == floor == 34 + 2 * tile

    def test_every_wire_colour_exists_in_both_themes(self, monkeypatch):
        html = _machine_html(monkeypatch)
        light, dark = html.split(".dark #machine-panel {")
        used = {w["color"] for c in overview._machine_payload(LLM)["cables"] for w in c["wires"]}
        assert used == {"read", "write", "bus", "pcie", "power"}
        for c in used:
            assert f"--mc-{c}:" in light and f"--mc-{c}:" in dark.split("}")[0]

    def test_reduced_motion_is_honoured(self, monkeypatch):
        assert "prefers-reduced-motion" in _machine_html(monkeypatch)

    def test_a_press_on_eject_never_starts_a_drag(self, monkeypatch):
        html = _machine_html(monkeypatch)
        assert 'ev.target.closest("button")' in html
        # The chips are swapped from the poll, so their buttons have to be wired up again.
        assert "window.htmx.process(t.chips)" in html

    def test_the_payload_cannot_break_out_of_its_script_tag(self, monkeypatch):
        _wire(monkeypatch)
        m = overview._machine_payload(LLM)
        m["gpus"][0]["name"] = "</script><script>alert(1)</script>"
        html = templates.env.get_template("_machine.html").render(m=m)
        assert "<script>alert(1)" not in html


class TestBoxBar:
    def test_power_and_heat_are_live_against_their_ceilings(self, web):  # noqa: F811
        html = web.get("/boxbar").text
        for key in ("power", "temp"):
            assert re.search(rf'id="bar-{key}-live" hx-preserve="true"', html)
            spec = json.loads(re.search(rf'id="bar-{key}-live"[^>]*data-live-chart=\'([^\']+)\'', html).group(1))
            assert spec == {"src": key, "ctx": f"bar-{key}"}
            cell = html.split(f'id="bar-{key}"')[1].split(">")[0]
            assert re.search(r'data-top="\d+(\.\d+)?"', cell)

    def test_rings_are_heat_until_a_threshold_is_crossed(self, monkeypatch, web):  # noqa: F811
        monkeypatch.setattr(hw, "host_disks", lambda _p: [
            {"label": "models", "paths": ["/models"], "free": 1011.0, "total": 2760.0},
            {"label": "docker", "paths": ["/etc/hosts"], "free": 0.0, "total": 5630.0},
        ])
        html = web.get("/boxbar").text
        ok = html.split('id="bar-disk-ring-0"')[1].split("/>")[0]
        full = html.split('id="bar-disk-ring-1"')[1].split("/>")[0]
        assert "style=\"stroke: rgb(" in ok and "text-red" not in ok
        assert "text-red-500" in full and "style=" not in full     # critical wins over heat

    def test_numbers_count(self, web):  # noqa: F811
        html = web.get("/boxbar").text
        for nid in ("bar-power-num", "bar-load-num", "bar-ram-num"):
            assert f'id="{nid}" data-count' in html


def test_the_overview_carries_the_motion_script(web):  # noqa: F811
    html = web.get("/").text
    assert 'const SERIES_URL = "/api/v1/series";' in html
    stops = json.loads(re.search(r"const HEAT = (\[.*?\]);", html).group(1))
    assert stops == [[f, list(c)] for f, c in HEAT_STOPS]


def test_the_hero_charts_follow_the_backend_it_leads_with(web, monkeypatch):  # noqa: F811
    real = overview._hero_context

    async def hero():
        ctx = await real()          # the empty box's standby context, every key present
        ctx.update(hero_model="m", hero_backend="llama-gpu0", hero_engine="llama")
        return ctx
    monkeypatch.setattr(overview, "_hero_context", hero)
    html = web.get("/hero").text
    assert 'id="hero-live-ctx" data-backend="llama-gpu0"' in html
    for metric in ("tps", "ctx"):
        spec = json.loads(re.search(rf'id="hero-live-{metric}" hx-preserve="true"[^>]*data-live-chart=\'([^\']+)\'', html).group(1))
        assert spec == {"src": "backend", "metric": metric, "window": 120, "ctx": "hero-live-ctx"}


def test_settle_runs_on_the_poll_not_a_quick_ease():
    """The rings and bars must not finish early and pause: their transitions take the panel's
    whole poll. Ease-out at 700 ms inside a 1 s poll was the "move, pause, move" complaint."""
    for name in ("_cards.html", "_machine.html", "_box_bar.html", "_viz.html", "_hero.html"):
        src = open(f"app/templates/{name}", encoding="utf-8").read()
        assert "transition-all duration-700 ease-out" not in src, name
