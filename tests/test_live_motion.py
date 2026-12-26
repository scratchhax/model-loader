"""The overview's continuous motion and heat colouring.

Charts are drawn in the browser (_live.html) from /api/v1/series and must survive the panels'
HTMX swaps; rings and bars move linearly over their panel's poll interval; levels against a
ceiling are coloured on the heat ramp, tenants keep their kind colours.

The per-GPU panels are now THE MACHINE (_machine.html): no charts, rings or legends - heat-
coloured bars that move over the poll, tenant chips that keep the kind colours, and pulses
that run into each unit at that unit's own utilisation.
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
    return templates.env.get_template(
        "_machine.html").render(**overview._machine_payload(LLM))


class TestMachine:
    def test_the_compute_bar_is_heat_and_moves_for_the_whole_second(self, monkeypatch):
        html = _machine_html(monkeypatch)
        bar = html.split('id="machine-gpu-0-barfill"')[1].split(">")[0]
        assert f"background: {heat(0.37)}" in bar           # 37% util on the wired card
        assert "duration-1000 ease-linear" in bar and "emerald" not in bar
        assert 'id="machine-gpu-0-num"' in html and ">37%<" in html

    def test_vram_bar_moves_linearly_too(self, monkeypatch):
        html = _machine_html(monkeypatch)
        seg = html.split('id="machine-gpu-0-vbarfill"')[1].split(">")[0]
        assert "duration-1000 ease-linear" in seg

    def test_tenant_kinds_ride_on_the_chips(self, monkeypatch):
        html = _machine_html(monkeypatch, comfy=ga.parse_comfy(ACTIVE, DONE))
        c0 = html.split('id="machine-gpu-0-chips"')[1].split('id="machine-gpu-1-chips"')[0]
        assert "llama-gpu0" in c0 and "bg-sky-500" in c0 and "64 tok/s" in c0
        c1 = html.split('id="machine-gpu-1-chips"')[1]
        assert "comfy" in c1 and "bg-fuchsia-500" in c1 and "+2 queued" in c1

    def test_the_pulses_run_into_each_unit_at_its_own_utilisation(self, monkeypatch):
        html = _machine_html(monkeypatch)
        # One path per connection, the dots live on their own layer, and both the movement
        # (requestAnimationFrame) and the numbers (a /machine/data poll) run off the stable
        # DOM - no HTMX swap ever restarts a pulse.
        for edge in ("e-disk-r0", "e-disk-w0",             # one storage array's cable pair
                     "e-net-rx0", "e-net-tx0",             # one NIC's in/out pair into the CPU
                     "e-ram-cpu", "e-ram-gpu"):
            assert f'id="{edge}"' in html
        assert 'id="machine-pulses"' in html
        assert "requestAnimationFrame" in html and 'fetch("/machine/data"' in html
        for node in ("machine-node-cpu", "machine-node-ram", "machine-node-disk",
                     "machine-node-gpu", "machine-node-net"):
            assert f'id="{node}"' in html
        assert "prefers-reduced-motion" in html
        # The pulse colours are the labels' colours: reads green, writes purple, the bus
        # amber, PCIe sky - a dot and the word it describes are never two colours apart.
        # The wire table arrives as JSON and every storage unit carries its OWN pair: the
        # r:/w: rates are that unit's own directional traffic, so a box with two arrays
        # has two green reads and two purple writes, never one pooled pair.
        assert '"rate": "r:nvme0n1"' in html and '"rate": "w:nvme0n1"' in html
        assert '"rate": "cpu"' in html and '"rate": "gpu"' in html
        # The wire table is an OBJECT with an edges key: the script reads MODEL.edges, and
        # a bare list here once threw "undefined (reading 'map')" and left every wire on
        # its markup default.
        spec = json.loads(re.search(r'id="machine-edges">(.*?)</script>', html, re.S).group(1))
        assert set(spec) == {"edges"}
        assert [e["id"] for e in spec["edges"][:2]] == ["e-disk-r0", "e-disk-w0"]
        # And the wires say it themselves: each is stroked in its own colour even with no
        # pulses on it, and each CABLE labels itself between its two wires in those colours
        # and with its unit's name - the pairing of wires and word is painted on the wires,
        # not inferred from a card. One label per pair, because two wordy pills cannot fit in
        # the couple of dozen pixels between one array's lanes.
        assert "stroke: rgb(16 185 129" in html and "stroke: rgb(139 92 246" in html
        assert 'id="wl-r0"' in html and 'id="wl-w0"' not in html
        assert ('>nvme0n1 <span class="text-emerald-600 dark:text-emerald-400">r</span>/'
                '<span class="text-violet-600 dark:text-violet-400">w</span></div>') in html
        assert "rates[e.rate]" in html and "e.wlEl.style.left" in html
        # The fifth node and its cables are in the fragment, not just in the payload: the NIC's
        # cable is green in and purple out like every other byte counter on the box, it labels
        # itself once between its wires, and the poll patches its numbers and beats its glow at
        # rates.net.
        assert 'id="machine-unit-net"' in html and 'id="wl-nx0"' in html
        assert ('>enp9s0 <span class="text-emerald-600 dark:text-emerald-400">in</span>/'
                '<span class="text-violet-600 dark:text-violet-400">out</span></div>') in html
        assert 'var UNITS = ["disk", "ram", "cpu", "gpu", "net"];' in html
        assert 'rich("machine-net-sub", d.net && d.net.sub);' in html
        assert 'beat("machine-node-net", rates.net' in html

        # The fan's perpendicular offsets are measured in PIXELS: the viewBox is
        # anisotropic - one unit is 1% of width AND 1% of height - so the old viewBox-unit
        # offsets were forty to eighty pixels sideways on a vertically stacked pair, flung
        # past the card edges with nothing attached. drawEdges takes the direction through
        # the stage rect; these two conversions are what that looks like, pinned.
        assert "nx * mag / s.width * 100" in html
        assert "ny * mag / s.height * 100" in html
        # The normal is CANONICAL, not the wire's own: derived from travel it points one way
        # for storage->RAM and the other for the reversed write beside it, so one cable's two
        # wires meant opposite physical things - and dragging storage across RAM flipped the
        # whole fan. Reading order decides it instead: down for a fan that stacks vertically,
        # right for one that stacks horizontally, so an off is reading order in every
        # arrangement and each cable scans read-then-write. Keying on one axis alone would
        # flip the stack as soon as the wire tilted off flat.
        assert "if (Math.abs(ny) >= Math.abs(nx) ? ny < 0 : nx < 0) { nx = -nx; ny = -ny; }" in html
        # And every lane is clamped to what BOTH cards can receive (the support radius of
        # each box along the wire's normal), so a crowded fan or a narrow browser window
        # pulls the outer wires back onto the card faces instead of missing them.
        assert "Math.min(halfProj(e.a, nx, ny), halfProj(e.b, nx, ny))" in html
        # Each label sits at its own point (lp) along the VISIBLE run between the facing
        # edges - the path itself runs centre to centre, and a fraction of that whole line put
        # the words right on top of a card's numbers - and BETWEEN the two wires of its cable
        # (loff), since a pill is far wider than the gap between two lanes.
        assert "lo = halfProj(e.a, ux, uy) + 8" in html
        assert "hi = n - halfProj(e.b, ux, uy) - 8" in html
        assert "loff = e.loff === undefined ? mag : e.loff" in html
        assert "nx * loff / s.width * 100" in html and "ny * loff / s.height * 100" in html
        # The wires and the dots ride BENEATH the cards (no z-index; the cards come later
        # in the DOM and paint over them): the cards hide each wire's inner half, so a wire
        # reads as plugging into the card's OUTER edge instead of lying across its face and
        # dying there, and the pulse dots emerge from the edge with it. The LABELS ride on
        # top (z-30): a wire's word must never hide under a box it describes.
        assert 'class="pointer-events-none absolute inset-0 h-full w-full"' in html
        assert 'id="machine-pulses" class="pointer-events-none absolute inset-0"' in html
        assert 'pointer-events-none absolute inset-0 z-30' in html
        # The poll patches the coloured sub lines as MARKUP - their words are spans - so a
        # textContent write would leave the tags showing as text on every poll.
        assert 'rich("machine-disk-sub", d.disk && d.disk.sub)' in html
        assert 'rich("machine-ram-sub", d.ram && d.ram.sub)' in html
        assert 'rich("machine-cpu-sub", d.cpu && d.cpu.sub)' in html

    def test_the_units_are_draggable_and_the_wires_follow(self, monkeypatch):
        html = _machine_html(monkeypatch)
        # Every unit is a grabbable wrapper, the arrangement survives a reload, and the paths
        # are recomputed from the node centres each frame - a dragged card takes its wires
        # with it instead of leaving them pointing at where it used to be.
        for unit in ("machine-unit-disk", "machine-unit-ram",
                     "machine-unit-cpu", "machine-unit-gpu"):
            assert f'id="{unit}"' in html
        assert "ml-machine-pos-v3" in html and "pointerdown" in html
        assert "getPointAtLength" in html and "drawEdges" in html
        # The dashboard lives on a widescreen AND on a portrait monitor: two default
        # layouts, picked by the same orientation query the stage height uses.
        assert "(orientation: portrait)" in html
        assert "wide:" in html and "stack:" in html

    def test_the_box_is_a_fixed_size(self, monkeypatch):
        html = _machine_html(monkeypatch)
        # The stage's height is CSS's alone - 18rem on a widescreen, 27rem in the portrait
        # column - and no script writes it: a fit that ran on load raced the stylesheet and
        # rescaled the diagram off the screen, and one that followed the cards made the box
        # breathe. Dragging clamps each card by its own extents instead, so the fixed box
        # always holds the whole arrangement.
        assert 'id="machine-stage" class="relative mt-2 h-[18rem]"' in html
        assert "#machine-stage { height: 27rem; }" in html
        # The base height is ALSO in the fragment's own <style> block: the inline script
        # runs the moment the fragment is inserted and the Tailwind CDN has not styled the
        # DOM yet - the stage measured zero height, every clamp came back null, and the
        # cards stayed stacked at their markup defaults (one disk card under another).
        assert "#machine-stage { height: 18rem; }" in html
        assert "fitStage" not in html and "machine-autofit" not in html
        assert "style.height" not in html
        assert "el.offsetWidth / 2" in html and "el.offsetHeight / 2" in html

    def test_the_cpu_node_lights_one_cell_per_core(self, monkeypatch):
        html = _machine_html(monkeypatch)
        # One cell per core on the HEAT ramp - the same stops web.py's heat() paints the
        # first paint with - and the poll recolours them in place by id. The row count
        # follows the core count and never changes between polls: the grid does not breathe.
        assert 'id="machine-cpu-cores"' in html and "grid-cols-10" in html
        for i in (0, 1, 2, 3):
            assert f'id="machine-core-{i}"' in html
        assert f'background: {heat(0.91)}' in html        # the wired 91% core, lit hot
        assert "heatColor(cores[ci] / 100)" in html
        assert "var HEAT = " in html                      # the browser's copy of the stops

    def test_the_unit_cards_do_not_breathe_with_their_text(self, monkeypatch):
        html = _machine_html(monkeypatch)
        # The readings wrap: a disk's sub line runs two lines when it is busy and the strata
        # arena note comes and goes with the container. Every unit's sub line - CPU, RAM and
        # each storage card - reserves the same two lines, so a card's size never depends on
        # what its text happens to say - and with the stage fixed too, nothing breathes.
        # Five nodes; the ones whose sub line lists several devices (storage arrays,
        # NICs) hold their box at a fixed height, so cards never resize as traffic
        # names more of them.
        assert html.count("line-clamp-2 h-[2.75em]") == 4
        # The thermals never wrap either: they are one line beside a truncating name.
        assert 'id="machine-gpu-0-therm"' in html and "whitespace-nowrap" in html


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
