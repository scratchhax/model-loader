"""The card panels: tenants per card, the ComfyUI adapter, and the per-card compute timeline.

Pinned against glados's real shape: a llama backend alone on GPU0, ComfyUI alone on GPU1, both
seen only through host-sensors' nvidia-smi table.
"""
from __future__ import annotations

import time
from pathlib import Path
from types import SimpleNamespace

from jinja2 import Environment, FileSystemLoader

from app import gpu_activity as ga
from app import gpu_procs as gp
from app import hw
from app.routers import overview

GLADOS = {
    "gpus": [
        {"index": 0, "bus": "00000000:01:00.0", "name": "NVIDIA GeForce RTX 5070",
         "mem_used_mib": 11716, "mem_total_mib": 12227, "util_pct": 37, "power_w": 120,
         "power_cap_w": 175, "temp_c": 57, "fan_pct": 30, "mem_busy_pct": 34},
        {"index": 1, "bus": "00000000:08:00.0", "name": "NVIDIA GeForce RTX 5070",
         "mem_used_mib": 7828, "mem_total_mib": 12227, "util_pct": 0, "power_w": 1,
         "power_cap_w": 175, "temp_c": 52, "fan_pct": 0},
    ],
    "procs": [
        {"pid": 435428, "gpu": 0, "mem_mib": 11704, "sm_pct": 21},
        {"pid": 2886019, "gpu": 1, "mem_mib": 7796, "sm_pct": 0},
    ],
}
OWNERS = {435428: ("llama-gpu0", "llama-server"), 2886019: ("comfy", "python")}

TEMPLATES = Path(__file__).resolve().parents[1] / "app" / "templates"

ACTIVE = {"jobs": [
    {"id": "b", "status": "pending", "create_time": 3000},
    {"id": "a", "status": "in_progress", "create_time": 1000, "execution_start_time": 1500},
    {"id": "c", "status": "pending", "create_time": 4000},
]}
DONE = {"jobs": [
    {"id": "z", "status": "completed", "execution_start_time": 10_000, "execution_end_time": 22_000,
     "preview_output": {"filename": "q_00001_.png", "subfolder": "glados",
                        "metadata": {"width": 1024, "height": 1440}}},
    {"id": "y", "status": "completed", "execution_start_time": 0, "execution_end_time": 10_000},
    {"id": "x", "status": "failed", "execution_start_time": 0, "execution_end_time": 1_000},
    {"id": "w", "status": "completed", "execution_start_time": 0, "execution_end_time": 60_000},
]}


class TestKinds:
    def test_backend_is_llm_whatever_its_name(self):
        assert ga.kind_of("comfy", True) == "llm"

    def test_names(self):
        assert ga.kind_of("comfy", False) == "image"
        assert ga.kind_of("chatterbox-tts", False) == "audio"
        assert ga.kind_of("qwen-asr", False) == "audio"
        assert ga.kind_of("pid 42", False) == "other"


class TestComfy:
    def test_parse(self):
        st = ga.parse_comfy(ACTIVE, DONE)
        assert st.busy and st.running.id == "a" and st.pending == 2
        assert [j.id for j in st.recent] == ["z", "y", "x", "w"]
        assert st.last.filename == "q_00001_.png" and (st.last.width, st.last.height) == (1024, 1440)
        assert st.failed_recent == 1

    def test_typical_is_the_median_of_successes(self):
        # 12, 10 and 60 s succeeded; the 1 s failure is not a render time.
        assert ga.parse_comfy(ACTIVE, DONE).typical_s == 12.0

    def test_progress_is_an_estimate_that_never_finishes(self, monkeypatch):
        st = ga.parse_comfy({"jobs": [{"id": "a", "status": "in_progress",
                                       "execution_start_time": 1_000_000}]}, DONE)
        monkeypatch.setattr(ga.time, "time", lambda: 1_000.0 + 6.0)
        assert st.progress_pct == 50
        monkeypatch.setattr(ga.time, "time", lambda: 1_000.0 + 600.0)
        assert st.progress_pct == 95

    def test_running_job_start_is_inferred_from_the_queue(self):
        # A running job carries create_time only (measured on ComfyUI 0.42). Queued at 5 s,
        # behind work that last ended at 60 s: it started at 60 s.
        st = ga.parse_comfy({"jobs": [{"id": "r", "status": "in_progress", "create_time": 5_000}]}, DONE)
        assert st.running.start_ms == 60_000
        # Queued after the worker went idle: it started when it was queued.
        st = ga.parse_comfy({"jobs": [{"id": "r", "status": "in_progress", "create_time": 90_000}]}, DONE)
        assert st.running.start_ms == 90_000

    def test_no_history_no_estimate(self):
        st = ga.parse_comfy(ACTIVE, {"jobs": []})
        assert st.typical_s == 0.0 and st.progress_pct is None

    def test_idle(self):
        st = ga.parse_comfy({"jobs": []}, DONE)
        assert not st.busy and st.pending == 0 and st.elapsed_s == 0.0

    def test_env_url_wins(self, monkeypatch):
        monkeypatch.setenv("COMFY_URL", "http://example:8188/")
        assert ga._discover_comfy_url("comfy") == "http://example:8188"

    def test_unreachable_is_a_status_not_an_exception(self, monkeypatch):
        monkeypatch.setattr(ga, "comfy_url", lambda c: "http://127.0.0.1:9")
        monkeypatch.setattr(ga, "_get_json", lambda u: (_ for _ in ()).throw(OSError("refused")))
        ga._comfy_cache.clear()
        st = ga.comfy_status("comfy")
        assert not st.ok and st.error == "OSError"


class TestTimedColumns:
    """Clock-time slots: a finished slot never changes, the line scrolls by age (2026-10-29: the
    old buffer slicing re-averaged every column on every poll, so lines shimmered and never sat flat)."""

    T0 = 1_000_000.0          # an arbitrary wall-clock start, not aligned to a slot

    def _series(self, n, f=lambda i: (i * 37) % 101):
        return [(self.T0 + i, float(f(i))) for i in range(n)]

    def test_a_finished_slot_never_changes_it_only_moves(self):
        s = self._series(600)
        before = ga.timed_columns(s[:400], 900, 60)
        after = ga.timed_columns(s[:401], 900, 60)
        # interior columns (not the cut left edge, not the rolling right edge): same means, x one second further left
        inner_b = {round(v, 9): x for x, v in before[1:-1]}
        moved = [(x, v) for x, v in after[1:-1] if round(v, 9) in inner_b]
        assert len(moved) >= len(before) - 4
        assert all(abs(inner_b[round(v, 9)] - x - 100.0 / 900) < 1e-9 for x, v in moved)

    def test_a_constant_stretch_is_exactly_flat(self):
        cols = ga.timed_columns(self._series(900, lambda i: 7.0), 900, 60)
        assert {v for _x, v in cols} == {7.0}

    def test_the_right_edge_is_a_rolling_mean_at_x_100(self):
        s = self._series(300)
        cols = ga.timed_columns(s, 900, 60)
        last15 = [v for t, v in s if t > s[-1][0] - 15]
        assert cols[-1][0] == 100.0 and abs(cols[-1][1] - sum(last15) / len(last15)) < 1e-9

    def test_the_left_edge_is_cut_at_zero(self):
        cols = ga.timed_columns(self._series(2000), 900, 60)
        assert cols[0][0] == 0.0 and all(x > 0 for x, _v in cols[1:])

    def test_after_a_restart_the_line_starts_part_way(self):
        cols = ga.timed_columns(self._series(60), 900, 60)
        assert cols[0][0] > 85          # one minute of a fifteen-minute window: the right end only

    def test_empty(self):
        assert ga.timed_columns([], 900) == []


class TestSparklines:
    def _samples(self, shares, util=0.0):
        return [ga.CardSample(ts=1_000_000.0 + i, util=util, vram_gb=0, share=s) for i, s in enumerate(shares)]

    def test_too_short(self):
        assert ga.sparklines(self._samples([{}] * 3))["lines"] == []

    def test_idle_tenant_draws_no_line_but_the_card_does(self):
        out = ga.sparklines(self._samples([{}] * 120, util=40.0))
        assert out["lines"] == [] and out["span_s"] == 900
        assert out["card"]["now"] == 40 and out["card"]["peak"] == 40

    def test_one_line_per_tenant_busiest_first(self):
        ga._kinds_seen.update({"llama-gpu0": "llm", "comfy": "image"})
        shares = [{"llama-gpu0": 30}] * 120 + [{"comfy": 90}] * 120
        out = ga.sparklines(self._samples(shares))
        assert [ln["label"] for ln in out["lines"]] == ["comfy", "llama-gpu0"]
        assert [ln["kind"] for ln in out["lines"]] == ["image", "llm"]
        comfy, llama = out["lines"]
        assert comfy["peak"] == 90 and comfy["now"] == 90 and llama["now"] == 0 and llama["peak"] == 30

    def test_curve_never_leaves_the_box(self):
        # whole slots of 0% then 100%: the sharpest steps the smoothing ever has to turn
        out = ga.sparklines(self._samples(([{"x": 0}] * 15 + [{"x": 100}] * 15) * 10))
        line = out["lines"][0]["line"]
        nums = [float(v) for seg in line.replace("M", " ").replace("C", " ").split() for v in seg.split(",")[1:]]
        assert nums and min(nums) >= ga._PAD - 0.01 and max(nums) <= ga._H - ga._PAD + 0.01


class TestCurve:
    def test_too_few(self):
        assert ga.curve([1, 2]) is None and ga.curve(None) is None
        assert ga.curve([(1.0, 1.0), (2.0, 2.0)], window_s=60) is None

    def test_a_plain_sequence_is_averaged_down(self):
        # prefill: one reading per request, no time axis
        cv = ga.curve(list(range(240)), top=240, points=60)
        assert cv["line"].count("C") == 59 and cv["peak"] < 240 and cv["last"] > 230

    def test_a_pinned_scale_leaves_headroom(self):
        # 300 W against a 600 W limit sits mid-box; against its own peak it would touch the top.
        flat = ga.curve([300] * 5, top=600)["line"]
        assert ga.curve([300] * 5)["line"] != flat and "16.00" in flat

    def test_a_timed_series_scrolls_and_sits_flat(self):
        s = [(1_000_000.0 + i, 300.0) for i in range(240)]
        cv = ga.curve(s, top=600, window_s=240)
        ys = {seg.split(",")[1] for seg in cv["line"].replace("M", " ").replace("C", " ").split()}
        assert ys == {"16.00"}           # a constant reading is a level line, every point
        assert cv["area"].endswith("Z") and cv["last"] == 300.0


def _wire(monkeypatch, comfy=None):
    # mem_busy_pct is the card's own VRAM-controller busy %: 34 here so the diagram's wording
    # ("vram busy 34%") can be pinned against a card that reports it.
    backend_card = hw.GpuCard(index=0, name="NVIDIA GeForce RTX 5070", util_pct=37,
                              vram_used_gb=11.44, vram_total_gb=11.94, temp_c=57,
                              power_w=120, bus="00000000:01:00.0", mem_busy_pct=34)
    st = SimpleNamespace(ok=True, gpu=SimpleNamespace(cards=[backend_card]))
    monkeypatch.setattr(overview.services, "_effective_container_names", lambda: ["llama-gpu0"])
    monkeypatch.setattr(overview.hw, "stats_for", lambda n: st)
    monkeypatch.setattr(overview.hw, "history_for", lambda n: [])
    monkeypatch.setattr(overview.hw, "host_sensors", lambda: {"nvidia": GLADOS})
    monkeypatch.setattr(overview, "_solo_backend", lambda: "")
    monkeypatch.setattr(gp, "card_index_by_gpu_id", lambda *_a, **_k: {})
    monkeypatch.setattr(gp, "host_sensors", lambda: {"nvidia": GLADOS})
    monkeypatch.setattr(gp, "_owner_map", lambda pids: {p: OWNERS[p] for p in pids if p in OWNERS})
    monkeypatch.setattr(gp, "gpu_capable_containers", lambda *_a, **_k: [
        {"name": "comfy", "running": True, "last_gb": 7.6},
        {"name": "quinn-train", "running": False, "last_gb": 9.0}])
    monkeypatch.setattr(overview.services, "engine_for", lambda n: "llama")
    monkeypatch.setattr(overview.services, "gpu_engines", lambda: [], raising=False)
    monkeypatch.setattr(ga, "comfy_status", lambda c: comfy or ga.parse_comfy({"jobs": []}, DONE))
    monkeypatch.setattr(ga, "timeline", lambda i: [])
    # The machine diagram reads the box's own telemetry; stubbed to still numbers so its
    # payload and pulse-rate math can be characterized without /proc, docker or wall clock.
    monkeypatch.setattr(overview.hw, "host_load", lambda: {
        "load1": 1.5, "load5": 1.0, "load15": 0.8, "cores": 16, "pct": 9.4, "ok": True})
    monkeypatch.setattr(overview.hw, "host_ram_gb", lambda: 64.0)
    monkeypatch.setattr(overview.hw, "host_ram_available_gb", lambda: 40.0)
    monkeypatch.setattr(overview.hw, "strata_arena_gb", lambda: 0.0)
    monkeypatch.setattr(overview.hw, "disk_io_rates", lambda: {
        "read_mbps": 12.0, "write_mbps": 3.0, "iops": 40.0, "device": "nvme0n1",
        "devices": ["nvme0n1"],
        "units": [{"name": "nvme0n1", "read_mbps": 12.0, "write_mbps": 3.0, "iops": 40.0}]})
    monkeypatch.setattr(overview.hw, "host_mem_io_rates", lambda: {
        "read_mbps": 3.0, "write_mbps": 0.4})
    # One gigabit NIC at rest-ish numbers: without this the payload tests would read THIS box's
    # real interface counters and every rate pin below would be a race with the network.
    monkeypatch.setattr(overview.hw, "net_io_rates", lambda: {
        "rx_mbps": 8.4, "tx_mbps": 1.25, "devices": ["enp9s0"],
        "units": [{"name": "enp9s0", "rx_mbps": 8.4, "tx_mbps": 1.25, "drops_s": 0.0,
                   "speed_mbps": 1000.0, "state": "up"}]})
    monkeypatch.setattr(overview.hw, "host_core_rates", lambda: [4.0, 91.0, 0.0, 55.0])
    monkeypatch.setattr(overview.hw, "host_swap_gb", lambda: (1.5, 8.0))
    monkeypatch.setattr(overview.hw, "host_disks", lambda _p: [
        {"label": "models", "paths": ["/models"], "free": 800.0, "total": 2000.0},
        {"label": "docker", "paths": ["/etc/hosts"], "free": 10.0, "total": 2000.0}])
    monkeypatch.setattr(overview.hw, "power_rollup", lambda _b, _e: {
        "wall_w": 300.0, "gpu_w": 120.0, "cpu_w": 60.0, "cpu_temp_c": 61.0,
        "hottest_c": 88.0, "hottest_label": "NVMe"})
    monkeypatch.setattr(overview, "_power_settings", lambda: {
        "power_warn_w": 500.0, "power_crit_w": 600.0, "power_baseline_w": 55.0,
        "temp_warn_c": 85.0, "temp_crit_c": 95.0, "psu_efficiency": 0.9})
    monkeypatch.setattr(overview.power_cap, "status", lambda: {"off": []})


LLM = {"llama-gpu0": {"model": "gemma-4-12b-it-IQ4_NL", "loading": False, "asleep": False,
                      "state": "generating", "tps": 64.2, "prefill_pct": 0, "slots_busy": 1}}


class TestCardsContext:
    def test_one_panel_per_host_card_each_with_its_tenant(self, monkeypatch):
        _wire(monkeypatch)
        ctx = overview._cards_context(LLM)
        p0, p1 = ctx["panels"]
        assert [r["label"] for r in p0["rows"]] == ["llama-gpu0"]
        assert [r["label"] for r in p1["rows"]] == ["comfy"]
        llama, comfy = p0["rows"][0], p1["rows"][0]
        assert llama["kind"] == "llm" and llama["llm"]["tps"] == 64.2 and llama["working"]
        assert comfy["kind"] == "image" and comfy["comfy"].last.id == "z"
        assert not comfy["working"]                       # resident, idle, not rendering
        assert comfy["eject"]["name"] == "comfy"
        assert [e["name"] for e in ctx["stopped"]] == ["quinn-train"]

    def test_a_render_counts_as_working_between_samples(self, monkeypatch):
        _wire(monkeypatch, comfy=ga.parse_comfy(ACTIVE, DONE))
        p1 = overview._cards_context({})["panels"][1]
        assert p1["working"][0]["label"] == "comfy"

    def test_segments_are_measured_and_name_the_remainder(self, monkeypatch):
        _wire(monkeypatch)
        p0 = overview._cards_context(LLM)["panels"][0]
        labels = [s["label"] for s in p0["segs"]]
        assert labels[0] == "llama-gpu0"
        # 11.44 GB used on the card, 11.43 attributed: too little left over to draw.
        assert "other" not in labels
        # The ring: 11.43 of 11.94 GB, starting at the top, a 2px gap before the free track.
        ring = p0["ring"][0]
        assert ring["offset"] == 0 and abs(ring["dash"] - (overview._RING_C * 11.43 / 11.94 - 2)) < 0.5

    def test_the_cards_kept_their_remainder(self, monkeypatch):
        """The panels moved to /machine (the topology box); what /cards keeps is everything
        that was never about one card: the stopped tenants and the engine switch."""
        _wire(monkeypatch, comfy=ga.parse_comfy(ACTIVE, DONE))
        ctx = overview._cards_context(LLM)
        from app.web import templates
        html = templates.env.get_template("_cards.html").render(**ctx, parked_engines=set())
        assert "gpu-panel-" not in html and "64 tok/s" not in html
        assert "quinn-train" in html and "restore" in html

    def test_the_machine_carries_the_cards_and_their_tenants(self, monkeypatch):
        _wire(monkeypatch, comfy=ga.parse_comfy(ACTIVE, DONE))
        g0, g1 = overview._machine_payload(LLM)["gpus"]
        assert (g0["index"], g1["index"]) == (0, 1)
        assert g0["short"] == "RTX 5070"                       # vendor prefix stripped, name kept
        assert "64 tok/s" in g0["chips_html"]                  # the llm tenant's chip
        assert "rendering" in g1["chips_html"] and "+2 queued" in g1["chips_html"]
        assert "<img" not in g1["chips_html"]                  # no thumbnails: they blinked on every poll

    # An engine switch, said above the cards (2026-10-30: a DeepSeek -> Qwen switch spent ~3 min on
    # an unload and 7.5 min loading, and the page looked idle throughout).
    def _switch_html(self, monkeypatch, sw, now):
        from app.web import templates
        _wire(monkeypatch)
        ctx = overview._cards_context({})
        ctx.update(engine_switch=sw, now=now)
        return templates.env.get_template("_cards.html").render(**ctx, parked_engines=set())

    def test_a_switch_in_progress_is_named_with_its_step_and_time(self, monkeypatch):
        html = self._switch_html(monkeypatch, {"engine": "strata", "phase": "unloading", "t0": 1000.0,
                                               "msg": "strata-ds unloads once any answer in progress finishes"}, 1095.0)
        assert 'id="engine-switch-banner"' in html and "Switching to Strata" in html
        assert "waiting for the current answer to finish, then unloading" in html and "1:35" in html
        # The banner is the only place a switch is spoken now: the panels used to carry an
        # "switching to X" headline of their own, and the machine diagram does not.
        assert "gpu-panel-" not in html and "switching to Strata" not in html

    def test_loading_and_failure(self, monkeypatch):
        html = self._switch_html(monkeypatch, {"engine": "deepseek", "phase": "loading", "t0": 0.0,
                                               "msg": "strata-ds up 40s, model not loaded yet"}, 455.0)
        assert "Switching to DeepSeek" in html and "loading the model" in html and "7:35" in html
        html = self._switch_html(monkeypatch, {"engine": "llama", "phase": "failed", "t0": 0.0,
                                               "msg": "could not stop strata: boom"}, 10.0)
        assert "Switch to llama.cpp failed" in html and "could not stop strata: boom" in html
        assert "bg-red-500/10" in html

    def test_a_finished_switch_says_so_briefly_then_goes(self, monkeypatch):
        done = {"engine": "strata", "phase": "done", "t0": 1000.0, "t1": 1452.0, "msg": ""}
        html = self._switch_html(monkeypatch, done, 1460.0)
        assert "Strata is serving" in html and "the switch took 7:32" in html
        assert 'id="engine-switch-banner"' not in self._switch_html(monkeypatch, done, 1500.0)
        assert 'id="engine-switch-banner"' not in self._switch_html(monkeypatch, {}, 1500.0)

    def test_renders_with_nothing(self):
        e = Environment(loader=FileSystemLoader(str(TEMPLATES)))
        assert "No GPU readings yet" in e.get_template("_cards.html").render(panels=[], now=time.time())
