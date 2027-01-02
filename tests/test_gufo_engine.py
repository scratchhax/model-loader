"""gufo: the fourth engine, read from its OWN Prometheus /metrics and llama.cpp's /slots.

Characterization of the ported shim state machine: busy from the engine's gauges with a
gen-advance latch, tok/s from the token-counter deltas, the prefill/decode split from the
slot's decoded count, max-held prefill figures, last_* latched at request end, open_task
from the monotonic completed counter, the spec-decode acceptance ratio, the idle context
hold, and the restart regression reset. No docker, no network: the two fetch seams are
monkeypatched, the same way the strata tests fake strata_metrics.
"""
from __future__ import annotations

import asyncio

import pytest

from app import engine_registry as reg
from app.services import engines
from app.services import speed as sp


def met(gen=0.0, gen_s=0.0, proc=0, defer=0, gauge=0.0, completed=0.0,
        acc=None, draft=None):
    """A gufo /metrics payload as _gufo_metrics would hand it back, already parsed."""
    m = {"llamacpp:tokens_predicted_total": gen,
         "llamacpp:tokens_predicted_seconds_total": gen_s,
         "llamacpp:requests_processing": proc,
         "llamacpp:requests_deferred": defer,
         "llamacpp:predicted_tokens_seconds": gauge,
         "gufo_request_success_total": completed}
    if acc is not None:
        m["llamacpp:spec_decode_num_accepted_tokens_total"] = acc
        m["llamacpp:spec_decode_num_draft_tokens_total"] = draft
    return m


def slot(i=0, processing=False, prompt=0, processed=0, prompt_ms=0, decoded=0,
         model="m1", n_ctx=4096, task=-1):
    """One gufo /slots document - llama.cpp's shape, fields _slot_speed reads."""
    return {"id": i, "n_ctx": n_ctx, "is_processing": processing, "id_task": task,
            "n_prompt_tokens": prompt, "n_prompt_tokens_cache": 0,
            "n_prompt_tokens_processed": processed, "prompt_ms": prompt_ms,
            "next_token": [{"n_decoded": decoded}], "model": model}


@pytest.fixture
def reader(monkeypatch):
    """The two fetch seams, swapped for boxes the test fills per poll."""
    sp._gufo_state.clear()
    sp._gufo_ctx_hold.clear()
    box = {"m": {}, "s": []}
    monkeypatch.setattr(sp, "_gufo_metrics", lambda name: dict(box["m"]))
    monkeypatch.setattr(sp, "_gufo_slots", lambda name: list(box["s"]))
    yield box
    sp._gufo_state.clear()
    sp._gufo_ctx_hold.clear()


def clock(monkeypatch, *times):
    """One time.time() reading per poll, in order."""
    it = iter(times)
    monkeypatch.setattr(sp.time, "time", lambda: next(it))


class TestRegistry:
    def test_gufo_is_one_more_entry(self):
        e = reg.get("gufo")
        assert e is not None and e.label == "Gufo" and e.single_model
        assert e.prom_metrics and not e.strata_metrics and not e.parks
        assert e.ready_path == "/v1/models" and e.ready_timeout_s == 420.0
        assert e.updates == {"repo": "gufo-org/toolboxes", "kind": "props",
                             "image": "ghcr.io/gufo-org/toolboxes/gufo-runtime",
                             "container": "gufo-engine"}
        assert "gufo-runtime" in e.runbook
        assert engines.READY_TIMEOUT_S["gufo"] == 420.0

    def test_it_is_not_strata_and_does_not_get_the_solo_row(self):
        assert not reg.speaks_strata("gufo")
        assert not sp._outside_slots("gufo", {"newest": "generating"})

    def test_a_200_v1_models_is_serving(self):
        assert reg.serving("gufo", 200, {"object": "list"})
        assert not reg.serving("gufo", 503, None)

    def test_the_derived_frozensets_say_so(self):
        assert sp._PROM_METRICS_ENGINES == {"gufo"}
        assert sp._METRICS_ENGINES == {"strata", "deepseek"}


class TestPromParsing:
    def test_comments_labels_and_summed_success_counter(self):
        text = ('# HELP gufo_request_success_total Successful requests by finish reason\n'
                '# TYPE gufo_request_success_total counter\n'
                'gufo_request_success_total{finished_reason="stop"} 156\n'
                'gufo_request_success_total{finished_reason="length"} 2\n'
                'llamacpp:tokens_predicted_total 134357\n'
                '\n'
                'gufo_request_queue_seconds_bucket{le="0.5"} 156\n'
                'gufo_request_queue_seconds_count 156\n')
        m = sp._parse_prom_text(text)
        assert m["gufo_request_success_total"] == 158.0     # summed across labels
        assert m["llamacpp:tokens_predicted_total"] == 134357.0
        assert m["gufo_request_queue_seconds_count"] == 156.0


class TestRates:
    def test_the_dict_has_the_strata_shape(self, reader, monkeypatch):
        clock(monkeypatch, 0.0)
        reader["m"] = met()
        out = sp._rates_from_gufo("g")
        assert set(out) == {"cur_gen_tps", "cur_gen_tokens", "cur_pp_tps", "cur_pp_pct",
                            "cur_pp_done", "cur_pp_total", "cur_prompt_tokens",
                            "last_gen_tps", "last_gen_tokens", "last_pp_tps", "newest",
                            "open_task", "open_slot", "expert_hit_pct", "conv_cache"}
        assert out["open_task"] is None and out["newest"] == "" and out["conv_cache"] is None

    def test_busy_from_the_processing_gauge(self, reader, monkeypatch):
        clock(monkeypatch, 0.0)
        reader["m"] = met(gen=100.0, proc=1)
        out = sp._rates_from_gufo("g")
        assert out["open_task"] == "1"          # completed 0 + 1
        assert out["newest"] == "prefill"       # nothing decoded yet

    def test_a_missed_sample_stays_busy_via_the_gen_latch(self, reader, monkeypatch):
        clock(monkeypatch, 0.0, 1.0)
        reader["m"] = met(gen=100.0)
        assert sp._rates_from_gufo("g")["open_task"] is None
        reader["m"] = met(gen=150.0)            # gauge says idle, the counter moved
        out = sp._rates_from_gufo("g")
        assert out["open_task"] == "1" and out["newest"] == "prefill"

    def test_tok_s_from_the_counter_deltas(self, reader, monkeypatch):
        clock(monkeypatch, 0.0, 2.0)
        reader["m"] = met(gen=100.0, gen_s=10.0, proc=1)
        sp._rates_from_gufo("g")
        reader["m"] = met(gen=160.0, gen_s=13.0, proc=1)
        out = sp._rates_from_gufo("g")
        assert out["cur_gen_tps"] == pytest.approx(20.0)   # 60 tokens / 3 predict-seconds
        assert out["cur_gen_tokens"] == 60

    def test_prefill_flips_to_generating_on_the_first_decoded_token(self, reader, monkeypatch):
        clock(monkeypatch, 0.0, 1.0)
        reader["m"] = met(gen=100.0, gen_s=10.0)
        reader["s"] = [slot(processing=True, prompt=1000, decoded=0)]
        assert sp._rates_from_gufo("g")["newest"] == "prefill"
        reader["s"] = [slot(processing=True, prompt=1000, decoded=5)]
        assert sp._rates_from_gufo("g")["newest"] == "generating"

    def test_the_finished_request_is_latched(self, reader, monkeypatch):
        clock(monkeypatch, 0.0, 1.0, 4.0)
        reader["m"] = met(gen=100.0, gen_s=10.0, proc=1)
        reader["s"] = [slot(processing=True, prompt=1000, processed=800, prompt_ms=500,
                            decoded=10)]
        sp._rates_from_gufo("g")
        reader["m"] = met(gen=110.0, gen_s=10.5, proc=1)
        reader["s"] = [slot(processing=True, prompt=1000, processed=800, prompt_ms=500,
                            decoded=20)]
        out = sp._rates_from_gufo("g")
        assert out["cur_gen_tps"] == pytest.approx(20.0)   # 10 tokens / 0.5 s
        # Now idle: the gauges are quiet and the latch window (2 s) has passed.
        reader["m"] = met(gen=110.0, gen_s=10.5)
        reader["s"] = [slot(processing=False)]
        out = sp._rates_from_gufo("g")
        assert out["open_task"] is None and out["newest"] == ""
        assert out["last_gen_tps"] == pytest.approx(20.0) and out["last_gen_tokens"] == 10
        assert out["last_pp_tps"] == pytest.approx(1600.0)  # 800 read over 500 ms

    def test_open_task_changes_between_requests(self, reader, monkeypatch):
        clock(monkeypatch, 0.0, 1.0, 2.0)
        reader["m"] = met(gen=100.0, proc=1, completed=5.0)
        assert sp._rates_from_gufo("g")["open_task"] == "6"
        reader["m"] = met(gen=100.0, completed=6.0)
        reader["s"] = []
        assert sp._rates_from_gufo("g")["open_task"] is None
        reader["m"] = met(gen=110.0, gen_s=0.5, proc=1, completed=6.0)
        assert sp._rates_from_gufo("g")["open_task"] == "7"

    def test_expert_hit_pct_from_the_spec_deltas(self, reader, monkeypatch):
        clock(monkeypatch, 0.0, 1.0)
        reader["m"] = met(proc=1, acc=10.0, draft=100.0)
        assert sp._rates_from_gufo("g")["expert_hit_pct"] == pytest.approx(10.0)
        reader["m"] = met(proc=1, acc=25.0, draft=120.0)
        assert sp._rates_from_gufo("g")["expert_hit_pct"] == pytest.approx(75.0)

    def test_no_spec_decode_counters_means_none(self, reader, monkeypatch):
        clock(monkeypatch, 0.0)
        reader["m"] = met(proc=1)
        assert sp._rates_from_gufo("g")["expert_hit_pct"] is None

    def test_a_failed_fetch_keeps_the_last_view(self, reader, monkeypatch):
        clock(monkeypatch, 0.0, 1.0)
        reader["m"] = met(gen=100.0, gen_s=10.0, proc=1)
        reader["s"] = [slot(processing=True, decoded=3)]
        sp._rates_from_gufo("g")
        reader["m"] = {}
        out = sp._rates_from_gufo("g")
        assert out["open_task"] == "1"          # the last sample still says running

    def test_a_restart_regression_resets_the_state(self, reader, monkeypatch):
        clock(monkeypatch, 0.0, 1.0)
        reader["m"] = met(gen=100.0)
        reader["s"] = [slot(processing=False, prompt=5000)]
        sp._rates_from_gufo("g")
        sp._gufo_ctx_hold["g"] = {0: (("m1", 4096), 5000)}
        reader["m"] = met(gen=50.0, proc=1)     # the counter went backwards
        reader["s"] = [slot(processing=True, decoded=0)]
        out = sp._rates_from_gufo("g")
        assert "g" not in sp._gufo_ctx_hold     # every hold was stale
        assert out["cur_gen_tokens"] == 0 and out["open_task"] == "1"


class TestCtxHold:
    def test_idle_zero_serves_the_held_figure(self):
        sp._gufo_hold_ctx("g", [slot(0, prompt=5000)])
        idle = [slot(0, prompt=0)]
        sp._gufo_hold_ctx("g", idle)
        assert idle[0]["n_prompt_tokens"] == 5000

    def test_an_active_slot_is_never_rewritten(self):
        sp._gufo_hold_ctx("g", [slot(0, prompt=5000)])
        busy = [slot(0, processing=True, prompt=0)]
        sp._gufo_hold_ctx("g", busy)
        assert busy[0]["n_prompt_tokens"] == 0

    def test_identity_change_invalidates(self):
        sp._gufo_hold_ctx("g", [slot(0, prompt=5000)])
        other = [slot(0, prompt=0, model="m2")]
        sp._gufo_hold_ctx("g", other)
        assert other[0]["n_prompt_tokens"] == 0
        assert 0 not in sp._gufo_ctx_hold["g"]

    def test_a_vanished_slot_takes_its_hold(self):
        sp._gufo_hold_ctx("g", [slot(0, prompt=5000)])
        sp._gufo_hold_ctx("g", [])
        assert sp._gufo_ctx_hold["g"] == {}


class TestIdleStrip:
    def test_the_idle_gate_reads_slots_and_the_bar_survives(self, monkeypatch):
        import time as _time
        for store in (sp._speed_cache, sp._rates_cache, sp._last_slots, sp._settled_task,
                      sp._tps_history, sp._ctx_history, sp._slot_history,
                      sp._gufo_state, sp._gufo_ctx_hold):
            store.clear()
        monkeypatch.setattr(sp, "engine_for", lambda name: "gufo")
        sp._rates_cache["g"] = (_time.time(), sp._gufo_view({}))   # idle rates, cached
        calls = []

        async def fake_slots(name, port, model):
            calls.append(name)
            return [slot(0, prompt=0, model="m1", n_ctx=4096)]
        monkeypatch.setattr(sp, "_slot_states", fake_slots)
        sp._gufo_ctx_hold["g"] = {0: (("m1", 4096), 5000)}
        out = asyncio.run(sp.inference_speed("g", 8080, "m1"))
        assert calls == ["g"]                     # idle /slots read anyway: it cannot wake gufo
        assert out.state == "idle"
        assert out.slots[0].ctx_used == 5000 and out.slots[0].ctx_total == 4096
        assert out.cache_known is True            # gufo reports n_prompt_tokens_cache
        assert out.solo is None                   # no solo row outside Strata


class TestFreezeRegressions:
    """The two freezes seen in production on 2026-12-29/30: the panel pinned at idle with
    latched figures while gufo decoded, and the idle tile latching 1-4 tok/s after 80+ runs."""

    def _armed(self, monkeypatch):
        import time as _time
        for store in (sp._speed_cache, sp._rates_cache, sp._last_slots, sp._settled_task,
                      sp._tps_history, sp._ctx_history, sp._slot_history,
                      sp._gufo_state, sp._gufo_ctx_hold):
            store.clear()
        monkeypatch.setattr(sp, "engine_for", lambda name: "gufo")
        # A running task: completed 5 -> open_task "6", stable while it runs.
        sp._rates_cache["g"] = (_time.time(), sp._gufo_view(
            {"running": True, "completed": 5.0, "tok_s": 20.0, "gen": 160.0,
             "req_gen": 100.0, "state": "generating", "dec": 5,
             "pp_total": 0, "pp_done": 0, "pp_ms": 0}))

    def test_gufo_never_settles_on_a_flickering_slot(self, monkeypatch):
        self._armed(monkeypatch)
        seen = {"s": [slot(0)]}                  # the flicker: everything reads idle
        calls = []

        async def fake_slots(name, port, model):
            calls.append(name)
            return list(seen["s"])
        monkeypatch.setattr(sp, "_slot_states", fake_slots)

        # A poll that catches the false phase: no busy claimed, and nothing settles either.
        out = asyncio.run(sp.inference_speed("g", 8080, "m1"))
        assert out.state == "idle" and not out.live
        assert "g" not in sp._settled_task
        assert calls == ["g"]
        sp._speed_cache.clear()                  # past the 0.35 s speed cache, same task

        # The next poll of the SAME open task reads /slots again and sees the work - a settled
        # marker would have silenced it and frozen the panel for the task's whole life.
        seen["s"] = [slot(0, processing=True, prompt=1000, decoded=60)]
        out = asyncio.run(sp.inference_speed("g", 8080, "m1"))
        assert calls == ["g", "g"]
        assert out.state == "generating" and out.live

    def test_the_idle_latch_is_the_whole_request_window(self, reader, monkeypatch):
        clock(monkeypatch, 0.0, 2.0, 4.0, 6.5)
        reader["m"] = met(gen=100.0, gen_s=10.0, proc=1)
        reader["s"] = [slot(processing=True, prompt=1000, decoded=5)]
        sp._rates_from_gufo("g")
        reader["m"] = met(gen=160.0, gen_s=13.0, proc=1)
        reader["s"] = [slot(processing=True, prompt=1000, decoded=60)]
        sp._rates_from_gufo("g")
        # The last decode sample: a stretched window collapses the instantaneous rate to 2.5.
        reader["m"] = met(gen=161.0, gen_s=13.4, proc=1)
        reader["s"] = [slot(processing=True, prompt=1000, decoded=61)]
        sp._rates_from_gufo("g")
        # Idle: the counters are quiet and the latch window (2 s) has passed.
        reader["m"] = met(gen=161.0, gen_s=13.4)
        reader["s"] = [slot(processing=False)]
        out = sp._rates_from_gufo("g")
        # The latch is the request's whole window - 61 tokens over 3.4 predict-seconds -
        # not the last poll's collapsed 2.5.
        assert out["last_gen_tps"] == pytest.approx(round(61 / 3.4, 2))   # the view rounds to 2 dp
        assert out["last_gen_tokens"] == 61
