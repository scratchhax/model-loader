"""The Reports tab (v2): the statistics that moved off the Router tab, plus the new
per-engine/per-model breakdown.

Characterization-style: pins what /reports renders and what app.reports computes over sqlite,
so the move from router_tab leaves no behaviour behind untested. The pure arithmetic (windows,
chart geometry) needs no database at all; the query tests record through router_api._record
into the web fixture's fresh tmp database.
"""
from __future__ import annotations

import time

import pytest

from app import db, reports
from app import router_api as ra
from app.config import settings
from tests.test_routes_smoke import web  # noqa: F401 - the fixture: real app, empty box


# ------------------------------------------------------------------ windows

def test_since_for_names_a_timestamp_per_range_key():
    now = time.time()
    assert reports.since_for("24h") == pytest.approx(now - 86400.0, abs=2.0)
    assert reports.since_for("7d") == pytest.approx(now - 7 * 86400.0, abs=2.0)
    assert reports.since_for("all") == 0.0          # unbounded on purpose
    # An unknown key falls back to the default window rather than raising or scanning everything.
    assert reports.since_for("bogus") == pytest.approx(now - 86400.0, abs=2.0)


def test_range_label_is_human_and_has_a_default():
    assert reports.range_label("24h") == "last 24 hours"
    assert reports.range_label("all") == "everything kept"
    assert reports.range_label("bogus") == "last 24 hours"


# ------------------------------------------------------------------ chart geometry

def test_charts_on_an_empty_window_say_so(web):
    out = reports.charts({"points": [], "grain": "hour"})
    assert out["empty"] and out["token_max"] == 0 and out["request_max"] == 0
    assert out["tokens"] == [] and out["requests"] == [] and out["ticks"] == []


def _point(read=0, output=0, reused=0, requests=0, failures=0, t=None):
    return {"t": t if t is not None else time.time(), "read": read, "output": output,
            "reused": reused, "requests": requests, "failures": failures}


def test_charts_stack_in_fixed_order_and_never_leave_the_plot(web):
    ser = {"grain": "hour", "points": [
        _point(read=100, output=50, reused=200, requests=3, failures=1),
        _point(read=0, output=0, reused=0, requests=0, failures=0),
    ]}
    out = reports.charts(ser)
    assert not out["empty"]
    assert len(out["tokens"]) == 2 and len(out["requests"]) == 2
    # The first bar's stack: reused at the bottom (it is free), then read, then output.
    keys = [s["key"] for s in out["tokens"][0]["segs"]]
    assert keys == ["reused", "read", "output"]
    # No segment above the plot top or below the baseline, whatever the values.
    for b in out["tokens"]:
        for s in b["segs"]:
            assert s["y"] >= 0 and s["h"] > 0
    # A bar with nothing in it draws no segments and no request bars.
    assert out["tokens"][1]["segs"] == []
    assert out["requests"][1]["ok_h"] == 0 and out["requests"][1]["bad_h"] == 0
    # Failures draw on top of the ok bar, in the same column.
    assert out["requests"][0]["failures"] == 1 and out["requests"][0]["ok_h"] > 0


def test_charts_keep_a_handful_of_ticks_however_many_buckets(web):
    n = 500
    ser = {"grain": "hour", "points": [_point(read=i, requests=i) for i in range(n)]}
    out = reports.charts(ser)
    assert 1 < len(out["ticks"]) <= 7          # never one label per bar
    assert out["token_max"] == max(range(n))   # the largest bucket sets the scale


def test_charts_on_a_single_bucket_still_draw_it(web):
    out = reports.charts({"grain": "hour", "points": [_point(read=10, output=5, requests=1)]})
    assert len(out["tokens"]) == 1 and len(out["ticks"]) == 1
    assert out["tokens"][0]["segs"]          # a one-bucket window is not drawn empty


# ------------------------------------------------------------------ per engine and model

def test_by_engine_model_merges_the_raw_and_rollup_tiers(web):
    now = time.time()
    # A recent raw request...
    ra._record(ts=now - 60, conv="c1", engine="strata", model="glm-6", status=200,
               prompt_tokens=100, cached_tokens=40, completion_tokens=50)
    # ...and an older hour already folded into the rollup, same engine and model.
    with db._LOCK, db._conn() as c:
        c.execute("INSERT INTO router_rollup (grain, bucket, engine, model, requests, failures,"
                  " prompt_tokens, completion_tokens, cached_tokens, ttft_ms_sum, ttft_n,"
                  " total_ms_sum, energy_wh_sum, energy_n)"
                  " VALUES ('hour', ?, 'strata', 'glm-6', 3, 1, 300, 90, 20, 0, 0, 0, 12.0, 3)",
                  (now - 5 * 86400,))
        # A busier older pair, to pin the sort order: busiest first.
        c.execute("INSERT INTO router_rollup (grain, bucket, engine, model, requests, failures,"
                  " prompt_tokens, completion_tokens, cached_tokens, ttft_ms_sum, ttft_n,"
                  " total_ms_sum, energy_wh_sum, energy_n)"
                  " VALUES ('hour', ?, 'llama', 'qwen-4', 10, 0, 1000, 400, 0, 0, 0, 0, 0, 0)",
                  (now - 5 * 86400,))
    rows = reports.by_engine_model(0.0)
    assert [(r["engine"], r["model"]) for r in rows] == [("llama", "qwen-4"), ("strata", "glm-6")]
    glm = rows[1]
    assert (glm["requests"], glm["failures"]) == (4, 1)
    assert (glm["prompt_tokens"], glm["cached_tokens"], glm["completion_tokens"]) == (400, 60, 140)
    assert glm["energy_wh"] == pytest.approx(12.0) and glm["energy_n"] == 3
    assert glm["wh_per_1k_out"] == pytest.approx(12.0 * 1000 / 140)
    # Nothing measured anywhere: the rate is None, not a wrong zero.
    assert rows[0]["wh_per_1k_out"] is None


def test_by_engine_model_respects_the_window(web):
    now = time.time()
    ra._record(ts=now - 60, conv="c1", engine="strata", model="glm-6", status=200)
    ra._record(ts=now - 10 * 86400, conv="c2", engine="strata", model="glm-6", status=200)
    assert len(reports.by_engine_model(now - 86400.0)) == 1     # only the recent one


# ------------------------------------------------------------------ conversations and turns

def test_conversations_group_turns_and_name_the_latest_model(web):
    now = time.time()
    ra._record(ts=now - 100, conv="run-a", engine="strata", model="glm-6", status=200,
               prompt_tokens=100, completion_tokens=10)
    ra._record(ts=now - 50, conv="run-a", engine="llama", model="qwen-4", status=500,
               error="not holding the cards", prompt_tokens=50, completion_tokens=0)
    ra._record(ts=now - 200, conv="run-b", engine="strata", model="glm-6", status=200)
    convs = reports.conversations(0.0)
    assert [c["conv"] for c in convs] == ["run-a", "run-b"]     # newest first
    a = convs[0]
    assert a["turns"] == 2 and a["failures"] == 1
    # engine and model come from the conversation's LATEST row, never an independent MAX().
    assert (a["engine"], a["model"]) == ("llama", "qwen-4")
    assert a["models_used"] == 2 and a["client"] == ""


def test_turns_are_oldest_first_and_an_unknown_conversation_is_empty(web):
    now = time.time()
    ra._record(ts=now - 200, conv="run-a", engine="strata", model="glm-6", status=200)
    ra._record(ts=now - 100, conv="run-a", engine="strata", model="glm-6", status=200)
    turns = reports.turns("run-a")
    assert [t["ts"] for t in turns] == sorted(t["ts"] for t in turns) and len(turns) == 2
    assert reports.turns("nope") == []


# ------------------------------------------------------------------ the page and its URLs

def test_reports_page_renders_every_section_and_honours_the_range(web):
    page = web.get("/reports").text
    assert ">Reports</h1>" in page
    assert "Per engine and model" in page and "Conversations" in page and "Recent requests" in page
    assert "last 7 days" in page                      # the default window
    assert "/reports?range=90d" in page               # every range key is a link
    assert "last 90 days" in web.get("/reports?range=90d").text
    assert "last 7 days" in web.get("/reports?range=bogus").text   # unknown falls back


def test_router_bookmarks_redirect_to_reports(web):
    # v1 kept the range picker on the Router tab's own URL, and conversation pages hung off
    # /router/conversation/. Both keep working; the stats now live on Reports.
    r = web.get("/router?range=7d", allow_redirects=False)
    assert r.status_code == 308 and r.headers["location"] == "/reports?range=7d"
    r = web.get("/router/conversation/abc", allow_redirects=False)
    assert r.status_code == 308 and r.headers["location"] == "/reports/conversation/abc"


def test_reports_is_read_only_exempt_like_the_router(web, monkeypatch):
    # /reports/ writes only this instance's comparison settings, so a read-only instance may
    # still post them - while everything else on the page stays a GET.
    monkeypatch.setattr(settings, "router_readonly", True)
    assert web.post("/reports/compare", data={"headline": ""}).status_code == 200
    assert web.post("/downloads/clear").status_code == 403
