"""The Router tab's "what this would have cost" panel (app.api_compare).

Pins the pricing rules: fresh vs reused input, Anthropic's cache-write premium, per-request
long-context tiers, DeepSeek's peak window, dated price changes, rollups priced short, and the
panel's settings round-trip.
"""
from __future__ import annotations

import time
from datetime import date, datetime, timezone

import pytest

from app import api_compare as ac
from app import db
from app import router_api as ra
from tests.test_routes_smoke import web  # noqa: F401 - the fixture: real app, empty box

# Wednesday 2027-03-03 12:00 UTC: weekday, outside DeepSeek's peak hours
OFF = datetime(2027, 3, 3, 12, tzinfo=timezone.utc).timestamp()
# Wednesday 2027-03-03 07:00 UTC: inside the 06-10 peak window
PEAK = datetime(2027, 3, 3, 7, tzinfo=timezone.utc).timestamp()
# Saturday 07:00 UTC: peak hour, but a weekend
SAT = datetime(2027, 3, 6, 7, tzinfo=timezone.utc).timestamp()


@pytest.fixture
def rdb(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "_DB_PATH", tmp_path / "router.db")
    db.init()
    ra._init_db()
    ra._init_rollup()
    return tmp_path


def rec(ts, prompt, cached, out):
    with db._conn() as c:
        c.execute("INSERT INTO router_request(ts, conv, engine, model, status, prompt_tokens, "
                  "cached_tokens, completion_tokens) VALUES(?, 'c', 'strata', 'm', 200, ?, ?, ?)",
                  (ts, prompt, cached, out))


def model(key):
    return next(m for m in ac.MODELS if m["key"] == key)


def cost(key, since=0.0, day=date(2026, 12, 23)):
    return ac.price_model(model(key), ac.usage_groups(since), day)


def test_fresh_cached_output_and_cache_write(rdb):
    # 100K prompt of which 90K reused, 100K output, short context, off-peak
    rec(OFF, 50_000, 45_000, 50_000)
    rec(OFF, 50_000, 45_000, 50_000)   # two 50K requests: under every long-context threshold
    sonnet = cost("claude-sonnet-5-6")
    assert sonnet["fresh"] == pytest.approx(10_000 * 2.00 * 1.25 / 1e6)
    assert sonnet["cached"] == pytest.approx(90_000 * 0.10 / 1e6)
    assert sonnet["out"] == pytest.approx(100_000 * 10.00 / 1e6)
    # no cache-write premium outside Anthropic
    sol = cost("gpt-6.2-sol")
    assert sol["fresh"] == pytest.approx(10_000 * 2.00 / 1e6)


def test_long_context_tier_is_per_request(rdb):
    rec(OFF, 150_000, 140_000, 1_000)   # over Haiku's 100K, under Gemini Pro's 200K
    haiku = cost("claude-haiku-5-5")
    assert haiku["fresh"] == pytest.approx(10_000 * 0.50 * 1.25 / 1e6)
    assert haiku["cached"] == pytest.approx(140_000 * 0.05 / 1e6)
    assert haiku["out"] == pytest.approx(1_000 * 2.50 / 1e6)
    pro = cost("gemini-3.1-pro")
    assert pro["out"] == pytest.approx(1_000 * 12.00 / 1e6)       # still short-context
    rec(OFF, 300_000, 290_000, 1_000)   # over OpenAI's 272K
    astra = cost("gpt-6.3-astra")
    assert astra["out"] == pytest.approx(1_000 * 40.00 / 1e6 + 1_000 * 60.00 / 1e6)


def test_deepseek_peak_doubles_only_weekday_peak_hours(rdb):
    rec(OFF, 1_000, 0, 1_000)
    rec(PEAK, 1_000, 0, 1_000)
    rec(SAT, 1_000, 0, 1_000)
    ds = cost("deepseek-flash")
    assert ds["out"] == pytest.approx((1_000 * 0.60 * 3 + 1_000 * 0.60) / 1e6)   # one of three doubled


def test_dated_price_change(rdb):
    rec(OFF, 1_000, 0, 1_000_000)
    assert cost("gemini-3.8-flash", day=date(2026, 12, 31))["out"] == pytest.approx(3.75)
    assert cost("gemini-3.8-flash", day=date(2027, 1, 1))["out"] == pytest.approx(7.50)


def test_rollups_are_priced_short_and_reported(rdb):
    with db._conn() as c:
        c.execute("INSERT INTO router_rollup(grain, bucket, engine, model, requests, prompt_tokens, "
                  "cached_tokens, completion_tokens) VALUES('day', ?, 'strata', 'm', 3, 600000, 500000, 0)",
                  (OFF,))
    haiku = cost("claude-haiku-5-5")
    assert haiku["fresh"] == pytest.approx(100_000 * 0.10 * 1.25 / 1e6)   # short rate, size unknown
    out = ac.compare(0.0, {"energy_wh": 0, "energy_n": 0}, date(2026, 12, 23))
    assert out["requests"] == 3 and out["unsized_input"] == 600_000


def box(monkeypatch, wh, metered):
    """Stub the whole-box meter: (Wh, metered seconds) for any window."""
    from app import energy
    monkeypatch.setattr(energy, "box_energy", lambda since: (wh, metered))


def test_compare_local_cost_is_whole_box_energy(rdb, monkeypatch):
    now = time.time()
    rec(now - 10 * 86400, 100_000, 90_000, 10_000)        # data starts 10 days ago
    settings = {"router.kwh_price": "0.30", "router.compare_headline": "gpt-6.3-astra"}
    monkeypatch.setattr(db, "get_setting", lambda k, d="": settings.get(k, d))
    # meter saw half the 10 days, drawing 1 kW: 5 days * 24 kWh = 120 kWh seen, 240 kWh filled
    box(monkeypatch, 120_000.0, 5 * 86400.0)
    out = ac.compare(now - 30 * 86400, {"energy_wh": 2000.0, "energy_n": 1}, date(2026, 12, 23))
    assert out["headline"]["key"] == "gpt-6.3-astra"
    assert out["kwh"] == pytest.approx(240.0, rel=1e-3)          # span is the data's 10 days, not 30
    assert out["box_coverage"] == pytest.approx(0.5, rel=1e-3)
    assert out["local_cost"] == pytest.approx(72.0, rel=1e-3)
    assert out["req_kwh"] == pytest.approx(2.0) and out["req_cost"] == pytest.approx(0.60)
    costs = [r["cost"] for r in out["rows"]]
    assert costs == sorted(costs, reverse=True) and out["rows"][0]["bar"] == 100.0


def test_no_meter_readings_means_no_local_cost(rdb, monkeypatch):
    rec(time.time() - 86400, 1_000, 0, 1_000)
    box(monkeypatch, 0.0, 0.0)
    out = ac.compare(0.0, {"energy_wh": 0, "energy_n": 0}, date(2026, 12, 23))
    assert out["kwh"] == 0.0 and out["local_cost"] == 0.0 and out["multiple"] is None


def test_breakeven_progress_and_projection(rdb, monkeypatch):
    now = time.time()
    # 60 days of history; every day 1M output tokens (= $10/day on Sonnet 5.6)
    for d in range(60):
        rec(now - (d + 0.5) * 86400, 1_000, 1_000, 1_000_000)
    settings = {"router.kwh_price": "0.10", "router.rig_cost": "1000"}
    monkeypatch.setattr(db, "get_setting", lambda k, d="": settings.get(k, d))
    box(monkeypatch, 10_000.0, 86400.0)             # 10 kWh/day average = $1/day
    b = ac.breakeven("claude-sonnet-5-6", 0.10, now=now, day=date(2026, 12, 23))
    assert b["ready"] and b["rig_cost"] == 1000.0
    assert b["api_all"] == pytest.approx(600.0, rel=1e-3)
    assert b["elec_all"] == pytest.approx(60.0, rel=1e-2)
    assert b["net_all"] == pytest.approx(540.0, rel=1e-2)
    assert b["progress"] == pytest.approx(54.0, rel=1e-2)
    assert b["per_day"] == pytest.approx(9.0, rel=1e-2)   # last 30 days: $300 API - $30 power
    assert b["days_left"] == pytest.approx(460.0 / 9.0, rel=2e-2)
    assert b["date"] and not b.get("paid_off")


def test_breakeven_paid_off_and_never(rdb, monkeypatch):
    now = time.time()
    rec(now - 5 * 86400, 1_000, 1_000, 10_000_000)       # $100 on Sonnet
    settings = {"router.rig_cost": "50"}
    monkeypatch.setattr(db, "get_setting", lambda k, d="": settings.get(k, d))
    box(monkeypatch, 0.0, 0.0)
    b = ac.breakeven("claude-sonnet-5-6", 0.10, now=now, day=date(2026, 12, 23))
    assert b["paid_off"] and b["beyond"] == pytest.approx(50.0, rel=1e-3)
    settings["router.rig_cost"] = "5000"
    box(monkeypatch, 1_000_000.0, 86400.0)               # 1,000 kWh/day: power beats savings
    b = ac.breakeven("claude-sonnet-5-6", 0.10, now=now, day=date(2026, 12, 23))
    assert b["per_day"] < 0 and "date" not in b and not b.get("paid_off")


def test_breakeven_without_history_or_cost(rdb, monkeypatch):
    monkeypatch.setattr(db, "get_setting", lambda k, d="": d)
    assert ac.breakeven("claude-sonnet-5-6", 0.1)["ready"] is False
    rec(time.time() - 86400, 1_000, 0, 1_000)
    box(monkeypatch, 0.0, 0.0)
    b = ac.breakeven("claude-sonnet-5-6", 0.1)
    assert b["ready"] and "progress" not in b


def test_bad_settings_fall_back(rdb, monkeypatch):
    settings = {"router.kwh_price": "lots", "router.compare_headline": "no-such-model",
                "router.rig_cost": "a lot"}
    monkeypatch.setattr(db, "get_setting", lambda k, d="": settings.get(k, d))
    assert ac.kwh_price() == ac.DEFAULT_KWH_PRICE
    assert ac.headline_key() == ac.DEFAULT_HEADLINE
    assert ac.rig_cost() == 0.0


def test_every_model_has_prices_and_a_class():
    for m in ac.MODELS:
        p = ac.prices_on(m)
        assert set(p) == {"in", "cached", "out"} and m["class"] in ac.CLASS_LABELS
        assert m["url"].startswith("https://")


def test_reports_page_shows_panel_and_post_saves(web):  # noqa: F811
    # v2 moved the cost comparison from the Router tab to Reports; the panel and its
    # settings-post behaviour are unchanged, only the URLs moved.
    page = web.get("/reports").text
    assert "What this would have cost" in page and "No requests in the last 7 days" in page
    r = web.post("/reports/compare", data={"range": "30d", "headline": "claude-opus-5-6",
                                           "kwh_price": "$0.31", "rig_cost": "$9,999,999"})
    assert r.status_code == 200 and 'id="api-compare"' in r.text
    assert db.get_setting("router.compare_headline") == "claude-opus-5-6"
    assert db.get_setting("router.kwh_price") == "0.31"
    assert db.get_setting("router.rig_cost") == "9999999.00"
    assert ac.rig_cost() == 9_999_999.0
    assert "No requests in the last 30 days" in r.text
    # nonsense is ignored, not stored
    web.post("/reports/compare", data={"headline": "nope", "kwh_price": "-4"})
    assert db.get_setting("router.compare_headline") == "claude-opus-5-6"
    assert db.get_setting("router.kwh_price") == "0.31"
