"""What the router's traffic would have cost on hosted APIs, next to what it cost here.

The Router tab already knows every request's prompt, reused (cached) and output tokens and the
wall energy it took. This prices the same token counts at published API list prices, so the page
can say "these requests would have cost $X on <model>" beside "they used Y kWh here".

Prices are a hand-maintained table, checked against each provider's own pricing page on
PRICES_CHECKED. They go stale; the page shows that date so nobody mistakes it for a live quote.

How the tokens are priced, and why:
- "fresh" input (prompt minus reused) at the model's input price. A provider that bills writing
  the prompt cache (Anthropic: 1.25x for the 5-minute cache) pays that on fresh input, because a
  chat's fresh tokens are exactly what the next turn reads back.
- reused input at the provider's cache-hit price. The local engines' prefix reuse and a hosted
  prompt cache do the same job, so this is the like-for-like rate. Hosted caches expire after
  minutes; ours do not, so on a real bill some of these would be full-price misses. That makes
  every figure here an UNDERestimate, which is the safe direction for a "this saved money" claim.
- output (thinking included) at the output price: every provider bills reasoning as output, and
  the engines count it in completion_tokens.
- long-context tiers per request, where the provider has one (prices jump for the whole request
  above a prompt size). Only the per-request rows know a request's size; tokens that have been
  folded into rollups are priced at the short-context rate - again an underestimate.
- DeepSeek's peak/off-peak split by the request's UTC hour. Day-grain rollups have no hour and
  are priced off-peak.
- Token counts are the local models' tokenizer. Hosted tokenizers differ (Anthropic's current one
  produces ~30% more tokens for the same text), which is not corrected for.
"""

from __future__ import annotations

import time
from datetime import date, datetime, timedelta

from . import db

PRICES_CHECKED = "2026-12-23"

# Prompt-size boundaries any listed model prices on. Usage is grouped by the highest one a
# request's prompt exceeds, so one pass over the data serves every model's tiers.
_THRESHOLDS = (100_000, 200_000, 272_000)

# DeepSeek's peak window: 01:00-04:00 and 06:00-10:00 UTC, Monday to Friday.
_DEEPSEEK_PEAK = {"weekdays": (1, 2, 3, 4, 5), "hours_utc": (1, 2, 3, 6, 7, 8, 9), "mult": 2.0}

# Per million tokens, USD. "periods": (first day it applies or None, prices) - the latest one whose
# date has come is used. "long": (prompt tokens above which, prices) for the whole request.
MODELS: tuple[dict, ...] = (
    {"key": "claude-opus-5-6", "name": "Claude Opus 5.6", "provider": "Anthropic", "class": "frontier",
     "url": "https://platform.claude.com/docs/en/about-claude/pricing", "cache_write": 1.25,
     "periods": ((None, {"in": 4.00, "cached": 0.20, "out": 20.00}),)},
    {"key": "claude-sonnet-5-6", "name": "Claude Sonnet 5.6", "provider": "Anthropic", "class": "mid",
     "url": "https://platform.claude.com/docs/en/about-claude/pricing", "cache_write": 1.25,
     "periods": ((None, {"in": 2.00, "cached": 0.10, "out": 10.00}),)},
    {"key": "claude-haiku-5-5", "name": "Claude Haiku 5.5", "provider": "Anthropic", "class": "small",
     "url": "https://platform.claude.com/docs/en/about-claude/pricing", "cache_write": 1.25,
     "periods": ((None, {"in": 0.10, "cached": 0.01, "out": 0.50}),),
     "long": (100_000, {"in": 0.50, "cached": 0.05, "out": 2.50})},
    {"key": "gpt-6.3-astra", "name": "GPT-6.3 Astra", "provider": "OpenAI", "class": "frontier",
     "url": "https://developers.openai.com/api/docs/pricing",
     "periods": ((None, {"in": 8.00, "cached": 0.40, "out": 40.00}),),
     "long": (272_000, {"in": 16.00, "cached": 0.80, "out": 60.00})},
    {"key": "gpt-6.2-sol", "name": "GPT-6.2 Sol", "provider": "OpenAI", "class": "mid",
     "url": "https://developers.openai.com/api/docs/pricing",
     "periods": ((None, {"in": 2.00, "cached": 0.10, "out": 10.00}),),
     "long": (272_000, {"in": 4.00, "cached": 0.20, "out": 15.00})},
    {"key": "gpt-6-luna", "name": "GPT-6 Luna", "provider": "OpenAI", "class": "small",
     "url": "https://developers.openai.com/api/docs/pricing",
     "periods": ((None, {"in": 0.10, "cached": 0.01, "out": 0.50}),),
     "long": (272_000, {"in": 0.20, "cached": 0.02, "out": 0.75})},
    {"key": "gemini-3.1-pro", "name": "Gemini 3.1 Pro", "provider": "Google", "class": "frontier",
     "url": "https://aistudio.google.com/docs/pricing",
     "periods": ((None, {"in": 2.00, "cached": 0.20, "out": 12.00}),),
     "long": (200_000, {"in": 4.00, "cached": 0.40, "out": 18.00})},
    {"key": "gemini-3.8-flash", "name": "Gemini 3.8 Flash", "provider": "Google", "class": "mid",
     "url": "https://aistudio.google.com/docs/pricing",
     "periods": ((None, {"in": 0.75, "cached": 0.075, "out": 3.75}),
                 ("2027-01-01", {"in": 1.50, "cached": 0.15, "out": 7.50}))},
    {"key": "deepseek-flash", "name": "DeepSeek V4.1 Flash (API)", "provider": "DeepSeek", "class": "same",
     "url": "https://api-docs.deepseek.com/quick_start/pricing", "peak": _DEEPSEEK_PEAK,
     "periods": ((None, {"in": 0.15, "cached": 0.003, "out": 0.60}),)},
)

CLASS_LABELS = {"frontier": "frontier", "mid": "mid-tier", "small": "small",
                "same": "runs here too"}

DEFAULT_HEADLINE = "claude-sonnet-5-6"
DEFAULT_KWH_PRICE = 0.17      # USD per kWh; the page asks for the real one


def _by_key(key: str) -> dict | None:
    return next((m for m in MODELS if m["key"] == key), None)


def prices_on(model: dict, day: date | None = None) -> dict:
    """The prices in force on `day` (today by default)."""
    day = day or date.today()
    cur = model["periods"][0][1]
    for start, prices in model["periods"]:
        if start is None or date.fromisoformat(start) <= day:
            cur = prices
    return cur


def _size_class(prompt_tokens: int) -> int:
    return sum(1 for t in _THRESHOLDS if prompt_tokens > t)


def usage_groups(since: float) -> list[dict]:
    """Token totals from `since`, grouped by prompt-size class and DeepSeek peak.

    size -1 means unknown (rollups), priced at short-context rates.
    """
    peak_days = ",".join(f"'{d}'" for d in _DEEPSEEK_PEAK["weekdays"])
    peak_hours = ",".join(str(h) for h in _DEEPSEEK_PEAK["hours_utc"])

    def peak_sql(col: str) -> str:
        return (f"(strftime('%w', {col}, 'unixepoch') IN ({peak_days}) AND "
                f"CAST(strftime('%H', {col}, 'unixepoch') AS INTEGER) IN ({peak_hours}))")

    size_sql = " + ".join(f"(prompt_tokens > {t})" for t in _THRESHOLDS)
    groups: dict[tuple[int, int], dict] = {}

    def add(size: int, peak: int, requests, prompt, cached, out) -> None:
        g = groups.setdefault((size, peak), {"size": size, "peak": peak, "requests": 0,
                                             "fresh": 0, "cached": 0, "out": 0})
        prompt, cached = int(prompt or 0), int(cached or 0)
        g["requests"] += int(requests or 0)
        g["fresh"] += max(0, prompt - cached)
        g["cached"] += min(cached, prompt)
        g["out"] += int(out or 0)

    with db._conn() as c:
        for row in c.execute(
                f"SELECT {size_sql} AS size, {peak_sql('ts')} AS peak, COUNT(*), "
                "SUM(prompt_tokens), SUM(cached_tokens), SUM(completion_tokens) "
                "FROM router_request WHERE ts >= ? GROUP BY 1, 2", (since,)):
            add(int(row[0] or 0), int(row[1] or 0), *row[2:])
        for row in c.execute(
                f"SELECT CASE WHEN grain = 'hour' THEN {peak_sql('bucket')} ELSE 0 END AS peak, "
                "SUM(requests), SUM(prompt_tokens), SUM(cached_tokens), SUM(completion_tokens) "
                "FROM router_rollup WHERE bucket >= ? GROUP BY 1", (since,)):
            add(-1, int(row[0] or 0), *row[1:])
    return list(groups.values())


def price_model(model: dict, groups: list[dict], day: date | None = None) -> dict:
    base = prices_on(model, day)
    long = model.get("long")
    long_cls = _size_class(long[0]) + 1 if long else None   # first class above the threshold
    peak = model.get("peak")
    cw = model.get("cache_write", 1.0)
    fresh = cached = out = 0.0
    for g in groups:
        p = long[1] if (long and g["size"] >= long_cls) else base
        mult = peak["mult"] if (peak and g["peak"]) else 1.0
        fresh += g["fresh"] * p["in"] * cw * mult / 1e6
        cached += g["cached"] * p["cached"] * mult / 1e6
        out += g["out"] * p["out"] * mult / 1e6
    return {"key": model["key"], "name": model["name"], "provider": model["provider"],
            "class": model["class"], "class_label": CLASS_LABELS[model["class"]],
            "url": model["url"], "fresh": fresh, "cached": cached, "out": out,
            "cost": fresh + cached + out}


def kwh_price() -> float:
    try:
        v = float(db.get_setting("router.kwh_price", str(DEFAULT_KWH_PRICE)))
        return v if 0 <= v < 10 else DEFAULT_KWH_PRICE
    except ValueError:
        return DEFAULT_KWH_PRICE


def headline_key() -> str:
    k = db.get_setting("router.compare_headline", DEFAULT_HEADLINE)
    return k if _by_key(k) else DEFAULT_HEADLINE


def compare(since: float, totals: dict, day: date | None = None) -> dict:
    """Everything the comparison panel shows for the window starting at `since`."""
    groups = usage_groups(since)
    rows = sorted((price_model(m, groups, day) for m in MODELS), key=lambda r: -r["cost"])
    top = max((r["cost"] for r in rows), default=0.0) or 1.0
    for r in rows:
        r["bar"] = round(100.0 * r["cost"] / top, 1)
    rate = kwh_price()
    # The local cost is the WHOLE box's electricity over the window, idle hours included - the
    # meter on the wall, not just what was drawn while requests ran. The per-request share
    # (totals' energy_wh) is kept as a secondary figure: on its own it made a 90-day window look
    # like a dollar of electricity when the box had drawn well over 100 kWh.
    now = time.time()
    first = _first_ts()
    span_from = max(since or 0.0, first or now)
    kwh, coverage = _box_kwh(span_from, now) if first else (0.0, 0.0)
    req_kwh = (totals.get("energy_wh") or 0.0) / 1000.0
    local = kwh * rate
    head = next(r for r in rows if r["key"] == headline_key())
    local_bar = round(100.0 * local / top, 1) if local > 0 else 0.0
    requests = sum(g["requests"] for g in groups)
    unsized = sum(g["fresh"] + g["cached"] for g in groups if g["size"] < 0)
    return {
        "rows": rows, "headline": head, "headline_key": head["key"],
        "local_cost": local, "local_bar": local_bar, "kwh": kwh, "kwh_price": rate,
        "box_coverage": coverage, "req_kwh": req_kwh, "req_cost": req_kwh * rate,
        "span_days": max(0.0, (now - span_from) / 86400.0),
        "energy_n": totals.get("energy_n") or 0, "requests": requests,
        "fresh": sum(g["fresh"] for g in groups), "cached": sum(g["cached"] for g in groups),
        "out": sum(g["out"] for g in groups), "unsized_input": unsized,
        "checked": PRICES_CHECKED, "models": MODELS,
        "multiple": (head["cost"] / local) if local > 0 else None,
        "breakeven": breakeven(head["key"], rate, day=day),
    }


# ---------------------------------------------------------------------- break-even
#
# "Is the rig paying for itself?" needs the WHOLE box's electricity, idle included: the box runs
# around the clock for this, so the hours nobody is chatting are part of what it costs. The
# per-request energy in the table above is only the share drawn while requests ran. The whole-box
# meter (energy.energy_hour) can start later than the router's history, or miss hours across
# restarts; those hours are filled at the measured average draw rather than counted as free.

PACE_DAYS = 30.0


def rig_cost() -> float:
    try:
        v = float(db.get_setting("router.rig_cost", "0") or 0)
        return v if 0 <= v < 1e7 else 0.0
    except ValueError:
        return 0.0


def _first_ts() -> float | None:
    with db._conn() as c:
        a = c.execute("SELECT MIN(ts) FROM router_request").fetchone()[0]
        b = c.execute("SELECT MIN(bucket) FROM router_rollup").fetchone()[0]
    vals = [v for v in (a, b) if v]
    return min(vals) if vals else None


def _box_kwh(since: float, now: float) -> tuple[float, float]:
    """(kWh the whole box drew from `since` to now, share of that span the meter saw).

    Unmetered time is filled at the metered average; with no metering at all it is 0 kWh, and
    the coverage of 0 tells the page to say so.
    """
    from . import energy
    wh, metered = energy.box_energy(since)
    span = max(1.0, now - since)
    if metered <= 0:
        return 0.0, 0.0
    return (wh / metered) * span / 1000.0, min(1.0, metered / span)


def breakeven(model_key: str, rate: float, now: float | None = None,
              day: date | None = None) -> dict:
    now = now or time.time()
    model = _by_key(model_key) or _by_key(DEFAULT_HEADLINE)
    cost = rig_cost()
    first = _first_ts()
    out = {"rig_cost": cost, "model": model["name"], "since": first, "ready": False}
    if not first:
        return out
    days = max(1.0, (now - first) / 86400.0)
    api_all = price_model(model, usage_groups(first), day)["cost"]
    kwh_all, cov_all = _box_kwh(first, now)
    pace_from = max(first, now - PACE_DAYS * 86400.0)
    pace_days = max(1.0, (now - pace_from) / 86400.0)
    api_pace = price_model(model, usage_groups(pace_from), day)["cost"]
    kwh_pace, _cov = _box_kwh(pace_from, now)
    net_all = api_all - kwh_all * rate
    per_day = (api_pace - kwh_pace * rate) / pace_days
    out.update({
        "ready": True, "days": days, "pace_days": pace_days,
        "api_all": api_all, "kwh_all": kwh_all, "elec_all": kwh_all * rate, "coverage": cov_all,
        "net_all": net_all, "per_day": per_day, "per_month": per_day * 30.44,
        "elec_month": kwh_pace * rate / pace_days * 30.44,
        "api_month": api_pace / pace_days * 30.44,
    })
    if cost > 0:
        remaining = cost - net_all
        out["progress"] = max(0.0, min(100.0, 100.0 * net_all / cost))
        out["remaining"] = remaining
        if remaining <= 0:
            out["paid_off"] = True
            out["beyond"] = -remaining
        elif per_day > 0:
            left = remaining / per_day
            out["days_left"] = left
            out["date"] = (datetime.fromtimestamp(now) + timedelta(days=left)).strftime("%B %Y")
    return out
