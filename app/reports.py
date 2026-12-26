"""The Reports page's arithmetic: windows, history queries, chart geometry, model breakdowns.

Pure logic over sqlite — no routes, no templates — so every edge case here is unit-testable.
Moved out of router_tab.py in v2: the Router tab keeps the CONTROLS (per-engine defaults,
backend pinning, auto-switch, the recording kill switch); every STATISTIC lives on /reports.

The queries follow the same two-tier rule router_api.totals() uses: raw rows cover the recent
window, router_rollup covers everything older, and a window reaching past the raw retention
reads both or it quietly means "as far back as the detail happens to go".
"""

from __future__ import annotations

import time

from . import db

# Windows the page offers. "all" is deliberately last and unbounded: with retention in place it
# is a real question again rather than an unbounded scan of everything ever recorded.
RANGES = (("24h", "last 24 hours", 86400.0), ("7d", "last 7 days", 7 * 86400.0),
          ("30d", "last 30 days", 30 * 86400.0), ("90d", "last 90 days", 90 * 86400.0),
          ("1y", "last year", 365 * 86400.0), ("all", "everything kept", 0.0))


def since_for(rng: str) -> float:
    """The `since` timestamp a range key names, or the default 24 h for an unknown one."""
    for key, _label, secs in RANGES:
        if key == rng:
            return (time.time() - secs) if secs else 0.0
    return time.time() - 86400.0


def range_label(rng: str) -> str:
    return next((label for key, label, _s in RANGES if key == rng), "last 24 hours")


def rows(since: float = 0.0, limit: int = 100) -> list[dict]:
    with db._conn() as c:
        return [dict(r) for r in c.execute(
            "SELECT ts, conv, client, asked, engine, backend, model, shape, stream, status, "
            "error, prompt_tokens, completion_tokens, cached_tokens, ttft_ms, total_ms, energy_wh "
            "FROM router_request WHERE ts >= ? ORDER BY ts DESC LIMIT ?", (since, limit))]


def conversations(since: float = 0.0, limit: int = 50) -> list[dict]:
    """One row per conversation, newest first.

    A conversation is the unit a person thinks in - "that chat got slow", "that one burned a lot
    of context" - and it is the thing the OpenAI protocol refuses to give you. Grouping on the
    prefix hash is what makes these questions answerable at all.
    """
    with db._conn() as c:
        # engine and model come from the conversation's LATEST row, not from MAX() of each:
        # independent aggregates pick independently and can pair an engine with a model it
        # never served.
        return [dict(r) for r in c.execute(
            "SELECT conv, COUNT(*) AS turns, MAX(ts) AS last_ts, "
            "       SUM(prompt_tokens) AS prompt_tokens, SUM(completion_tokens) AS completion_tokens, "
            "       SUM(cached_tokens) AS cached_tokens, "
            "       AVG(NULLIF(ttft_ms,0)) AS avg_ttft, AVG(total_ms) AS avg_total, "
            "       SUM(status >= 400) AS failures, "
            "       SUM(CASE WHEN energy_wh >= 0 THEN energy_wh ELSE 0 END) AS energy_wh, "
            "       SUM(energy_wh IS NULL) AS energy_pending, SUM(energy_wh >= 0) AS energy_n, "
            "       COUNT(DISTINCT CASE WHEN model <> '' THEN model END) AS models_used, "
            "       (SELECT engine FROM router_request x WHERE x.conv = r.conv AND x.engine <> '' "
            "         ORDER BY x.ts DESC LIMIT 1) AS engine, "
            "       (SELECT model  FROM router_request x WHERE x.conv = r.conv AND x.model  <> '' "
            "         ORDER BY x.ts DESC LIMIT 1) AS model, "
            "       MAX(client) AS client "
            "FROM router_request r WHERE conv <> '' AND ts >= ? "
            "GROUP BY conv ORDER BY last_ts DESC LIMIT ?", (since, limit))]


def turns(conv: str) -> list[dict]:
    """Every recorded turn of one conversation, oldest first.

    Only possible inside the raw window - once a conversation has been folded into hourly totals
    its individual turns are gone, by design. The page says so rather than showing an empty
    table that looks like a bug.
    """
    with db._conn() as c:
        return [dict(r) for r in c.execute(
            "SELECT ts, asked, engine, backend, model, stream, status, error, prompt_tokens, "
            "cached_tokens, completion_tokens, ttft_ms, total_ms, energy_wh "
            "FROM router_request WHERE conv = ? ORDER BY ts", (conv,))]


# Chart geometry is computed here rather than in template expressions: it is arithmetic with
# edge cases (an all-zero window, a single bucket, a stack whose segments round to sub-pixel
# heights) and those are worth being able to read and test.
_CHART_W = 720.0
_CHART_H = 132.0
_CHART_PAD_B = 16.0        # room for the time axis
_BAR_GAP = 2.0             # the surface gap the mark spec asks for between adjacent bars
_SEG_GAP = 2.0             # and between stacked segments, so a stack reads as parts


def charts(ser: dict) -> dict:
    pts = ser.get("points") or []
    n = len(pts)
    out = {"grain": ser.get("grain", "hour"), "w": _CHART_W, "h": _CHART_H,
           "tokens": [], "requests": [], "token_max": 0, "request_max": 0,
           "ticks": [], "empty": n == 0}
    if not n:
        return out

    plot_h = _CHART_H - _CHART_PAD_B
    # The gaps between stacked segments take vertical space too, so the VALUES are scaled into
    # what is left. Scaling to the full height and then inserting gaps pushed the tallest stack
    # off the top of the plot - caught by checking that no segment had a negative y.
    stack_h = plot_h - 2 * _SEG_GAP          # at most three segments, so at most two gaps
    bar_w = max(1.0, (_CHART_W / n) - _BAR_GAP)

    token_max = max((p["read"] + p["output"] + p["reused"]) for p in pts) or 1
    req_max = max(p["requests"] for p in pts) or 1
    out["token_max"], out["request_max"] = token_max, req_max

    for i, p in enumerate(pts):
        x = (i * (_CHART_W / n)) + (_BAR_GAP / 2)
        # Stack order is fixed, so a series never changes colour between renders: reused at the
        # bottom (it is free), then the work that cost something.
        segs, y = [], plot_h
        for key, slot in (("reused", 3), ("read", 1), ("output", 2)):
            v = p[key]
            if v <= 0:
                continue
            h = (v / token_max) * stack_h
            if h < 0.6:        # keep a non-zero value visible rather than rounding it away
                h = 0.6
            y -= h
            segs.append({"key": key, "slot": slot, "x": round(x, 2), "y": round(y, 2),
                         "w": round(bar_w, 2), "h": round(max(0.6, h - _SEG_GAP), 2), "v": v})
            y -= _SEG_GAP
        out["tokens"].append({"x": round(x, 2), "w": round(bar_w, 2), "t": p["t"],
                              "segs": segs, "total": p["read"] + p["output"] + p["reused"],
                              "read": p["read"], "reused": p["reused"], "output": p["output"]})

        ok = p["requests"] - p["failures"]
        h_ok = (ok / req_max) * plot_h if ok > 0 else 0.0
        h_bad = (p["failures"] / req_max) * plot_h if p["failures"] else 0.0
        out["requests"].append({
            "x": round(x, 2), "w": round(bar_w, 2), "t": p["t"],
            "ok_y": round(plot_h - h_ok, 2), "ok_h": round(h_ok, 2),
            "bad_y": round(plot_h - h_ok - h_bad - (_SEG_GAP if h_ok and h_bad else 0), 2),
            "bad_h": round(h_bad, 2),
            "requests": p["requests"], "failures": p["failures"]})

    # A handful of ticks, never one per bar: a label under every bucket is unreadable at an
    # hour's resolution and tells you nothing a few anchors do not.
    step = max(1, -(-n // 6))     # ceil: n//6 gives a label under EVERY bar for small n
    out["ticks"] = [{"x": round((i * (_CHART_W / n)) + bar_w / 2, 2), "t": pts[i]["t"]}
                    for i in range(0, n, step)]
    return out


def by_engine_model(since: float = 0.0) -> list[dict]:
    """Per-engine, per-model totals across BOTH tiers, busiest first.

    The same two-tier rule as router_api.totals(): raw rows for the recent window, the rollup
    for everything older, merged on (engine, model). A negative energy_wh means "not measured"
    (the meter was down), so it sums like the rest of the code does - counted in energy_n only
    when it is >= 0 - and wh_per_1k_out is None rather than a wrong number when nothing was
    measured.
    """
    keys = ("requests", "failures", "prompt_tokens", "cached_tokens", "completion_tokens",
            "energy_wh", "energy_n")
    merged: dict[tuple[str, str], dict] = {}

    def _bump(engine: str, model: str, vals) -> None:
        row = merged.setdefault((engine or "", model or ""),
                                {"engine": engine or "", "model": model or "",
                                 "requests": 0, "failures": 0, "prompt_tokens": 0,
                                 "cached_tokens": 0, "completion_tokens": 0,
                                 "energy_wh": 0.0, "energy_n": 0})
        for k, v in zip(keys, vals):
            row[k] += v or 0

    with db._conn() as c:
        for r in c.execute(
                "SELECT engine, model, COUNT(*), SUM(status >= 400), SUM(prompt_tokens), "
                "       SUM(cached_tokens), SUM(completion_tokens), "
                "       SUM(CASE WHEN energy_wh >= 0 THEN energy_wh ELSE 0 END), SUM(energy_wh >= 0) "
                "FROM router_request WHERE ts >= ? GROUP BY engine, model", (since,)):
            _bump(r["engine"], r["model"], tuple(r[2:]))
        for r in c.execute(
                "SELECT engine, model, SUM(requests), SUM(failures), SUM(prompt_tokens), "
                "       SUM(cached_tokens), SUM(completion_tokens), "
                "       SUM(energy_wh_sum), SUM(energy_n) "
                "FROM router_rollup WHERE bucket >= ? GROUP BY engine, model", (since,)):
            _bump(r["engine"], r["model"], tuple(r[2:]))

    out = list(merged.values())
    for row in out:
        out_tokens = row["completion_tokens"]
        row["wh_per_1k_out"] = (row["energy_wh"] * 1000 / out_tokens) \
            if (row["energy_n"] and out_tokens) else None
    out.sort(key=lambda r: (-r["requests"], r["engine"], r["model"]))
    return out
