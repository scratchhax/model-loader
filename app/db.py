from __future__ import annotations

import sqlite3
import threading
import time
from pathlib import Path

from .config import settings

_LOCK = threading.Lock()
_DB_PATH: Path | None = None
GUFO_SINGLE_CONTAINER_MODE_KEY = "gufo_single_container_mode"


def _path() -> Path:
    global _DB_PATH
    if _DB_PATH is None:
        settings.data_dir.mkdir(parents=True, exist_ok=True)
        _DB_PATH = settings.data_dir / "model_loader.db"
    return _DB_PATH


def _conn() -> sqlite3.Connection:
    c = sqlite3.connect(_path())
    c.row_factory = sqlite3.Row
    c.execute("PRAGMA journal_mode=WAL")
    return c


def init() -> None:
    with _LOCK, _conn() as c:
        c.executescript(
            """
            CREATE TABLE IF NOT EXISTS kv (
                key   TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS download_history (
                id           INTEGER PRIMARY KEY AUTOINCREMENT,
                repo_id      TEXT NOT NULL,
                filename     TEXT NOT NULL,
                dest_path    TEXT NOT NULL,
                total_bytes  INTEGER NOT NULL,
                status       TEXT NOT NULL,
                error        TEXT,
                started_at   REAL NOT NULL,
                completed_at REAL
            );
            CREATE TABLE IF NOT EXISTS avatar_cache (
                owner       TEXT PRIMARY KEY,
                url         TEXT NOT NULL,
                fetched_at  REAL NOT NULL
            );
            -- hf_size is what makes this check mean something. A commit date moves every
            -- time a repo's metadata is touched, so date alone calls a model stale when
            -- nothing about the weights changed; a GGUF whose byte count differs has
            -- genuinely been rebuilt. hf_path is the file's path INSIDE the repo, which is
            -- not the local one (downloads land in a subdir of our own making) and is what
            -- a re-download has to ask for.
            CREATE TABLE IF NOT EXISTS update_check (
                filename          TEXT PRIMARY KEY,
                repo_id           TEXT NOT NULL,
                hf_last_modified  TEXT,
                hf_size           INTEGER,
                hf_path           TEXT,
                checked_at        REAL NOT NULL
            );
            -- One row per completed llama-server request, scraped from its logs.
            -- UNIQUE(backend, instance, task) is what makes ingestion idempotent: the scraper
            -- re-reads the whole log tail every pass rather than tracking a watermark, and
            -- relies on this constraint to drop what it has already seen.
            CREATE TABLE IF NOT EXISTS req_timing (
                id            INTEGER PRIMARY KEY AUTOINCREMENT,
                ts            REAL NOT NULL,
                backend       TEXT NOT NULL,
                instance      TEXT NOT NULL,
                task          INTEGER NOT NULL,
                model_path    TEXT NOT NULL DEFAULT '',
                alias         TEXT NOT NULL DEFAULT '',
                spec_type     TEXT NOT NULL DEFAULT '',
                prompt_tokens INTEGER NOT NULL DEFAULT 0,
                prompt_tps    REAL    NOT NULL DEFAULT 0,
                gen_tokens    INTEGER NOT NULL DEFAULT 0,
                gen_tps       REAL    NOT NULL DEFAULT 0,
                draft_acc     REAL,
                draft_len     REAL,
                UNIQUE(backend, instance, task)
            );
            CREATE INDEX IF NOT EXISTS req_timing_model
                ON req_timing(model_path, ts DESC);
            CREATE INDEX IF NOT EXISTS req_timing_alias
                ON req_timing(alias, ts DESC);
            -- The arguments one spawned llama-server instance was given. Stored whole, as
            -- JSON, rather than as columns for the flags that seemed interesting: what makes
            -- two runs different is discovered by diffing these, so a fixed column set would
            -- have to be extended every time it guessed wrong.
            CREATE TABLE IF NOT EXISTS server_config (
                backend    TEXT NOT NULL,
                instance   TEXT NOT NULL,
                alias      TEXT NOT NULL DEFAULT '',
                model_path TEXT NOT NULL DEFAULT '',
                argv_json  TEXT NOT NULL DEFAULT '{}',
                first_seen REAL NOT NULL DEFAULT 0,
                PRIMARY KEY (backend, instance)
            );

            -- What a model is good at, in your judgement. Deliberately manual: the public
            -- coding benchmarks are contaminated (their problems sit in nearly every model's
            -- training data, so scores compress into a band that barely discriminates), and
            -- creative writing has no execution oracle at all - an automated score there is
            -- an LLM judging an LLM. Reading four responses and rating them yourself is both
            -- cheaper and better evidence for how these models will do on YOUR prompts.
            --
            -- run_id records which benchmark run a rating was formed from. Legacy: the
            -- benchmark pages are gone in v2, so new ratings carry none, and the column
            -- stays so old badges keep their trace back to the output they came from.
            -- Nullable, and ON DELETE is not enforced: losing the run never silently
            -- erases the verdict.
            CREATE TABLE IF NOT EXISTS model_badge (
                id         INTEGER PRIMARY KEY AUTOINCREMENT,
                alias      TEXT NOT NULL,
                category   TEXT NOT NULL,
                rating     INTEGER NOT NULL,
                note       TEXT NOT NULL DEFAULT '',
                run_id     INTEGER,
                created_at REAL NOT NULL,
                -- One rating per category per model. Re-rating updates in place, so the
                -- badge always reflects your latest opinion instead of accumulating a
                -- history nothing reads.
                UNIQUE(alias, category)
            );
            CREATE INDEX IF NOT EXISTS model_badge_alias ON model_badge(alias);

            """
        )
    _add_missing_columns()


def _add_missing_columns() -> None:
    """Add columns that were introduced after a table shipped.

    CREATE TABLE IF NOT EXISTS does nothing to a table that already exists, so a new column
    has to be ALTERed in on any database created before it was added.
    """
    wanted = {
        "update_check": (
            ("hf_size", "INTEGER"),
            ("hf_path", "TEXT"),
        ),
    }
    with _LOCK, _conn() as c:
        for table, cols in wanted.items():
            try:
                have = {r["name"] for r in c.execute(f"PRAGMA table_info({table})").fetchall()}
            except sqlite3.Error:
                continue
            if not have:
                continue  # table not created yet; the CREATE above already has these
            for name, decl in cols:
                if name not in have:
                    try:
                        c.execute(f"ALTER TABLE {table} ADD COLUMN {name} {decl}")
                    except sqlite3.Error:
                        pass


def get_setting(key: str, default: str = "") -> str:
    with _LOCK, _conn() as c:
        row = c.execute("SELECT value FROM kv WHERE key = ?", (key,)).fetchone()
        return row["value"] if row else default


def set_setting(key: str, value: str) -> None:
    with _LOCK, _conn() as c:
        c.execute(
            "INSERT INTO kv(key, value) VALUES(?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (key, value),
        )


def gufo_single_container_mode() -> bool:
    try:
        return get_setting(GUFO_SINGLE_CONTAINER_MODE_KEY, "0") == "1"
    except sqlite3.Error:
        return False


def set_gufo_single_container_mode(enabled: bool) -> None:
    set_setting(GUFO_SINGLE_CONTAINER_MODE_KEY, "1" if enabled else "0")


def record_download(*, repo_id: str, filename: str, dest_path: str, total_bytes: int,
                    status: str, error: str | None, started_at: float, completed_at: float | None) -> None:
    with _LOCK, _conn() as c:
        c.execute(
            "INSERT INTO download_history(repo_id, filename, dest_path, total_bytes, status, error, started_at, completed_at) "
            "VALUES(?, ?, ?, ?, ?, ?, ?, ?)",
            (repo_id, filename, dest_path, total_bytes, status, error, started_at, completed_at),
        )


def owner_by_filename() -> dict[str, str]:
    """filename -> owner, from successful downloads."""
    with _LOCK, _conn() as c:
        rows = c.execute(
            "SELECT filename, repo_id FROM download_history WHERE status = 'done'"
        ).fetchall()
    return {r["filename"]: (r["repo_id"].split("/", 1)[0] if "/" in r["repo_id"] else r["repo_id"]) for r in rows}


def downloaded_files_by_repo() -> dict[str, list[str]]:
    """{repo_id: [filename, ...]} of successfully-downloaded files, one entry per repo."""
    with _LOCK, _conn() as c:
        rows = c.execute(
            "SELECT repo_id, filename FROM download_history WHERE status = 'done' ORDER BY id DESC"
        ).fetchall()
    out: dict[str, list[str]] = {}
    for r in rows:
        rid = r["repo_id"]
        if not rid:
            continue
        # Preserve insertion order for stable display; skip duplicate filenames per repo.
        lst = out.setdefault(rid, [])
        if r["filename"] not in lst:
            lst.append(r["filename"])
    return out


def get_avatar(owner: str) -> dict | None:
    with _LOCK, _conn() as c:
        r = c.execute("SELECT url, fetched_at FROM avatar_cache WHERE owner = ?", (owner,)).fetchone()
        return {"url": r["url"], "fetched_at": r["fetched_at"]} if r else None


def set_avatar(owner: str, url: str, fetched_at: float) -> None:
    with _LOCK, _conn() as c:
        c.execute(
            "INSERT INTO avatar_cache(owner, url, fetched_at) VALUES(?, ?, ?) "
            "ON CONFLICT(owner) DO UPDATE SET url = excluded.url, fetched_at = excluded.fetched_at",
            (owner, url, fetched_at),
        )


def all_update_checks() -> dict[str, dict]:
    with _LOCK, _conn() as c:
        rows = c.execute("SELECT filename, repo_id, hf_last_modified, hf_size, hf_path, "
                         "checked_at FROM update_check").fetchall()
    return {r["filename"]: dict(r) for r in rows}


def set_update_check(filename: str, repo_id: str, hf_last_modified: str | None, checked_at: float,
                     hf_size: int | None = None, hf_path: str | None = None) -> None:
    with _LOCK, _conn() as c:
        c.execute(
            "INSERT INTO update_check(filename, repo_id, hf_last_modified, hf_size, hf_path, checked_at) "
            "VALUES(?, ?, ?, ?, ?, ?) "
            "ON CONFLICT(filename) DO UPDATE SET repo_id = excluded.repo_id, "
            "hf_last_modified = excluded.hf_last_modified, hf_size = excluded.hf_size, "
            "hf_path = excluded.hf_path, checked_at = excluded.checked_at",
            (filename, repo_id, hf_last_modified, hf_size, hf_path, checked_at),
        )


def download_records() -> list[dict]:
    """Latest 'done' record per (filename, repo_id)."""
    with _LOCK, _conn() as c:
        rows = c.execute(
            "SELECT filename, repo_id, MAX(id) AS id FROM download_history "
            "WHERE status = 'done' GROUP BY filename, repo_id"
        ).fetchall()
    return [dict(r) for r in rows]


def record_timings(backend: str, samples: list) -> int:
    """Store request samples, ignoring any already held. Returns the number newly inserted.

    INSERT OR IGNORE against UNIQUE(backend, instance, task) is what lets the scraper re-read
    the same log tail on every pass without either duplicating rows or having to remember how
    far it got last time.
    """
    if not samples:
        return 0
    rows = [(s.ts, backend, s.instance, s.task, s.model_path, s.alias, s.spec_type,
             s.prompt_tokens, s.prompt_tps, s.gen_tokens, s.gen_tps,
             s.draft_acc, s.draft_len) for s in samples]
    with _LOCK, _conn() as c:
        before = c.total_changes
        c.executemany(
            "INSERT OR IGNORE INTO req_timing("
            "ts, backend, instance, task, model_path, alias, spec_type, "
            "prompt_tokens, prompt_tps, gen_tokens, gen_tps, draft_acc, draft_len) "
            "VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            rows,
        )
        return c.total_changes - before


def recent_timings(*, model_path: str = "", alias: str = "",
                   min_gen_tokens: int = 0, limit: int = 400) -> list[sqlite3.Row]:
    """Most recent samples for a model, newest first.

    Matched on alias first, model_path only as a fallback.

    The alias IS the models.ini section name - it is what the router passes as --alias - so it
    is the exact key for "this section's history". Path is broader than intended: two sections
    can point at the same GGUF under completely different settings, and matching on path pooled
    them, so one section's panel reported another section's throughput as its own.
    """
    where, params = ["gen_tokens >= ?"], [int(min_gen_tokens)]
    if alias:
        where.append("alias = ?")
        params.append(alias)
    elif model_path:
        where.append("model_path = ?")
        params.append(model_path)
    else:
        return []
    params.append(int(limit))
    with _LOCK, _conn() as c:
        return list(c.execute(
            "SELECT * FROM req_timing WHERE " + " AND ".join(where)
            + " ORDER BY ts DESC LIMIT ?", params
        ).fetchall())


def record_server_configs(backend: str, configs: list) -> int:
    """Upsert the argv of each spawned instance. Re-ingest overwrites, because a later pass
    over the log may have seen the full argv block where an earlier one caught only the
    announcement line."""
    if not configs:
        return 0
    import json as _json
    rows = [(backend, c.instance, c.alias, c.model_path,
             _json.dumps(c.argv or {}, sort_keys=True), c.first_seen) for c in configs]
    with _LOCK, _conn() as c:
        c.executemany(
            "INSERT INTO server_config(backend, instance, alias, model_path, argv_json, first_seen) "
            "VALUES(?, ?, ?, ?, ?, ?) "
            "ON CONFLICT(backend, instance) DO UPDATE SET "
            "  alias      = CASE WHEN excluded.alias      != '' THEN excluded.alias      ELSE server_config.alias END, "
            "  model_path = CASE WHEN excluded.model_path != '' THEN excluded.model_path ELSE server_config.model_path END, "
            "  argv_json  = CASE WHEN excluded.argv_json  != '{}' THEN excluded.argv_json ELSE server_config.argv_json END, "
            # max(), not "keep the old one". `instance` is the child's PID and the kernel
            # recycles it, so with a few hundred spawns a collision is expected. On a collision
            # the alias, path and argv above are correctly overwritten by the new spawn, and
            # first_seen must move with them, or `latest_server_config` (ORDER BY first_seen
            # DESC) never surfaces today's model and the live VRAM meter refuses to draw.
            #
            # Re-ingesting the SAME spawn is still a no-op: first_seen is parsed from the
            # announcement line's log timestamp, so a second pass yields an identical value and
            # max() keeps it.
            "  first_seen = max(excluded.first_seen, server_config.first_seen)",
            rows,
        )
    return len(rows)


def timings_by_instance(*, model_path: str = "", alias: str = "",
                        min_gen_tokens: int = 0) -> list[sqlite3.Row]:
    """Per-instance aggregates for one model, newest instance first.

    Grouping is by instance because the router respawns on any argument change, so an instance
    is exactly one configuration. Percentiles are computed by the caller: SQLite has no median,
    and the row counts here are small enough that sorting in Python is cheaper than faking it.
    """
    where, params = ["gen_tokens >= ?"], [int(min_gen_tokens)]
    if alias:
        where.append("alias = ?")
        params.append(alias)
    elif model_path:
        where.append("model_path = ?")
        params.append(model_path)
    else:
        return []
    with _LOCK, _conn() as c:
        return list(c.execute(
            "SELECT t.instance, t.gen_tps, t.prompt_tps, t.draft_acc, t.draft_len, t.ts, "
            "       t.spec_type, t.backend "
            "FROM req_timing t WHERE " + " AND ".join(where) + " ORDER BY t.ts DESC", params
        ).fetchall())


def server_configs_for(instances: list[str]) -> dict[str, dict]:
    """{instance: argv dict} for the given instances."""
    if not instances:
        return {}
    import json as _json
    qs = ",".join("?" * len(instances))
    with _LOCK, _conn() as c:
        rows = c.execute(
            "SELECT instance, argv_json FROM server_config WHERE instance IN (%s)" % qs,
            list(instances)).fetchall()
    out = {}
    for r in rows:
        try:
            out[r["instance"]] = _json.loads(r["argv_json"] or "{}")
        except ValueError:
            out[r["instance"]] = {}
    return out


def latest_server_config(backend: str) -> dict:
    """The newest spawn recorded for a backend: {instance, alias, model_path, argv}.

    {} when telemetry has never seen this backend spawn. Rows persist across restarts, so a
    caller treating the result as current should pair it with a liveness check - the live VRAM
    meter does exactly that and falls back to the plain bar when the two disagree.
    """
    import json as _json
    with _LOCK, _conn() as c:
        r = c.execute(
            "SELECT instance, alias, model_path, argv_json FROM server_config "
            "WHERE backend = ? ORDER BY first_seen DESC, instance DESC LIMIT 1",
            (backend,)).fetchone()
    if not r:
        return {}
    try:
        argv = _json.loads(r["argv_json"] or "{}")
    except ValueError:
        argv = {}
    return {"instance": r["instance"], "alias": r["alias"] or "",
            "model_path": r["model_path"] or "", "argv": argv if isinstance(argv, dict) else {}}


# ---------------------------------------------------------------- badges
#
# A fixed vocabulary, not free-form tags. The whole point of a badge is answering "which of
# these is best at X" at a glance, and two models tagged "good at code" and "solid coder"
# cannot be compared or sorted. Adding a category here is a one-line change; letting every
# badge invent its own wording is not reversible once there is data.

BADGE_CATEGORIES = (
    ("coding", "Coding"),
    ("writing", "Creative writing"),
    ("reasoning", "Reasoning"),
    ("tools", "Tool use"),
    ("vision", "Vision"),
)
BADGE_KEYS = frozenset(k for k, _ in BADGE_CATEGORIES)
BADGE_LABELS = dict(BADGE_CATEGORIES)


def badge_set(alias: str, category: str, rating: int, note: str = "",
              run_id: int | None = None) -> tuple[bool, str]:
    """Assign or update one badge. Returns (ok, error).

    Validated here rather than only in the form, because the category is a closed set and a
    typo would otherwise create a badge that renders as a blank chip and can never be matched
    by anything looking for a known category.
    """
    alias = (alias or "").strip()
    if not alias:
        return False, "no model given"
    if category not in BADGE_KEYS:
        return False, f"unknown category {category!r}"
    try:
        rating = int(rating)
    except (TypeError, ValueError):
        return False, "rating must be a number"
    if not 1 <= rating <= 5:
        return False, "rating must be 1-5"
    with _LOCK, _conn() as c:
        c.execute(
            "INSERT INTO model_badge(alias, category, rating, note, run_id, created_at) "
            "VALUES(?, ?, ?, ?, ?, ?) "
            "ON CONFLICT(alias, category) DO UPDATE SET "
            "  rating = excluded.rating, note = excluded.note, "
            "  run_id = excluded.run_id, created_at = excluded.created_at",
            (alias, category, rating, (note or "").strip()[:500],
             int(run_id) if run_id else None, time.time()))
    return True, ""


def badge_clear(alias: str, category: str) -> None:
    with _LOCK, _conn() as c:
        c.execute("DELETE FROM model_badge WHERE alias = ? AND category = ?", (alias, category))


def badges_for(alias: str) -> list[sqlite3.Row]:
    with _LOCK, _conn() as c:
        return list(c.execute("SELECT * FROM model_badge WHERE alias = ? ORDER BY category",
                              (alias,)).fetchall())


def badges_by_alias() -> dict[str, list[sqlite3.Row]]:
    """Every badge, grouped by model. One query, because the models list needs all of them
    and asking per row would issue a query per model on every page render."""
    out: dict[str, list[sqlite3.Row]] = {}
    with _LOCK, _conn() as c:
        for r in c.execute("SELECT * FROM model_badge ORDER BY alias, category"):
            out.setdefault(r["alias"], []).append(r)
    return out
