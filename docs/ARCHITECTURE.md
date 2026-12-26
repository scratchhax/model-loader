# Architecture

## Stack

- **FastAPI** — HTTP routes, no async DB (sqlite is sync + fast enough).
- **Jinja2** — server-rendered templates.
- **HTMX** — partial swaps for polling, form submits without page reload.
- **Alpine.js** — small client-side interactions (tab switches, modals, clipboard).
- **Tailwind CSS via CDN** — no build step. `theme.css` is a thin extension for one-off colors.
- **docker SDK for Python** — container discovery, exec, stats.
- **sqlite** — app-level state (HF token, download history, avatar cache, the router's request log and its retention rollups, and your per-model capability badges).

Everything ships as one Docker image. Deps in `requirements.txt` are pinned. Python 3.12 slim base.

## File layout

```
app/
  main.py             FastAPI app factory, middleware, startup, and the router includes.
  routers/            One APIRouter module per nav section, included by main.py.
  router_api.py       The :8086 inference router: a second FastAPI app in the same image,
                      run as its own uvicorn process (engine aliases, ranking, auto-switch,
                      request log and its retention tiers).
  reports.py          The Reports page's arithmetic: windows, history queries, chart geometry,
                      per-engine/per-model breakdowns. Pure logic over sqlite; the routes are
                      routers/reports.py.
  narrate.py          The status lines streamed while a switch brings an engine up.
  engine_registry.py  Every engine declared once: readiness check, timeout, parking, colour.
  engine_controls.py  The per-engine routing row shared by the Router tab and engine pages.
  web.py              Shared Jinja env + response plumbing (toast/chip builders).
  fit.py              VRAM/RAM placement math inputs shared by search estimates and config.
  services/           Package: docker SDK seam, models-dir helpers, engine switching,
                      OpenWebUI reconciler, speed math. Split along its section seams;
                      __init__.py re-exports the whole surface, so call sites keep
                      spelling services.foo and module state lives in one submodule.
  autoconfig.py       KV cache math, preset picker, VRAM fit, MoE offload strategy.
  hw.py               Background sampler thread, per-container stats cache.
  hf.py               HF Hub API client (search, tree, avatar cache).
  gguf_meta.py        Hand-rolled GGUF v3 metadata reader (no numpy).
  ini.py              models.ini schema (98 fields, 10 tiers) + parser + writer.
  downloader.py       Range download engine (1 stream by default, up to 8), SHA-256 check,
                      sqlite-backed job history, resume after a restart.
  db.py               Sqlite prefs, router request log, badges (schema inline in init()).
  migrate_layout.py   One-shot: flat GGUF layout -> per-model-subdir + absolute paths.
  config.py           pydantic-settings for env vars.
  utils.py            Small helpers (size formatting, stem parsing, etc.).
  templates/          Jinja2 templates. Underscore prefix = partial (HTMX fragment).
```

## Data flow

### On startup

1. `app/main.py` calls `hw.start_sampler()` — spawns a daemon thread that polls each discovered llama container every 2 seconds and caches stats.
2. Docker client connects to `/var/run/docker.sock`.
3. FastAPI serves. Templates render from cache-warm stats.

### On page render

- Every page extends `base.html`, which includes the nav, palette (for Cmd-K), and Tailwind CDN link.
- Long-polling pages (`/engines`, `/downloads`) use `hx-get` with `hx-trigger="every 2s"` to swap in fresh partials without a full reload.
- Cards remember DOM identity so animations don't restart on each poll.

### On download

1. `POST /download` inserts a row into `downloads` sqlite table with status=`queued`.
2. A background worker picks it up when its turn comes: one file at a time and one stream per file by default, both set on the Downloads page. With more than one stream, the file is split into that many byte ranges.
3. A single stream writes straight to the temp file and hashes as it goes. Parallel streams each seek and write their own region of a preallocated temp, and what each range has received is kept beside it so a stopped download resumes. Progress + speed sample every 500ms into an in-memory ring buffer for the sparkline.
4. On completion, the SHA-256 is checked against the one Hugging Face published (a mismatch discards the file and fails the job), the temp is moved into place, `status=done`.
5. If a companion `*mmproj*.gguf` exists in the same repo, it's auto-queued into the same subdir.

### On config save

1. Form POST hits `POST /engines/llama/section/{name}`.
2. `ini.py` reads current `models.ini`, updates the named section, writes atomically via `os.replace()`.
3. Before overwriting, current file is copied to `models.ini.bak-<timestamp>`. Only the 10 newest backups are kept.

### On OpenWebUI reconcile

1. `POST /containers/sync-openwebui` collects: (a) current llama backends from docker socket, (b) contents of `openai.api_base_urls` from `webui.db` via `docker exec open-webui python3 -c "..."`.
2. Computes diff: missing = backends not in webui, stale = webui URLs pointing at containers that no longer exist.
3. Writes the reconciled list back to `webui.db` (still via docker exec + inline python), preserving user-set URL prefixes.
4. Restarts `open-webui` container to force it to re-read the config.

Why direct DB write? OpenWebUI uses `PersistentConfig` — env vars are only seed values on a virgin DB, subsequent reads come from `webui.db`. Editing compose env vars post-first-boot changes nothing.

The same `docker exec` channel drives three more OpenWebUI features:

- **Per-connection model whitelists** (`openai.api_configs[i].model_ids`), so a CPU backend can offer only the models it can actually run.
- **Dead-id detection.** OpenWebUI *renders* that whitelist rather than intersecting it with what the backend reports, so an id left behind by a deleted or renamed model still appears in the picker and fails with "model not found" only when someone selects it. Model Loader flags those and prunes them automatically after a rename or delete.
- **Vision capability** (`model.meta.capabilities.vision`). Unlike the config table, `model` is ordinary application data read per request, so this needs no restart. The flag is derived from the projector's own metadata rather than the mere presence of an `mmproj`, because llama.cpp uses that same slot for audio encoders.

## Design choices worth calling out

### v2: fewer tabs, same URLs that matter

v2 is built to run BESIDE the live v1 container, not replace it in place, so the nav was consolidated rather than the API churned:

- **One nav item per thing you go TO.** Containers, models.ini and the Strata management page folded into an Engines umbrella (`/engines`, `/engines/llama`, `/engines/strata`); the Router tab's statistics moved to a Reports page (`/reports`) and the Router keeps only its controls. Search is one page with an engine filter instead of two pages. Maya, the Benchmark and the Prompts library are gone outright.
- **Old page URLs 308.** `/config*`, `/containers` and `/strata/models` redirect to the new pages (308, so a stale POST keeps its method and body); the redirect routes live at the bottom of the module that used to own the URLs. Per-backend endpoints (`/containers/{name}/...`) and the whole `/api/v1/*` JSON API kept their URLs — bookmarks, dashboards and scripts see no change.

### One directory per model

`/models/<stem>/<file>.gguf` instead of flat `/models/<file>.gguf`. Reason: many models ship a matching `mmproj-*.gguf` (vision projector). In a flat layout, mmproj files from two different models will collide by filename. With per-stem subdirs, they can't.

`app/migrate_layout.py` does the one-shot conversion and rewrites `models.ini` with absolute paths.

### Explicit absolute `model = /models/<stem>/<file>.gguf` in every ini section

`llama-server --models-dir /models --models-preset foo.ini` does *not* join the `model` value with `--models-dir`. It takes the value literally. If you write `model = foo.gguf`, llama-server looks in `$PWD`, not `/models`. Autoconfig always writes absolute paths to avoid this footgun.

### Hand-rolled GGUF metadata parser (no numpy)

`gguf_meta.py` reads the GGUF v3 header + metadata KV pairs manually. Weight tensors are skipped. This avoids pulling numpy (~50 MB) into the image just to parse a few dozen integers. About 200 lines.

### Sampler runs in a thread, not asyncio

Docker SDK is sync. Running `nvidia-smi` via `container.exec_run()` is sync. Wrapping this in an async loop with `run_in_executor` bought us nothing — the thread does the same work with less ceremony. 2-second sample interval is plenty for a homelab dashboard.

### PersistentConfig-aware OpenWebUI sync

See "On OpenWebUI reconcile" above. Writing directly to `webui.db` is the only way that actually works.

### Autoconfig is a suggestion, not an action

The models.ini page (Engines → llama.cpp) shows Autoconfig's recommendation in a panel, but doesn't apply it — you manually save the form, so you can pull it up for reference without anything reaching `models.ini`.

Once you do press Fill, though, it is **destructive within its declared domain**: `AUTOCONFIG_DOMAIN` lists every key Autoconfig has an opinion about, and Fill clears the ones it wants unset as well as writing the ones it has values for. That is deliberate — the alternative left stale placement keys behind that Save then wrote straight back — but it means a hand-tuned value inside the domain will be cleared. Keys outside the domain are never touched. See `docs/AUTOCONFIG.md`.

## What's intentionally not here

- **No auth.** Personal-use tool. Reverse-proxy it if you need auth.
- **No queue backend.** In-process asyncio queue for downloads. Rebooting model-loader mid-download means resuming from the last chunk (which is fine since chunks are byte-range).
- **No metrics export.** Prometheus/Grafana are out of scope. The dashboard is the "monitoring UI."
- **No user prefs beyond a global HF token.** Single-user tool.
- **No frontend build.** Tailwind from CDN. No PostCSS, no Vite, no npm at all.
- **Tests exist and grow.** `python3 -m pytest` (dev-only pytest in `requirements-dev.txt`). They are characterization-style — pinning today's behavior — and every new feature ships with them. Correctness beyond the suite is still "production of one"; do not adopt this policy on a team.
