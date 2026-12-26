# AGENTS.md

Model Loader: FastAPI + HTMX + Alpine + Tailwind (all via CDN, no frontend build) web UI managing llama.cpp GGUF models and containers on one personal homelab box. Ships as a single Docker container (python:3.12-slim), deps pinned in `requirements.txt`. Single-user, no auth, LAN-only, mounts the Docker socket.

**v2** (this branch/worktree): built to run BESIDE the live v1 container, not replace it in place. Maya, the Benchmark and the Prompts library are removed; the `/api/v1/*` JSON API stays stable for existing dashboards and scripts. The Reports page has landed: the Router tab keeps only its controls (defaults, pinning, auto-switch, recording) and every statistic lives at `/reports`. Search is one page with an engine filter (any engine / llama.cpp / Strata) and the nav says Search. The Engines umbrella has landed: `/engines` is the old Containers page (one section per engine), models.ini is llama's engine page at `/engines/llama`, Strata management is at `/engines/strata`, and the v1 page URLs (`/config*`, `/containers`, `/strata/models`) 308 to the new ones. The nav is eight items: Overview · Models · Search · Engines · Router · Downloads · Reports · Settings, and the Downloads item carries a badge counting jobs in flight. Docs and polish have landed: README and `docs/` describe the v2 shape (Engines umbrella, Reports page, no Maya/Benchmark/Prompts), the orphaned benchmark screenshot is gone, and the nav badge is covered by a smoke test. That was the last planned v2 item — the branch is ready to merge.

## Commands

- Tests: `python3 -m pytest` from the repo root (single file: `python3 -m pytest tests/test_ini.py`). Dev-only deps in `requirements-dev.txt` (`pip install -r requirements-dev.txt`); pytest is deliberately NOT in `requirements.txt` — the shipped image stays lean and the Dockerfile only copies `app/`.
- **Every new feature ships with unit tests** (repo rule). Write them characterization-style: pin what the code does today. If a test surfaces a latent bug, report it, don't silently fix it. Tests need no docker and no network — `tests/conftest.py`'s `ini_env` fixture redirects the `settings` singleton's paths to tmp dirs; monkeypatch `app.utils.docker.from_env` for docker-touching code.
- Still no lint config and no typecheck. CI (`.github/workflows/tests.yml`) runs both gates on every PR and push to main; run them locally too and paste both outputs in the PR description: `python3 -m pytest` and `python3 -m pyflakes app/` — the latter must show no undefined names (unused-import and unused-local notices are tolerated; `app/services/__init__.py`'s facade re-exports always show as unused). pyflakes catches dead cross-module references that tests never execute.
- Deploy/build: run compose from the **parent compose project dir** (`~/ai-lab`), not this repo — this repo is symlinked in as `./model_loader`. `bootstrap.sh` inserts the service into an existing compose file (idempotent, backs it up first).
- Local dev: `pip install -r requirements.txt && uvicorn app.main:app --reload --port 8090`. Defaults in `app/config.py` are container paths (`/models`, `/data`) — override `MODELS_DIR`, `MODELS_INI_PATH`, `DATA_DIR` for host runs.
- One-shot layout migration (idempotent): `docker exec model-loader python3 -m app.migrate_layout`.

## Architecture

- Routes live in `app/routers/` — one module per nav section (overview, power, models, settings, search, downloads, config, containers, strata, updates, router_tab, reports) plus `badges` and `palette`, each an `APIRouter` included by `app/main.py`. The Router tab's statistics moved to `app/reports.py` + `/reports` in v2; the Router tab keeps only controls. The Engines umbrella folded Containers, models.ini and Strata management into one nav item: `config.py` serves `/engines/llama*`, `containers.py` serves `/engines` (the per-backend endpoints keep their `/containers/{name}/...` URLs), `strata.py` serves `/engines/strata` — the v1 page URLs 308 from redirect routes at the bottom of each module. `main.py` (~210 lines) keeps only app-level plumbing: the factory, the read-only and same-site middleware, startup, and the includes. The per-engine routing row is `app/engine_controls.py` + `_engine_row.html`. Shared response plumbing is `app/web.py` (templates + `_toast`/`_QUEUED_CHIP`/`_blocked_chip`, and `_form_note` for settings forms, which target a `.form-note` inside themselves rather than replacing themselves); shared placement math is `app/fit.py`. `app/services/` is a package (docker SDK seam, backend probing, engine switching, OpenWebUI reconciler, speed math) whose `__init__` re-exports the whole surface — call sites keep spelling `services.foo`; module state lives in exactly one submodule. `autoconfig.py` (VRAM fit math) is the other large module. Docs' file trees lag behind `app/` — trust the directory.
- Templates: underscore prefix = HTMX partial fragment; pages extend `base.html`. Polling pages use `hx-trigger="every 2s"` partial swaps.
- sqlite schema is inline in `db.init()` — new tables/columns go there.
- `hw.py` sampler is a plain daemon thread over the sync docker SDK; this is deliberate, don't asyncio-ify it (see `docs/ARCHITECTURE.md`).
- `ini.py` writes `models.ini` atomically (`os.replace`) with 10 rolling `.bak` copies.

## Gotchas

- **Dev/second instance against a live host: set `ROUTER_READONLY=true`.** A second instance otherwise races the primary over GPU start/stop/switch; the middleware in `main.py` refuses all mutating routes except `/router/`.
- **A host-run instance needs write access to the live data dir.** The container runs as root and owns `model_loader_data/` (sqlite WAL writes `-shm`/`-wal` on every open); a dev instance running as your user 500s with `attempt to write a readonly database` until the dir is `chown`ed to you. Root keeps working regardless of ownership, so the container is unaffected.
- Autoconfig **Fill is destructive within `AUTOCONFIG_DOMAIN`**: it clears keys it wants unset, not just writes values. Don't widen the domain casually.
- llama-server command-line flags **override** `models.ini` silently. Per-model settings belong in the ini; container `command:` stays limited to `--models-preset`, `--host`, `--port`, `--models-max`.
- `model =` values in ini must be **absolute** (`/models/...`); llama-server does not join them with `--models-dir`.
- OpenWebUI config only takes effect via direct writes to `webui.db` (PersistentConfig); compose env vars are seed-only after first boot.
- Non-llama engines (Strata) are discovered by the `ai-lab.engine` container label and are intentionally excluded from autoconfig, log telemetry, and `models.ini`. See `docs/STRATA_COEXISTENCE.md`.
- Vulkan images have no SMI tool: VRAM must be declared via `GPU_VRAM=container:GB` or fit/autoconfig can't size.

## Conventions

- Commit messages: single-line prose summary, capitalized, no conventional-commit prefixes (match `git log`). Work lands on `main` via PRs (merge commits).
- LF line endings enforced via `.gitattributes`.
- Deeper context: `docs/ARCHITECTURE.md` (design rationale), `docs/AUTOCONFIG.md` (fit math + calibration), `docs/TROUBLESHOOTING.md`, `docs/HOST_SENSORS.md`.
