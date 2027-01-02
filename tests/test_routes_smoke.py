from __future__ import annotations

import pytest
from docker.errors import NotFound
from starlette.testclient import TestClient

from app import db, hf, hw, ini
from app import utils as app_utils
from app.config import settings
from app.main import app


class FakeContainers:
    def list(self, all=False, filters=None, **kw):
        return []

    def get(self, name):
        raise NotFound("no such container")


class FakeClient:
    def __init__(self):
        self.containers = FakeContainers()

    def ping(self):
        return True


@pytest.fixture
def web(tmp_path, monkeypatch):
    """Every GET route against an empty box: no containers, no models, fresh db.

    Docker is stubbed at from_env (the one seam every module shares), the hw sampler thread is
    switched off, and the three HF network calls the search pages make are stubbed to canned
    answers. Startup still runs for real: db.init, router tables.
    """
    models = tmp_path / "models"
    models.mkdir()
    monkeypatch.setattr(settings, "models_dir", models)
    monkeypatch.setattr(settings, "models_ini_path", models / "models.ini")
    monkeypatch.setattr(settings, "data_dir", tmp_path / "data")
    monkeypatch.setattr(db, "_DB_PATH", None)
    fake = FakeClient()
    monkeypatch.setattr(app_utils.docker, "from_env", lambda *a, **k: fake)
    monkeypatch.setattr(app_utils, "_DOCKER_CLIENT", None)
    monkeypatch.setattr(hw, "start_sampler", lambda: None)
    monkeypatch.setattr("app.energy.start", lambda: None)   # the wall-power meter thread, likewise
    # the startup reconcile thread outlives the fixture; left running it reaches db after the
    # tmp data_dir is torn down and the restored /data default raises in a daemon thread
    monkeypatch.setattr("app.main._reconcile_strata_config", lambda: None)

    async def one_result(query="", limit=30, sort="downloads"):
        return [hf.HfModel(id="o/m", downloads=1, likes=0, last_modified="",
                           pipeline_tag=None, tags=["gguf"], gguf_count=1)]

    async def no_avatars(owners):
        return {}

    async def one_detail(repo_id, revision="main"):
        return hf.HfRepoDetail(id=repo_id, files=[hf.HfFile(
            path="m-Q4_K_M.gguf", size=1000, quant="Q4_K_M",
            shard_base="m", shard_index=None, shard_total=None)], readme_snippet=None)

    monkeypatch.setattr(hf, "search_models", one_result)
    monkeypatch.setattr(hf, "owner_avatars", no_avatars)
    monkeypatch.setattr(hf, "repo_detail", one_detail)
    with TestClient(app) as c:
        yield c


PAGES = [
    ("/", "Model Loader"),
    ("/models", ">Models</h1>"),
    ("/settings", "Settings"),
    ("/search", "Search Hugging Face"),
    ("/downloads", "Downloads"),
    ("/engines/llama", "models.ini"),
    ("/engines/gufo", "model &amp; parameters"),
    ("/engines", ">Engines</h1>"),
    ("/reports", ">Reports</h1>"),
]


@pytest.mark.parametrize("url,marker", PAGES)
def test_pages_render_on_an_empty_box(web, url, marker):
    r = web.get(url)
    assert r.status_code == 200
    assert marker in r.text


@pytest.mark.parametrize("url", ["/hero", "/gpu-strip", "/cards", "/boxbar"])
def test_polling_partials_render(web, url):
    assert web.get(url).status_code == 200


def test_v2_redirects_to_dashboard_permanently(web):
    r = web.get("/v2", allow_redirects=False)
    assert r.status_code == 308 and r.headers["location"] == "/"


def test_palette_json(web):
    r = web.get("/palette.json")
    assert r.status_code == 200
    assert isinstance(r.json(), dict)


def test_nav_badge_counts_downloads_in_flight(web, monkeypatch):
    # The chip is computed per render from the in-memory job list: queued or downloading
    # counts, finished does not. Monkeypatched because the singleton manager carries whatever
    # earlier tests in the session queued.
    import re
    from types import SimpleNamespace
    from app.downloader import manager
    monkeypatch.setattr(manager, "snapshot", lambda: [])
    assert 'id="nav-dl-badge"' not in web.get("/").text
    monkeypatch.setattr(manager, "snapshot",
                        lambda: [SimpleNamespace(status="downloading"),
                                 SimpleNamespace(status="queued"),
                                 SimpleNamespace(status="done")])
    html = web.get("/").text
    assert re.search(r'id="nav-dl-badge"[^>]*>2</span>', html)
    assert "2 downloads in flight" in html
    # The More menu renders its own copy of every tab, so the chip is in both; the menu's has
    # no id (ids must stay unique) but carries the same class.
    assert html.count('class="nav-dl-badge') == 2


def test_classic_dashboard_is_gone(web):
    assert web.get("/classic").status_code == 404


@pytest.mark.parametrize("url", ["/maya", "/benchmark", "/prompts"])
def test_v2_removals_are_gone(web, url):
    # Maya, the benchmark and the prompt library were removed in v2; their URLs 404 rather
    # than redirect, because nothing they pointed at still exists.
    assert web.get(url).status_code == 404


def test_header_shows_the_v2_marker(web):
    # v2 runs beside the live v1 container, so the header says which instance you are on.
    assert ">v2</span>" in web.get("/").text


def test_model_detail_unknown_file_is_404(web):
    assert web.get("/model/zzz-not-here.gguf").status_code == 404


def test_search_results_use_stubbed_hub(web):
    r = web.get("/search/results", params={"q": "deep"})
    assert r.status_code == 200 and "o/m" in r.text


def test_search_repo_page_groups_stubbed_files(web):
    r = web.get("/search/repo/o/r")
    assert r.status_code == 200 and "m-Q4_K_M.gguf" in r.text


def test_config_section_edit_redirects_without_hx(web):
    r = web.get("/engines/llama/section/voice/edit", allow_redirects=False)
    assert r.status_code == 303 and r.headers["location"].startswith("/engines/llama?edit=voice")


def test_config_section_edit_unknown_is_404(web):
    r = web.get("/engines/llama/section/ghost/edit", headers={"HX-Request": "true"})
    assert r.status_code == 404


def test_config_section_edit_form_for_seeded_section(web):
    ini.upsert_section("voice", {"model": "/models/voice/x.gguf", "alias": "voice"}, "")
    r = web.get("/engines/llama/section/voice/edit", headers={"HX-Request": "true"})
    assert r.status_code == 200 and "<form" in r.text


def test_autoconfig_panel_without_gguf(web):
    ini.upsert_section("voice", {"model": "/models/voice/x.gguf"}, "")
    r = web.get("/engines/llama/section/voice/autoconfig")
    assert r.status_code == 200 and "No GGUF found" in r.text


def test_container_subroutes_degrade_without_docker(web):
    assert "unknown backend" in web.get("/containers/nope/dashboard").text
    assert "container not found" in web.get("/containers/nope/logs").text
    assert web.get("/containers/nope/diagnose").status_code == 200


def test_engines_switch_reports_no_switch(web):
    r = web.get("/engines/switch")
    assert r.status_code == 200 and r.json() == {}


def test_downloads_rows_empty(web):
    assert web.get("/downloads/rows").status_code == 200


def test_clear_finished_post_works_with_no_jobs(web):
    assert web.post("/downloads/clear").status_code == 200


def test_readonly_guard_blocks_posts_but_not_gets(web, monkeypatch):
    monkeypatch.setattr(settings, "router_readonly", True)
    r = web.post("/downloads/clear")
    assert r.status_code == 403 and "read-only" in r.json()["detail"]
    assert web.get("/").status_code == 200


def test_readonly_guard_answers_htmx_posts_with_a_chip(web, monkeypatch):
    # HTMX swaps on 2xx only, so a bare 403 made a refused button look dead: click, and
    # nothing visibly happens - a Strata quant that "does not download" with no explanation.
    # htmx requests get the app's blocked chip instead, reason in the tooltip.
    monkeypatch.setattr(settings, "router_readonly", True)
    r = web.post("/strata/install", headers={"HX-Request": "true"})
    assert r.status_code == 200
    assert "Blocked: read-only instance" in r.text
    assert "read-only instance: the live Model Loader owns this action" in r.text


def test_slow_requests_are_logged(web, monkeypatch, capsys):  # noqa: F811
    # A page that is slow mid-load cannot be diagnosed later: the next one must say what it was.
    from app import main
    monkeypatch.setattr(main, "_SLOW_REQUEST_S", 0.0)
    web.get("/boxbar")
    assert "model-loader: slow request GET /boxbar" in capsys.readouterr().out


def test_the_models_census_is_cached(monkeypatch):
    from app.routers import overview
    calls = []
    monkeypatch.setattr(overview, "_models_snap", None)
    monkeypatch.setattr(overview.services, "snapshot_models_dir", lambda: calls.append(1) or "snap")
    assert overview._models_snapshot_cached() == "snap" and overview._models_snapshot_cached() == "snap"
    assert calls == [1]



def test_single_container_mode_setting_round_trip(web):
    from app import db

    assert db.gufo_single_container_mode() is False
    response = web.post("/engines/gufo/single-mode", data={"enabled": "1"})
    assert response.status_code == 200
    assert "Single container mode on" in response.text
    assert db.gufo_single_container_mode() is True

    response = web.post("/engines/gufo/single-mode", data={})
    assert response.status_code == 200
    assert "Single container mode off" in response.text
    assert db.gufo_single_container_mode() is False

    page = web.get("/engines/gufo?container=gufo-engine")
    assert page.status_code == 200
    assert 'hx-post="/engines/gufo/single-mode"' in page.text
    assert page.text.index("Single container mode") < page.text.index('<nav class="mt-3 flex flex-wrap gap-2 text-sm">')



def test_gufo_header_reports_active_engines(web, monkeypatch):
    from app.routers import gufo as gr

    class Container:
        def __init__(self, name):
            self.name = name

    class Containers:
        def list(self, filters):
            assert filters == {"label": "ai-lab.engine=gufo"}
            return [Container("gufo-mistral"), Container("gufo-engine")]

        def get(self, name):
            raise KeyError(name)

    class Client:
        containers = Containers()

    monkeypatch.setattr(gr.services, "_docker_client", lambda: Client())
    assert gr._active_engines() == ["gufo-engine", "gufo-mistral"]

    monkeypatch.setattr(gr, "_active_engines", lambda: ["gufo-mistral"])
    page = web.get("/engines/gufo?container=gufo-engine")
    assert page.status_code == 200
    assert "Active engine" in page.text
    assert "gufo-mistral" in page.text



def test_gufo_defaults_to_active_engine(web, monkeypatch):
    from app.routers import gufo as gr

    monkeypatch.setattr(gr, "_engines", lambda: {
        "gufo-engine": gr.Path("/no/engine.yaml"),
        "gufo-mistral": gr.Path("/no/mistral.yaml"),
    })
    monkeypatch.setattr(gr, "_active_engines", lambda: ["gufo-mistral"])
    monkeypatch.setattr(gr, "_container_cmd", lambda name: "")
    monkeypatch.setattr(gr, "_live_served", lambda name, port: [])
    monkeypatch.setattr(gr, "_model_options", lambda: [])
    monkeypatch.setattr(gr, "_backups", lambda name: [])
    monkeypatch.setattr(gr.gufo_config, "read_text",
                        lambda path: "command: 'serve llm --model /models/a.gguf'")

    page = web.get("/engines/gufo")
    assert page.status_code == 200
    assert 'name="container" value="gufo-mistral"' in page.text

    explicit = web.get("/engines/gufo?container=gufo-engine")
    assert explicit.status_code == 200
    assert 'name="container" value="gufo-engine"' in explicit.text