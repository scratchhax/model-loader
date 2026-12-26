from __future__ import annotations

import pytest

from app.config import settings


@pytest.fixture
def ini_env(tmp_path, monkeypatch):
    """Point models.ini and the models dir at a fresh tmp directory.

    `settings` is an import-time singleton, but ini.py reads its path attributes
    at CALL time, so redirecting the two paths per test is the whole isolation
    story - no env juggling before import, no docker, no network.
    """
    models = tmp_path / "models"
    models.mkdir()
    monkeypatch.setattr(settings, "models_dir", models)
    monkeypatch.setattr(settings, "models_ini_path", models / "models.ini")
    return models


@pytest.fixture(autouse=True)
def _fresh_router_discovery(monkeypatch):
    """The router reuses one backend discovery for a couple of seconds. Tests swap the backends
    between calls, so each sees a fresh one unless it is testing the reuse itself."""
    from app import router_api
    monkeypatch.setattr(router_api, "_LIVE_TTL_S", 0.0)
    monkeypatch.setattr(router_api, "_live_cache", None)


@pytest.fixture(autouse=True)
def _fresh_backend_host_cache(monkeypatch):
    """backend_host caches name -> container address for a few seconds. Tests swap containers
    between calls, so each sees a fresh one unless it is testing the cache itself."""
    from app.services import backends
    monkeypatch.setattr(backends, "_backend_hosts", {})


@pytest.fixture(autouse=True)
def _fresh_container_discovery(monkeypatch):
    """Container discovery is reused for a couple of seconds; tests swap the fake docker between
    calls, so each sees a fresh one unless it is testing the reuse itself."""
    from app.services import backends
    monkeypatch.setattr(backends, "_DISCOVER_TTL_S", 0.0)
    monkeypatch.setattr(backends, "_discover_cache", None)
