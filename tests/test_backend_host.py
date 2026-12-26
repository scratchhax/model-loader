"""A host-run instance must reach its backends by container address, not container name.

Compose networks resolve names through docker's embedded DNS; a host-run development
instance has no such DNS, and `http://strata:8080` from the host is a resolution failure
that reads as "no model" on a box that plainly holds one. backend_host resolves the name
through docker inspect (the container's own IPv4, reachable from the host AND from every
container on the network) and caches the answer briefly; the name fallback keeps the
inside-the-compose-network behaviour unchanged.

The same shape of bug hit host_sensors: the publisher's file lives in the LIVE instance's
data dir, and a host-run instance with no /data mount showed "no CPU data" while the
reading was right there in the shared data dir it already had open.
"""
from __future__ import annotations

import asyncio
import json
import time
from types import SimpleNamespace as NS

from docker.errors import NotFound

from app import hw
from app.config import settings
from app.services import backends as bk


class _FoundClient:
    """Docker client stub whose one container answers inspect with a given address."""

    def __init__(self, ip: str = "172.18.0.11"):
        self.inspects = 0
        self.attrs = {"NetworkSettings": {"Networks": {"bridge": {"IPAddress": ip}}}}

    def get(self, name):
        self.inspects += 1
        return NS(attrs=self.attrs)

    @property
    def containers(self):
        return NS(get=self.get)


def _fresh_cache(monkeypatch):
    monkeypatch.setattr(bk, "_backend_hosts", {})


def test_backend_host_resolves_the_container_address(monkeypatch):
    _fresh_cache(monkeypatch)
    client = _FoundClient()
    monkeypatch.setattr(bk, "_docker_client", lambda: client)
    assert bk.backend_host("strata") == "172.18.0.11"
    assert client.inspects == 1


def test_backend_host_falls_back_to_the_name_without_docker(monkeypatch):
    _fresh_cache(monkeypatch)
    monkeypatch.setattr(bk, "_docker_client", lambda: None)
    assert bk.backend_host("strata") == "strata"


def test_backend_host_falls_back_when_docker_has_no_ipv4(monkeypatch):
    _fresh_cache(monkeypatch)
    # IPv6-only or a missing address: the name is the only thing left to try.
    monkeypatch.setattr(bk, "_docker_client", lambda: _FoundClient(ip=""))
    assert bk.backend_host("strata") == "strata"


def test_backend_host_falls_back_when_the_container_is_gone(monkeypatch):
    _fresh_cache(monkeypatch)

    class _Gone:
        containers = NS(get=lambda name: (_ for _ in ()).throw(NotFound("no")))

    monkeypatch.setattr(bk, "_docker_client", lambda: _Gone())
    assert bk.backend_host("strata") == "strata"


def test_backend_host_is_cached_until_the_ttl_expires(monkeypatch):
    _fresh_cache(monkeypatch)
    client = _FoundClient()
    monkeypatch.setattr(bk, "_docker_client", lambda: client)
    assert bk.backend_host("strata") == "172.18.0.11"
    # A restart moved it, but the cache has not expired: the old answer stands.
    client.attrs = {"NetworkSettings": {"Networks": {"bridge": {"IPAddress": "172.18.0.99"}}}}
    assert bk.backend_host("strata") == "172.18.0.11"
    assert client.inspects == 1
    # Past the TTL the next probe heals it.
    bk._backend_hosts["strata"] = (time.time() - bk._BACKEND_HOST_TTL_S - 1, "stale")
    assert bk.backend_host("strata") == "172.18.0.99"
    assert client.inspects == 2


def test_the_probe_asks_the_resolved_address(monkeypatch):
    _fresh_cache(monkeypatch)
    monkeypatch.setattr(bk, "_docker_client", lambda: _FoundClient())
    monkeypatch.setattr(bk, "_key_map", lambda: {})
    seen: list[str] = []

    class _R:
        status_code = 200

        def json(self):
            return {"data": [{"id": "qwen3", "status": {"value": "loaded"}}]}

    class _Http:
        async def get(self, url, timeout=None, headers=None):
            seen.append(url)
            return _R()

    monkeypatch.setattr(bk, "_http", lambda: _Http())
    loaded, err, failed, loading, sleeping, unloaded = asyncio.run(
        bk._probe_loaded_model("strata", 8080))
    assert seen == ["http://172.18.0.11:8080/v1/models"]
    assert loaded == "qwen3" and err is None and failed is None


# ---------- host_sensors: the shared-data-dir fallback ----------


def _publish(path, age_s=0.0):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"ts": time.time() - age_s, "cpu_package_w": 42.2,
                                "cpu_temp_c": 66.0}), encoding="utf-8")


def test_host_sensors_reads_the_shared_data_dir_when_container_path_is_absent(monkeypatch, tmp_path):
    monkeypatch.setattr(hw, "_HOST_SENSORS_PATH", tmp_path / "nope" / "host_sensors.json")
    monkeypatch.setattr(settings, "data_dir", str(tmp_path / "data"))
    _publish(tmp_path / "data" / "host_sensors.json")
    got = hw.host_sensors()
    assert got.get("cpu_package_w") == 42.2
    assert "stale" not in got


def test_host_sensors_still_prefers_the_container_path(monkeypatch, tmp_path):
    live = tmp_path / "live"
    monkeypatch.setattr(hw, "_HOST_SENSORS_PATH", live / "host_sensors.json")
    monkeypatch.setattr(settings, "data_dir", str(tmp_path / "data"))
    _publish(live / "host_sensors.json")
    _publish(tmp_path / "data" / "host_sensors.json")
    live.joinpath("host_sensors.json").write_text(
        json.dumps({"ts": time.time(), "cpu_package_w": 1.0}), encoding="utf-8")
    assert hw.host_sensors().get("cpu_package_w") == 1.0


def test_host_sensors_is_empty_when_both_candidates_are_absent(monkeypatch, tmp_path):
    monkeypatch.setattr(hw, "_HOST_SENSORS_PATH", tmp_path / "nope.json")
    monkeypatch.setattr(settings, "data_dir", str(tmp_path / "data"))
    assert hw.host_sensors() == {}


def test_host_sensors_stale_first_file_is_not_rescued_by_the_fallback(monkeypatch, tmp_path):
    # Pinned behaviour: the FIRST readable file decides. A stale publisher file in the
    # container path answers stale even when the shared data dir has a fresh one - the
    # container's own publisher is authoritative while it exists.
    live = tmp_path / "live"
    monkeypatch.setattr(hw, "_HOST_SENSORS_PATH", live / "host_sensors.json")
    monkeypatch.setattr(settings, "data_dir", str(tmp_path / "data"))
    _publish(live / "host_sensors.json", age_s=hw._HOST_SENSORS_MAX_AGE_S + 5)
    _publish(tmp_path / "data" / "host_sensors.json")
    got = hw.host_sensors()
    assert got.get("stale") is True