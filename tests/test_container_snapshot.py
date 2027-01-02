"""One shared picture of the containers. Docker's list call costs the daemon ~100 ms of CPU with
the containerd image store, and three helpers each made one per poll: a page nobody was touching
kept dockerd and containerd near two cores (2026-12-26). The list now finds new containers
every 10 s, and state comes from inspecting each known one, which is nearly free."""
from __future__ import annotations

import time
from types import SimpleNamespace

import pytest
from docker.errors import DockerException, NotFound

from app import gpu_procs, utils
from app.services import backends, gpu


class Box:
    """A docker with a clock, counting what it is asked."""

    def __init__(self, *names):
        self.live = {n: "running" for n in names}
        self.lists = self.inspects = 0
        self.now = 1000.0
        box = self

        class C:
            def __init__(self, name):
                self.name, self.attrs = name, {
                    "HostConfig": {"DeviceRequests": [{}]}, "Image": "sha256:" + name,
                    "Config": {"Image": "ghcr.io/ggml-org/llama.cpp:server-cuda", "Cmd": []}}
                self.status = box.live[name]

            def reload(self):
                box.inspects += 1
                if self.name not in box.live:
                    raise NotFound("gone")
                self.status = box.live[self.name]

            def stop(self):
                box.live[self.name] = self.status = "exited"

        class Containers:
            def list(self, all=False):
                assert all, "a stopped container is still one the page draws"
                box.lists += 1
                return [C(n) for n in box.live]

            def get(self, name):
                return C(name)
        self.containers = Containers()


@pytest.fixture
def box(monkeypatch):
    b = Box("llama", "comfy")
    monkeypatch.setattr(utils, "time", SimpleNamespace(
        monotonic=lambda: b.now, time=time.time, sleep=time.sleep))
    utils.forget_containers()
    yield b
    utils.forget_containers()


def names(rows):
    return {c.name: c.status for c in rows}


def test_polls_inside_a_second_cost_docker_nothing(box):
    for _ in range(5):
        utils.container_snapshot(box)
    assert (box.lists, box.inspects) == (1, 0)


def test_state_is_refreshed_without_listing_again(box):
    utils.container_snapshot(box)
    box.live["comfy"] = "exited"
    box.now += 1.1
    assert names(utils.container_snapshot(box)) == {"llama": "running", "comfy": "exited"}
    assert (box.lists, box.inspects) == (1, 2)


def test_a_new_container_is_found_by_the_next_list(box):
    utils.container_snapshot(box)
    box.live["strata"] = "running"
    box.now += utils._CONTAINER_LIST_TTL_S + 0.1
    assert "strata" in names(utils.container_snapshot(box)) and box.lists == 2


def test_a_removed_container_forces_a_list_at_once(box):
    utils.container_snapshot(box)
    del box.live["comfy"]
    box.live["comfy-new"] = "running"
    box.now += 1.1
    assert set(names(utils.container_snapshot(box))) == {"llama", "comfy-new"} and box.lists == 2


def test_fresh_always_lists(box):
    utils.container_snapshot(box)
    box.live["strata"] = "running"
    assert "strata" in names(utils.container_snapshot(box, fresh=True)) and box.lists == 2


def test_another_client_never_sees_this_ones_containers(box):
    utils.container_snapshot(box)
    assert set(names(utils.container_snapshot(Box("other")))) == {"other"}


def test_an_unreachable_docker_raises_and_leaves_nothing_behind(box):
    utils.container_snapshot(box)

    def down(all=False):
        raise DockerException("no socket")
    good, box.containers.list = box.containers.list, down
    with pytest.raises(DockerException):
        utils.container_snapshot(box, fresh=True)
    box.containers.list = good
    assert len(utils.container_snapshot(box)) == 2


def test_the_overview_helpers_share_one_list(box, monkeypatch):
    for mod, attr in ((gpu, "_docker_client"), (backends, "_docker_client"), (gpu_procs, "docker_client")):
        monkeypatch.setattr(mod, attr, lambda: box)
    backends.invalidate_discovery()
    try:
        assert [r["name"] for r in gpu.gpu_holders()] == ["comfy", "llama"]
        assert len(gpu_procs.gpu_capable_containers()) == 2
        assert box.lists == 1
        gpu.gpu_holders(fresh=True)          # what the engine switch asks before it stops anything
        assert box.lists == 2
    finally:
        backends.invalidate_discovery()


def test_stopping_one_shows_on_the_very_next_poll(box, monkeypatch):
    monkeypatch.setattr(gpu_procs, "docker_client", lambda: box)
    utils.container_snapshot(box)
    assert gpu_procs.set_container_running("comfy", start=False)[0]
    assert names(utils.container_snapshot(box))["comfy"] == "exited"


def test_an_images_tag_is_asked_for_once(monkeypatch):
    class C:
        asked = 0
        attrs = {"Image": "sha256:one"}

        @property
        def image(self):
            C.asked += 1
            return type("I", (), {"tags": ["strata:0.2"], "short_id": "sha256:one"})
    monkeypatch.setattr(backends, "_image_tags", {})
    assert [backends._image_tag(C()) for _ in range(4)] == ["strata:0.2"] * 4 and C.asked == 1



def test_configured_gufo_engines_are_included_as_stopped(monkeypatch):
    monkeypatch.setattr(backends, "settings", SimpleNamespace(gufo_engines=lambda: {
        "gufo-engine": "/gufo-compose/engine.yaml",
        "gufo-mistral": "/gufo-compose/mistral.yaml",
    }))
    running = backends.LlamaBackend(
        name="gufo-mistral", found=True, status="running", engine="gufo")

    rows = backends._with_configured_gufo([running])
    by_name = {backend.name: backend for backend in rows}
    assert set(by_name) == {"gufo-engine", "gufo-mistral"}
    assert by_name["gufo-mistral"] is running
    stopped = by_name["gufo-engine"]
    assert stopped.engine == "gufo"
    assert stopped.status == "stopped"
    assert stopped.found is False


def test_not_found_gufo_placeholder_is_not_grouped_as_llama(monkeypatch):
    monkeypatch.setattr(backends, "settings", SimpleNamespace(gufo_engines=lambda: {
        "gufo-engine": "/gufo-compose/engine.yaml",
    }))
    missing = backends.LlamaBackend(name="gufo-engine", found=False, status="not_found")

    [row] = backends._with_configured_gufo([missing])
    assert row.engine == "gufo"
    assert row.status == "stopped"

    stopped = backends.LlamaBackend(
        name="gufo-engine", found=True, status="exited", engine="gufo")
    [row] = backends._with_configured_gufo([stopped])
    assert row.status == "stopped"



def test_gufo_cards_follow_engines_yaml_order(monkeypatch):
    from app.routers import containers

    monkeypatch.setattr(containers, "settings", SimpleNamespace(gufo_engines=lambda: {
        "gufo-engine": "/gufo-compose/engine.yaml",
        "gufo-mistral": "/gufo-compose/mistral.yaml",
    }))
    rows = [
        backends.LlamaBackend(name="gufo-mistral", found=True, status="running", engine="gufo"),
        backends.LlamaBackend(name="gufo-engine", found=False, status="stopped", engine="gufo"),
        backends.LlamaBackend(name="llama-b", found=True, status="running"),
        backends.LlamaBackend(name="llama-a", found=True, status="running"),
    ]

    groups = containers._engine_groups(rows)
    gufo = next(group for group in groups if group["engine"] == "gufo")
    llama = next(group for group in groups if group["engine"] == "llama")
    assert [backend.name for backend in gufo["backends"]] == ["gufo-engine", "gufo-mistral"]
    assert [backend.name for backend in llama["backends"]] == ["llama-b", "llama-a"]
