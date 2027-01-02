"""The gufo recreate helper (app/gufo_recreate.py) against a fake docker client.

No daemon, no production container: the client is a stub that records what recreate asked it to
do, so the identity cross-check, the create-kwargs fidelity, the network/alias handling and the
failure-cleanup path are all characterised exactly.
"""
from __future__ import annotations

import shlex

import pytest

from app import gufo_recreate as gr

NEW_CMD = "serve --host 0.0.0.0 --port 8080 llm --model /models/b.gguf -c 2048"


def _attrs(engine_label="gufo"):
    labels = {"ai-lab.engine": engine_label,
              "com.docker.compose.project": "ix-gufo-engine",
              "com.docker.compose.service": "gufo",
              "com.docker.compose.project.config_files": "/mnt/.ix-apps/rendered/docker-compose.yaml"}
    if engine_label is None:
        labels.pop("ai-lab.engine")
    return {
        "Config": {"Image": "img:latest", "Entrypoint": ["gufo"], "Cmd": ["serve"],
                   "Labels": labels, "Env": ["PATH=/bin"], "User": "1000:1000",
                   "WorkingDir": "/home/gufo", "Tty": False},
        "HostConfig": {"Binds": ["/a:/b:rw"], "Devices": [{"PathOnHost": "/dev/kfd"}],
                       "PortBindings": {"8080/tcp": [{"HostPort": "9941"}]},
                       "RestartPolicy": {"Name": "unless-stopped"}, "SecurityOpt": ["seccomp=unconfined"],
                       "Ulimits": [{"Name": "memlock", "Hard": -1, "Soft": -1}],
                       "GroupAdd": ["video", "render"], "Memory": 103079215104,
                       "NetworkMode": "ix-gufo-engine_default"},
        "NetworkSettings": {"Networks": {"ix-gufo-engine_default": {"Aliases": ["gufo-engine", "gufo"]}}},
    }


class FakeAPI:
    def __init__(self, fail_start=False):
        self.created = None
        self.connected = []
        self.disconnected = []
        self.started = []
        self.removed = []
        self.fail_start = fail_start

    def create_container(self, **kw):
        self.created = kw
        return {"Id": "newcid"}

    def connect_container_to_network(self, cid, net, aliases=None):
        self.connected.append((cid, net, aliases))

    def disconnect_container_from_network(self, cid, net):
        self.disconnected.append((cid, net))

    def start(self, cid):
        if self.fail_start:
            raise RuntimeError("boom")
        self.started.append(cid)

    def remove_container(self, cid, force=False):
        self.removed.append(cid)


class FakeContainer:
    def __init__(self, attrs):
        self.attrs = attrs
        self.stopped = False
        self.removed = False

    def stop(self, timeout=0):
        self.stopped = True

    def remove(self):
        self.removed = True


class FakeContainers:
    def __init__(self, c):
        self.c = c

    def get(self, name):
        return self.c


class FakeClient:
    def __init__(self, attrs, fail_start=False):
        self.container = FakeContainer(attrs)
        self.containers = FakeContainers(self.container)
        self.api = FakeAPI(fail_start=fail_start)


class TestIdentity:
    def test_a_foreign_container_is_refused_before_any_mutation(self):
        client = FakeClient(_attrs(engine_label=None))
        with pytest.raises(gr.GufoRefused):
            gr.recreate(client, "gufo-engine", NEW_CMD)
        assert client.container.stopped is False      # never touched it
        assert client.api.created is None

    def test_the_engine_label_is_the_identity_key(self):
        assert gr.identity_ok(_attrs(), "gufo")
        assert not gr.identity_ok(_attrs(engine_label="other"), "gufo")
        assert not gr.identity_ok(_attrs(engine_label=None), "gufo")


class TestRecreate:
    def test_command_is_swapped_and_config_copied(self):
        client = FakeClient(_attrs())
        cid = gr.recreate(client, "gufo-engine", NEW_CMD)
        assert cid == "newcid"
        kw = client.api.created
        assert kw["command"] == shlex.split(NEW_CMD)
        assert kw["image"] == "img:latest"
        assert kw["entrypoint"] == ["gufo"]
        assert kw["name"] == "gufo-engine"
        assert kw["user"] == "1000:1000"
        assert kw["working_dir"] == "/home/gufo"
        # labels carried across verbatim, including the compose set and the identity label
        assert kw["labels"]["ai-lab.engine"] == "gufo"
        assert kw["labels"]["com.docker.compose.project"] == "ix-gufo-engine"

    def test_host_config_keeps_runtime_and_drops_network_mode(self):
        client = FakeClient(_attrs())
        gr.recreate(client, "gufo-engine", NEW_CMD)
        hc = client.api.created["host_config"]
        assert hc["Binds"] == ["/a:/b:rw"]
        assert hc["Devices"] == [{"PathOnHost": "/dev/kfd"}]
        assert hc["RestartPolicy"] == {"Name": "unless-stopped"}
        assert hc["GroupAdd"] == ["video", "render"]
        assert hc["AutoRemove"] is False
        assert "NetworkMode" not in hc                # re-attached with aliases instead

    def test_network_and_aliases_are_reattached_and_bridge_dropped(self):
        client = FakeClient(_attrs())
        gr.recreate(client, "gufo-engine", NEW_CMD)
        assert client.api.connected == [
            ("newcid", "ix-gufo-engine_default", ["gufo-engine", "gufo"])]
        assert ("newcid", "bridge") in client.api.disconnected
        assert client.api.started == ["newcid"]

    def test_old_container_is_stopped_and_removed_first(self):
        client = FakeClient(_attrs())
        gr.recreate(client, "gufo-engine", NEW_CMD)
        assert client.container.stopped and client.container.removed

    def test_a_start_failure_cleans_up_the_half_built_container(self):
        client = FakeClient(_attrs(), fail_start=True)
        with pytest.raises(gr.GufoRecreateError):
            gr.recreate(client, "gufo-engine", NEW_CMD)
        assert "newcid" in client.api.removed         # best-effort removal
        assert client.api.started == []

    def test_a_missing_container_is_an_error_not_a_refusal(self):
        class Boom:
            def __init__(self):
                self.containers = self
                self.api = FakeAPI()

            def get(self, name):
                raise KeyError(name)
        with pytest.raises(gr.GufoRecreateError):
            gr.recreate(Boom(), "gufo-engine", NEW_CMD)



class TestStopOthers:
    def test_only_other_running_gufo_containers_are_stopped(self):
        target = FakeContainer(_attrs())
        target.name = "gufo-engine"
        target.status = "running"
        other = FakeContainer(_attrs())
        other.name = "gufo-mistral"
        other.status = "running"
        foreign = FakeContainer(_attrs(engine_label=None))
        foreign.name = "unrelated"
        foreign.status = "running"
        already_stopped = FakeContainer(_attrs())
        already_stopped.name = "gufo-old"
        already_stopped.status = "exited"
        client = FakeClient(_attrs())
        client.containers.list = lambda all=False: [target, other, foreign, already_stopped]

        assert gr.stop_others(client, "gufo-engine") == ["gufo-mistral"]
        assert other.stopped
        assert not target.stopped
        assert not foreign.stopped
        assert not already_stopped.stopped