"""Recreate the gufo container so a rewritten ``command:`` takes effect.

A command change needs a RECREATE, not a restart (a plain restart keeps the old Cmd). There is no
compose CLI inside the model-loader container, so this drives the docker socket directly: it copies
the running container's create-time config from ``inspect`` — which is the Docker Engine API's own
shape, so the field names line up — swaps the command, and rebuilds the container with the SAME
name, labels (including the ``com.docker.compose.*`` set, so a later ``compose up`` converges),
network and aliases.

Identity cross-check (decision 6): the compose file's path is NOT a safe identity key here — on
TrueNAS the ``com.docker.compose.project.config_files`` label points at the ix-apps RENDERED stub
(`/mnt/.ix-apps/.../rendered/docker-compose.yaml`, an `include:` of the user compose), not at the
file this app edits, so a path-equality check would always refuse. The stable identity is the
`ai-lab.engine=gufo` label the compose sets itself; recreate refuses any container that does not
carry it.

The docker client is passed in (no top-level `docker` import) so the logic is unit-testable with a
fake client. This module never polls health and never touches the compose file — the router does
the backup/write/health/restore orchestration around it.
"""
from __future__ import annotations

import shlex

__all__ = ["GufoRecreateError", "GufoRefused", "ENGINE_LABEL", "recreate", "stop_others"]

ENGINE_LABEL = "ai-lab.engine"

# HostConfig fields worth carrying across a recreate. Anything runtime-only (ContainerIDFile,
# Networks, Annotations, ...) is left out; AutoRemove is forced False so the container persists.
_HC_KEEP = [
    "Binds", "Devices", "PortBindings", "RestartPolicy", "SecurityOpt", "Ulimits", "GroupAdd",
    "Memory", "MemorySwap", "MemoryReservation", "ShmSize", "Privileged", "CapAdd", "CapDrop",
    "PidMode", "IpcMode", "UsernsMode", "ExtraHosts", "Dns", "DnsOptions", "DnsSearch",
    "LogConfig", "ReadonlyRootfs", "Sysctls", "Tmpfs", "Cgroup", "Cgroupns", "CpuShares",
    "CpusetCpus", "CpusetMems", "NanoCpus", "BlkioConfig", "OomScoreAdj",
    "PidsLimit", "StorageOpt", "Isolation", "NetworkMode",
]


class GufoRecreateError(RuntimeError):
    """The recreate could not be completed."""


class GufoRefused(GufoRecreateError):
    """The target is not the gufo engine this app owns; refusing to touch it."""


def _get(client, name: str):
    try:
        return client.containers.get(name)
    except Exception as e:  # noqa: BLE001 - docker SDK raises several NotFound shapes
        raise GufoRecreateError(f"container {name!r} not found: {e}") from e


def identity_ok(attrs: dict, engine_label: str) -> bool:
    labels = ((attrs.get("Config") or {}).get("Labels") or {})
    return labels.get(ENGINE_LABEL) == engine_label


def _host_config(attrs: dict) -> dict:
    hc = attrs.get("HostConfig") or {}
    out: dict = {}
    for k in _HC_KEEP:
        if k == "NetworkMode":
            continue                            # networks are re-attached with aliases below
        if k in hc and hc[k] not in (None, [], {}, ""):
            out[k] = hc[k]
    out["AutoRemove"] = False
    return out


def _networks(attrs: dict) -> list[tuple[str, list]]:
    nets = (attrs.get("NetworkSettings") or {}).get("Networks") or {}
    return [(name, (info or {}).get("Aliases") or []) for name, info in nets.items()]


def recreate(client, name: str, new_command: str, engine_label: str = "gufo",
             stop_timeout: int = 15) -> str:
    """Rebuild ``name`` with ``new_command``; returns the new container id.

    Raises GufoRefused if the container is not the gufo engine, GufoRecreateError on any docker
    failure. On a post-removal failure the half-built container is removed best-effort so a retry
    starts clean.
    """
    c = _get(client, name)
    attrs = c.attrs or {}
    if not identity_ok(attrs, engine_label):
        raise GufoRefused(
            f"container {name!r} lacks label {ENGINE_LABEL}={engine_label!r}; "
            f"refusing to recreate something this app does not own")
    cfg = attrs.get("Config") or {}
    hc = _host_config(attrs)
    nets = _networks(attrs)
    labels = cfg.get("Labels") or {}

    try:
        c.stop(timeout=stop_timeout)
    except Exception:  # noqa: BLE001 - already stopped is fine
        pass
    try:
        c.remove()
    except Exception as e:  # noqa: BLE001
        raise GufoRecreateError(f"could not remove {name!r}: {e}") from e

    try:
        cid = client.api.create_container(
            image=cfg.get("Image"),
            command=shlex.split(new_command),
            entrypoint=cfg.get("Entrypoint"),
            name=name,
            labels=labels,
            environment=cfg.get("Env"),
            user=cfg.get("User"),
            working_dir=cfg.get("WorkingDir"),
            tty=bool(cfg.get("Tty")),
            host_config=hc,
        )["Id"]
    except Exception as e:  # noqa: BLE001
        raise GufoRecreateError(f"could not create {name!r}: {e}") from e

    try:
        for net_name, aliases in nets:
            client.api.connect_container_to_network(cid, net_name, aliases=aliases or None)
        if nets:
            # create() without a network_mode lands on the default bridge; drop it so the rebuilt
            # container is on exactly the networks it was before.
            try:
                client.api.disconnect_container_from_network(cid, "bridge")
            except Exception:  # noqa: BLE001 - not on bridge (or already gone) is fine
                pass
        client.api.start(cid)
    except Exception as e:  # noqa: BLE001
        try:
            client.api.remove_container(cid, force=True)
        except Exception:  # noqa: BLE001
            pass
        raise GufoRecreateError(f"could not start recreated {name!r}: {e}") from e
    return cid


def stop_others(client, keep: str, engine_label: str = "gufo",
                stop_timeout: int = 15) -> list[str]:
    """Stop every other running container with this app's gufo identity label."""
    try:
        containers = client.containers.list(all=True)
    except Exception as e:  # noqa: BLE001
        raise GufoRecreateError(f"could not list containers: {e}") from e
    stopped = []
    for container in containers:
        attrs = container.attrs or {}
        name = getattr(container, "name", "") or (attrs.get("Name") or "").lstrip("/")
        if not name or name == keep or not identity_ok(attrs, engine_label):
            continue
        if getattr(container, "status", "running") != "running":
            continue
        try:
            container.stop(timeout=stop_timeout)
        except Exception as e:  # noqa: BLE001
            raise GufoRecreateError(f"could not stop {name!r}: {e}") from e
        stopped.append(name)
    return stopped