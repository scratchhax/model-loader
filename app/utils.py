from __future__ import annotations

import re
import shlex
import threading
import time

import docker
from docker.errors import DockerException, NotFound


def human_bytes(n: float) -> str:
    step = 1024.0
    n = float(n)
    for unit in ("B", "KB", "MB", "GB", "TB", "PB"):
        if abs(n) < step:
            return f"{int(n)} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= step
    return f"{n:.1f} EB"


_SHARD_RE = re.compile(r"-(\d{5})-of-(\d{5})(?=\.[^.]+$)")


def container_env(attrs: dict | None) -> dict[str, str]:
    """A container's environment as a dict, from docker inspect's Config.Env ("K=V" strings).
    {} for anything that is not an inspect result. Values are stripped; a key with no "=" is skipped."""
    env: dict[str, str] = {}
    try:
        entries = ((attrs or {}).get("Config") or {}).get("Env") or []
    except AttributeError:
        return env
    for entry in entries:
        if isinstance(entry, str) and "=" in entry:
            k, _, v = entry.partition("=")
            env[k.strip()] = v.strip()
    return env


def shard_key(filename: str) -> tuple[str, int | None, int | None]:
    """Return (base_name_without_shard_suffix, part_index, part_total) or (name, None, None)."""
    m = _SHARD_RE.search(filename)
    if not m:
        return filename, None, None
    return _SHARD_RE.sub("", filename), int(m.group(1)), int(m.group(2))


_DOCKER_CLIENT: "docker.DockerClient | None" = None
_DOCKER_CLIENT_OK = 0.0
_DOCKER_LOCK = threading.Lock()


def docker_client() -> "docker.DockerClient | None":
    """One shared docker client for the whole app, not one per call.

    A `docker.from_env()` per call, never closed, leaks a requests.Session and a urllib3 pool on
    every 500 ms-2 s poll. The SDK client is safe to share across threads (the urllib3 pool is
    thread-safe and the session is read-only after construction), and it has to survive a
    dockerd restart, so the cached client is pinged at most once per 5 s and rebuilt when the
    ping fails.

    Returns None when docker is unreachable.
    """
    global _DOCKER_CLIENT, _DOCKER_CLIENT_OK
    with _DOCKER_LOCK:
        now = time.time()
        if _DOCKER_CLIENT is not None and now - _DOCKER_CLIENT_OK < 5.0:
            return _DOCKER_CLIENT
        if _DOCKER_CLIENT is not None:
            try:
                _DOCKER_CLIENT.ping()
                _DOCKER_CLIENT_OK = now
                return _DOCKER_CLIENT
            except DockerException:
                try:
                    _DOCKER_CLIENT.close()
                except Exception:  # noqa: BLE001 - best effort; rebuild regardless
                    pass
        try:
            # from_env() itself round-trips /version, so a fresh client needs no ping.
            _DOCKER_CLIENT = docker.from_env()
            _DOCKER_CLIENT_OK = time.time()
        except DockerException:
            _DOCKER_CLIENT = None
        return _DOCKER_CLIENT


# One picture of the containers, shared by every poll. Docker's LIST call is the expensive one:
# with the containerd image store it costs the daemon 100-130 ms of CPU (20 containers, Docker
# 29), and an open Overview plus a status page asked for it several times a second, which kept
# dockerd and containerd near two whole cores. Inspecting one container by id is nearly free, so
# the list only runs to find containers that are new, and state comes from inspecting each.
_CONTAINER_LIST_TTL_S = 10.0
_CONTAINER_STATE_TTL_S = 1.0
_containers: "tuple[object, float, float, list] | None" = None   # (client, listed, refreshed, rows)
_containers_lock = threading.Lock()


def container_snapshot(client, fresh: bool = False) -> list:
    """Every container, running or not, as the SDK's own objects. Treat them as read-only.

    State is at most _CONTAINER_STATE_TTL_S old. A container created since the last list shows
    up within _CONTAINER_LIST_TTL_S; one that was removed (or recreated, which is a removal)
    forces a new list at once. `fresh` lists now: for a decision to stop or start something,
    never for a poll. Raises what the SDK raises when docker cannot be reached.
    """
    global _containers
    with _containers_lock:
        now = time.monotonic()
        hit = _containers if _containers and _containers[0] is client else None
        if hit and not fresh:
            _, listed, refreshed, rows = hit
            if now - refreshed < _CONTAINER_STATE_TTL_S:
                return list(rows)
            if now - listed < _CONTAINER_LIST_TTL_S:
                try:
                    for c in rows:
                        c.reload()
                    _containers = (client, listed, time.monotonic(), rows)
                    return list(rows)
                except NotFound:
                    pass
        _containers = None
        rows = client.containers.list(all=True)
        done = time.monotonic()
        _containers = (client, done, done, rows)
        return list(rows)


def forget_containers() -> None:
    """The next container_snapshot() lists again. Called after this app starts or stops one."""
    global _containers
    with _containers_lock:
        _containers = None


def timed_shell(cmd: str, seconds: int = 5) -> list[str]:
    """Wrap a shell command for docker exec_run so it cannot hang forever.

    exec_run has no timeout parameter: a wedged nvidia-smi/rocm-smi on a sick
    GPU blocks the read indefinitely, freezing whatever thread asked - the 2 s
    sampler, or worse an event-loop handler. coreutils `timeout` inside the
    container caps it (exit 124, which every caller already treats as "no
    data"); on an image without `timeout` the exec dies at 127 instead.
    Degraded telemetry beats a frozen sampler.
    """
    return ["sh", "-c", f"timeout {seconds} sh -c {shlex.quote(cmd)}"]
