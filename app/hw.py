from __future__ import annotations

import json
import os
import re
import shutil
import threading
import time
from collections import deque
from pathlib import Path
from dataclasses import dataclass, field, replace

import docker
from docker.errors import DockerException, NotFound

from .config import settings
from .utils import docker_client, timed_shell


@dataclass
class GpuCard:
    """One physical GPU. Kept alongside the aggregate because the aggregate hides the
    thing that actually matters on a layer-split multi-GPU box: pooled VRAM can look
    roomy while ONE card is full. Non-split allocations (mmproj, compute buffers,
    cuBLAS workspace) land on the main GPU, so OOMs are routinely device-specific."""
    index: int
    name: str
    util_pct: float
    vram_used_gb: float
    vram_total_gb: float
    temp_c: float
    power_w: float
    # The enforced board power limit, when the driver reports one. Worth carrying: a capped card
    # sitting at its limit and an uncapped card coasting look identical as a bare wattage, and it
    # also gives the sampler a ceiling to sanity-check readings against.
    power_cap_w: float = 0.0
    fan_pct: float = 0.0     # 0 when the card does not report a fan, or reports it as stopped
    fan_rpm: float = 0.0
    # How busy the card's OWN memory controller is (amdgpu's mem_busy_percent, NVIDIA's
    # utilization.memory). Deliberately labelled VRAM busy rather than "memory": it counts the
    # link between the GPU and its VRAM chips, NOT the PCIe path to host RAM - there is no
    # PCIe byte counter anywhere on this stack, so nothing here claims to know that.
    mem_busy_pct: float = 0.0
    # PCI bus id, on NVIDIA. A container given one card numbers it 0 whichever card it is, so
    # the bus is the only thing that says which of the HOST's cards this reading describes.
    bus: str = ""

    @property
    def vram_free_gb(self) -> float:
        return round(max(0.0, self.vram_total_gb - self.vram_used_gb), 2)

    @property
    def vram_pct(self) -> float:
        return round(100.0 * self.vram_used_gb / self.vram_total_gb, 1) if self.vram_total_gb else 0.0


@dataclass
class GpuStats:
    vendor: str
    name: str
    util_pct: float
    vram_used_gb: float
    vram_total_gb: float
    temp_c: float
    power_w: float
    power_cap_w: float = 0.0   # sum of the cards' caps, 0 when none of them report one
    gpu_count: int = 1
    cards: list[GpuCard] = field(default_factory=list)  # per-device detail


@dataclass
class HistoryPoint:
    ts: float
    gpu_util: float
    vram_used_gb: float
    cpu_pct: float
    mem_used_gb: float
    per_gpu_util: list[float] = field(default_factory=list)
    per_gpu_vram_used_gb: list[float] = field(default_factory=list)


@dataclass
class ContainerRuntimeStats:
    cpu_pct: float
    mem_used_gb: float
    mem_limit_gb: float
    # For backends whose model does not live on a GPU: the model is mmap'd, so container RSS
    # (which subtracts cache, correctly for its own purposes) reads megabytes for a model
    # measured in tens of gigabytes. These two come from /proc inside the container and are
    # what the live RAM meter needs. 0 when no process holds the loaded model.
    proc_rss_gb: float = 0.0        # RSS of the llama-server process that loaded the model
    model_resident_gb: float = 0.0  # resident share of the GGUF's own mmap (part of the RSS)


@dataclass
class BackendStats:
    ok: bool
    error: str | None = None
    gpu: GpuStats | None = None
    container: ContainerRuntimeStats | None = None


_CACHE: dict[str, BackendStats] = {}
# Rolling in-memory history for sparklines. 450 samples at the 2s interval = 15 minutes.
# Deliberately not persisted: this is a live view, not telemetry, and a bounded deque
# per backend costs a few KB and can never grow without limit.
_HISTORY_MAXLEN = 450
_HISTORY: dict[str, deque] = {}
_SAMPLE_INTERVAL_S = 1.0   # rocm-smi/nvidia-smi through docker exec costs ~90 ms, so 1 s is
                           # a ~9% duty cycle - cheap enough for a live readout, and the
                           # dashboard cannot show anything fresher than this.

# Container CPU%/RSS is read on its own thread because Docker's stats endpoint blocks for ~2 s
# per container while it derives CPU% from two samples, and sharing the 1 s tick would delay
# every GPU figure on the page by seconds. Nothing needs RSS at 1 Hz.
_RUNTIME_INTERVAL_S = 2.0
_RUNTIME_MAX_AGE_S = 20.0
_RUNTIME_CACHE: dict[str, tuple[float, "ContainerRuntimeStats | None"]] = {}
_VENDOR_CACHE: dict[str, str] = {}
_LOCK = threading.Lock()
_sampler_started = False


def _client() -> docker.DockerClient | None:
    # Shared app-wide client; a docker.from_env() per call leaked on every 2 s sample.
    return docker_client()


def _detect_vendor(container) -> str:
    with _LOCK:
        cached = _VENDOR_CACHE.get(container.name)
        if cached:
            return cached
    image = ""
    try:
        image = ((container.image.tags or [container.image.short_id]) or [""])[0].lower()
    except DockerException:
        pass
    # Vendor decides which probe to run, and it is read off the image tag because that is
    # the only thing available without exec'ing into a container that may not be running.
    if "rocm" in image or "hip" in image:
        vendor = "amd"
    elif "cuda" in image or "nvidia" in image:
        vendor = "nvidia"
    elif "vulkan" in image:
        # Vulkan is a rendering API, not a vendor: the card underneath may be AMD, NVIDIA or
        # Intel, and the image ships neither rocm-smi nor nvidia-smi as a rule. Treated as its
        # own case so it can try both probes and then degrade to a declared VRAM figure,
        # rather than falling into "unknown" and reporting no GPU at all.
        vendor = "vulkan"
    else:
        # An image whose name says nothing about its GPU stack is known by the devices it was
        # given: /dev/kfd is AMD, an NVIDIA device or a GPU request is NVIDIA. Without this, an
        # engine like that holding both cards drew no card panels and "GPUs 0 W" at the wall
        # while it generated (the same trap backends._vendor_from_devices fixed in #164).
        host = (getattr(container, "attrs", None) or {}).get("HostConfig") or {}
        devices = [str((d or {}).get("PathOnHost") or "") for d in host.get("Devices") or []]
        if "/dev/kfd" in devices:
            vendor = "amd"
        elif any(d.startswith("/dev/nvidia") for d in devices) or host.get("DeviceRequests"):
            vendor = "nvidia"
        else:
            vendor = "unknown"
    with _LOCK:
        _VENDOR_CACHE[container.name] = vendor
    return vendor


def _read_nvidia(container) -> GpuStats | None:
    """Read NVIDIA GPU stats. When a container sees N GPUs, aggregate:
       - util: average across cards
       - VRAM used / total: sum
       - temperature: max (hottest card sets the throttle)
       - power: sum
       - name: shown as "N × <name>" if all same, else "<name>+<name>+..."
    """
    cmd = (
        "nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total,"
        "temperature.gpu,power.draw,name,fan.speed,power.limit,pci.bus_id,utilization.memory "
        "--format=csv,noheader,nounits"
    )
    try:
        r = container.exec_run(timed_shell(cmd), demux=False)
    except DockerException:
        return None
    if r.exit_code != 0:
        return None
    try:
        lines = [ln for ln in r.output.decode(errors="replace").strip().splitlines() if ln.strip()]
        if not lines:
            return None
        utils, mems_used, mems_total, temps, powers, names = [], [], [], [], [], []
        cards: list[GpuCard] = []
        for line in lines:
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 5:
                continue
            utils.append(float(parts[0]))
            mems_used.append(float(parts[1]))
            mems_total.append(float(parts[2]))
            temps.append(float(parts[3]))
            powers.append(float(parts[4]))
            names.append(parts[5] if len(parts) > 5 else "GPU")
            # fan.speed is "[N/A]" on cards without a controllable fan (datacentre parts,
            # some laptops), so it is parsed leniently rather than trusted.
            try:
                fan_pct = float(parts[6]) if len(parts) > 6 else 0.0
            except ValueError:
                fan_pct = 0.0
            # power.limit reads "[N/A]" where the board exposes no limit.
            try:
                power_cap = float(parts[7]) if len(parts) > 7 else 0.0
            except ValueError:
                power_cap = 0.0
            # utilization.memory is the card's own memory-controller busy %, and reads "[N/A]"
            # on some drivers - parsed leniently, like the fan and the cap above it.
            try:
                mem_busy = float(parts[9]) if len(parts) > 9 else 0.0
            except ValueError:
                mem_busy = 0.0
            cards.append(GpuCard(
                index=len(cards), name=names[-1],
                util_pct=utils[-1],
                vram_used_gb=round(mems_used[-1] / 1024.0, 2),
                vram_total_gb=round(mems_total[-1] / 1024.0, 2),
                temp_c=temps[-1], power_w=powers[-1], power_cap_w=power_cap,
                fan_pct=fan_pct, bus=parts[8] if len(parts) > 8 else "",
                mem_busy_pct=mem_busy,
            ))
        if not utils:
            return None
        # name: "N × X" when homogeneous, else joined
        if len(set(names)) == 1:
            display_name = f"{len(names)} × {names[0]}" if len(names) > 1 else names[0]
        else:
            display_name = " + ".join(names)
        return GpuStats(
            vendor="nvidia",
            name=display_name,
            util_pct=round(sum(utils) / len(utils), 1),
            vram_used_gb=round(sum(mems_used) / 1024.0, 1),
            vram_total_gb=round(sum(mems_total) / 1024.0, 1),
            temp_c=max(temps),
            power_w=round(sum(powers), 1),
            power_cap_w=round(sum(c.power_cap_w for c in cards), 1),
            gpu_count=len(utils),
            cards=cards,
        )
    except (ValueError, IndexError):
        return None


def _read_vulkan(container, container_name: str) -> GpuStats | None:
    """Best-effort stats for a Vulkan backend.

    Vulkan says nothing about the vendor underneath, and the llama.cpp Vulkan image carries
    no vendor SMI tool, so there is usually nothing to query. Order of attempts:

      1. rocm-smi, then nvidia-smi — occasionally present on images built on a vendor base,
         and if either answers we get real utilisation for free.
      2. The GPU_VRAM declaration. No utilisation, temperature or power, but it makes
         vram_total_gb non-zero, which is the number Autoconfig actually needs. Without it
         Autoconfig sees a 0 GB budget and reports "doesn't fit at any context" for every
         model, which reads as a broken app rather than a missing setting.

    Returns None only when we have neither a probe nor a declared size — the caller then
    surfaces the "declare GPU_VRAM" message instead of silently showing nothing.
    """
    probed = _read_amd(container, container_name) or _read_nvidia(container)
    if probed is not None:
        return replace(probed, vendor="vulkan")

    declared = float(settings.gpu_vram_map.get(container_name, 0) or 0)
    if declared <= 0:
        return None
    return GpuStats(
        vendor="vulkan",
        name="Vulkan device (no SMI tool in image — VRAM from GPU_VRAM)",
        util_pct=0.0,
        vram_used_gb=0.0,
        vram_total_gb=round(declared, 1),
        temp_c=0.0,
        power_w=0.0,
    )


def _amd_num(card: dict, include: tuple[str, ...], exclude: tuple[str, ...] = ()) -> float:
    """First numeric value in a rocm-smi card dict whose key matches, or 0.0.

    Keys are matched by substring rather than spelled out because rocm-smi renames them between
    releases: power has been "Average Graphics Package Power (W)" and "Current Socket Graphics
    Package Power (W)", and VRAM totals have moved between --showmemuse and --showmeminfo. A
    literal lookup silently returns zero on the wrong version, which then reads as "this backend
    has no VRAM" and stops autoconfig dead.
    """
    for key, val in card.items():
        k = key.lower()
        if all(n in k for n in include) and not any(x in k for x in exclude):
            try:
                return float(str(val).strip())
            except (TypeError, ValueError):
                continue
    return 0.0


def _amd_name(card_key: str, card: dict) -> str:
    """A useful label for an AMD card, with its ISA when the marketing name is vague.

    rocm-smi reports "AMD Radeon Graphics" for anything its PCI-ID table predates - on this rig
    that is a pair of Radeon AI PRO R9700s, which the container's older ROCm userspace does not
    recognise even though the host's newer amd-smi does. The gfx target is the more useful fact
    anyway: gfx1201 is what decides whether a ROCm build has kernels for the card at all.
    """
    name = ""
    for key in ("Card Series", "Card Model", "Device Name", "Card SKU", "Market Name"):
        v = str(card.get(key) or "").strip()
        if v and v.lower() not in ("n/a", "unknown"):
            name = v
            break
    gfx = str(card.get("GFX Version") or "").strip()
    if gfx and gfx.lower() not in ("n/a", "unknown"):
        return f"{name} ({gfx})" if name else gfx
    return name or card_key


def _read_amd_power(container) -> dict[str, tuple[float, float]]:
    """{card key: (draw W, cap W)} from a rocm-smi call that asks for nothing else.

    Power has to be read on its own. "Average Graphics Package Power" averages over the interval
    since the previous read, so it depends on when in the invocation each card is sampled:
    bundled behind the other --show flags, two evenly loaded cards read as far apart as 63/302 W
    while --showpower alone gave 152/153 W, matching hwmon. The pair total stays right either
    way, which is the tell for a timing artefact rather than a bad sensor.

    Returns {} if the call fails, and the caller falls back to the bundled figures.
    """
    try:
        r = container.exec_run(timed_shell("rocm-smi --showpower --showmaxpower --json"), demux=False)
    except DockerException:
        return {}
    if r.exit_code != 0:
        return {}
    try:
        parsed = json.loads(r.output.decode(errors="replace"))
    except (json.JSONDecodeError, UnicodeDecodeError):
        return {}
    if not isinstance(parsed, dict):
        return {}
    out: dict[str, tuple[float, float]] = {}
    for key, card in parsed.items():
        if not isinstance(card, dict):
            continue
        draw = _amd_num(card, ("power",), exclude=("cap", "limit", "max"))
        cap = _amd_num(card, ("power", "max")) or _amd_num(card, ("power", "cap"))
        if draw or cap:
            out[key] = (draw, cap)
    return out


# The amdgpu driver publishes per-card telemetry in sysfs, world-readable from any container,
# this one included, with no /dev/kfd and no ROCm. It is the first source because the rocm-smi
# route needs a running GPU container that ships rocm-smi, and none does while Strata 0.2 holds
# the cards (its image has no ROCm tools, and the other engines' containers are stopped then).
_SYSFS_DRM = "/sys/class/drm"

# PCI device id -> name. The driver exposes no marketing name for these cards (product_name is
# absent), and rocm-smi's own table called them "AMD Radeon Graphics".
_AMD_DEVICE_NAMES = {0x7551: "AMD Radeon AI PRO R9700"}


def _sysfs_num(path, scale: float = 1.0) -> float:
    try:
        with open(path, encoding="ascii") as f:
            return float(f.read().strip()) / scale
    except (OSError, ValueError):
        return 0.0


def _read_amd_sysfs(root: str = _SYSFS_DRM) -> GpuStats | None:
    """Per-card AMD stats from /sys/class/drm/card*/device, or None when there are no AMD cards.

    ORDERED BY PCI ADDRESS, not by drm card number, because that is the order HIP and the engines
    number the cards in, and every per-card figure on the page is matched to theirs. The drm numbers
    do not follow it here: card0 is 0000:08:00.0 (behind the chipset, the slow link) and card2 is
    0000:03:00.0 (on the CPU's lanes); the engines call them card 1 and card 0, and Strata's own
    PCIe probe (19.1 vs 6.6 GB/s) and the expert-load timings (0.19 vs 1.07 ms an expert) agree
    on which is which.
    Displays and the iGPU (no mem_info_vram_total) are skipped.
    """
    import glob
    import os
    devs: dict[str, str] = {}
    for card in glob.glob(os.path.join(root, "card[0-9]*")):
        if "-" in os.path.basename(card):
            continue                                    # a connector (card0-DP-5), not a device
        dev = os.path.join(card, "device")
        try:
            with open(os.path.join(dev, "vendor"), encoding="ascii") as f:
                if f.read().strip() != "0x1002":
                    continue
        except OSError:
            continue
        if not os.path.exists(os.path.join(dev, "mem_info_vram_total")):
            continue
        devs[os.path.basename(os.path.realpath(dev))] = dev
    if not devs:
        return None
    cards: list[GpuCard] = []
    for i, pci in enumerate(sorted(devs)):
        dev = devs[pci]
        hw = next(iter(sorted(glob.glob(os.path.join(dev, "hwmon", "hwmon*")))), "")
        power = _sysfs_num(os.path.join(hw, "power1_average"), 1e6) if hw else 0.0
        if not power and hw:
            power = _sysfs_num(os.path.join(hw, "power1_input"), 1e6)
        try:
            with open(os.path.join(dev, "device"), encoding="ascii") as f:
                dev_id = int(f.read().strip(), 16)
        except (OSError, ValueError):
            dev_id = 0
        cards.append(GpuCard(
            index=i,
            name=_AMD_DEVICE_NAMES.get(dev_id, f"AMD Radeon (0x{dev_id:04x})" if dev_id else "AMD Radeon"),
            util_pct=_sysfs_num(os.path.join(dev, "gpu_busy_percent")),
            vram_used_gb=round(_sysfs_num(os.path.join(dev, "mem_info_vram_used"), 1024 ** 3), 2),
            vram_total_gb=round(_sysfs_num(os.path.join(dev, "mem_info_vram_total"), 1024 ** 3), 2),
            temp_c=_sysfs_num(os.path.join(hw, "temp1_input"), 1000) if hw else 0.0,
            power_w=round(power, 1),
            power_cap_w=round(_sysfs_num(os.path.join(hw, "power1_cap"), 1e6), 1) if hw else 0.0,
            # pwm1 is 0-255; rocm-smi's "Fan speed (%)" is the same figure as a percentage
            fan_pct=round(_sysfs_num(os.path.join(hw, "pwm1")) * 100.0 / 255.0, 1) if hw else 0.0,
            fan_rpm=_sysfs_num(os.path.join(hw, "fan1_input")) if hw else 0.0,
            mem_busy_pct=_sysfs_num(os.path.join(dev, "mem_busy_percent")),
        ))
    names = [c.name for c in cards]
    display = (f"{len(names)} × {names[0]}" if len(set(names)) == 1 and len(names) > 1
               else (names[0] if len(names) == 1 else " + ".join(names)))
    return GpuStats(
        vendor="amd",
        name=display,
        util_pct=round(sum(c.util_pct for c in cards) / len(cards), 1),
        vram_used_gb=round(sum(c.vram_used_gb for c in cards), 1),
        vram_total_gb=round(sum(c.vram_total_gb for c in cards), 1),
        temp_c=max(c.temp_c for c in cards),
        power_w=round(sum(c.power_w for c in cards), 1),
        power_cap_w=round(sum(c.power_cap_w for c in cards), 1),
        gpu_count=len(cards),
        cards=cards,
    )


def _read_amd(container, container_name: str) -> GpuStats | None:
    """Per-card AMD stats, aggregated the same way as NVIDIA.

    Reads EVERY card, not just the first. The earlier version took `next(iter(data.items()))`
    and sourced VRAM only from the GPU_VRAM override, so on a two-card ROCm box the sampler
    reported one device and no per-card capacities - which quietly disables the per-card fit
    check in autoconfig. That check is the thing standing between a config that clears the
    pooled budget and one that OOMs a single device, so on AMD the most dangerous class of
    mis-sizing was invisible.

    VRAM comes from the hardware when rocm-smi reports it, and falls back to the GPU_VRAM
    override (split across the cards) only when it does not.
    """
    # --showmeminfo gives byte-accurate totals; the rest are cheap. Older rocm-smi builds reject
    # unknown flags outright, so fall back to the minimal set it has always understood.
    cmds = (
        "rocm-smi --showid --showproductname --showuse --showmemuse "
        "--showmeminfo vram --showtemp --showpower --showmaxpower --showfan --json",
        "rocm-smi --showuse --showmemuse --showtemp --showpower --json",
    )
    data: dict | None = None
    for cmd in cmds:
        try:
            r = container.exec_run(timed_shell(cmd), demux=False)
        except DockerException:
            return None
        if r.exit_code != 0:
            continue
        try:
            parsed = json.loads(r.output.decode(errors="replace"))
        except (json.JSONDecodeError, UnicodeDecodeError):
            continue
        if isinstance(parsed, dict) and parsed:
            data = parsed
            break
    if not data:
        return None

    # rocm-smi keys cards as "card0", "card1", ...; sort numerically so device order is stable.
    def _idx(key: str) -> int:
        digits = "".join(ch for ch in key if ch.isdigit())
        return int(digits) if digits else 0

    items = sorted(((k, v) for k, v in data.items() if isinstance(v, dict)), key=lambda kv: _idx(kv[0]))
    if not items:
        return None

    # Power comes from its own call; the bundled figures below are only a fallback.
    power_by_card = _read_amd_power(container)

    env_total = float(settings.gpu_vram_map.get(container_name, 0) or 0.0)
    per_card_env = (env_total / len(items)) if env_total else 0.0

    cards: list[GpuCard] = []
    for i, (card_key, card) in enumerate(items):
        total_b = _amd_num(card, ("vram", "total"), exclude=("used", "%"))
        used_b = _amd_num(card, ("vram", "used"))
        total_gb = round(total_b / (1024 ** 3), 2) if total_b else round(per_card_env, 2)
        used_gb = round(used_b / (1024 ** 3), 2) if used_b else 0.0
        if not used_gb:
            # No byte figure: derive from the percentage this build does report.
            pct = _amd_num(card, ("vram", "%"))
            used_gb = round(total_gb * pct / 100.0, 2) if (pct and total_gb) else 0.0
        util = _amd_num(card, ("gpu use",)) or _amd_num(card, ("gfx", "activity"))
        temp = _amd_num(card, ("temperature", "edge")) or _amd_num(card, ("temperature", "junction"))
        # "Max Graphics Package Power (W)" tracks the enforced cap, not the board's rating: it
        # reads 210 on these cards after amd-smi caps them down from 300.
        power, power_cap = power_by_card.get(
            card_key,
            (_amd_num(card, ("power",), exclude=("cap", "limit", "max")),
             _amd_num(card, ("power", "max")) or _amd_num(card, ("power", "cap"))),
        )
        # "Fan speed (level)" is a raw PWM value (0-255) and would read as 102%, so the percent
        # key is matched explicitly and the level excluded.
        fan_pct = _amd_num(card, ("fan", "%"), exclude=("level",))
        fan_rpm = _amd_num(card, ("fan", "rpm"))
        cards.append(GpuCard(index=i, name=_amd_name(card_key, card), util_pct=util,
                             vram_used_gb=used_gb, vram_total_gb=total_gb,
                             temp_c=temp, power_w=power, power_cap_w=power_cap,
                             fan_pct=fan_pct, fan_rpm=fan_rpm))

    names = [c.name for c in cards]
    display = (f"{len(names)} × {names[0]}" if len(set(names)) == 1 and len(names) > 1
               else (names[0] if len(names) == 1 else " + ".join(names)))
    return GpuStats(
        vendor="amd",
        name=display,
        util_pct=round(sum(c.util_pct for c in cards) / len(cards), 1),
        vram_used_gb=round(sum(c.vram_used_gb for c in cards), 1),
        vram_total_gb=round(sum(c.vram_total_gb for c in cards), 1),
        temp_c=max(c.temp_c for c in cards),
        power_w=round(sum(c.power_w for c in cards), 1),
        power_cap_w=round(sum(c.power_cap_w for c in cards), 1),
        gpu_count=len(cards),
        cards=cards,
    )


def _model_proc_mem(container) -> tuple[float, float]:
    """(process RSS GiB, resident share of the model file's mmap GiB), or (0.0, 0.0).

    The CPU meter needs exactly these two numbers and nothing else carries them. llama.cpp
    mmaps GGUFs by default, so the weights live in the page cache: container RSS reads
    megabytes for a model measured in tens of gigabytes, and there is no GPU to charge them
    to. /proc is the only view that separates the model's own resident pages (file-backed,
    evictable, shared with anyone else mapping the same file) from the process's anonymous
    memory (KV, compute buffers, allocator).

    The process is found by matching the model PATH in its cmdline rather than by pgrep on
    a name: the router's children each carry the path they loaded, the router itself does
    not, and the image's process layout is not something to assume. smaps sums the Rss of
    every mapping of that exact path; several matches are summed (an identical model in two
    respawns is not a thing, but two instances of it is).
    """
    from . import db  # late import: db is sqlite-only, but hw must not grow a dependency on it at load
    path = (db.latest_server_config(container.name).get("model_path") or "").strip()
    if not path or not path.startswith("/"):
        return 0.0, 0.0
    q = path.replace("'", "'\\''")
    cmd = """m='%s'; rss=0; mm=0; \
for d in /proc/[0-9]*; do \
if tr '\\0' '\\n' < "$d/cmdline" 2>/dev/null | grep -qxF -- "$m"; then \
r=$(awk '/^Rss:/{s+=$2}END{print s+0}' "$d/smaps_rollup" 2>/dev/null) || r=; \
[ -n "$r" ] || continue; \
f=$(awk -v m="$m" '/^[0-9a-f]/{cur=0;n="";for(i=6;i<=NF;i++)n=n (i>6?" ":"") $i;if(n==m)cur=1}/^Rss:/{if(cur)t+=$2+0}END{print t+0}' "$d/smaps" 2>/dev/null) || f=0; \
rss=$((rss + r)); mm=$((mm + f)); \
fi; done; \
[ "$rss" -gt 0 ] && echo "$rss $mm" """ % q
    try:
        # sh -c, not the bare string: the SDK shlex-splits strings and execs them with no
        # shell, which turns redirections and $() into argv and dies at 127. Generous
        # timeout: smaps of a 30 GB process is the slowest read in this module.
        r = container.exec_run(timed_shell(cmd, 15), demux=False)
    except DockerException:
        return 0.0, 0.0
    if r.exit_code != 0:
        return 0.0, 0.0
    try:
        rss_kb, mm_kb = r.output.decode(errors="replace").split()[-2:]
        rss = round(int(rss_kb) / (1024 ** 2), 2)
        mm = round(int(mm_kb) / (1024 ** 2), 2)
        return (rss, min(mm, rss))
    except (ValueError, IndexError):
        return 0.0, 0.0


def _read_container_runtime(container) -> ContainerRuntimeStats | None:
    try:
        s = container.stats(stream=False)
    except DockerException:
        return None
    try:
        cpu = s.get("cpu_stats") or {}
        pre = s.get("precpu_stats") or {}
        cpu_delta = (cpu.get("cpu_usage") or {}).get("total_usage", 0) - (pre.get("cpu_usage") or {}).get("total_usage", 0)
        sys_delta = cpu.get("system_cpu_usage", 0) - pre.get("system_cpu_usage", 0)
        percpu = (cpu.get("cpu_usage") or {}).get("percpu_usage") or []
        online = cpu.get("online_cpus") or len(percpu) or 1
        cpu_pct = (cpu_delta / sys_delta) * online * 100.0 if sys_delta > 0 else 0.0

        mem = s.get("memory_stats") or {}
        stats_sub = mem.get("stats") or {}
        cache_bytes = int(stats_sub.get("cache") or stats_sub.get("inactive_file") or 0)
        mem_used = max(0, int(mem.get("usage", 0)) - cache_bytes)
        mem_limit = int(mem.get("limit") or 0)
        out = ContainerRuntimeStats(
            cpu_pct=round(cpu_pct, 1),
            mem_used_gb=round(mem_used / (1024 ** 3), 2),
            mem_limit_gb=round(mem_limit / (1024 ** 3), 1) if mem_limit else 0.0,
        )
        # The /proc probe rides this thread rather than the 1 s GPU tick: it is only read for
        # the RAM meter, and nothing needs a model's resident-set at 1 Hz. Cheap either way -
        # a handful of file reads per matching pid, no tool call.
        out.proc_rss_gb, out.model_resident_gb = _model_proc_mem(container)
        return out
    except (KeyError, TypeError, ZeroDivisionError, ValueError):
        return None


# Per-card raw power samples, keyed (container, card index), newest last. Three of them, spanning
# ~3 s at the sampler's 1 s tick: see _clean_card_power for the measurements behind that.
_POWER_SAMPLES: dict[tuple[str, int], list[float]] = {}
_POWER_WINDOW = 3


def _clean_card_power(name: str, cards: list[GpuCard]) -> None:
    """Replace each card's raw power sample with a median of recent ones, in place.

    A guard for the sensor itself; reading power on its own (_read_amd_power) removes most bad
    readings. Both available sources overshoot the enforced cap sometimes, and the one that
    looks most trustworthy is not. Pooled over 36 steady-load samples against a 210 W cap:

        hwmon power1_average (what nvtop shows)   sd 87.9 W   median 148 W   29/72 over cap
        rocm-smi --showpower, raw                 sd 21.5 W   median 154 W    2/72 over cap
        rocm-smi --showpower, median of 3         sd  4.7 W   median 154 W    0/72 over cap

    The two sensors agree on the answer (pair total 305 vs 308 W) and disagree on the noise.

    A median rather than an average, because the errors are impulses. Width 3 rather than 5:
    the extra samples buy about 1 W of jitter and cost a second of lag. And no discarding of
    over-cap readings: the excursions come in mirrored pairs, so dropping only the high half
    can only read low.
    """
    for c in cards:
        key = (name, c.index)
        with _LOCK:   # the sampler's prune block pops keys from this dict too
            window = _POWER_SAMPLES.setdefault(key, [])
            window.append(c.power_w)
            del window[:-_POWER_WINDOW]
            c.power_w = round(sorted(window)[len(window) // 2], 1)


def _collect(name: str) -> BackendStats:
    client = _client()
    if client is None:
        return BackendStats(ok=False, error="docker unreachable")
    try:
        c = client.containers.get(name)
    except NotFound:
        return BackendStats(ok=False, error="container not found")
    except DockerException as e:
        return BackendStats(ok=False, error=f"{type(e).__name__}: {e}")

    if c.status != "running":
        return BackendStats(ok=False, error=f"container is {c.status}")

    vendor = _detect_vendor(c)
    if vendor == "nvidia":
        gpu = _read_nvidia(c)
    elif vendor == "amd":
        # sysfs first: no docker exec (~90 ms), and no need for the container to ship rocm-smi
        gpu = _read_amd_sysfs() or _read_amd(c, name)
    elif vendor == "vulkan":
        gpu = _read_vulkan(c, name)
    else:
        gpu = None
    if gpu and gpu.cards:
        _clean_card_power(name, gpu.cards)
        # The pooled figure is what the wall estimate sums, so it has to follow the cards.
        gpu.power_w = round(sum(card.power_w for card in gpu.cards), 1)
        gpu.power_cap_w = round(sum(card.power_cap_w for card in gpu.cards), 1)
    # Whatever the runtime thread last published. Not read inline: that call takes ~2 s.
    with _LOCK:
        entry = _RUNTIME_CACHE.get(name)
    cont = entry[1] if entry and (time.time() - entry[0]) <= _RUNTIME_MAX_AGE_S else None
    return BackendStats(ok=True, gpu=gpu, container=cont)


def gpu_count_for(name: str) -> int:
    """Return the number of GPUs visible inside the named container. Defaults to 1 if unknown."""
    stats = stats_for(name)
    if stats.ok and stats.gpu and stats.gpu.gpu_count > 0:
        return stats.gpu.gpu_count
    return 1


def card_vram_gb_for(name: str) -> list[float]:
    """Per-card total VRAM (GiB) for a llama container, in device order.

    Pooled VRAM is the wrong number for a layer-split box: llama.cpp must place each layer
    on ONE card, so a config can fit the pool comfortably and still OOM a single device.
    Returns [] when the sampler has not probed this container yet, in which case callers
    should fall back to dividing the pooled figure evenly.
    """
    stats = stats_for(name)
    if stats.ok and stats.gpu and stats.gpu.cards:
        return [c.vram_total_gb for c in stats.gpu.cards]
    return []


def vram_gb_for(name: str) -> float:
    """Return total VRAM in GiB for a llama container.
    Prefers settings.gpu_vram_map, falls back to what the sampler has already probed."""
    m = settings.gpu_vram_map
    if name in m:
        return float(m[name])
    stats = stats_for(name)
    if stats.ok and stats.gpu and stats.gpu.vram_total_gb > 0:
        return float(stats.gpu.vram_total_gb)
    return 0.0


# The sampler's probe needs a RUNNING llama backend, but the card totals themselves are a
# property of the machine, published world-readable by the amdgpu driver. Autoconfig uses
# these to size a plan while the llama backend is stopped - the plan describes the state
# after the engine switch, when those cards are llama's again.
_DRM_CARDS = Path("/sys/class/drm")


def sysfs_card_vram_gb() -> list[float]:
    """Per-card total VRAM (GiB) read straight from sysfs, in card order.

    [] when nothing is readable: no amdgpu driver, a masked /sys, or an nvidia box
    (nvidia publishes no mem_info_vram_total, so this stays an amdgpu fact and nvidia
    keeps relying on the live probe, which is what it has always done).
    """
    out: list[float] = []
    try:
        cards = sorted(_DRM_CARDS.glob("card[0-9]*/device/mem_info_vram_total"))
    except OSError:
        return []
    for p in cards:
        try:
            out.append(round(int(p.read_text().strip()) / 1024 ** 3, 1))
        except (OSError, ValueError):
            continue
    return out


def sysfs_gpu_vendor() -> str:
    """GPU vendor from the DRM driver symlink: 'rocm' for amdgpu, 'cuda' for nvidia, '' else."""
    try:
        for link in sorted(_DRM_CARDS.glob("card[0-9]*/device/driver")):
            name = Path(os.readlink(link)).name
            if name == "amdgpu":
                return "rocm"
            if name == "nvidia":
                return "cuda"
    except OSError:
        pass
    return ""


def _record_history(name: str, s: BackendStats) -> None:
    """Append one sample. Called from the sampler only; caller holds no lock."""
    if not s.ok:
        return
    g, c = s.gpu, s.container
    pt = HistoryPoint(
        ts=time.time(),
        gpu_util=g.util_pct if g else 0.0,
        vram_used_gb=g.vram_used_gb if g else 0.0,
        cpu_pct=c.cpu_pct if c else 0.0,
        mem_used_gb=c.mem_used_gb if c else 0.0,
        per_gpu_util=[card.util_pct for card in (g.cards if g else [])],
        per_gpu_vram_used_gb=[card.vram_used_gb for card in (g.cards if g else [])],
    )
    with _LOCK:
        buf = _HISTORY.get(name)
        if buf is None:
            buf = _HISTORY[name] = deque(maxlen=_HISTORY_MAXLEN)
        buf.append(pt)


def history_for(name: str) -> list[HistoryPoint]:
    with _LOCK:
        return list(_HISTORY.get(name) or ())


def sparkline(values: list[float], max_hint: float | None = None) -> str:
    """SVG polyline points in a 100x20 viewBox. Matches the download-row sparkline style.

    max_hint pins the vertical scale (e.g. 100 for a percentage, or total VRAM) so the
    line means the same thing frame to frame. Without it a flat-but-busy metric would
    rescale every tick and look like wild swings.
    """
    if len(values) < 2:
        return ""
    top = max_hint if max_hint else (max(values) or 1.0)
    if top <= 0:
        top = 1.0
    n = len(values)
    return " ".join(
        f"{i * (100 / (n - 1)):.1f},{20 - min(1.0, v / top) * 18:.1f}"
        for i, v in enumerate(values)
    )


def stats_for(name: str) -> BackendStats:
    """Non-blocking. Returns cached stats populated by the background sampler."""
    with _LOCK:
        cached = _CACHE.get(name)
    if cached is not None:
        return cached
    return BackendStats(ok=False, error="warming up…")


def _sample_loop() -> None:
    # Local import to avoid circulars at module load
    from . import services
    while True:
        discovery_ok = True
        _record_host_history()
        try:
            names = services._effective_container_names()
        except Exception:  # noqa: BLE001
            names, discovery_ok = [], False
        for name in names:
            try:
                s = _collect(name)
            except Exception as e:  # noqa: BLE001
                s = BackendStats(ok=False, error=f"sampler error: {e}")
            with _LOCK:
                _CACHE[name] = s
            try:
                _record_history(name, s)
            except Exception:  # noqa: BLE001 — history is cosmetic, never break sampling
                pass
        # Drop history for backends that have genuinely gone away, so a removed container's
        # buffer doesn't sit around for the life of the process.
        #
        # Only prune when discovery actually succeeded AND returned something. A transient
        # docker-socket failure yields an empty list that is indistinguishable from "all
        # containers removed" — pruning on that would wipe every backend's cache and its
        # entire 15-minute history because the socket blipped for one 2s tick.
        if discovery_ok and names:
            with _LOCK:
                for gone in [k for k in _HISTORY if k not in names]:
                    _HISTORY.pop(gone, None)
                    _CACHE.pop(gone, None)
                    _RUNTIME_CACHE.pop(gone, None)
                    _VENDOR_CACHE.pop(gone, None)
                    for key in [k for k in _POWER_SAMPLES if k[0] == gone]:
                        _POWER_SAMPLES.pop(key, None)
        time.sleep(_SAMPLE_INTERVAL_S)


def _runtime_loop() -> None:
    """Container CPU%/RSS, on its own slow thread. See _RUNTIME_INTERVAL_S."""
    from . import services
    client = _client()
    while True:
        try:
            names = services._effective_container_names()
        except Exception:  # noqa: BLE001
            names = []
        for name in names:
            stats = None
            try:
                if client is None:
                    client = _client()
                if client is not None:
                    c = client.containers.get(name)
                    if c.status == "running":
                        stats = _read_container_runtime(c)
            except (NotFound, DockerException):
                stats = None
            except Exception:  # noqa: BLE001 — this thread must not die
                stats = None
            with _LOCK:
                _RUNTIME_CACHE[name] = (time.time(), stats)
        time.sleep(_RUNTIME_INTERVAL_S)


def start_sampler() -> None:
    global _sampler_started
    if _sampler_started:
        return
    _sampler_started = True
    threading.Thread(target=_sample_loop, daemon=True, name="hw-sampler").start()
    threading.Thread(target=_runtime_loop, daemon=True, name="hw-runtime").start()


# ---------------------------------------------------------------- host sensors + power roll-up

# Rolling history for the two things the dashboard draws. 240 samples at the panel's 1s poll is
# four minutes - long enough to see a job start and the fans catch up.
_POWER_HISTORY_MAX = 240
_POWER_MIN_GAP_S = 0.5
_power_history: list[tuple[float, float, float, str]] = []   # (ts, wall_w, temp_c, temp_label)
# Written from the dashboard render (event loop) AND the 2 s power_partial poll (threadpool),
# read by both - the append/truncate and the read need one lock or the sparkline can
# duplicate or drop samples while the window arithmetic races itself.
_POWER_HIST_LOCK = threading.Lock()


def power_history() -> tuple[list[float], list[float]]:
    """(wall watts, hottest temperature) series, oldest first."""
    with _POWER_HIST_LOCK:
        return [w for _t, w, _c, _l in _power_history], [c for _t, _w, c, _l in _power_history]


def power_series() -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    """power_history() with each reading's timestamp, for the time-slotted curves."""
    with _POWER_HIST_LOCK:
        return [(t, w) for t, w, _c, _l in _power_history], [(t, c) for t, _w, c, _l in _power_history]


# Published by host-sensors.service into the LIVE instance's data directory. A second instance
# has its own data directory and therefore cannot see it, which showed up as "CPU power not
# reporting" on an otherwise working box - the reading was fine, the file was simply elsewhere.
# Overridable so a parallel instance can be pointed at the real publisher read-only, rather than
# each instance needing its own copy of a host service.
_HOST_SENSORS_PATH = Path(os.environ.get("HOST_SENSORS_PATH") or "/data/host_sensors.json")
_HOST_SENSORS_MAX_AGE_S = 15.0     # a stale file is worse than no file


def _host_sensors_candidates() -> list[Path]:
    """Where the publisher's file might be, in the order to look.

    The container path first (the live instance's own), then this instance's data dir: a
    host-run development instance has no /data, and when it shares the live instance's data
    dir - the supported way to run beside the container - the published file is right there
    and the "no CPU data" warning was a mount detail, not a missing reading.
    """
    out = [_HOST_SENSORS_PATH, Path(settings.data_dir) / "host_sensors.json"]
    return out


def host_sensors() -> dict:
    """CPU package power and host temperatures, published by host-sensors.service.

    Empty when the file is missing or stale: RAPL is root-only and invisible inside a container,
    so if that unit is not running this genuinely cannot be known, and guessing would undermine
    the one number the page exists to provide.
    """
    for path in _host_sensors_candidates():
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        ts = float(raw.get("ts") or 0)
        if ts and (time.time() - ts) > _HOST_SENSORS_MAX_AGE_S:
            return {"stale": True, "age_s": round(time.time() - ts, 1)}
        return raw
    return {}


def host_nvidia_cards() -> list[GpuCard]:
    """Every NVIDIA card on the host, from host-sensors.service. [] without it, or on AMD.

    A llama container sees only the cards it was given, so on a box that pins one container per
    card the backends between them describe a subset - and the card an image generator has to
    itself is in nobody's view at all. The host publisher sees them all.
    """
    return _nv_cards(host_sensors().get("nvidia") or {})


def _nv_cards(nv: dict) -> list[GpuCard]:
    """The publisher's gpus block as cards, in the host's own numbering.

    A malformed entry is dropped rather than costing the whole set. Split out so a caller that
    has already read the sensors file - power_rollup - does not read it a second time.
    """
    out: list[GpuCard] = []
    for g in (nv or {}).get("gpus") or []:
        try:
            out.append(GpuCard(
                index=int(g["index"]), name=str(g.get("name") or "GPU"),
                util_pct=float(g.get("util_pct") or 0),
                vram_used_gb=round(float(g.get("mem_used_mib") or 0) / 1024.0, 2),
                vram_total_gb=round(float(g.get("mem_total_mib") or 0) / 1024.0, 2),
                temp_c=float(g.get("temp_c") or 0), power_w=float(g.get("power_w") or 0),
                power_cap_w=float(g.get("power_cap_w") or 0),
                fan_pct=float(g.get("fan_pct") or 0), bus=str(g.get("bus") or ""),
                # The card's own VRAM-controller busy %, from an optional key: a publisher that
                # predates it shows nothing rather than a steady zero.
                mem_busy_pct=float(g.get("mem_busy_pct") or 0)))
        except (KeyError, TypeError, ValueError):
            continue
    out.sort(key=lambda c: c.index)
    return out


def _backend_cards() -> list[GpuCard]:
    """The first backend container that reports cards, as that container sees them.

    ONE container's view rather than a sum across them: a card two containers were both handed
    reports its full draw in each of them, while a card numbered 0 inside a container pinned to
    the host's second slot is a DIFFERENT card from the one numbered 0 in a container pinned to
    the first. The vendor tools report no bus id, so those two cases are indistinguishable from
    here, and a sum across containers is a total that could be either doubled or halved.
    """
    from . import services
    for name in services._effective_container_names():
        st = stats_for(name)
        if st.ok and st.gpu and st.gpu.cards:
            return st.gpu.cards
    return []


def power_rollup(baseline_w: float, psu_efficiency: float) -> dict:
    """What the machine is drawing, split into measured parts and a stated allowance.

    On NVIDIA the GPU watts come from the host publisher, because it sees every card whoever is
    driving it. The backends see only the cards they were given, and a box whose GPUs are busy
    with an image generator or a training run has no backend in the list at all - which showed up
    here as "0 W GPUs" next to two cards pulling three hundred watts between them. The host
    figures are the same nvidia-smi the tenant table and the strip's VRAM meters are built from,
    so nothing on the page disagrees with anything else on it. On AMD, or with the publisher not
    running, fall back to the backends' own vendor tools, which carries two caveats: a card no
    backend was given is missing from the total, and the total is one container's view.
    """
    host = host_sensors()
    cards = _nv_cards(host.get("nvidia") or {})
    gpu_src = "host"
    if not cards:
        cards, gpu_src = _backend_cards(), "backends"
    gpu_w = round(sum(c.power_w for c in cards), 1)
    gpu_temp_max = max((c.temp_c for c in cards), default=0.0)
    gpu_cards = [{"index": c.index, "watts": round(c.power_w, 1),
                  "temp_c": round(c.temp_c, 1)} for c in cards]

    cpu_w = host.get("cpu_package_w")
    # Hottest device, named: "78 C" is not actionable unless you know whether it is a GPU
    # junction, the CPU package or an NVMe controller baking under the cards.
    hottest_c, hottest_label = 0.0, ""
    for label, value in (("GPU", gpu_temp_max), ("CPU", host.get("cpu_temp_c")),
                         ("NVMe", host.get("nvme_temp_max_c"))):
        try:
            v = float(value or 0)
        except (TypeError, ValueError):
            continue
        if v > hottest_c:
            hottest_c, hottest_label = v, label
    measured_w = gpu_w + (cpu_w or 0.0)
    dc_w = measured_w + max(0.0, baseline_w)
    eff = psu_efficiency if 0.5 <= psu_efficiency <= 1.0 else 0.9
    wall_w = dc_w / eff
    now = time.time()
    with _POWER_HIST_LOCK:
        if not _power_history or (now - _power_history[-1][0]) >= _POWER_MIN_GAP_S:
            _power_history.append((now, round(wall_w, 1), round(hottest_c, 1), hottest_label))
            if len(_power_history) > _POWER_HISTORY_MAX:
                del _power_history[:len(_power_history) - _POWER_HISTORY_MAX]

    return {
        "hottest_c": round(hottest_c, 1) if hottest_c else None,
        "hottest_label": hottest_label,
        "gpu_w": round(gpu_w, 1),
        "gpu_cards": gpu_cards,
        # "host": every card on the box, whoever is driving it. "backends": only what a running
        # backend was given. "": nothing to measure, so the 0 W is real. The panel says which.
        "gpu_src": gpu_src if cards else "",
        "gpu_temp_max_c": round(gpu_temp_max, 1) if gpu_temp_max else None,
        "cpu_w": round(cpu_w, 1) if cpu_w is not None else None,
        "cpu_temp_c": host.get("cpu_temp_c"),
        "nvme_temp_max_c": host.get("nvme_temp_max_c"),
        "baseline_w": round(max(0.0, baseline_w), 1),
        "measured_w": round(measured_w, 1),
        "wall_w": round(wall_w, 1),
        "psu_efficiency": eff,
        "host_ok": bool(host) and not host.get("stale"),
        "host_stale": bool(host.get("stale")),
    }


def host_ram_gb() -> float:
    """Total host RAM in GiB, or 0.0 if it cannot be read.

    Read from /proc/meminfo, which inside a container reports the HOST's memory unless
    something like lxcfs is masking it. Needed as a ceiling: CPU-offloaded layers live in
    system RAM, so a model larger than VRAM + RAM cannot run at any offload setting, and
    offering it a context estimate is worse than saying nothing.
    """
    try:
        with open("/proc/meminfo", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemTotal:"):
                    return round(int(line.split()[1]) / 1024 / 1024, 1)
    except (OSError, ValueError, IndexError):
        pass
    return 0.0


def usable_ram_gb() -> float:
    """Host RAM minus the reserve the OS and everything else need, minus Strata's arena.

    This, not MemTotal, is what a model may actually occupy. Sizing against total RAM plans
    for memory that is already spoken for by the page cache, the other containers on the box
    and the kernel itself — the result loads, then swaps or gets OOM-killed.

    Reserve defaults to 32 GB and is set with HOST_RAM_RESERVE_GB. On top of it, a running
    Strata's pinned expert arena (35-55 GB of anonymous memory) is subtracted as measured
    fact, not guessed reserve: it is the single largest tenant of this box's RAM whenever
    Strata is up, and unlike page cache it does not give itself back.
    """
    total = host_ram_gb()
    if total <= 0:
        return 0.0
    return round(max(0.0, total - float(settings.host_ram_reserve_gb) - strata_arena_gb()), 1)


def host_ram_available_gb() -> float:
    """MemAvailable from /proc/meminfo, in GiB - what the kernel says it could actually
    hand out now, cache included. 0.0 when unreadable."""
    try:
        with open("/proc/meminfo", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    return round(int(line.split()[1]) / 1024 / 1024, 1)
    except (OSError, ValueError, IndexError):
        pass
    return 0.0



def host_load() -> dict:
    """Load average with the core count to read it against: {load1, load5, load15, cores, pct}.

    /proc/loadavg is not namespaced, so inside this container it still reports the HOST's
    figure, which is the one worth showing: the question is whether the box is saturated, not
    whether this process is.

    `cores` is carried alongside deliberately. A load of 6 means idle on 32 cores and
    desperate on 4, and a bare number invites exactly the wrong conclusion. `pct` is load1
    against cores, which is the form a reader can judge without doing arithmetic.
    """
    out = {"load1": 0.0, "load5": 0.0, "load15": 0.0, "cores": 0, "pct": 0.0, "ok": False}
    try:
        with open("/proc/loadavg", encoding="utf-8") as fh:
            parts = fh.read().split()
        out["load1"] = round(float(parts[0]), 2)
        out["load5"] = round(float(parts[1]), 2)
        out["load15"] = round(float(parts[2]), 2)
        out["ok"] = True
    except (OSError, ValueError, IndexError):
        return out
    cores = os.cpu_count() or 0
    out["cores"] = cores
    if cores:
        out["pct"] = round(min(100.0, 100.0 * out["load1"] / cores), 1)
    return out


def host_swap_gb() -> tuple[float, float]:
    """(used, total) swap in GiB from /proc/meminfo. (0.0, 0.0) when there is none.

    Worth a line precisely because this box has none. With no swap the kernel has no slack:
    a model sized a few GB too large is an OOM kill rather than a slow run, and the pinned
    expert arena has nowhere to be pushed. A panel that silently omits swap lets a reader
    assume a safety net that is not there.
    """
    total = free = 0.0
    try:
        with open("/proc/meminfo", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("SwapTotal:"):
                    total = int(line.split()[1]) / 1024 / 1024
                elif line.startswith("SwapFree:"):
                    free = int(line.split()[1]) / 1024 / 1024
    except (OSError, ValueError, IndexError):
        return (0.0, 0.0)
    return (round(max(0.0, total - free), 1), round(total, 1))




# Host history, for the load and RAM sparklines on the overview.
#
# Recorded in the SAMPLER rather than in the /hoststats request handler, because a history that
# only advances while a browser is open is not a history: it would be empty on first paint and
# full of gaps that mean "nobody was looking" rather than "nothing happened".
_HOST_HISTORY_MAX = 240
_host_history: deque = deque(maxlen=_HOST_HISTORY_MAX)   # (ts, load_pct, ram_available_gb)
_HOST_HIST_LOCK = threading.Lock()


def _record_host_history() -> None:
    """One host sample per sampler tick. Never raises: the caller is the sampling loop."""
    try:
        pct = float(host_load().get("pct") or 0.0)
        avail = host_ram_available_gb()
    except Exception:  # noqa: BLE001 - a /proc hiccup must not stop backend sampling
        return
    with _HOST_HIST_LOCK:
        _host_history.append((time.time(), pct, avail))


def host_load_history() -> list[float]:
    """Load as a percentage of core count, oldest first."""
    with _HOST_HIST_LOCK:
        return [p for _ts, p, _r in _host_history]


def host_ram_history() -> list[float]:
    """MemAvailable in GiB, oldest first."""
    with _HOST_HIST_LOCK:
        return [r for _ts, _p, r in _host_history]


def host_series() -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    """(load %, MemAvailable GiB) with each reading's timestamp, for the time-slotted curves."""
    with _HOST_HIST_LOCK:
        return [(t, p) for t, p, _r in _host_history], [(t, r) for t, _p, r in _host_history]

# ---------- disk I/O ----------
# /proc/diskstats is system-wide, so inside a container it still reports the HOST's counters -
# the same trick /proc/meminfo and /proc/loadavg play. The machine diagram's DISK unit pulses
# on this, and it is the only I/O figure the box had: everything else here was capacity.
_DISKSTATS_RE = re.compile(r"^(sd[a-z]+|nvme\d+n\d+|md\d+|vd[a-z]+|xvd[a-z]+)$")
# (sectors_read, sectors_written, reads_completed, writes_completed) per physical device.
_DISK_IO_CACHE: dict = {}


def _diskstats_snapshot() -> dict[str, tuple[int, int, int, int]]:
    out: dict[str, tuple[int, int, int, int]] = {}
    try:
        text = Path("/proc/diskstats").read_text(encoding="utf-8")
    except OSError:
        return out
    for line in text.splitlines():
        f = line.split()
        if len(f) < 14 or not _DISKSTATS_RE.match(f[2]):
            continue
        out[f[2]] = (int(f[5]), int(f[9]), int(f[3]), int(f[7]))
    return out


def _storage_devices(mounts: list[tuple[str, str]] | None = None) -> list[str]:
    """Whole-disk names backing the mounted filesystems, deduped, in mount order.

    The DISK unit is the box's storage, not the models dir's disk: on a box with md0 and
    md1 both count, because the diagram answers "what is the machine doing", not "what is
    the models dir doing". A partition name is resolved to its whole disk because diskstats
    counts whole disks; boot partitions and snap loops are plumbing and stay out.
    """
    if mounts is None:
        mounts = []
        try:
            # /proc/mounts by SOURCE NAME, not /proc/self/mountinfo's major:minor: the
            # capacity census keys by device number, this census needs the name.
            for line in Path("/proc/mounts").read_text(encoding="utf-8").splitlines():
                f = line.split()
                if len(f) >= 2 and f[0].startswith("/dev/"):
                    mounts.append((f[0], f[1]))
        except OSError:
            pass
    out: list[str] = []
    for dev, point in mounts:
        if point == "/boot" or point.startswith("/boot/"):
            continue
        name = dev.rsplit("/", 1)[-1]
        if not name or name.startswith("loop"):
            continue
        # A partition name is resolved to its whole disk (md0p2 -> md0, sdb1 -> sdb) ONLY
        # when the stripped name is itself a disk: md1 and nvme0n1 end in digits and are
        # already whole, and stripping them would invent disks that do not exist.
        whole = name
        if not _DISKSTATS_RE.match(name):
            stripped = re.sub(r"p?\d+$", "", name)
            if _DISKSTATS_RE.match(stripped):
                whole = stripped
        if whole and whole not in out:
            out.append(whole)
    return out


def disk_io_rates(mounts: list[tuple[str, str]] | None = None) -> dict:
    """Read/write MB/s and IOPS across the box's mounted disks since the previous call.

    Zeros on the first. A delta sampler with no thread of its own: whoever asks first seeds
    the counters, whoever asks a second later gets the rate. One stale second of idle is a
    small under-read, which is the honest direction for a pulse rate.
    """
    out = {"read_mbps": 0.0, "write_mbps": 0.0, "iops": 0.0, "device": "",
           "devices": [], "units": []}
    snap = _diskstats_snapshot()
    if not snap:
        return out
    keys = [k for k in _storage_devices(mounts) if k in snap]
    if not keys:
        # No mount table to read (tests, a non-Linux dev box): every physical device it can
        # see. One wrong disk name is worse than an unnamed total.
        keys = sorted(snap)
    out["devices"] = keys
    out["device"] = " · ".join(keys)
    tot = tuple(sum(snap[k][i] for k in keys) for i in range(4))
    now = time.time()
    prev = _DISK_IO_CACHE.get("v")
    _DISK_IO_CACHE["v"] = (now, {k: snap[k] for k in keys}, tot)
    dt = (now - prev[0]) if prev else 0.0
    if dt <= 0.05:
        # First call, or too soon after it: zeros everywhere. The cards still render - a
        # storage unit with no traffic since the last call is a storage unit at rest.
        out["units"] = [{"name": k, "read_mbps": 0.0, "write_mbps": 0.0, "iops": 0.0}
                        for k in keys]
        return out
    p = prev[1]
    # Per storage unit: the diagram gives every mounted array its own wire pair to RAM, so
    # every array's traffic is its own number, not a share of a pooled one.
    out["units"] = [
        {"name": k,
         "read_mbps": round(max(0, snap[k][0] - p[k][0]) * 512 / 1e6 / dt, 1),
         "write_mbps": round(max(0, snap[k][1] - p[k][1]) * 512 / 1e6 / dt, 1),
         "iops": round((max(0, snap[k][2] - p[k][2])
                        + max(0, snap[k][3] - p[k][3])) / dt, 1)}
        for k in keys if k in p]
    d = [max(0, tot[i] - prev[2][i]) for i in range(4)]
    out["read_mbps"] = round(d[0] * 512 / 1e6 / dt, 1)
    out["write_mbps"] = round(d[1] * 512 / 1e6 / dt, 1)
    out["iops"] = round((d[2] + d[3]) / dt, 1)
    return out


# ---------- Network I/O ----------
# /proc/net/dev is NAMESPACED: inside model-loader's bridge network it lists lo and the
# container's own eth0 veth and nothing else, so the box's NIC is simply not in there. The host's
# sysfs is bind-mounted at /host/sys for exactly this reason (verified on this machine: through
# the mount, enp9s0's counters read byte-identical to the host's), and HOST_SYS_PATH says where
# that mount lives - a dev instance running on the host has no mount, and plain /sys is the right
# answer there. Nothing else in this file needs the distinction: diskstats and the GPU classes
# are not netns-filtered, which is why they have always worked from inside the container.
_NET_IO_CACHE: dict = {}


def _net_sysfs_root() -> Path:
    """Where interface sysfs lives: the host's mount when it is there, else this namespace's."""
    for root in (os.environ.get("HOST_SYS_PATH", "/host/sys"), "/sys"):
        p = Path(root) / "class" / "net"
        if p.is_dir():
            return p
    return Path("/sys/class/net")


def _physical_nics(root: Path) -> list[str]:
    """Interfaces backed by real hardware, by name.

    The test is the ``device`` link every PCI-backed NIC carries and no software interface has:
    docker0, the box's br-* bridges, every veth* peer of a container's eth0 and lo all lack it.
    Speed cannot do this job - the bridges cheerfully report 10 Gb/s - and summing interfaces
    would count one packet three times on its way out through the NIC (container, bridge, uplink).
    With no host mount we fall back to this namespace's /sys and may name the container's own
    veth: an interface labelled with its real name beats a network node that says nothing."""
    try:
        return sorted(p.name for p in root.iterdir()
                      if (p / "device").exists() and p.name != "lo")
    except OSError:
        return []


def _nic_counters(d: Path) -> tuple[int, int, int]:
    """(rx_bytes, tx_bytes, drops) for one interface; zeros if it vanished mid-poll."""
    def read(rel: str) -> int:
        try:
            return int((d / rel).read_text(encoding="ascii").strip())
        except (OSError, ValueError):
            return 0
    return (read("statistics/rx_bytes"), read("statistics/tx_bytes"),
            read("statistics/rx_dropped") + read("statistics/tx_dropped"))


def net_io_rates() -> dict:
    """rx/tx MB/s for the box's physical NICs since the previous call, one entry per interface.

    Zeros on the first: a delta sampler with no thread of its own, seeded by whoever asks first -
    the same shape as disk_io_rates. Each entry also carries the link's speed and operstate, which
    are facts about the cable rather than traffic: 1 Gb/s beside "0.4 MB/s" says whether the wire
    is idle or merely slow, and drops are counted where they happen (the NIC), not in the stack."""
    out = {"rx_mbps": 0.0, "tx_mbps": 0.0, "devices": [], "units": []}
    root = _net_sysfs_root()
    names = [n for n in _physical_nics(root) if (root / n / "statistics").is_dir()]
    if not names:
        return out
    out["devices"] = names

    def link(n: str) -> tuple[float, str]:
        try:
            # -1 or "invalid" while there is no carrier: the cable is simply unplugged.
            speed = max(0.0, float((root / n / "speed").read_text(encoding="ascii").strip()))
        except (OSError, ValueError):
            speed = 0.0
        try:
            state = (root / n / "operstate").read_text(encoding="ascii").strip()
        except OSError:
            state = "unknown"
        return speed, state

    snap = {n: _nic_counters(root / n) for n in names}
    now = time.time()
    prev = _NET_IO_CACHE.get("v")
    _NET_IO_CACHE["v"] = (now, snap)
    dt = (now - prev[0]) if prev else 0.0
    if dt <= 0.05:
        out["units"] = [{"name": n, "rx_mbps": 0.0, "tx_mbps": 0.0, "drops_s": 0.0,
                         "speed_mbps": link(n)[0], "state": link(n)[1]} for n in names]
        return out
    p = prev[1]
    units = []
    for n in names:
        speed, state = link(n)
        if n not in p:
            # Appeared since the last call (a NIC that just got its cable): list it at rest
            # rather than invent a rate out of a counter nobody has a previous value for.
            units.append({"name": n, "rx_mbps": 0.0, "tx_mbps": 0.0, "drops_s": 0.0,
                          "speed_mbps": speed, "state": state})
            continue
        units.append({"name": n,
                      "rx_mbps": round(max(0, snap[n][0] - p[n][0]) / 1e6 / dt, 2),
                      "tx_mbps": round(max(0, snap[n][1] - p[n][1]) / 1e6 / dt, 2),
                      "drops_s": round(max(0, snap[n][2] - p[n][2]) / dt, 1),
                      "speed_mbps": speed, "state": state})
    out["units"] = units
    out["rx_mbps"] = round(sum(u["rx_mbps"] for u in units), 2)
    out["tx_mbps"] = round(sum(u["tx_mbps"] for u in units), 2)
    return out


# ---------- RAM I/O ----------
# The page cache is RAM's IO: reads land here on their way from disk to a process, writes
# leave here on their way back out. pgpgin/pgpgout count exactly that traffic in kB. (Swap
# paging is a different number and sits at zero on a box that is not dying; the page cache
# is the flow the disk-RAM wires actually carry, so it is what the RAM node says.)
_MEM_IO_CACHE: dict = {}


def _vmstat() -> dict[str, int]:
    out: dict[str, int] = {}
    try:
        text = Path("/proc/vmstat").read_text(encoding="utf-8")
    except OSError:
        return out
    for line in text.splitlines():
        f = line.split()
        if len(f) == 2:
            try:
                out[f[0]] = int(f[1])
            except ValueError:
                pass
    return out


def host_mem_io_rates() -> dict:
    """Page-cache read/write MB/s through RAM since the previous call, zeros on the first.

    The same delta-sampler contract as disk_io_rates: whoever asks first seeds the counters.
    """
    out = {"read_mbps": 0.0, "write_mbps": 0.0}
    v = _vmstat()
    if "pgpgin" not in v:
        return out
    now = time.time()
    prev = _MEM_IO_CACHE.get("v")
    _MEM_IO_CACHE["v"] = (now, (v["pgpgin"], v["pgpgout"]))
    if prev is None:
        return out
    dt = now - prev[0]
    if dt <= 0.05:
        return out
    d = [max(0, v["pgpgin"] - prev[1][0]), max(0, v["pgpgout"] - prev[1][1])]
    out["read_mbps"] = round(d[0] * 1024 / 1e6 / dt, 1)
    out["write_mbps"] = round(d[1] * 1024 / 1e6 / dt, 1)
    return out


# ---------- per-core CPU ----------
# /proc/stat carries one line per core, and the grid on the CPU node lights one cell per
# line - same delta-sampler contract as the disk and page-cache samplers: whoever asks
# first seeds the counters, whoever asks a second later gets the rate. Busy is total minus
# idle minus iowait; the aggregate "cpu" line is skipped (it would be one more cell saying
# what the headline number already says).
_CORE_CACHE: dict = {}


def host_core_rates() -> list[float]:
    """Each core's busy percent since the previous call, zeros on the first.

    One cell of the CPU node's core grid per entry, in /proc/stat's order.
    """
    try:
        text = Path("/proc/stat").read_text(encoding="utf-8")
    except OSError:
        return []
    cur: dict[str, tuple[int, int]] = {}
    for line in text.splitlines():
        f = line.split()
        if len(f) >= 11 and f[0].startswith("cpu") and f[0][3:].isdigit():
            cur[f[0]] = (sum(int(x) for x in f[1:]), int(f[4]) + int(f[5]))
    prev = _CORE_CACHE.get("v")
    _CORE_CACHE["v"] = cur
    if prev is None or not cur:
        return [0.0] * len(cur)
    out = []
    for k, (total, idle) in cur.items():
        p = prev.get(k)
        if p is None:
            out.append(0.0)            # a core that appeared mid-session: no delta yet
            continue
        dt = total - p[0]
        busy = dt - (idle - p[1])
        out.append(round(100.0 * max(0, busy) / dt, 1) if dt > 0 else 0.0)
    return out


def host_disk_gb(path: Path | str) -> tuple[float, float]:
    """(free, total) GiB for the filesystem holding `path`. (0.0, 0.0) if it cannot be read.

    Deliberately NOT services.snapshot_models_dir(), which also walks the directory to count
    and size every GGUF. That is the right thing once per page load and the wrong thing in a
    one-second poll; this is a single statvfs.

    The models volume is the filesystem worth watching rather than the container's own root:
    it is where the weights land, it is the one that fills up, and on this box it is the NVMe
    array that everything else shares.
    """
    try:
        u = shutil.disk_usage(str(path))
        return (round(u.free / 1024 ** 3, 1), round(u.total / 1024 ** 3, 1))
    except OSError:
        return (0.0, 0.0)


# Filesystems that hold data. Everything else in mountinfo (overlay root, proc, sysfs, tmpfs,
# cgroup, devpts, mqueue) is the container's own plumbing and says nothing about the host.
_REAL_FS = {"ext2", "ext3", "ext4", "xfs", "btrfs", "zfs", "f2fs", "jfs", "bcachefs",
            "nfs", "nfs4", "cifs", "smb3", "fuseblk", "ntfs", "ntfs3", "exfat", "vfat"}
# Docker bind-mounts these three from its data-root into every container, so whichever disk
# they sit on is the one images, containers and volumes fill. It is the disk the app would
# otherwise never see: no compose mount names it, and on wheatley it hit 100% while the strip
# showed only the models disk, healthy at 62%.
_DOCKER_FILES = ("/etc/hosts", "/etc/hostname", "/etc/resolv.conf")
_MOUNTS_TTL_S = 60.0
_mounts_cache: tuple[float, list[tuple[str, str]]] = (0.0, [])


def _unescape_mount(s: str) -> str:
    # mountinfo writes space, tab, newline and backslash as octal escapes (\040 ...).
    return re.sub(r"\\([0-7]{3})", lambda m: chr(int(m.group(1), 8)), s)


def _read_mounts(mountinfo: str = "/proc/self/mountinfo") -> list[tuple[str, str]]:
    """(disk key, mount point) for every real filesystem this process can see.

    The key is what shares free space. Usually that is the device (major:minor), but every ZFS
    dataset and btrfs subvolume gets a device number of its own while drawing on one pool: on
    glados /models (tank) and /data (tank/services) read as two disks with the same 10.7 TB
    free. So ZFS is keyed by pool name and btrfs by its backing device.
    """
    try:
        lines = Path(mountinfo).read_text().splitlines()
    except OSError:
        return []
    out = []
    for line in lines:
        left, sep, right = line.partition(" - ")
        f, r = left.split(), right.split()
        if not sep or len(f) < 5 or not r or r[0] not in _REAL_FS:
            continue
        point = _unescape_mount(f[4])
        # Boot partitions are firmware plumbing, not filesystems anyone watches: the box bar
        # drew the 1 GB vfat EFI partition as a ring of its own, and /boot holds the kernels.
        if point == "/boot" or point.startswith("/boot/"):
            continue
        key = f[2]
        if r[0] == "zfs" and len(r) > 1:
            key = "zfs:" + r[1].split("/", 1)[0]
        elif r[0] == "btrfs" and len(r) > 1:
            key = "btrfs:" + r[1]
        out.append((key, point))
    return out


def _mounts() -> list[tuple[str, str]]:
    # The mount table changes on a container recreate, never between polls; re-reading it each
    # second would be harmless but pointless.
    global _mounts_cache
    now = time.monotonic()
    if now - _mounts_cache[0] > _MOUNTS_TTL_S:
        _mounts_cache = (now, _read_mounts())
    return _mounts_cache[1]


def host_disks(models_dir: Path | str, mounts: list[tuple[str, str]] | None = None,
               usage=shutil.disk_usage) -> list[dict]:
    """One entry per host filesystem this container can see: [{label, paths, free, total}].

    Bind mounts of the same filesystem share a device number, so wheatley's /models, /strata
    and /data collapse into one disk, and the three Docker-managed files into another. Named
    for what fills them: "models" for the one holding the models dir, "docker" for Docker's
    data-root, otherwise the mount point's last component. Models first, then docker, then the
    rest by name. With no mount table to read (tests, a non-Linux dev box), the models dir alone.
    """
    mounts = _mounts() if mounts is None else mounts
    models = str(models_dir).rstrip("/") or "/"
    # The mount holding the models dir is the longest mount point that prefixes it.
    holder = max((m for m in mounts if models == m[1] or models.startswith(m[1].rstrip("/") + "/")),
                 key=lambda m: len(m[1]), default=None)
    groups: dict[str, list[str]] = {}
    for dev, point in mounts:
        groups.setdefault(dev, []).append(point)
    if not groups:
        groups = {"models": [models]}
        holder = ("models", models)

    out = []
    for dev, points in groups.items():
        labels = []
        if holder and dev == holder[0]:
            labels.append("models")
        if any(p in _DOCKER_FILES for p in points):
            labels.append("docker")
        if not labels:
            labels.append(points[0].rstrip("/").rsplit("/", 1)[-1] or "root")
        probe = models if "models" in labels else points[0]
        try:
            u = usage(probe)
            free, total = round(u.free / 1024 ** 3, 1), round(u.total / 1024 ** 3, 1)
        except OSError:
            continue
        if total <= 0:
            continue
        out.append({"label": " · ".join(labels), "paths": points, "free": free, "total": total})
    rank = lambda d: (0 if d["label"].startswith("models") else 1 if "docker" in d["label"] else 2, d["label"])
    return sorted(out, key=rank)

# The arena probe is a docker exec, and the arena moves on the timescale of a model load,
# not a poll - a 10 s TTL keeps it off the hot path without ever showing a stale load.
_STRATA_ARENA_TTL_S = 10.0
_strata_arena_cache: tuple[float, float] = (0.0, 0.0)


def strata_arena_gb() -> float:
    """Anonymous memory of the running Strata container in GiB: the pinned expert arena.

    Read from the container's own cgroup (memory.stat's anon line, or v1's rss line) via
    docker exec, because the distinction is the whole point: page cache is reclaimable and
    harmless, while the pinned arena is what suspends KFD queues when the kernel takes its
    pages back - the documented `verify: timed out` stall. 0.0 when there is no Strata, no
    docker, or the cgroup says nothing: a failed probe must never under-count usable RAM
    by inventing an arena.
    """
    global _strata_arena_cache
    now = time.time()
    t, gb = _strata_arena_cache
    if now - t < _STRATA_ARENA_TTL_S:
        return gb
    gb = 0.0
    client = _client()
    if client is not None:
        try:
            # Every Strata-server container (the Qwen install and DeepSeek): they are exclusive,
            # so at most one is running, and whichever it is pins its experts the same way.
            from . import engine_registry
            running = [c for e in engine_registry.STRATA_PROTOCOL
                       for c in client.containers.list(filters={"label": f"ai-lab.engine={e}"})]
            # The largest, not the first: a switch with "unload instead of stop" leaves the
            # displaced one RUNNING but parked (near 0 GB), and taking whichever answered first
            # reported the parked Qwen's 0 while DeepSeek pinned ~100 GB (2026-10-30).
            for c in running:
                r = c.exec_run(
                    timed_shell("awk '/^anon /{print $2; exit} /^rss /{print $2; exit}' "
                                "/sys/fs/cgroup/memory.stat 2>/dev/null"),
                    demux=False)
                if r.exit_code == 0 and r.output:
                    gb = max(gb, int(r.output.decode(errors="replace").strip() or 0) / 1024 ** 3)
        except (DockerException, ValueError, AttributeError):
            gb = 0.0
    _strata_arena_cache = (now, round(gb, 1))
    return _strata_arena_cache[1]
