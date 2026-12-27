"""The machine diagram's telemetry, its payload, and its endpoints.

The disk sampler is the box's I/O figure: a delta over /proc/diskstats across every mounted
whole disk (boot partitions and snap loops are plumbing), per unit, because each one can have a
cable of its own. The payload is numbers: what each unit reads, which units are joined, and the
0 to 1 rate each wire pulses at. /machine renders the skeleton once with the first reading, and
/machine/data re-answers it every second for the browser to patch in.
"""
from __future__ import annotations

import json
import re

import pytest

from app import hw
from app.config import settings
from app.routers import overview

from test_gpu_activity import LLM, _wire
from test_routes_smoke import web  # noqa: F401 - the shared empty-box fixture


@pytest.fixture(autouse=True)
def _fresh_disk_io_cache():
    """The samplers' counters are module state, like the router and backend-host caches:
    each test seeds and deltas its own."""
    hw._DISK_IO_CACHE.clear()
    hw._MEM_IO_CACHE.clear()
    hw._CORE_CACHE.clear()


# A real /proc/diskstats table: two whole disks, two partitions (excluded - a partition's
# counters are the disk's, and the anchored name regex says so), 14 fields each.
DISKSTATS = """\
199       0 nvme0n1 500 0 100000 40 0 0 2000 80 0 300 0 0
259       0 nvme0n1p1 500 0 100000 40 0 0 2000 80 0 300 0 0
  8       0 sdb 10 0 5000 5 0 0 30 2 0 20 0 0
  8       1 sdb1 9 0 4000 4 0 0 25 2 0 18 0 0
"""

MOUNTS = """\
/dev/nvme0n1p1 / ext4 rw,relatime 0 0
/dev/sdb1 /models tank rw,relatime 0 0
tmpfs /dev/shm tmpfs rw,nosuid,nodev 0 0
"""


def _fake_path(files):
    """A Path stand-in serving canned /proc tables, keyed by the path it is opened with."""
    class P:
        def __init__(self, s):
            self.s = str(s)

        def read_text(self, encoding="utf-8"):
            return files[self.s]
    return P


class TestDiskstatsParsing:
    def test_the_table_is_parsed_to_whole_disks_only(self, monkeypatch):
        monkeypatch.setattr(hw, "Path", _fake_path({"/proc/diskstats": DISKSTATS}))
        # (sectors_read, sectors_written, reads_completed, writes_completed) per device;
        # partitions (nvme0n1p1, sdb1) are not disks and stay out.
        assert hw._diskstats_snapshot() == {
            "nvme0n1": (100000, 2000, 500, 0),
            "sdb": (5000, 30, 10, 0),
        }

    def test_a_missing_table_is_empty_not_an_exception(self, monkeypatch):
        class P:
            def __init__(self, s):
                pass

            def read_text(self, encoding="utf-8"):
                raise OSError("no diskstats here")
        monkeypatch.setattr(hw, "Path", P)
        assert hw._diskstats_snapshot() == {}


class TestStorageDevices:
    def test_every_mounted_whole_disk_counts(self):
        # md0 and md1 both back a mounted filesystem and both answer for the box; the boot
        # partition and the snap loops are plumbing, not storage anyone watches.
        mounts = [("/dev/md0p2", "/"), ("/dev/md1", "/HDDPool"),
                  ("/dev/nvme2n1p1", "/boot/efi"), ("/dev/loop0", "/snap/core20/2922")]
        assert hw._storage_devices(mounts) == ["md0", "md1"]

    def test_two_mounts_on_one_disk_are_one_disk(self):
        # Bind mounts of the same device share its counters; naming it twice would name it
        # once too many.
        assert hw._storage_devices([("/dev/md0p2", "/"), ("/dev/md0p2", "/var/lib/docker")]) == ["md0"]

    def test_boot_is_excluded_even_when_it_is_passed(self):
        assert hw._storage_devices([("/dev/nvme2n1p1", "/boot/efi")]) == []


class TestDiskIoRates:
    def test_the_first_call_seeds_the_counters_and_returns_zeros(self, monkeypatch):
        monkeypatch.setattr(hw, "_diskstats_snapshot",
                            lambda: {"nvme0n1": (100, 50, 10, 5)})
        monkeypatch.setattr(hw.time, "time", lambda: 1000.0)
        assert hw.disk_io_rates(mounts=[("/dev/nvme0n1p1", "/")]) == {
            "read_mbps": 0.0, "write_mbps": 0.0, "iops": 0.0,
            "device": "nvme0n1", "devices": ["nvme0n1"],
            "units": [{"name": "nvme0n1", "read_mbps": 0.0, "write_mbps": 0.0, "iops": 0.0}]}

    def test_the_rates_are_the_delta_over_the_previous_call(self, monkeypatch):
        snap = {"nvme0n1": [0, 0, 0, 0], "sdb": [9, 9, 9, 9]}   # lists: mutated between calls
        monkeypatch.setattr(hw, "_diskstats_snapshot", lambda: snap)
        t = [1000.0]
        monkeypatch.setattr(hw.time, "time", lambda: t[0])
        mounts = [("/dev/nvme0n1p1", "/")]
        hw.disk_io_rates(mounts=mounts)                          # seed at zero
        snap["nvme0n1"] = [1953125, 3906250, 1000, 500]
        t[0] = 1001.0
        # 1953125 sectors x 512 B = 1 GB in a second; sdb is not mounted on this box, so
        # its counters are not counted at all.
        assert hw.disk_io_rates(mounts=mounts) == {
            "read_mbps": 1000.0, "write_mbps": 2000.0, "iops": 1500.0,
            "device": "nvme0n1", "devices": ["nvme0n1"],
            "units": [{"name": "nvme0n1", "read_mbps": 1000.0,
                       "write_mbps": 2000.0, "iops": 1500.0}]}
        # Counters that went backwards read as idle, never negative.
        snap["nvme0n1"] = [10, 10, 10, 10]
        t[0] = 1002.0
        assert hw.disk_io_rates(mounts=mounts)["read_mbps"] == 0.0

    def test_every_mounted_disk_is_summed_and_named(self, monkeypatch):
        # The box has two arrays and both speak for themselves: the totals count both and
        # name both, and EACH array carries its own per-unit numbers - the diagram gives
        # every storage unit its own wire pair to RAM, so its traffic is its own number,
        # not a share of a pooled one.
        snap = {"nvme0n1": [0, 0, 0, 0], "sdb": [0, 0, 0, 0]}
        monkeypatch.setattr(hw, "_diskstats_snapshot", lambda: snap)
        t = [1000.0]
        monkeypatch.setattr(hw.time, "time", lambda: t[0])
        mounts = [("/dev/nvme0n1p1", "/"), ("/dev/sdb1", "/models")]
        hw.disk_io_rates(mounts=mounts)
        snap["nvme0n1"] = [1953125, 0, 0, 0]
        snap["sdb"] = [0, 0, 0, 100]
        t[0] = 1001.0
        out = hw.disk_io_rates(mounts=mounts)
        assert out["device"] == "nvme0n1 · sdb"
        assert out["devices"] == ["nvme0n1", "sdb"]
        assert out["read_mbps"] == 1000.0 and out["iops"] == 100.0
        assert out["units"] == [
            {"name": "nvme0n1", "read_mbps": 1000.0, "write_mbps": 0.0, "iops": 0.0},
            {"name": "sdb", "read_mbps": 0.0, "write_mbps": 0.0, "iops": 100.0}]

    def test_no_mount_table_totals_every_device_it_can_see(self, monkeypatch):
        # Tests and non-Linux dev boxes: with nothing to read the mount table says, every
        # physical device counts - an unnamed total beats one wrong disk name.
        snap = {"nvme0n1": [0, 0, 0, 0], "sdb": [0, 0, 0, 0]}
        monkeypatch.setattr(hw, "_diskstats_snapshot", lambda: snap)
        t = [1000.0]
        monkeypatch.setattr(hw.time, "time", lambda: t[0])
        hw.disk_io_rates(mounts=[])
        snap["nvme0n1"] = [1953125, 0, 0, 0]
        snap["sdb"] = [0, 0, 0, 100]
        t[0] = 1001.0
        out = hw.disk_io_rates(mounts=[])
        assert out["device"] == "nvme0n1 · sdb"
        assert out["read_mbps"] == 1000.0 and out["iops"] == 100.0

    def test_a_call_within_fifty_ms_of_the_last_reads_nothing(self, monkeypatch):
        snap = {"nvme0n1": [0, 0, 0, 0]}
        monkeypatch.setattr(hw, "_diskstats_snapshot", lambda: snap)
        t = [1000.0]
        monkeypatch.setattr(hw.time, "time", lambda: t[0])
        mounts = [("/dev/nvme0n1p1", "/")]
        hw.disk_io_rates(mounts=mounts)
        snap["nvme0n1"] = [1953125, 0, 0, 0]
        t[0] = 1000.01
        assert hw.disk_io_rates(mounts=mounts)["read_mbps"] == 0.0

    def test_a_partition_mount_resolves_to_the_whole_disk(self, monkeypatch):
        # The mount says nvme0n1p1; diskstats says nvme0n1. The rates are the disk's, and
        # the other disk in the box - unmounted here - is not counted.
        snap = {"nvme0n1": [0, 0, 0, 0], "sda": [0, 0, 0, 0]}
        monkeypatch.setattr(hw, "_diskstats_snapshot", lambda: snap)
        t = [1000.0]
        monkeypatch.setattr(hw.time, "time", lambda: t[0])
        mounts = [("/dev/nvme0n1p1", "/")]
        hw.disk_io_rates(mounts=mounts)
        snap["nvme0n1"] = [1953125, 0, 0, 0]
        snap["sda"] = [0, 0, 0, 500]
        t[0] = 1001.0
        out = hw.disk_io_rates(mounts=mounts)
        assert out == {"read_mbps": 1000.0, "write_mbps": 0.0, "iops": 0.0,
                       "device": "nvme0n1", "devices": ["nvme0n1"],
                       "units": [{"name": "nvme0n1", "read_mbps": 1000.0,
                                  "write_mbps": 0.0, "iops": 0.0}]}


class TestMemIoRates:
    """RAM's IO stat: the page cache's read/write traffic, the flow the disk-RAM wires carry."""

    def test_first_call_seeds_the_counters_and_returns_zeros(self, monkeypatch):
        files = {"/proc/vmstat": "pgpgin 1000\npgpgout 20\nnr_free_pages 99\n"}
        monkeypatch.setattr(hw, "Path", _fake_path(files))
        monkeypatch.setattr(hw.time, "time", lambda: 1000.0)
        assert hw.host_mem_io_rates() == {"read_mbps": 0.0, "write_mbps": 0.0}

    def test_the_rates_are_the_delta_over_the_previous_call(self, monkeypatch):
        files = {"/proc/vmstat": "pgpgin 1000\npgpgout 20\n"}
        monkeypatch.setattr(hw, "Path", _fake_path(files))
        t = [1000.0]
        monkeypatch.setattr(hw.time, "time", lambda: t[0])
        hw.host_mem_io_rates()                                # seed
        files["/proc/vmstat"] = "pgpgin 2000\npgpgout 30\n"   # +1000 kB in, +10 kB out
        t[0] = 1001.0
        # kB to MB the same way the disk sampler goes sectors to MB: 1000 kB is ~1 MB.
        assert hw.host_mem_io_rates() == {"read_mbps": 1.0, "write_mbps": 0.0}

    def test_counters_that_go_backwards_read_as_idle(self, monkeypatch):
        files = {"/proc/vmstat": "pgpgin 5\npgpgout 5\n"}
        monkeypatch.setattr(hw, "Path", _fake_path(files))
        t = [1000.0]
        monkeypatch.setattr(hw.time, "time", lambda: t[0])
        hw.host_mem_io_rates()
        files["/proc/vmstat"] = "pgpgin 1\npgpgout 1\n"
        t[0] = 1001.0
        assert hw.host_mem_io_rates() == {"read_mbps": 0.0, "write_mbps": 0.0}

    def test_no_vmstat_is_zeros_not_an_exception(self, monkeypatch):
        monkeypatch.setattr(hw, "Path", _fake_path({"/proc/vmstat": ""}))
        assert hw.host_mem_io_rates() == {"read_mbps": 0.0, "write_mbps": 0.0}


STAT = """\
cpu  999 0 99 900 9000 0 0 0 0 0
cpu0 100 0 0 100 20 0 0 0 0 0
cpu1 0 0 0 0 100 0 0 0 0 0
intr 1 2 3
"""

STAT2 = """\
cpu  999 0 99 900 9000 0 0 0 0 0
cpu0 300 0 0 200 120 0 0 0 0 0
cpu1 100 0 0 0 100 0 0 0 0 0
intr 1 2 3
"""


class TestCoreRates:
    """The CPU node's core grid: one delta-sampled busy percent per /proc/stat core line."""

    def test_first_call_seeds_the_counters_and_returns_zeros(self, monkeypatch):
        monkeypatch.setattr(hw, "Path", _fake_path({"/proc/stat": STAT}))
        assert hw.host_core_rates() == [0.0, 0.0]

    def test_the_rates_are_the_delta_over_the_previous_call(self, monkeypatch):
        files = {"/proc/stat": STAT}
        monkeypatch.setattr(hw, "Path", _fake_path(files))
        hw.host_core_rates()
        # cpu0: +400 jiffies total, +200 idle -> half busy. cpu1: +100 total, no idle -> busy.
        files["/proc/stat"] = STAT2
        assert hw.host_core_rates() == [50.0, 100.0]

    def test_the_aggregate_cpu_line_is_not_a_core(self, monkeypatch):
        monkeypatch.setattr(hw, "Path", _fake_path({"/proc/stat": STAT}))
        assert len(hw.host_core_rates()) == 2

    def test_no_stat_lines_is_an_empty_grid_not_an_exception(self, monkeypatch):
        monkeypatch.setattr(hw, "Path", _fake_path({"/proc/stat": ""}))
        assert hw.host_core_rates() == []


def _units(*names):
    return [{"name": n, "read_mbps": 0.0, "write_mbps": 0.0, "iops": 0.0} for n in names]


class TestDiskGroups:
    def test_up_to_three_disks_keep_a_cable_each(self):
        out = overview._disk_groups(_units("md0", "md1", "nvme2n1"))
        assert [(g["name"], g["label"], g["devices"]) for g in out] == [
            ("md0", "md0", ["md0"]), ("md1", "md1", ["md1"]), ("nvme2n1", "nvme2n1", ["nvme2n1"])]

    def test_more_are_bundled_by_type_with_their_traffic_summed(self):
        # Eight cables between two units was a wall of overlapping lines.
        units = _units("nvme0n1", "nvme1n1", "sda", "sdb", "md0")
        units[0].update(read_mbps=10.0, iops=5.0)
        units[1].update(read_mbps=2.5, write_mbps=1.0, iops=1.0)
        out = overview._disk_groups(units)
        assert [(g["name"], g["label"]) for g in out] == [
            ("nvme", "nvme ×2"), ("sd", "sd ×2"), ("md", "md0")]
        assert (out[0]["read_mbps"], out[0]["write_mbps"], out[0]["iops"]) == (12.5, 1.0, 6.0)
        assert out[1]["devices"] == ["sda", "sdb"]


class TestMachineCables:
    def test_what_joins_what(self):
        nics = [{"name": "enp9s0"}]
        got = [(c["a"], c["b"], c["name"], c.get("card"), [w["rate"] for w in c["wires"]])
               for c in overview._machine_cables(_units("md0"), nics, [0, 1])]
        assert got == [
            ("disk", "ram", "md0", None, ["r:md0", "w:md0"]),
            ("net", "cpu", "", None, ["rx:enp9s0", "tx:enp9s0"]),
            ("ram", "cpu", "", None, ["cpu"]),
            # PCIe per card, so a split model shows which card is working.
            ("ram", "gpu", "", 0, ["gpu:0"]), ("ram", "gpu", "", 1, ["gpu:1"]),
            ("power", "cpu", "", None, ["power:cpu"]),
            ("power", "gpu", "", 1, ["power:gpu"])]

    def test_in_is_one_colour_and_out_the_other_on_disks_and_nics_alike(self):
        cables = overview._machine_cables(_units("md0"), [{"name": "enp9s0"}], [])
        for c in cables[:2]:
            assert [w["color"] for w in c["wires"]] == ["read", "write"]
            # The outbound wire runs the other way: its pulses travel back.
            assert [bool(w.get("back")) for w in c["wires"]] == [False, True]

    def test_nics_are_named_only_when_there_are_several(self):
        two = overview._machine_cables([], [{"name": "enp9s0"}, {"name": "enp1s0"}], [])
        assert [c["name"] for c in two[:2]] == ["enp9s0", "enp1s0"]

    def test_no_cards_means_no_wires_to_them(self):
        assert all(c["b"] != "gpu" for c in overview._machine_cables([], [], []))


class TestMachinePayload:
    def test_every_wire_pulses_at_a_rate_the_payload_carries(self, monkeypatch):
        _wire(monkeypatch)
        p = overview._machine_payload(LLM)
        for c in p["cables"]:
            for w in c["wires"]:
                assert w["rate"] in p["rates"], w

    def test_the_rates(self, monkeypatch):
        _wire(monkeypatch)
        r = overview._machine_payload(LLM)["rates"]
        # Storage: MB/s of 500, over a floor, so a quiet disk still ticks. The NIC: its share of
        # its own 1 Gb/s (125 MB/s), no floor. Power: watts of the box's 600 W limit.
        assert r == pytest.approx({
            "cpu": 0.094, "gpu": 0.37, "gpu:0": 0.37, "gpu:1": 0.0,
            "disk": 0.024, "r:nvme0n1": 0.06, "w:nvme0n1": 0.06,
            "net": 8.4 / 125.0, "rx:enp9s0": 8.4 / 125.0, "tx:enp9s0": 1.25 / 125.0,
            "ram": 0.6 * 0.37, "power": 0.5, "power:gpu": 0.2, "power:cpu": 0.1})

    def test_a_bundle_pulses_at_its_busiest_disk(self, monkeypatch):
        _wire(monkeypatch)
        units = _units("sda", "sdb", "sdc", "sdd")
        units[2]["read_mbps"] = 250.0
        monkeypatch.setattr(hw, "disk_io_rates", lambda: {
            "read_mbps": 250.0, "write_mbps": 0.0, "iops": 0.0, "units": units})
        p = overview._machine_payload(LLM)
        assert p["rates"]["r:sd"] == 0.5 and p["rates"]["w:sd"] == 0.06
        assert [u["name"] for u in p["disk"]["units"]] == ["sda", "sdb", "sdc", "sdd"]

    def test_a_write_heats_the_storage_unit_like_a_read(self, monkeypatch):
        _wire(monkeypatch)
        monkeypatch.setattr(hw, "disk_io_rates", lambda: {
            "read_mbps": 0.0, "write_mbps": 900.0, "iops": 10.0,
            "units": [{"name": "sdb", "read_mbps": 0.0, "write_mbps": 900.0, "iops": 10.0}]})
        r = overview._machine_payload(LLM)["rates"]
        assert r["w:sdb"] == 1.0 and r["disk"] == 1.0

    def test_a_nic_with_no_link_pulses_nothing(self, monkeypatch):
        _wire(monkeypatch)
        monkeypatch.setattr(hw, "net_io_rates", lambda: {"units": [
            {"name": "enp9s0", "rx_mbps": 0.0, "tx_mbps": 0.0, "drops_s": 0.0,
             "speed_mbps": 0.0, "state": "down"}]})
        r = overview._machine_payload(LLM)["rates"]
        assert r["rx:enp9s0"] == r["tx:enp9s0"] == r["net"] == 0.0

    def test_a_container_with_no_host_mount_has_no_nics_and_no_net_cable(self, monkeypatch):
        # Without the host's /sys this namespace sees only the container's own veth, which is not
        # the machine's uplink, so nothing is named and nothing is wired.
        _wire(monkeypatch)
        monkeypatch.setattr(hw, "net_io_rates", lambda: {"units": []})
        p = overview._machine_payload(LLM)
        assert p["net"] == {"units": []} and p["rates"]["net"] == 0.0
        assert all(c["a"] != "net" for c in p["cables"])

    def test_the_readings(self, monkeypatch):
        _wire(monkeypatch)
        monkeypatch.setattr(hw, "strata_arena_gb", lambda: 12.0)
        p = overview._machine_payload(LLM)
        assert p["cpu"] == {"pct": 9.4, "load1": 1.5, "threads": 16, "cores": [4.0, 91.0, 0.0, 55.0],
                            "temp_c": 61.0, "level": ""}
        assert p["ram"] == {"used_gb": 24.0, "total_gb": 64.0, "avail_gb": 40.0, "pinned_gb": 12.0,
                            "read_mbps": 3.0, "write_mbps": 0.4, "swap_used_gb": 1.5,
                            "swap_total_gb": 8.0, "level": ""}
        assert (p["disk"]["read_mbps"], p["disk"]["write_mbps"]) == (12.0, 3.0)
        assert [(d["label"], d["free_gb"], d["level"]) for d in p["disk"]["free"]] == [
            ("models", 800.0, ""), ("docker", 10.0, "crit")]
        assert p["net"]["units"][0]["speed_mbps"] == 1000.0
        assert p["power"]["wall_w"] == 300.0 and p["power"]["level"] == ""
        assert p["power"]["hottest_label"] == "NVMe" and p["power"]["temp_level"] == "warn"

    def test_the_numbers_turn_amber_and_red_where_the_box_strip_does(self, monkeypatch):
        _wire(monkeypatch)
        monkeypatch.setattr(hw, "host_load", lambda: {
            "load1": 40.0, "load5": 30.0, "load15": 20.0, "cores": 16, "pct": 100.0, "ok": True})
        monkeypatch.setattr(hw, "host_ram_available_gb", lambda: 12.0)
        p = overview._machine_payload(LLM)
        assert p["cpu"]["level"] == "crit" and p["rates"]["cpu"] == 1.0
        assert p["ram"]["level"] == "warn"

    def test_no_meminfo_is_zeros_and_no_alarm(self, monkeypatch):
        _wire(monkeypatch)
        monkeypatch.setattr(hw, "host_ram_gb", lambda: 0.0)
        monkeypatch.setattr(hw, "host_ram_available_gb", lambda: 0.0)
        ram = overview._machine_payload(LLM)["ram"]
        assert ram["total_gb"] == 0.0 and ram["used_gb"] == 0.0 and ram["level"] == ""

    def test_each_card_has_its_thermals_memory_and_tenants(self, monkeypatch):
        _wire(monkeypatch)
        g0, g1 = overview._machine_payload(LLM)["gpus"]
        # Power against the enforced cap; a card whose fan reads zero is not told about its fan.
        assert g0["therm_txt"] == "57°C · 120/175 W · fan 30%"
        assert g1["therm_txt"] == "52°C · 1/175 W"
        assert g0["util"] == 37 and g0["mem_txt"] == "vram busy 34%"
        assert [(s["label"], s["kind"]) for s in g0["segs"]] == [("llama-gpu0", "llm")]
        assert g0["kinds"] == {"llama-gpu0": "llm"} and g0["glow"] == "llm"
        assert "llama-gpu0" in g0["chips_html"] and "64 tok/s" in g0["chips_html"]
        assert "comfy" in g1["chips_html"]

    def test_a_tenant_that_can_be_ejected_keeps_its_button(self, monkeypatch):
        _wire(monkeypatch)
        g0, g1 = overview._machine_payload(LLM)["gpus"]
        assert 'hx-post="/gpu-tenants/comfy/eject"' in g1["chips_html"]
        assert "/eject" not in g0["chips_html"]


class TestShortCard:
    def test_the_vendor_goes_and_the_model_stays(self):
        assert overview._short_card("NVIDIA GeForce RTX 5070") == "RTX 5070"
        assert overview._short_card("AMD Radeon AI PRO R9700") == "R9700"
        assert overview._short_card("Arc B580") == "Arc B580"


class TestMachineEndpoints:
    def test_the_dashboard_loads_the_machine_once(self, web):
        # Once, not on a poll: the panel's own script patches the numbers, so an HTMX swap
        # here would restart the pulses every second.
        assert 'hx-get="/machine" hx-trigger="load"' in web.get("/").text

    def test_machine_renders_every_unit_and_the_first_reading(self, web):
        r = web.get("/machine")
        assert r.status_code == 200 and "The machine" in r.text
        for u in ("disk", "net", "ram", "cpu", "power", "gpu"):
            assert f'id="machine-unit-{u}"' in r.text
        first = json.loads(re.search(r'id="machine-first">(.*?)</script>', r.text, re.S).group(1))
        assert set(first) == set(web.get("/machine/data").json())
        assert re.search(r'data-m="no-gpu">No GPU readings yet', r.text)   # the empty box says so

    def test_machine_data_on_an_empty_box(self, web):
        d = web.get("/machine/data").json()
        assert set(d) == {"ts", "cpu", "ram", "disk", "net", "power", "gpus", "cables", "rates"}
        assert d["gpus"] == []

    def test_the_api_serves_the_same_feed_without_the_markup(self, web, monkeypatch):
        async def llm():
            return LLM
        _wire(monkeypatch)
        monkeypatch.setattr(overview, "_llm_activity", llm)
        d = web.get("/api/v1/machine").json()
        assert d["version"] == 1 and len(d["gpus"]) == 2
        assert all("chips_html" not in g for g in d["gpus"])
        assert "chips_html" in web.get("/machine/data").json()["gpus"][0]
        assert "/api/v1/machine" in str(web.get("/api/v1").json())
