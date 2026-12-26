"""The machine diagram's new telemetry, its payload math, and its two endpoints.

The disk sampler is the box's I/O figure - hw.py knew capacity only - a delta over
/proc/diskstats across EVERY mounted whole-disk (boot partitions and snap loops are
plumbing), with per-unit numbers because the diagram gives each storage unit its own wire
pair to RAM. The payload turns each unit's telemetry into pulse rates (a wire pulses at
its own unit's own directional traffic), /machine renders the topology once, and
/machine/data re-answers it every second for the browser's patch loop.
"""
from __future__ import annotations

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


class TestMachinePayload:
    def test_each_units_pulse_rate_is_its_own_utilisation(self, monkeypatch):
        _wire(monkeypatch)
        p = overview._machine_payload(LLM)
        # cpu 9.4% of cores; ram 24 of 64 GB in use; gpu the BUSIEST card's 37%. The disk's
        # rates are PER STORAGE UNIT and DIRECTIONAL: the read wire pulses at that unit's
        # reads (12/500) and the write wire at its writes (3/500) - both under the floor,
        # so the trickle IS the floor - and the node glow at the busier of the two against
        # the iops ceiling.
        # The NIC wires pulse at their share of ITS OWN negotiated capacity (1 Gb/s =
        # 125 MB/s), and unlike the storage wires they get no floor: a link with nothing on it
        # is genuinely still, and its card says whether the cable is even in.
        assert p["rates"] == pytest.approx(
            {"cpu": 0.094, "ram": 0.375, "gpu": 0.37, "disk": 0.024,
             "r:nvme0n1": 0.06, "w:nvme0n1": 0.06,
             "rx:enp9s0": 8.4 / 125.0, "tx:enp9s0": 1.25 / 125.0, "net": 8.4 / 125.0})
        assert p["gpu_rate"] == pytest.approx(0.37)
        # The wire table the browser runs on: one read/write PAIR per storage unit out of the
        # single storage box into RAM, one rx/tx PAIR per physical NIC into the CPU, then the
        # memory bus and PCIe. Each pair's rate is that unit's own traffic; the glow is its
        # busiest device's. kind says which fan a cable belongs to - the markup draws one loop
        # per fan, so the two can never borrow each other's wires.
        assert [(e["id"], e["rate"]) for e in p["edges"]] == [
            ("e-disk-r0", "r:nvme0n1"), ("e-disk-w0", "w:nvme0n1"),
            ("e-net-rx0", "rx:enp9s0"), ("e-net-tx0", "tx:enp9s0"),
            ("e-ram-cpu", "cpu"), ("e-ram-gpu", "gpu")]

    def test_each_unit_is_one_cable_that_scans_read_then_write(self):
        # Bundled like real cables AND in the order they read: an array's read and write run
        # down ONE side of the line between the cards - even arrays before it, odd after it -
        # with the READ FIRST, so the fan scans md0 read, md0 write, md1 read, md1 write
        # top-to-bottom (or left-to-right when storage sits above RAM). Mirroring each cable
        # across the line, which is what this did, reversed whichever cable was mirrored into
        # write-then-read; splitting reads and writes into opposite halves lost "which line is
        # md0's" altogether.
        #
        # off is PIXELS along drawEdges' CANONICAL normal - down when the fan stacks vertically,
        # right when it stacks horizontally - so it is a physical coordinate that reading order
        # sorts by: reversed travel (every write runs ram->disk) no longer flips a wire to the
        # other side.
        units = [{"name": "md0", "read_mbps": 0.0, "write_mbps": 0.0, "iops": 0.0},
                 {"name": "md1", "read_mbps": 0.0, "write_mbps": 0.0, "iops": 0.0}]
        edges = overview._machine_edges(units)
        by_rate = {e["rate"]: e for e in edges}

        # Lanes: each cable's wires 12 px and 28 px from the centre line, a further array
        # stacking outward by another 32. drawEdges clamps them to what both cards can take.
        assert by_rate["r:md0"]["off"] == -28 and by_rate["w:md0"]["off"] == -12
        assert by_rate["r:md1"]["off"] == 12 and by_rate["w:md1"]["off"] == 28
        # One cable per unit: both of its wires on the same side of the bus...
        assert by_rate["r:md0"]["off"] < 0 and by_rate["w:md0"]["off"] < 0
        assert by_rate["r:md1"]["off"] > 0 and by_rate["w:md1"]["off"] > 0
        # ...and every cable reads read-then-write in the SAME direction, the whole point of
        # the canonical normal: sorting the fan by off gives it its reading order.
        for name in ("md0", "md1"):
            assert by_rate[f"r:{name}"]["off"] < by_rate[f"w:{name}"]["off"]
        # A third array moves to an OUTER lane rather than landing on the first two, and keeps
        # the same reading order.
        units.append({"name": "md2", "read_mbps": 0.0, "write_mbps": 0.0, "iops": 0.0})
        third = {e["rate"]: e for e in overview._machine_edges(units)}
        assert third["r:md2"]["off"] == -60 and third["w:md2"]["off"] == -44
        assert third["r:md2"]["off"] < by_rate["r:md0"]["off"]
        assert third["r:md2"]["off"] < third["w:md2"]["off"]
        assert [e["id"] for e in edges[:4]] == ["e-disk-r0", "e-disk-w0",
                                                "e-disk-r1", "e-disk-w1"]
        # ONE label per cable, sitting BETWEEN its two wires: a pill is sixty-odd pixels wide
        # while one cable's lanes are sixteen apart, so a word placed on a wire prints over the
        # neighbouring cable's word - and the write needs no word of its own.
        assert by_rate["w:md0"]["wl"] == "" and by_rate["r:md0"]["wl"] == "wl-r0"
        for name in ("md0", "md1"):
            read, write = by_rate[f"r:{name}"], by_rate[f"w:{name}"]
            assert read["off"] < read["loff"] < write["off"]
        # Each cable's word sits at its own point along the bus, so parallel cables between the
        # same two cards never stack their words on one pixel.
        assert [(e["lp"], e["wl"]) for e in edges[:4] if e["wl"]] == [(0.3, "wl-r0"),
                                                                      (0.5, "wl-r1")]
        # The bus and PCIe stay on the line itself.
        assert by_rate["cpu"]["off"] == 0 and by_rate["gpu"]["off"] == 0

    def test_the_nic_cables_scan_in_then_out(self):
        # The NIC is wired to the CPU with the same bundling as a storage array: rx (into the
        # box) first in reading order, tx after it, one label between the two. kind tags which
        # fan a cable belongs to so the markup can draw one loop per fan instead of guessing by
        # rate prefix - "rx:" would otherwise borrow the storage loop's "r:".
        nics = [{"name": "enp9s0", "rx_mbps": 3.0, "tx_mbps": 12.0, "drops_s": 0.0,
                 "speed_mbps": 1000.0, "state": "up"},
                {"name": "enp1s0", "rx_mbps": 0.0, "tx_mbps": 0.0, "drops_s": 0.0,
                 "speed_mbps": 2500.0, "state": "up"}]
        # One table holding a storage array AND the NIC, because the point of this test is that
        # the two cables agree about what green and purple mean.
        units = [{"name": "md0", "read_mbps": 0.0, "write_mbps": 0.0, "iops": 0.0}]
        by_rate = {e["rate"]: e for e in overview._machine_edges(units, nics)}
        for nic in ("enp9s0", "enp1s0"):
            rx, tx = by_rate[f"rx:{nic}"], by_rate[f"tx:{nic}"]
            assert rx["kind"] == tx["kind"] == "net"
            assert (rx["a"], rx["b"]) == ("net", "cpu")      # inbound: the NIC into the CPU
            assert (tx["a"], tx["b"]) == ("cpu", "net")      # outbound: the stack back out
            # in before out along the reading axis, and the word between its two wires.
            assert rx["off"] < rx["loff"] < tx["off"]
        # The NIC's colours are not its own: inbound IS a read and outbound IS a write, so they
        # borrow storage's two hexes exactly. A third meaning for sky - the fabric colour - would
        # make one colour mean two things depending on which cable it was on.
        disk_r, disk_w = by_rate["r:md0"]["color"], by_rate["w:md0"]["color"]
        assert by_rate["rx:enp9s0"]["color"] == disk_r
        assert by_rate["tx:enp9s0"]["color"] == disk_w
        # One word per cable, and no word of its own for tx: the rule that keeps a storage
        # array's pair to one name.
        assert by_rate["rx:enp9s0"]["wl"] == "wl-nx0" and by_rate["tx:enp9s0"]["wl"] == ""

    def test_the_nic_line_names_speed_always_and_drops_only_when_they_happen(self, monkeypatch):
        # The negotiated speed is a fact about the cable, so it is printed even at rest - an idle
        # wire and an unplugged one must not look alike. Dropped packets are traffic-shaped: a few
        # every few seconds would print as "0 drop/s", which reads as a clean NIC, so that part of
        # the line waits until a second actually has packets falling on the floor.
        _wire(monkeypatch)

        def nics(drops):
            monkeypatch.setattr(overview.hw, "net_io_rates", lambda: {
                "rx_mbps": 0.0, "tx_mbps": 0.0, "devices": ["enp9s0"],
                "units": [{"name": "enp9s0", "rx_mbps": 0.0, "tx_mbps": 0.0, "drops_s": drops,
                           "speed_mbps": 1000.0, "state": "up"}]})
            return overview._machine_payload(LLM)["net"]["sub"]

        import re
        assert "1 Gb/s" in nics(0.0) and "drop" not in re.sub("<[^>]+>", "", nics(0.0))
        assert "2434 drop/s" in re.sub("<[^>]+>", "", nics(2433.6))

    def test_a_container_with_no_host_mount_says_so_and_wires_nothing(self, monkeypatch):
        # Without the host's /sys this namespace sees only lo and the container's own eth0 veth,
        # so there is no uplink to name. The node admits that rather than presenting the veth as
        # if it were the machine's cable or inventing a rate - and no net wires are drawn at all.
        _wire(monkeypatch)
        monkeypatch.setattr(overview.hw, "net_io_rates", lambda: {
            "rx_mbps": 0.0, "tx_mbps": 0.0, "devices": [], "units": []})
        p = overview._machine_payload(LLM)
        assert p["net"]["num"] == "idle"
        assert p["net"]["sub"] == "host sysfs is not mounted"
        assert [e for e in p["edges"] if e["kind"] == "net"] == []
        assert p["rates"]["net"] == 0.0

    def test_the_numbers_each_unit_says(self, monkeypatch):
        _wire(monkeypatch)
        p = overview._machine_payload(LLM)
        # The words are coloured with the pulse they describe: load amber (the bus wire's
        # colour), read green and write purple - on disk AND on RAM, because RAM's read and
        # write ARE the disk wires' traffic, counted where it lands.
        assert p["cpu"]["num"] == "9%"
        assert p["cpu"]["sub"] == ('<span class="text-amber-600 dark:text-amber-400">load</span> '
                                   '1.50 · 16 cores')
        # The core grid rides the same payload: one busy percent per core, ready to light a
        # cell each - the template renders them on the heat ramp, the poll recolours them.
        assert p["cpu"]["cores"] == [4.0, 91.0, 0.0, 55.0]
        # The network card names each NIC with its in/out, the speed it negotiated (so an idle
        # wire and an unplugged one are distinguishable) and its drops; VRAM busy is said by the
        # card whose driver reports it, in words that keep it clear of the PCIe path's claim.
        assert p["net"]["num"] == "9.7 MB/s"
        assert p["net"]["sub"] == (
            '<span class="block" title="enp9s0: in / out MB/s, drops/s">'
            '<span class="font-semibold text-slate-600 dark:text-slate-300">enp9s0</span> '
            '<span class="text-emerald-600 dark:text-emerald-400">8.4</span>/'
            '<span class="text-violet-600 dark:text-violet-400">1.2</span> MB/s · 1 Gb/s</span>')
        assert p["gpus"][0]["mem_txt"] == "vram busy 34%"
        assert p["ram"]["num"] == "24.0/64 GB"
        assert p["ram"]["sub"] == (
            '<span class="text-emerald-600 dark:text-emerald-400">read 3.0 MB/s</span>'
            ' · <span class="text-violet-600 dark:text-violet-400">write 0.4 MB/s</span>')
        # ONE storage box for the whole box: the headline is its total reads, and the sub
        # line lists every array - name, read green over write purple, iops after - because
        # a pooled headline alone would hide which array is working.
        assert p["disk"]["num"] == "12.0 MB/s"
        assert p["disk"]["sub"] == (
            '<span class="block" title="nvme0n1: read / write MB/s, iops">'
            '<span class="font-semibold text-slate-600 dark:text-slate-300">nvme0n1</span> '
            '<span class="text-emerald-600 dark:text-emerald-400">12.0</span>/'
            '<span class="text-violet-600 dark:text-violet-400">3.0</span> MB/s'
            ' · 40 iops</span>')

    def test_the_arena_is_named_when_strata_pins_it(self, monkeypatch):
        _wire(monkeypatch)
        monkeypatch.setattr(hw, "strata_arena_gb", lambda: 12.0)
        p = overview._machine_payload(LLM)
        assert p["ram"]["sub"].endswith(" · 12 GB pinned by strata")

    def test_no_meminfo_says_so_and_pulses_nothing(self, monkeypatch):
        _wire(monkeypatch)
        monkeypatch.setattr(hw, "host_ram_gb", lambda: 0.0)
        monkeypatch.setattr(hw, "host_ram_available_gb", lambda: 0.0)
        p = overview._machine_payload(LLM)
        assert p["ram"]["num"] == "no reading"
        assert p["ram"]["sub"] == "meminfo is not answering"
        assert p["rates"]["ram"] == 0.0

    def test_a_load_average_above_the_core_count_saturates(self, monkeypatch):
        _wire(monkeypatch)
        monkeypatch.setattr(hw, "host_load", lambda: {
            "load1": 40.0, "load5": 30.0, "load15": 20.0, "cores": 16, "pct": 250.0, "ok": True})
        assert overview._machine_payload(LLM)["rates"]["cpu"] == 1.0

    def test_a_storage_units_rate_saturates_at_its_reference_ceiling(self, monkeypatch):
        _wire(monkeypatch)
        monkeypatch.setattr(hw, "disk_io_rates", lambda: {
            "read_mbps": 900.0, "write_mbps": 0.0, "iops": 10.0, "device": "sdb",
            "devices": ["sdb"],
            "units": [{"name": "sdb", "read_mbps": 900.0, "write_mbps": 0.0, "iops": 10.0}]})
        rates = overview._machine_payload(LLM)["rates"]
        assert rates["r:sdb"] == 1.0 and rates["disk"] == 1.0

    def test_the_gpu_node_carries_both_cards_with_thermals_and_chips(self, monkeypatch):
        _wire(monkeypatch)
        p = overview._machine_payload(LLM)
        assert [g["index"] for g in p["gpus"]] == [0, 1]
        # The old panels' thermals, spelled identically: power against the enforced cap,
        # and a card whose fan reads zero is not told about its fan.
        assert p["gpus"][0]["therm_txt"] == "57°C · 120 / 175 W · fan 30%"
        assert p["gpus"][1]["therm_txt"] == "52°C · 1 / 175 W"
        assert p["gpus"][0]["num"] == "37%" and p["gpus"][1]["num"] == "0%"
        assert "llama-gpu0" in p["gpus"][0]["chips_html"] and "64 tok/s" in p["gpus"][0]["chips_html"]
        assert "comfy" in p["gpus"][1]["chips_html"]


class TestMachineEndpoints:
    def test_the_dashboard_loads_the_machine_once(self, web):
        # Once, not on a poll: the panel's own script patches the numbers, so an HTMX swap
        # here would restart the pulse dots every second.
        assert 'hx-get="/machine" hx-trigger="load"' in web.get("/").text

    def test_machine_renders_the_topology(self, web):
        r = web.get("/machine")
        assert r.status_code == 200
        assert "The machine" in r.text and "ml-glass" in r.text
        for node in ("machine-node-cpu", "machine-node-ram",
                     "machine-node-disk", "machine-node-gpu"):
            assert f'id="{node}"' in r.text
        # One wire pair and one label PER STORAGE UNIT's CABLE the box actually has, all
        # leaving the single storage box - however many /proc/mounts says on whatever
        # machine runs the tests. The cable gets one word between its two wires, not a pill
        # per wire: two pills cannot fit in the lane gap.
        d = web.get("/machine/data").json()
        pairs = [e for e in d["edges"] if e["rate"][:2] in ("r:", "w:")]
        for i in range(len(pairs) // 2):
            assert f'id="e-disk-r{i}"' in r.text and f'id="e-disk-w{i}"' in r.text
            assert f'id="wl-r{i}"' in r.text and f'id="wl-w{i}"' not in r.text
        assert "Storage" in r.text
        assert "No GPU readings yet" in r.text      # the empty box's GPU node says so

    def test_machine_data_is_the_same_contract_as_json(self, web):
        d = web.get("/machine/data")
        assert d.status_code == 200
        payload = d.json()
        assert set(payload) == {"cpu", "ram", "disk", "net", "gpus", "gpu_rate", "edges",
                                 "rates"}
        # The wire pulses are the units' own: cpu, ram, gpu, the storage box's and network
        # nodes' glows, plus r:/w: per storage unit and rx:/tx: per NIC.
        names = {e["rate"][2:] for e in payload["edges"] if e["kind"] == "disk"}
        nics = {e["rate"][3:] for e in payload["edges"] if e["kind"] == "net"}
        assert set(payload["rates"]) == (
            {"cpu", "ram", "gpu", "disk", "net"}
            | {f"{k}:{n}" for n in names for k in ("r", "w")}
            | {f"{k}:{n}" for n in nics for k in ("rx", "tx")})
        assert payload["gpus"] == []                # empty box: no cards, no chips
