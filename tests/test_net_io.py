"""The box's network traffic, read through the HOST's sysfs.

/proc/net/dev is namespaced: inside model-loader's bridge network it lists lo and the container's
own eth0 veth and nothing else, so the machine's NIC is not in there at all. The counters therefore
come from the host's /sys/class/net, bind-mounted at /host/sys (HOST_SYS_PATH says where), which
is also the only place the negotiated link speed and operstate live - facts the network node needs,
because "0.4 MB/s" means something different on a 1 Gb/s NIC than on an unplugged one.

These tests build that tree with real directories: the whole point is WHICH interfaces the census
admits, and no string stub can answer that.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from app import hw


def _iface(root: Path, name: str, rx: int = 0, tx: int = 0, drops: int = 0,
           speed: str = "1000", state: str = "up", physical: bool = True) -> Path:
    """One interface as the kernel lays it out, with a statistics dir and link attributes."""
    d = root / "class" / "net" / name
    (d / "statistics").mkdir(parents=True)
    if physical:
        (d / "device").mkdir()          # a PCI-backed NIC carries this link; software does not
    for f, v in (("rx_bytes", rx), ("tx_bytes", tx),
                 ("rx_dropped", drops), ("tx_dropped", 0)):
        (d / "statistics" / f).write_text(f"{v}\n")
    (d / "speed").write_text(f"{speed}\n")
    (d / "operstate").write_text(f"{state}\n")
    return d


def _retouch(d: Path, rx: int, tx: int, drops: int = 0) -> None:
    (d / "statistics" / "rx_bytes").write_text(f"{rx}\n")
    (d / "statistics" / "tx_bytes").write_text(f"{tx}\n")
    (d / "statistics" / "rx_dropped").write_text(f"{drops}\n")


@pytest.fixture(autouse=True)
def _host_sysfs(monkeypatch, tmp_path):
    """A host sysfs in tmp_path with the mount pointer aimed at it, and a clean delta cache."""
    hw._NET_IO_CACHE.clear()
    (tmp_path / "class" / "net").mkdir(parents=True)
    monkeypatch.setenv("HOST_SYS_PATH", str(tmp_path))
    yield tmp_path
    hw._NET_IO_CACHE.clear()


class TestCensus:
    def test_only_pci_backed_interfaces_get_a_wire(self, tmp_path):
        # As measured on the box: one real NIC, a docker bridge, eight br-* peers of containers'
        # eth0s, their veths and lo. The device link is what separates them - speed cannot, since
        # the bridges cheerfully negotiate 10 Gb/s.
        _iface(tmp_path, "enp9s0")
        _iface(tmp_path, "docker0", speed="0", state="down", physical=False)
        _iface(tmp_path, "br-be12f9dbc751", speed="10000", physical=False)
        _iface(tmp_path, "veth2464d13", speed="10000", physical=False)
        _iface(tmp_path, "lo", speed="invalid", state="unknown", physical=False)
        assert hw.net_io_rates()["devices"] == ["enp9s0"]

    def test_a_container_namespace_yields_no_nics_not_the_veth_it_thinks_is_one(self, monkeypatch):
        # With no host mount the fallback is this namespace's /sys. A container there sees only lo
        # and its own eth0 (no device link), so the census comes back empty and the node says so -
        # it does not present the veth as if it were the machine's uplink.
        monkeypatch.setenv("HOST_SYS_PATH", "/nonexistent-host-sys")
        monkeypatch.setattr(hw, "_net_sysfs_root", lambda: Path("/definitely/not/here"))
        assert hw.net_io_rates() == {"rx_mbps": 0.0, "tx_mbps": 0.0, "devices": [], "units": []}

    def test_the_fallback_without_a_mount_is_this_kernels_sysfs(self, monkeypatch):
        monkeypatch.setenv("HOST_SYS_PATH", "/nonexistent-host-sys")
        assert hw._net_sysfs_root() == Path("/sys/class/net")


class TestRates:
    def test_first_call_seeds_the_counters_and_returns_zeros(self, tmp_path, monkeypatch):
        _iface(tmp_path, "enp9s0", rx=1_000_000, tx=2_000_000)
        monkeypatch.setattr(hw.time, "time", lambda: 1000.0)
        assert hw.net_io_rates() == {
            "rx_mbps": 0.0, "tx_mbps": 0.0, "devices": ["enp9s0"],
            "units": [{"name": "enp9s0", "rx_mbps": 0.0, "tx_mbps": 0.0, "drops_s": 0.0,
                       "speed_mbps": 1000.0, "state": "up"}]}

    def test_the_rates_are_the_delta_over_the_previous_call(self, tmp_path, monkeypatch):
        nic = _iface(tmp_path, "enp9s0", rx=0, tx=0)
        clock = iter([1000.0, 1002.0])
        monkeypatch.setattr(hw.time, "time", lambda: next(clock))
        hw.net_io_rates()                                    # seeds
        _retouch(nic, rx=25_000_000, tx=5_000_000, drops=200)
        out = hw.net_io_rates()
        assert out["units"] == [{"name": "enp9s0", "rx_mbps": 12.5, "tx_mbps": 2.5,
                                 "drops_s": 100.0, "speed_mbps": 1000.0, "state": "up"}]
        assert (out["rx_mbps"], out["tx_mbps"]) == (12.5, 2.5)

    def test_two_nics_are_totalled_but_stay_listed_apart(self, tmp_path, monkeypatch):
        a = _iface(tmp_path, "enp9s0", rx=0, tx=0)
        b = _iface(tmp_path, "enp1s0", rx=0, tx=0, speed="2500")
        clock = iter([1000.0, 1001.0])
        monkeypatch.setattr(hw.time, "time", lambda: next(clock))
        hw.net_io_rates()
        _retouch(a, 10_000_000, 0)
        _retouch(b, 0, 4_000_000)
        out = hw.net_io_rates()
        assert [(u["name"], u["rx_mbps"], u["tx_mbps"]) for u in out["units"]] == [
            ("enp1s0", 0.0, 4.0), ("enp9s0", 10.0, 0.0)]
        assert (out["rx_mbps"], out["tx_mbps"]) == (10.0, 4.0)

    def test_an_interface_that_just_appeared_is_listed_at_rest(self, tmp_path, monkeypatch):
        # No previous counters for it means no rate: inventing one out of a total-so-far would
        # claim the box downloaded something it did not.
        _iface(tmp_path, "enp9s0", rx=0, tx=0)
        hw.net_io_rates()
        _iface(tmp_path, "enp1s0", rx=50_000_000, tx=80_000_000, speed="2500")
        unit = {u["name"]: u for u in hw.net_io_rates()["units"]}["enp1s0"]
        assert (unit["rx_mbps"], unit["tx_mbps"]) == (0.0, 0.0)
        assert unit["speed_mbps"] == 2500.0


class TestLinkFacts:
    def test_a_cable_that_is_not_plugged_in_reports_no_link(self, tmp_path):
        _iface(tmp_path, "enp9s0", speed="-1", state="down")
        unit = hw.net_io_rates()["units"][0]
        assert unit["speed_mbps"] == 0.0 and unit["state"] == "down"

    def test_drops_are_counted_where_they_happen(self, tmp_path, monkeypatch):
        nic = _iface(tmp_path, "enp9s0", rx=0, tx=0, drops=0)
        clock = iter([1000.0, 1005.0])
        monkeypatch.setattr(hw.time, "time", lambda: next(clock))
        hw.net_io_rates()
        _retouch(nic, rx=0, tx=0, drops=12_168)              # as measured on enp9s0
        assert hw.net_io_rates()["units"][0]["drops_s"] == 2433.6
