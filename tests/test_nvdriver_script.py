"""nvdriver.sh on a pretend machine (NVDRIVER_TEST_ROOT): the boot line it writes, the modprobe
rule that picks the driver, and its safety state machine (armed -> trying -> on, and every way
back to NVIDIA's own driver)."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "nvdriver.sh"
CARDS = ("0000:01:00.0", "0000:02:00.0")
FLAG = "gpu_shepherd.nvdriver=1"
pytestmark = pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")

# modprobe pretends to load a driver: it binds every card to it (nvidia_rs fails if $T/rs-fails exists).
MODPROBE = r'''
echo "modprobe $*" >>"$T/calls"
[ "$1" = -a ] && shift
case "$1" in
  nvidia_rs) [ -e "$T/rs-fails" ] && exit 1; mkdir -p "$T/sys/module/nvidia_rs"; drv=nvidia_rs ;;
  nvidia*)   mkdir -p "$T/sys/module/nvidia"; drv=nvidia ;;
  *) exit 0 ;;
esac
for d in "$T"/sys/bus/pci/devices/*; do
  [ "$(cat "$d/class")" = 0x030000 ] && ln -sfn "../../../bus/pci/drivers/$drv" "$d/driver"
done
exit 0
'''

STUBS = {
    "update-grub": "exit 0",
    "systemctl": 'echo "systemctl $*" >>"$T/calls"; exit 0',
    "modinfo": '[ -f "$T/built-module" ]',
    "modprobe": MODPROBE,
    "depmod": "exit 0",
    "udevadm": "exit 0",
    "nvidia-smi": 'cat "$T/smi" 2>/dev/null; exit 0',
    "lspci": 'echo "01:00.0 VGA compatible controller: NVIDIA Corporation GA104 [GeForce RTX 3070] (rev a1)"',
    "mokutil": 'echo "SecureBoot disabled"',
}


class Machine:
    def __init__(self, root: Path):
        self.root = root
        bindir = root / "bin"
        bindir.mkdir()
        for name, body in STUBS.items():
            p = bindir / name
            p.write_text('#!/bin/bash\nT="$NVDRIVER_TEST_ROOT"\n' + body + "\n")
            p.chmod(0o755)
        for pci in CARDS:
            d = root / "sys/bus/pci/devices" / pci
            d.mkdir(parents=True)
            (d / "vendor").write_text("0x10de\n")
            (d / "class").write_text("0x030000\n")
            (d / "device").write_text("0x2484\n")
        audio = root / "sys/bus/pci/devices/0000:01:00.1"
        audio.mkdir(parents=True)
        (audio / "vendor").write_text("0x10de\n")
        (audio / "class").write_text("0x040300\n")
        (audio / "device").write_text("0x228b\n")
        (root / "sys/module/nvidia").mkdir(parents=True)
        (root / "sys/module/nvidia/version").write_text("580.178.04\n")
        (root / "etc/default").mkdir(parents=True)
        (root / "etc/default/grub").write_text('GRUB_CMDLINE_LINUX_DEFAULT="quiet splash"\n')
        (root / "etc/systemd/system").mkdir(parents=True)
        (root / "run").mkdir()
        (root / "proc/sys/kernel/random").mkdir(parents=True)
        (root / "proc/version").write_text("Linux version 6.8.0\n")
        (root / "data").mkdir()
        (root / "compose.yaml").write_text(f"    environment:\n      SHEPHERD_DATA_DIR: {root / 'data'}\n")
        shutil.copy(SCRIPT, root / "nvdriver.sh")
        self.env = {**os.environ, "NVDRIVER_TEST_ROOT": str(root), "PATH": f"{bindir}:{os.environ['PATH']}"}
        self.boot(nvd=False)

    def install(self) -> None:
        """What a successful --install leaves behind (the build itself needs the real thing)."""
        (self.root / "built-module").touch()
        host = self.root / "var/lib/gpu-shepherd-nvdriver"
        host.mkdir(parents=True, exist_ok=True)
        (host / "built").write_text("f817744\n6.8.0\n")

    def boot(self, nvd: bool, gpus: int = 2) -> None:
        """A fresh boot: with the option, no driver is loaded until the boot service picks one;
        without it, udev loads NVIDIA's driver as usual."""
        cmdline = "quiet splash" + (f" {FLAG}" if nvd else "")
        (self.root / "proc/cmdline").write_text(cmdline + "\n")
        (self.root / "proc/sys/kernel/random/boot_id").write_text(os.urandom(8).hex() + "\n")
        (self.root / "smi").write_text("".join(f"GPU {i}: NVIDIA GeForce RTX 3070 (UUID: x)\n" for i in range(gpus)))
        shutil.rmtree(self.root / "run/gpu-shepherd-nvdriver", ignore_errors=True)
        shutil.rmtree(self.root / "sys/module/nvidia_rs", ignore_errors=True)
        for pci in CARDS:
            link = self.root / "sys/bus/pci/devices" / pci / "driver"
            if link.is_symlink():
                link.unlink()
            if not nvd:
                link.symlink_to("../../../bus/pci/drivers/nvidia")

    def reboot(self, gpus: int = 2, recovery: bool = False) -> None:
        """Boot with whatever the boot line says now (recovery mode leaves it out), then run the boot service."""
        self.boot(nvd=self.configured() and not recovery, gpus=gpus)
        self.run("--boot")

    def run(self, *args: str, check: bool = True) -> subprocess.CompletedProcess:
        r = subprocess.run(["bash", str(self.root / "nvdriver.sh"), *args], env=self.env,
                           capture_output=True, text=True, timeout=60)
        if check:
            assert r.returncode == 0, r.stdout + r.stderr
        return r

    def configured(self) -> bool:
        p = self.root / "etc/default/grub.d/99-gpu-shepherd-nvdriver.cfg"
        if not p.exists():
            return False
        assert f'GRUB_CMDLINE_LINUX_DEFAULT="${{GRUB_CMDLINE_LINUX_DEFAULT:-}} {FLAG}"' in p.read_text()
        return True

    def status(self) -> dict:
        return json.loads((self.root / "data/nvdriver/status.json").read_text())

    def state(self) -> str:
        return self.status()["state"]

    def drivers(self) -> list[str]:
        return [c["driver"] for c in self.status()["cards"]]


@pytest.fixture
def m(tmp_path) -> Machine:
    machine = Machine(tmp_path)
    machine.install()
    return machine


def test_check_lists_the_cards(m):
    m.run("--check")
    st = m.status()
    assert [c["pci"] for c in st["cards"]] == list(CARDS) and m.drivers() == ["nvidia", "nvidia"]
    assert st["installed"] and st["built"] and st["state"] == "off" and st["blocker"] == ""
    assert st["nvidia_version"] == "580.178.04" and not st["active"] and not st["configured"]


def test_on_then_a_good_boot_confirms(m):
    m.run("--on")
    assert m.configured() and m.state() == "armed"
    assert (m.root / "etc/modprobe.d/gpu-shepherd-nvdriver.conf").exists()
    m.reboot()
    assert m.state() == "trying" and m.drivers() == ["nvidia_rs", "nvidia_rs"]
    assert (m.root / "run/gpu-shepherd-nvdriver/load").exists()
    m.run("--confirm")
    assert m.state() == "on"
    m.reboot()                                          # later boots stay on
    assert m.state() == "on" and m.drivers() == ["nvidia_rs", "nvidia_rs"]


def test_modprobe_rule_keeps_each_driver_to_its_boots(m):
    m.run("--on")
    rule = (m.root / "etc/modprobe.d/gpu-shepherd-nvdriver.conf").read_text()
    for mod in ("nvidia", "nvidia_uvm", "nvidia_modeset", "nvidia_drm"):
        assert (f"install {mod} {{ ! grep -qw {FLAG} /proc/cmdline || [ -e /run/gpu-shepherd-nvdriver/stock ]; }} "
                f"&& /sbin/modprobe --ignore-install {mod} $CMDLINE_OPTS") in rule
    assert ("install nvidia_rs [ -e /run/gpu-shepherd-nvdriver/load ] && "
            "/sbin/modprobe --ignore-install nvidia_rs $CMDLINE_OPTS") in rule
    # the guard itself, run the way modprobe runs it
    guard = rule.split("install nvidia ", 1)[1].split(" && ")[0].replace("/proc/cmdline", str(m.root / "proc/cmdline"))
    assert subprocess.run(["sh", "-c", guard]).returncode == 0          # this boot has no option: NVIDIA's loads
    m.boot(nvd=True)
    assert subprocess.run(["sh", "-c", guard]).returncode != 0          # with it: NVIDIA's is kept out


def test_off_is_the_rollback(m):
    m.run("--on")
    m.reboot()
    m.run("--confirm")
    m.run("--off")
    assert not m.configured() and m.state() == "off"
    assert m.status()["active"] and "Reboot to switch back" in m.status()["message"]
    m.reboot()
    assert m.drivers() == ["nvidia", "nvidia"]


def test_a_boot_that_dies_before_the_check_goes_back_at_once(m):
    m.run("--on")
    m.reboot()                                          # trying, then the machine freezes before --confirm
    m.reboot()                                          # this boot still has the option on its line
    assert m.state() == "off" and not m.configured()
    assert m.drivers() == ["nvidia", "nvidia"]          # ... but runs NVIDIA's driver
    assert (m.root / "run/gpu-shepherd-nvdriver/stock").exists()
    assert "stopped before" in m.status()["note"]


def test_recovery_mode_turns_it_off(m):
    m.run("--on")
    m.reboot(recovery=True)
    assert m.state() == "off" and not m.configured() and m.drivers() == ["nvidia", "nvidia"]
    m.run("--on")
    m.reboot()
    m.run("--confirm")
    m.reboot(recovery=True)                             # also once it was confirmed
    assert m.state() == "off"


def test_lost_gpu_turns_it_off_from_the_next_boot(m):
    m.run("--on")
    m.reboot(gpus=1)
    m.run("--confirm")
    assert m.state() == "off" and not m.configured()
    assert "1 of 2" in m.status()["note"]


def test_a_card_it_did_not_take_turns_it_off(m):
    m.run("--on")
    m.reboot()
    (m.root / "sys/bus/pci/devices" / CARDS[1] / "driver").unlink()
    m.run("--confirm")
    assert m.state() == "off" and CARDS[1] in m.status()["note"]


def test_nvidia_rs_failing_to_load_falls_back(m):
    m.run("--on")
    (m.root / "rs-fails").touch()
    m.reboot()
    assert m.state() == "off" and not m.configured() and m.drivers() == ["nvidia", "nvidia"]
    assert "did not load" in m.status()["note"]


def test_a_new_kernel_without_the_module_falls_back(m):
    m.run("--on")
    m.reboot()
    m.run("--confirm")
    (m.root / "built-module").unlink()                  # the kernel was updated
    m.reboot()
    st = m.status()
    assert st["state"] == "off" and m.drivers() == ["nvidia", "nvidia"]
    assert "not built for kernel" in st["note"] and st["installed"] and not st["built"]


def test_blockers(tmp_path):
    m = Machine(tmp_path)
    r = m.run("--on", check=False)
    assert r.returncode == 1 and not m.configured()                     # not installed
    m.install()
    (tmp_path / "sys/module/nvidia/version").write_text("590.44.01\n")
    assert m.run("--on", check=False).returncode == 1
    assert "580.178.04 only" in m.status()["message"] and "590.44.01" in m.status()["blocker"]
    (tmp_path / "sys/module/nvidia/version").write_text("580.178.04\n")
    (tmp_path / "bin/mokutil").write_text('#!/bin/bash\necho "SecureBoot enabled"\n')
    assert m.run("--on", check=False).returncode == 1 and "Secure Boot" in m.status()["message"]
    (tmp_path / "bin/mokutil").write_text('#!/bin/bash\necho "SecureBoot disabled"\n')
    unlock = tmp_path / "etc/default/grub.d/99-gpu-shepherd-unlock.cfg"
    unlock.parent.mkdir(parents=True)
    unlock.write_text('GRUB_CMDLINE_LINUX_DEFAULT="${GRUB_CMDLINE_LINUX_DEFAULT:-} gpu_unlock.targets=0000:01:00.0"\n')
    assert m.run("--on", check=False).returncode == 1 and "tensor unlock" in m.status()["message"]
    unlock.unlink()
    m.run("--on")
    assert m.configured()


def test_uninstall_waits_for_a_boot_without_it(m):
    m.run("--on")
    m.reboot()
    assert m.run("--uninstall", check=False).returncode == 1
    m.run("--off")
    m.reboot()
    m.run("--uninstall")
    assert not (m.root / "etc/modprobe.d/gpu-shepherd-nvdriver.conf").exists()
    assert not m.status()["installed"] and m.state() == "off"


def test_dashboard_request(m):
    req = m.root / "data/nvdriver/request"
    req.parent.mkdir(parents=True, exist_ok=True)
    req.write_text("on\n")
    m.run("--from-dashboard")
    assert not req.exists() and m.configured()
    assert "requested from the dashboard" in (m.root / "data/nvdriver/log.txt").read_text()
    req.write_text("rm -rf /\n")
    m.run("--from-dashboard")
    assert m.configured()


def test_service_reloads_systemd_only_when_units_change(m):
    calls = m.root / "calls"
    (m.root / "bin/nvidia-ctk").write_text(f'#!/bin/bash\necho "nvidia-ctk $*" >>"{calls}"\nexit 0\n')
    (m.root / "bin/nvidia-ctk").chmod(0o755)
    (m.root / "run/systemd/system").mkdir(parents=True)
    m.run("--install-service")
    log = calls.read_text().splitlines()
    reload = log.index("systemctl daemon-reload")
    assert "nvidia-ctk system create-dev-char-symlinks --create-all" in log[:reload]
    assert (m.root / "etc/systemd/system/gpu-shepherd-nvdriver.service").exists()        # installed: boot service too
    assert not [c for c in log if c.startswith("systemctl enable") and "--no-reload" not in c]
    calls.write_text("")
    m.run("--install-service")
    assert "daemon-reload" not in calls.read_text()
