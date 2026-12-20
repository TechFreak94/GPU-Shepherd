"""Automatic NVIDIA driver updates: update.sh holds the driver out of unattended-upgrades on
Debian/Ubuntu and reports the loaded and installed driver versions in driver.json, and the
dashboard, API and CLI say when a restart is needed or held updates are waiting."""
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import gpushepherd.gpu as gpu_mod
from gpushepherd import updates
from gpushepherd.app import create_app
from gpushepherd.backend import FakeBackend

ROOT = Path(__file__).resolve().parent.parent
UBUNTU = ["nvidia-driver-595", "libnvidia-compute-595", "nvidia-utils-595",
          "linux-modules-nvidia-595-generic", "nvidia-container-toolkit", "libnvidia-container1"]


def run(tmp_path, packages=UBUNTU, loaded="595.99.02", installed="595.112.07", upgradable=(), args=("--gpu-links",)):
    machine, bin_dir, clone, data = (tmp_path / n for n in ("machine", "bin", "clone", "data"))
    for d in (machine / "run/systemd/system", machine / "proc/driver/nvidia", machine / "etc/apt/apt.conf.d",
              bin_dir, clone, data, tmp_path / "lib"):
        d.mkdir(parents=True, exist_ok=True)
    (machine / "proc/version").write_text("Linux version 6.8")
    (machine / "proc/driver/nvidia/version").write_text(
        f"NVRM version: NVIDIA UNIX Open Kernel Module for x86_64  {loaded}  Release Build  (builder@host)\n")
    lib = tmp_path / "lib" / f"libnvidia-ml.so.{installed}"
    lib.write_text("")
    link = tmp_path / "lib" / "libnvidia-ml.so.1"
    link.unlink(missing_ok=True)
    link.symlink_to(lib.name)
    tools = {
        "systemctl": '[ "$1" = is-enabled ] && exit 1\nexit 0',
        "docker": "exit 0", "nvidia-ctk": "exit 0", "nvidia-smi": "exit 0",
        "dpkg-query": "\n".join(f"echo 'ii  {p}'" for p in packages) or "exit 0",
        "ldconfig": f"echo '\tlibnvidia-ml.so.1 (libc6,x86-64) => {link}'",
        "apt": "\n".join(f"echo '{p}/noble-updates 1.0 amd64 [upgradable from: 0.9]'" for p in upgradable) or "exit 0",
    }
    for name, body in tools.items():
        (bin_dir / name).write_text(f"#!/bin/sh\n{body}\n")
        (bin_dir / name).chmod(0o755)
    shutil.copy(ROOT / "update.sh", clone / "update.sh")
    (clone / "compose.yaml").write_text(f"services:\n  gpu-shepherd:\n    environment:\n      SHEPHERD_DATA_DIR: {data}\n")
    env = {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}", "UPDATE_TEST_ROOT": str(machine)}
    r = subprocess.run(["bash", str(clone / "update.sh"), *args], env=env, capture_output=True, text=True)
    hold = machine / "etc/apt/apt.conf.d/51gpu-shepherd-nvidia"
    status = data / "update/driver.json"
    return r, hold, (json.loads(status.read_text()) if status.exists() else None)


def test_holds_the_driver_and_reports_a_mismatch(tmp_path):
    r, hold, status = run(tmp_path, upgradable=["libnvidia-compute-595", "nvidia-container-toolkit", "curl"])
    assert r.returncode == 0, r.stdout + r.stderr
    text = hold.read_text()
    assert "Unattended-Upgrade::Package-Blacklist" in text
    assert "^linux-(image|headers|modules" in text           # ready-built modules: kernels wait too
    assert "leave the NVIDIA driver alone" in r.stdout
    assert status["loaded"] == "595.99.02" and status["installed"] == "595.112.07"
    assert status["held"] is True and status["waiting"] == ["libnvidia-compute-595"]


def test_blacklist_pattern_matches_the_driver_but_not_the_toolkit(tmp_path):
    import re
    _, hold, _ = run(tmp_path)
    pattern = re.search(r'"(\^\(\?!.*?)";', hold.read_text()).group(1)
    driver = ["nvidia-driver-595", "libnvidia-compute-595", "nvidia-dkms-595", "libcuda1", "libnvcuvid1",
              "xserver-xorg-video-nvidia-595", "linux-modules-nvidia-595-generic", "libglx-nvidia0", "nvidia-driver"]
    other = ["nvidia-container-toolkit", "nvidia-container-toolkit-base", "libnvidia-container1",
             "libnvidia-container-tools", "curl", "linux-firmware"]
    assert all(re.match(pattern, p) for p in driver)          # unattended-upgrades uses re.match
    assert not any(re.match(pattern, p) for p in other)


def test_dkms_driver_keeps_kernel_updates(tmp_path):
    _, hold, _ = run(tmp_path, packages=["nvidia-driver-595", "nvidia-dkms-595"])
    assert "Package-Blacklist" in hold.read_text() and "linux-(image" not in hold.read_text()


def test_nothing_without_an_apt_driver(tmp_path):
    r, hold, status = run(tmp_path, packages=["nvidia-container-toolkit"])
    assert r.returncode == 0 and not hold.exists()
    assert status["held"] is False and status["waiting"] == []


def test_firmware_files_are_not_a_driver(tmp_path):
    """Ubuntu's linux-firmware-nvidia-graphics is installed on machines without any NVIDIA driver."""
    _, hold, _ = run(tmp_path, packages=["linux-firmware-nvidia-graphics"])
    assert not hold.exists()


def test_kernel_rule_is_added_when_ready_built_modules_come_later(tmp_path):
    _, hold, _ = run(tmp_path, packages=["nvidia-driver-595", "nvidia-dkms-595"])
    assert "linux-(image" not in hold.read_text()
    r, hold, _ = run(tmp_path)
    assert r.returncode == 0 and "^linux-(image" in hold.read_text() and "leave the kernel alone too" in r.stdout
    written = hold.read_text()
    r, hold, _ = run(tmp_path)                              # once
    assert hold.read_text() == written and "kernel alone" not in r.stdout
    hold.write_text('Unattended-Upgrade::Package-Blacklist {\n    "nvidia";\n};\n')
    run(tmp_path)                                           # a file someone wrote themselves stays as it is
    assert "linux-" not in hold.read_text()


def test_allow_is_kept_and_hold_puts_it_back(tmp_path):
    r, hold, status = run(tmp_path, args=("--driver-auto-updates", "allow"))
    assert r.returncode == 0, r.stderr
    assert "Package-Blacklist" not in hold.read_text() and status["held"] is False
    run(tmp_path)                                           # a normal run doesn't undo the choice
    assert "Package-Blacklist" not in hold.read_text()
    r, hold, status = run(tmp_path, args=("--driver-auto-updates", "hold"))
    assert "Package-Blacklist" in hold.read_text() and status["held"] is True
    r, _, _ = run(tmp_path, args=("--driver-auto-updates", "maybe"))
    assert r.returncode == 1


# ---------------------------------------------------------------------- reading it

def write(root, booted_ago=3600, checked_ago=60, **kw):
    d = root / "update"
    d.mkdir(parents=True, exist_ok=True)
    raw = {"checked_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() - checked_ago)),
           "loaded": "595.99.02", "installed": "595.112.07", "held": True, "waiting": []} | kw
    (d / "driver.json").write_text(json.dumps(raw))
    return time.time() - booted_ago


def test_driver_status(tmp_path):
    assert not updates.driver_status(tmp_path).restart_needed            # no file yet
    booted = write(tmp_path)
    st = updates.driver_status(tmp_path, booted)
    assert st.restart_needed and st.held
    booted = write(tmp_path, booted_ago=30, checked_ago=600)              # written before the last boot
    assert not updates.driver_status(tmp_path, booted).restart_needed
    booted = write(tmp_path, installed="595.99.02", waiting=["libnvidia-compute-595"])
    st = updates.driver_status(tmp_path, booted)
    assert not st.restart_needed and st.waiting == ["libnvidia-compute-595"]


@pytest.fixture
def ui(tmp_path, monkeypatch):
    monkeypatch.setenv("SHEPHERD_FAKE_GPUS", "2x8192:Test GPU")
    monkeypatch.setenv("SHEPHERD_ADMIN_PASSWORD", "correct-horse")
    monkeypatch.setattr(gpu_mod, "_cache", (0.0, [], ""))
    monkeypatch.setattr(updates, "boot_time", lambda: time.time() - 3600)
    client = TestClient(create_app(data_dir=str(tmp_path), backend=FakeBackend(), demo=True, autostart=False))
    r = client.post("/login", data={"user": "admin", "password": "correct-horse"}, follow_redirects=False)
    assert r.status_code == 303
    return client, tmp_path


def test_dashboard_and_api_show_it(ui):
    client, root = ui
    assert "Restart needed" not in client.get("/ui/dashboard").text
    write(root)
    html = client.get("/ui/dashboard").text
    assert "Restart needed" in html and "595.112.07" in html and 'hx-get="/ui/power"' in html
    drv = client.get("/api/v1/state").json()["nvidia_driver"]
    assert drv["restart_needed"] is True and drv["loaded"] == "595.99.02"
    write(root, installed="595.99.02", waiting=["libnvidia-compute-595", "nvidia-utils-595"])
    html = client.get("/ui/dashboard").text
    assert "Restart needed" not in html and "NVIDIA driver update waiting" in html and "2 packages" in html
