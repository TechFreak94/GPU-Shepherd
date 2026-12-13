"""The experimental community driver: reading nvdriver.sh's status, asking it for changes, the
Settings card, the GPU tile badges and the API."""
from __future__ import annotations

import json
import os
import time

import pytest
from fastapi.testclient import TestClient

from gpushepherd import auth, gpu as gpu_mod, nvdriver
from gpushepherd.app import create_app
from gpushepherd.backend import FakeBackend
from gpushepherd.config import Store

A, B = "0000:01:00.0", "0000:02:00.0"


def write_status(root, driver="nvidia", **over):
    raw = {"checked_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "run": "done", "message": "",
           "installed": True, "built": True, "built_commit": "f817744", "built_kernel": "6.8.0", "kernel": "6.8.0",
           "version": "2026-12-02", "commit": "f817744", "nvidia_needed": "580.178.04", "nvidia_version": "580.178.04",
           "source": True, "bootloader": "grub", "blocker": "", "service": True, "active": False, "configured": False,
           "loaded": False, "state": "off", "note": "", "repo": "/home/me/GPU-Shepherd",
           "cards": [{"pci": p, "device": "2484", "name": "NVIDIA Corporation GA104 [GeForce RTX 3070]", "driver": driver}
                     for p in (A, B)]}
    raw.update(over)
    d = nvdriver.folder(root)
    d.mkdir(parents=True, exist_ok=True)
    (d / "status.json").write_text(json.dumps(raw))


def pending(root):
    p = nvdriver.folder(root) / "request"
    return p.read_text() if p.exists() else ""


def done(root):
    (nvdriver.folder(root) / "request").unlink()


def test_status_without_a_file(tmp_path):
    st = nvdriver.status(tmp_path)
    assert not st.checked and not st.service and st.cards == [] and st.state == "off" and not st.reboot_needed


def test_status_and_badges(tmp_path):
    write_status(tmp_path, configured=True, state="armed")
    st = nvdriver.status(tmp_path)
    assert st.reboot_needed and st.badge(A) == "nvdriver after reboot" and not st.cards[0].on_nvdriver
    write_status(tmp_path, driver="nvidia_rs", active=True, configured=True, loaded=True, state="on")
    st = nvdriver.status(tmp_path)
    assert not st.reboot_needed and st.cards[0].on_nvdriver
    assert nvdriver.badges(st, {0: "00000000:01:00.0", 1: B, 2: ""}) == {0: "nvdriver", 1: "nvdriver"}
    write_status(tmp_path, driver="nvidia_rs", active=True, configured=False)
    assert nvdriver.status(tmp_path).badge(A) == "nvdriver until reboot"
    write_status(tmp_path)
    assert nvdriver.badges(nvdriver.status(tmp_path), {0: A}) == {}


def test_outdated_after_a_kernel_update(tmp_path):
    write_status(tmp_path, built=False, kernel="6.9.0")
    st = nvdriver.status(tmp_path)
    assert st.outdated and st.installed and not st.built


def test_bad_status_is_ignored(tmp_path):
    write_status(tmp_path, active="yes", cards=[{"pci": "../etc"}, "nonsense"])
    st = nvdriver.status(tmp_path)
    assert st.cards == [] and st.active is False


def test_request(tmp_path):
    nvdriver.request(tmp_path, "on")
    assert pending(tmp_path) == "on\n" and nvdriver.status(tmp_path).busy
    with pytest.raises(ValueError):
        nvdriver.request(tmp_path, "reboot")


def test_stale_request_is_not_busy(tmp_path):
    write_status(tmp_path)
    nvdriver.request(tmp_path, "check")
    old = time.time() - 600
    os.utime(nvdriver.folder(tmp_path) / "request", (old, old))
    assert not nvdriver.status(tmp_path).busy


# ---------------------------------------------------------------------- dashboard

@pytest.fixture
def ui(tmp_path, monkeypatch):
    monkeypatch.setenv("SHEPHERD_FAKE_GPUS", "2x8192:Test GPU")
    monkeypatch.setenv("SHEPHERD_ADMIN_PASSWORD", "correct-horse")
    monkeypatch.setattr(gpu_mod, "_cache", (0.0, [], ""))
    app = create_app(data_dir=str(tmp_path), backend=FakeBackend(), demo=True, autostart=False)
    client = TestClient(app)
    r = client.post("/login", data={"user": "admin", "password": "correct-horse"}, follow_redirects=False)
    assert r.status_code == 303
    client.headers["HX-Request"] = "true"
    return client, tmp_path


def test_settings_card_without_the_host_service(ui):
    client, root = ui
    html = client.get("/settings").text
    assert "Community NVIDIA driver" in html and "nvdriver.sh --install-service" in html
    r = client.post("/ui/nvdriver/install")
    assert r.status_code == 204 and "install-service" in r.headers["HX-Trigger"]
    assert pending(root) == ""


def test_install_on_off_and_remove(ui):
    client, root = ui
    write_status(root, installed=False, built=False)
    html = client.get("/ui/nvdriver/card").text
    assert "Install…" in html and "Use from the next boot" not in html
    assert client.post("/ui/nvdriver/on").status_code == 204                 # not installed yet
    r = client.post("/ui/nvdriver/install")
    assert r.status_code == 200 and pending(root) == "install\n" and "Installing" in r.headers["HX-Trigger"]
    assert client.post("/ui/nvdriver/check").status_code == 204              # busy until the host takes it
    done(root)

    write_status(root)
    assert "Use from the next boot" in client.get("/ui/nvdriver/card").text
    assert client.post("/ui/nvdriver/off").status_code == 204                # already off
    r = client.post("/ui/nvdriver/on")
    assert r.status_code == 200 and pending(root) == "on\n"
    done(root)

    write_status(root, configured=True, state="armed")
    html = client.get("/ui/nvdriver/card").text
    assert "Reboot the server to switch drivers" in html and "recovery mode" in html and "Back to NVIDIA" in html
    assert client.post("/ui/nvdriver/on").status_code == 204                 # already set
    assert client.post("/ui/nvdriver/off").status_code == 200 and pending(root) == "off\n"
    done(root)

    write_status(root, driver="nvidia_rs", active=True, configured=False, loaded=True, state="off")
    r = client.post("/ui/nvdriver/uninstall")
    assert r.status_code == 204 and "reboot first" in r.headers["HX-Trigger"]
    write_status(root)
    assert client.post("/ui/nvdriver/uninstall").status_code == 200 and pending(root) == "uninstall\n"


def test_blocker_and_new_kernel(ui):
    client, root = ui
    write_status(root, installed=False, built=False, blocker="nvdriver works with NVIDIA's driver 580.178.04 only")
    assert "580.178.04 only" in client.get("/ui/nvdriver/card").text
    r = client.post("/ui/nvdriver/install")
    assert r.status_code == 204 and "580.178.04" in r.headers["HX-Trigger"]
    write_status(root, built=False, kernel="6.9.0")
    html = client.get("/ui/nvdriver/card").text
    assert "Install again" in html and "now runs 6.9.0" in html
    r = client.post("/ui/nvdriver/on")
    assert r.status_code == 204 and "install it again" in r.headers["HX-Trigger"]


def test_gpu_tile_badges(ui):
    client, root = ui
    assert "nvdriver" not in client.get("/ui/dashboard").text
    write_status(root, driver="nvidia_rs", active=True, configured=True, loaded=True, state="on")
    assert ">nvdriver<" in client.get("/ui/dashboard").text


def test_log(ui):
    client, root = ui
    assert "Nothing yet" in client.get("/ui/nvdriver/log").text
    nvdriver.folder(root).mkdir(parents=True, exist_ok=True)
    (nvdriver.folder(root) / "log.txt").write_text("==> Building nvdriver")
    assert "Building nvdriver" in client.get("/ui/nvdriver/log").text


def test_api(tmp_path, monkeypatch):
    monkeypatch.setenv("SHEPHERD_FAKE_GPUS", "2x8192:Test GPU")
    monkeypatch.setattr(gpu_mod, "_cache", (0.0, [], ""))
    app = create_app(data_dir=str(tmp_path), backend=FakeBackend(), demo=True, autostart=False)
    client = TestClient(app, headers={"Authorization": f"Bearer {auth.api_token(Store(tmp_path))}"})
    write_status(tmp_path, driver="nvidia_rs", active=True, configured=True, loaded=True, state="on")
    got = client.get("/api/v1/nvdriver").json()
    assert got["state"] == "on" and got["now"] and got["next_boot"] and got["cards"][0]["driver"] == "nvidia_rs"
    r = client.post("/api/v1/nvdriver/off")
    assert r.status_code == 202 and pending(tmp_path) == "off\n"
    assert client.post("/api/v1/nvdriver/reboot").status_code == 400


def test_replace_nvidia_driver(ui):
    client, root = ui
    write_status(root, installed=False, built=False, nvidia_version="590.44.01", nvidia_loaded="590.44.01")
    html = client.get("/ui/nvdriver/card").text
    assert "Replace NVIDIA's driver…" in html and "This server has 590.44.01" in html
    r = client.post("/ui/nvdriver/install")                                   # wrong driver: replace it first
    assert r.status_code == 204 and "Replace NVIDIA" in r.headers["HX-Trigger"] and pending(root) == ""
    r = client.post("/ui/nvdriver/driver")
    assert r.status_code == 200 and pending(root) == "driver\n" and "Reboot afterwards" in r.headers["HX-Trigger"]
    done(root)

    write_status(root, installed=False, built=False, nvidia_loaded="590.44.01", driver_replaced=True)
    html = client.get("/ui/nvdriver/card").text
    assert "Replace NVIDIA's driver…" not in html and "finish switching NVIDIA" in html
    assert client.post("/ui/nvdriver/driver").status_code == 204             # already the right one
    assert client.post("/ui/nvdriver/install").status_code == 200 and pending(root) == "install\n"
    done(root)

    write_status(root, installed=False, built=False, nvidia_version="590.44.01", driver_blocker="Only apt and dnf")
    r = client.post("/ui/nvdriver/driver")
    assert r.status_code == 204 and "Only apt and dnf" in r.headers["HX-Trigger"]


def test_tensor_unlock_blocks_it(ui):
    client, root = ui
    from gpushepherd import gpu_unlock
    d = gpu_unlock.folder(root)
    d.mkdir(parents=True, exist_ok=True)
    (d / "status.json").write_text(json.dumps({"checked_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                                               "installed": True, "service": True, "state": "armed",
                                               "configured": A, "cards": [{"pci": A, "family": "GA104"}]}))
    write_status(root)
    html = client.get("/ui/nvdriver/card").text
    assert "The tensor unlock is on" in html
    for action in ("install", "on", "driver"):
        r = client.post(f"/ui/nvdriver/{action}")
        assert r.status_code == 204 and "tensor unlock" in r.headers["HX-Trigger"]
    assert pending(root) == ""
    assert client.post("/ui/nvdriver/check").status_code == 200              # checking still works
