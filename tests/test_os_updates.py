"""Settings > System updates: the host's OS packages, listed and installed through update.sh's service."""
import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import gpushepherd.gpu as gpu_mod
from gpushepherd import auth, os_updates, updates
from gpushepherd.app import create_app
from gpushepherd.backend import FakeBackend
from gpushepherd.config import Store

ROOT = Path(__file__).resolve().parent.parent
NOW = lambda: updates.datetime.now(updates.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")  # noqa: E731
PACKAGES = [{"name": "curl", "version": "8.5.0-2u6", "from": "8.5.0-2u5", "security": True, "kind": "", "held": False},
            {"name": "docker-ce", "version": "5:29.1", "from": "5:29.0", "security": False, "kind": "docker", "held": False},
            {"name": "libnvidia-compute-595", "version": "595.112", "from": "595.99", "security": False,
             "kind": "driver", "held": True}]


def service_on(root: Path):
    (root / "update").mkdir(parents=True, exist_ok=True)
    (root / "update" / "status.json").write_text(json.dumps(
        {"checked_at": "2026-10-23T10:00:00Z", "state": "idle", "repo": "/home/u/gpu-shepherd", "dashboard_updates": True}))


def host_says(root: Path, **state):
    d = root / "os-updates"
    d.mkdir(parents=True, exist_ok=True)
    base = {"at": NOW(), "state": "idle", "message": "", "manager": "apt", "distro": "Ubuntu 24.04 LTS",
            "lists_at": NOW(), "auto_security": True, "driver_hold": True, "count": 3, "packages": PACKAGES,
            "reboot_required": False, "reboot_packages": []}
    (d / "state.json").write_text(json.dumps(base | state))


@pytest.fixture
def ui(tmp_path, monkeypatch):
    monkeypatch.setenv("SHEPHERD_FAKE_GPUS", "1x8192:Test GPU")
    monkeypatch.setenv("SHEPHERD_ADMIN_PASSWORD", "correct-horse")
    monkeypatch.delenv("SHEPHERD_INSTALL", raising=False)
    monkeypatch.setattr(gpu_mod, "_cache", (0.0, [], ""))
    app = create_app(data_dir=str(tmp_path), backend=FakeBackend(), demo=True, autostart=False)
    client = TestClient(app, headers={"Authorization": f"Bearer {auth.api_token(Store(tmp_path))}"})
    return client, tmp_path


def test_status_from_the_host_file(tmp_path):
    assert not os_updates.status(tmp_path).checked
    host_says(tmp_path)
    st = os_updates.status(tmp_path)
    assert st.supported and st.count == 3 and st.security == 1 and st.restarts_docker
    assert [p.name for p in st.installable] == ["curl", "docker-ce"] and [p.name for p in st.held] == ["libnvidia-compute-595"]
    (tmp_path / "os-updates" / "state.json").write_text("not json")
    assert not os_updates.status(tmp_path).checked
    host_says(tmp_path, state="busy", at="2026-01-01T00:00:00Z")          # quiet for ages: it died
    st = os_updates.status(tmp_path)
    assert st.stuck and not st.busy


def test_needs_the_update_service_and_apt(ui, monkeypatch):
    client, root = ui
    r = client.post("/api/v1/os-updates/install")
    assert r.status_code == 409 and "--enable-dashboard-updates" in r.json()["error"]
    service_on(root)
    host_says(root, manager="dnf", packages=[], count=0)
    r = client.post("/api/v1/os-updates/install")
    assert r.status_code == 409 and "sudo dnf upgrade" in r.json()["error"]
    monkeypatch.setenv("SHEPHERD_INSTALL", "image")
    r = client.post("/api/v1/os-updates/check")
    assert r.status_code == 409 and "apt upgrade" in r.json()["error"]
    assert not (root / "update" / "request").exists()


def test_requests_go_through_the_update_service(ui):
    client, root = ui
    service_on(root)
    host_says(root)
    r = client.post("/api/v1/os-updates/install")
    assert r.status_code == 202 and (root / "update" / "request").read_text() == "os\ninstall\n"
    # the Updates card doesn't take it for an update of GPU Shepherd
    assert not updates.status(root).pending and not updates.status(root).busy
    assert client.get("/api/v1/os-updates").json()["busy"]
    assert client.post("/api/v1/os-updates/check").status_code == 409
    (root / "update" / "request").unlink()
    host_says(root, packages=PACKAGES[2:], count=1)                    # only the held driver is waiting
    r = client.post("/api/v1/os-updates/install")
    assert r.status_code == 409 and "Install everything" in r.json()["error"]
    assert client.post("/api/v1/os-updates/install-all").status_code == 202
    assert (root / "update" / "request").read_text() == "os\ninstall-all\n"
    assert client.post("/api/v1/os-updates/nope").status_code == 400
    with pytest.raises(ValueError):
        os_updates.request(root, "rm -rf")
    data = client.get("/api/v1/os-updates").json()
    assert data["held"] == ["libnvidia-compute-595"] and data["installable"] == 0


def test_card_names_what_is_held_and_counts_its_own_security_fixes(ui):
    client, root = ui
    client.post("/login", data={"user": "admin", "password": "correct-horse"})
    service_on(root)
    held = [p | {"security": True, "held": True} for p in (
        {"name": "docker.io", "version": "2", "from": "1", "kind": "docker"},
        {"name": "linux-generic", "version": "2", "from": "1", "kind": "kernel"})]
    host_says(root, packages=[*PACKAGES, *held], count=5)
    assert os_updates.status(root).held_names == "NVIDIA driver, kernel and Docker"
    html = " ".join(client.get("/ui/os-updates/card", headers={"HX-Request": "true"}).text.split())
    assert "2 ready to install, 1 of them security fixes" in html
    assert "3 held back (NVIDIA driver, kernel and Docker)" in html
    host_says(root, packages=held[:1], count=1)                        # only Docker: no restart needed
    st = os_updates.status(root)
    assert st.held_names == "Docker" and not st.held_need_restart and not st.restarts_docker
    html = client.get("/ui/os-updates/card", headers={"HX-Request": "true"}).text
    assert "until the server restarts" not in html and "Docker restarts" in html


def test_settings_card_and_dashboard(ui):
    client, root = ui
    r = client.post("/login", data={"user": "admin", "password": "correct-horse"}, follow_redirects=False)
    assert r.status_code == 303
    html = client.get("/settings").text
    assert "System updates" in html
    service_on(root)
    client.get("/settings")                    # Tailscale asks first; the one request file isn't replaced
    assert (root / "update" / "request").read_text() == "tailscale\nrefresh\n"
    (root / "update" / "request").unlink()
    client.get("/ui/os-updates/card", headers={"HX-Request": "true"})     # no report yet: asks the host for one
    assert (root / "update" / "request").read_text() == "os\nrefresh\n"
    (root / "update" / "request").unlink()
    host_says(root, reboot_required=True, reboot_packages=["linux-base"])
    html = client.get("/ui/os-updates/card", headers={"HX-Request": "true"}).text
    assert "3 waiting" in html and "Install updates" in html and "Install everything" in html
    assert "Docker is among them" in html and "libnvidia-compute-595" in html and "Restart needed" in html
    assert not (root / "update" / "request").exists()                       # fresh report: no new request
    assert "Restart needed" in client.get("/ui/dashboard").text
    r = client.post("/ui/os-updates/install", headers={"HX-Request": "true"})
    assert r.status_code == 200 and (root / "update" / "request").read_text() == "os\ninstall\n"


# ---------------------------------------------------------------------- update.sh on the host

@pytest.mark.skipif(not shutil.which("git") or not shutil.which("flock"), reason="needs git and flock")
def test_update_sh_lists_and_installs_keeping_the_driver(tmp_path):
    machine, bin_dir, data, clone = (tmp_path / n for n in ("machine", "bin", "data", "clone"))
    for d in (machine / "etc/apt/apt.conf.d", machine / "var/cache/apt", machine / "var/run", bin_dir, data, clone):
        d.mkdir(parents=True)
    (machine / "proc").mkdir()
    (machine / "proc/version").write_text("Linux version 6.8")
    (machine / "etc/os-release").write_text('PRETTY_NAME="Ubuntu 24.04 LTS"\n')
    (machine / "var/cache/apt/pkgcache.bin").write_text("")
    (machine / "etc/apt/apt.conf.d/20auto-upgrades").write_text('APT::Periodic::Unattended-Upgrade "1";\n')
    lines = ["curl/noble-updates,noble-security 8.5.0-2u6 amd64 [upgradable from: 8.5.0-2u5]",
             "docker-ce/noble 5:29.1 amd64 [upgradable from: 5:29.0]",
             "libnvidia-compute-595/noble-updates 595.112 amd64 [upgradable from: 595.99]",
             "linux-generic/noble-updates 6.8.0.51 amd64 [upgradable from: 6.8.0.50]"]
    held = lines[2:]
    tools = {
        "docker": "exit 0",
        "dpkg-query": "echo 'ii  nvidia-driver-595'; echo 'ii  linux-modules-nvidia-595-generic'",
        "apt": f'[ -f {tmp_path}/upgraded ] && printf "%s\\n" {" ".join(repr(x) for x in held)} || '
               f'printf "%s\\n" {" ".join(repr(x) for x in lines)}',
        "apt-get": f'echo "apt-get $*" >> {tmp_path}/calls\n'
                   f'for a in "$@"; do case "$a" in Dir::Etc::Preferences=*) cat "${{a#*=}}" >> {tmp_path}/prefs ;; esac; done\n'
                   f'case "$*" in *upgrade*) touch {tmp_path}/upgraded; touch {machine}/var/run/reboot-required ;; esac\n'
                   f'echo "DEBIAN_FRONTEND=$DEBIAN_FRONTEND" >> {tmp_path}/calls',
    }
    for name, body in tools.items():
        (bin_dir / name).write_text(f"#!/bin/bash\n{body}\n")
        (bin_dir / name).chmod(0o755)
    shutil.copy(ROOT / "update.sh", clone / "update.sh")
    subprocess.run(["git", "init", "-q"], cwd=clone, check=True)
    (clone / "compose.yaml").write_text(f"    environment:\n      SHEPHERD_DATA_DIR: {data}\n")
    env = {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}", "UPDATE_TEST_ROOT": str(machine)}

    def run(action):
        os_updates.request(data, action)
        r = subprocess.run(["bash", str(clone / "update.sh"), "--from-dashboard"], env=env, capture_output=True, text=True)
        assert r.returncode == 0, r.stdout + r.stderr
        assert not (data / "update" / "request").exists()
        return os_updates.status(data)

    st = run("refresh")                        # from apt's cache: no apt-get at all
    assert st.checked and st.supported and st.distro == "Ubuntu 24.04 LTS" and st.auto_security and st.driver_hold
    assert st.count == 4 and st.security == 1 and st.lists_at
    assert {p.name: (p.kind, p.held) for p in st.packages} == {
        "curl": ("", False), "docker-ce": ("docker", False), "libnvidia-compute-595": ("driver", True),
        "linux-generic": ("kernel", True)}       # ready-built driver modules: kernels are held too
    assert not (tmp_path / "calls").exists() and not (data / "update" / "log.txt").exists()

    st = run("install")
    calls = (tmp_path / "calls").read_text()
    assert "update" in calls and "--with-new-pkgs upgrade" in calls and "--force-confold" in calls
    assert "DEBIAN_FRONTEND=noninteractive" in calls
    prefs = (tmp_path / "prefs").read_text()     # held packages stay at their installed versions
    assert "Package: libnvidia-compute-595\nPin: version 595.99\nPin-Priority: 1001" in prefs
    assert "Package: linux-generic\nPin: version 6.8.0.50" in prefs and "curl" not in prefs
    assert st.run == "done" and st.message == "Installed 2 update(s)." and st.reboot_required
    assert [p.name for p in st.packages] == ["libnvidia-compute-595", "linux-generic"]
    assert "system updates, from the dashboard: install" in os_updates.log_text(data)

    (tmp_path / "prefs").unlink()
    (tmp_path / "upgraded").unlink()
    run("install-all")                           # the driver too: no pins
    assert not (tmp_path / "prefs").exists()

    # a normal run (the daily check) keeps the last result and refreshes the list
    subprocess.run(["bash", str(clone / "update.sh"), "--gpu-links"], env=env, capture_output=True, text=True)
    st = os_updates.status(data)
    assert st.run == "done" and st.message == "Installed 2 update(s)." and st.count == 2


@pytest.mark.skipif(not shutil.which("git") or not shutil.which("flock"), reason="needs git and flock")
def test_update_sh_holds_kernels_while_the_community_driver_is_installed(tmp_path):
    """nvdriver.sh's unattended-upgrades file holds kernels (nvidia_rs is built for one): the card says so."""
    machine, bin_dir, data, clone = (tmp_path / n for n in ("machine", "bin", "data", "clone"))
    for d in (machine / "etc/apt/apt.conf.d", machine / "var/cache/apt", machine / "var/run", bin_dir, data, clone):
        d.mkdir(parents=True)
    (machine / "proc").mkdir()
    (machine / "proc/version").write_text("Linux version 6.8")
    (machine / "etc/os-release").write_text('PRETTY_NAME="Ubuntu 24.04 LTS"\n')
    (machine / "var/cache/apt/pkgcache.bin").write_text("")
    (machine / "etc/apt/apt.conf.d/52gpu-shepherd-nvdriver").write_text(
        'Unattended-Upgrade::Package-Blacklist {\n    "^linux-(image|headers|modules)";\n};\n')
    lines = ["curl/noble-updates 8.5.0-2u6 amd64 [upgradable from: 8.5.0-2u5]",
             "linux-generic/noble-updates 6.8.0.51 amd64 [upgradable from: 6.8.0.50]"]
    tools = {"docker": "exit 0", "dpkg-query": "exit 0",       # NVIDIA's driver came from its own installer
             "apt": f'printf "%s\\n" {" ".join(repr(x) for x in lines)}'}
    for name, body in tools.items():
        (bin_dir / name).write_text(f"#!/bin/bash\n{body}\n")
        (bin_dir / name).chmod(0o755)
    shutil.copy(ROOT / "update.sh", clone / "update.sh")
    subprocess.run(["git", "init", "-q"], cwd=clone, check=True)
    (clone / "compose.yaml").write_text(f"    environment:\n      SHEPHERD_DATA_DIR: {data}\n")
    env = {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}", "UPDATE_TEST_ROOT": str(machine)}
    os_updates.request(data, "refresh")
    r = subprocess.run(["bash", str(clone / "update.sh"), "--from-dashboard"], env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    st = os_updates.status(data)
    assert {p.name: (p.kind, p.held) for p in st.packages} == {"curl": ("", False), "linux-generic": ("kernel", True)}


@pytest.mark.skipif(not shutil.which("git") or not shutil.which("flock"), reason="needs git and flock")
def test_update_sh_keeps_what_the_servers_own_blacklist_names(tmp_path):
    """Kernel and Docker packages that unattended-upgrades leaves alone wait for Install everything too."""
    machine, bin_dir, data, clone = (tmp_path / n for n in ("machine", "bin", "data", "clone"))
    for d in (machine / "etc/apt/apt.conf.d", machine / "proc", bin_dir, data, clone):
        d.mkdir(parents=True)
    (machine / "proc/version").write_text("Linux version 6.8")
    names = ["curl", "docker.io", "containerd", "runc", "linux-generic", "postgresql", "python3-docker"]
    lines = [f"{n}/noble-updates 2.0 amd64 [upgradable from: 1.0]" for n in names]
    rules = ["linux-", "docker.io", "containerd", "postgres", "(broken"]
    tools = {"docker": "exit 0", "dpkg-query": "exit 0",               # no NVIDIA driver: no hold of our own
             "apt": f'printf "%s\\n" {" ".join(repr(x) for x in lines)}',
             "apt-config": "cat <<'END'\nUnattended-Upgrade::Package-Blacklist \"\";\n" + "".join(
                 f'Unattended-Upgrade::Package-Blacklist:: "{r}";\n' for r in rules) + "END",
             "apt-get": f'for a in "$@"; do case "$a" in Dir::Etc::Preferences=*) cat "${{a#*=}}" >> {tmp_path}/prefs ;; esac; done'}
    for name, body in tools.items():
        (bin_dir / name).write_text(f"#!/bin/bash\n{body}\n")
        (bin_dir / name).chmod(0o755)
    shutil.copy(ROOT / "update.sh", clone / "update.sh")
    subprocess.run(["git", "init", "-q"], cwd=clone, check=True)
    (clone / "compose.yaml").write_text(f"    environment:\n      SHEPHERD_DATA_DIR: {data}\n")
    env = {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}", "UPDATE_TEST_ROOT": str(machine)}
    os_updates.request(data, "install")
    r = subprocess.run(["bash", str(clone / "update.sh"), "--from-dashboard"], env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    st = os_updates.status(data)
    assert [p.name for p in st.held] == ["docker.io", "containerd", "linux-generic"]     # only kinds the card explains
    assert st.held_names == "kernel and Docker" and not st.driver_hold
    prefs = (tmp_path / "prefs").read_text()
    assert [x[9:] for x in prefs.splitlines() if x.startswith("Package: ")] == ["docker.io", "containerd", "linux-generic"]
