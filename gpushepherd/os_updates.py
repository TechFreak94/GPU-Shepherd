"""System updates: the host's operating system packages, listed and installed from Settings.

GPU Shepherd runs in a container, so it can't update the host's packages itself. update.sh's
service on the host does it (dashboard updates must be on), through the same request file as
updates (updates.request("os", ACTION)); see os_request in update.sh. The host writes its answers
to <data dir>/os-updates/:

  state.json  written by update.sh after every request and at every run of it (the daily check
              too, from apt's cache): at, state (idle / busy / done / failed), message, manager
              (apt / dnf / zypper / pacman / ""), distro, lists_at (when apt last asked the mirrors),
              auto_security (unattended-upgrades is on), driver_hold (see update.sh's
              hold_driver_updates), count, packages [{name, version, from, security, kind (driver /
              kernel / docker / ""), held}], reboot_required and reboot_packages
              (/var/run/reboot-required)
  log.txt     the output of the last check or install

Only apt (Debian, Ubuntu and their relatives) is supported for now. "install" leaves held updates
where they are: what the NVIDIA driver hold keeps back, and driver, kernel and Docker packages on
the server's own unattended-upgrades blacklist. "install-all" installs those too; after a driver or
kernel update the machine needs a restart before GPU apps start again.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

from . import updates

ACTIONS = ("refresh", "check", "install", "install-all")
STUCK = 1800            # seconds: a check or install whose log has been quiet this long has died
REFRESH_AFTER = 900     # seconds: the Settings card asks for a fresh list when it is older than this
COMMANDS = {"dnf": "sudo dnf upgrade", "zypper": "sudo zypper update", "pacman": "sudo pacman -Syu"}


@dataclass
class Package:
    name: str
    version: str = ""
    old: str = ""                   # the installed version
    security: bool = False
    kind: str = ""                  # driver / kernel / docker / ""
    held: bool = False              # kept back by the NVIDIA driver hold or the server's own blacklist


@dataclass
class OsUpdates:
    checked: bool = False           # the host has answered at least once
    run: str = ""                   # idle / busy / done / failed: the last request
    message: str = ""
    at: str = ""
    age: float = 0.0
    manager: str = ""
    distro: str = ""
    lists_at: str = ""
    auto_security: bool = False
    driver_hold: bool = False
    count: int = 0
    packages: list[Package] = field(default_factory=list)
    reboot_required: bool = False
    reboot_packages: list[str] = field(default_factory=list)
    service: bool = False           # update.sh's service is there to do the work
    image: bool = False             # the published image: no update.sh at all
    command: str = ""               # update.sh, for the hints
    pending: str = ""               # a request the host hasn't picked up yet
    pending_stale: bool = False
    stuck: bool = False

    @property
    def busy(self) -> bool:
        return (self.run == "busy" and not self.stuck) or (bool(self.pending) and not self.pending_stale)

    @property
    def supported(self) -> bool:
        return self.manager == "apt"

    @property
    def installable(self) -> list[Package]:
        """What Install updates installs: everything but the held packages."""
        return [p for p in self.packages if not p.held]

    @property
    def held(self) -> list[Package]:
        return [p for p in self.packages if p.held]

    @property
    def held_names(self) -> str:
        """What is held, in words: "NVIDIA driver, kernel and Docker"."""
        kinds = {p.kind for p in self.held}
        names = [name for kind, name in (("driver", "NVIDIA driver"), ("kernel", "kernel"), ("docker", "Docker")) if kind in kinds]
        return " and ".join(filter(None, (", ".join(names[:-1]), names[-1]))) if names else ""

    @property
    def held_need_restart(self) -> bool:
        return any(p.kind in ("driver", "kernel") for p in self.held)

    @property
    def security(self) -> int:
        return sum(1 for p in self.packages if p.security)

    @property
    def restarts_docker(self) -> bool:
        return any(p.kind == "docker" for p in self.installable)

    @property
    def other_command(self) -> str:
        return COMMANDS.get(self.manager, "your package manager")

    @property
    def lists_ago(self) -> str:
        return updates.ago(self.lists_at)


def folder(root: Path) -> Path:
    return Path(root) / "os-updates"


def status(root: Path, now: float | None = None) -> OsUpdates:
    u = updates.status(root, now)
    st = OsUpdates(service=u.dashboard_updates and not u.image, image=u.image, command=u.command)
    d = folder(root)
    try:
        raw = json.loads((d / "state.json").read_text())
    except (OSError, ValueError):
        raw = None
    if isinstance(raw, dict):
        st.checked = True
        st.run, st.message, st.at, st.manager, st.distro, st.lists_at = (
            str(raw.get(k) or "") for k in ("state", "message", "at", "manager", "distro", "lists_at"))
        st.auto_security = raw.get("auto_security") is True
        st.driver_hold = raw.get("driver_hold") is True
        st.reboot_required = raw.get("reboot_required") is True
        st.reboot_packages = [str(p) for p in raw.get("reboot_packages") or [] if isinstance(p, str)][:50]
        for p in raw.get("packages") or []:
            if isinstance(p, dict) and p.get("name"):
                st.packages.append(Package(name=str(p["name"]), version=str(p.get("version") or ""),
                                           old=str(p.get("from") or ""), security=p.get("security") is True,
                                           kind=str(p.get("kind") or ""), held=p.get("held") is True))
        try:
            st.count = max(int(raw.get("count") or 0), len(st.packages))
        except (TypeError, ValueError):
            st.count = len(st.packages)
        st.age = updates.seconds_since(st.at, now)
        if st.run == "busy":
            quiet = st.age
            try:
                quiet = min(quiet, (now or time.time()) - (d / "log.txt").stat().st_mtime)
            except OSError:
                pass
            st.stuck = quiet > STUCK
    req = updates.folder(root) / "request"
    try:
        lines = req.read_text().split()
        if lines and lines[0] == "os":
            st.pending = lines[1] if len(lines) > 1 else "refresh"
            st.pending_stale = (now or time.time()) - req.stat().st_mtime > updates.STALE_REQUEST
    except OSError:
        pass
    return st


def needs_refresh(st: OsUpdates) -> bool:
    """The Settings card asks the host for a fresh list when it has none or an old one."""
    return st.service and not st.busy and (not st.checked or st.age < 0 or st.age > REFRESH_AFTER)


def request(root: Path, action: str) -> None:
    if action not in ACTIONS:
        raise ValueError(f"unknown system updates action {action!r}")
    updates.request(root, "os", action)


def log_text(root: Path, lines: int = 0) -> str:
    try:
        text = (folder(root) / "log.txt").read_text(errors="replace")[-30000:]
    except OSError:
        return ""
    return "\n".join(text.splitlines()[-lines:]) if lines else text
