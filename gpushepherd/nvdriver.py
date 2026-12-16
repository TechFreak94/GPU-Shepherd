"""The experimental community driver: nvdriver (https://github.com/QuixiAI/nvdriver) on the host.

nvdriver is a community-built, open-source replacement for NVIDIA's kernel driver (nvidia.ko).
GPU Shepherd can't swap a kernel driver from inside its container, so nvdriver.sh on the host
does the work, and the two sides talk through files in <data dir>/nvdriver/ (the same path inside
and outside the container), like gpu_unlock.py and gpu-unlock.sh:

  status.json  written by nvdriver.sh after every action and at boot (see write_status there)
  request      written here: one line, "check", "driver", "install", "on", "off" or "uninstall"; a systemd
               path unit installed with dashboard updates (or `nvdriver.sh --install-service`) runs it
  log.txt      the output of the last action asked for here

nvdriver replaces only NVIDIA's kernel module, so NVIDIA's libraries must be the one version it was
written for (nvidia_needed). "driver" has nvdriver.sh put that version in place of the installed
driver (NVIDIA's own installer, with apt kept from installing the distribution's driver over it).

Switching drivers takes effect at the next reboot. The safety state nvdriver.sh keeps ("state"):
off, armed (set for the next boot), trying (the first boot with it, checked after 10 minutes),
on (checked and working). A failed check, a boot that dies before it, a boot without it (GRUB's
recovery mode) or nvidia_rs not loading turns it back off.
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

ACTIONS = ("check", "driver", "install", "on", "off", "uninstall")
PCI = re.compile(r"^[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]$")
STALE_REQUEST = 120         # seconds: a request nobody picked up means the host service isn't there
STUCK = 3 * 3600            # seconds: a build that reported nothing for this long has died
URL = "https://github.com/QuixiAI/nvdriver"
MODULE = "nvidia_rs"        # nvdriver's kernel module, as a card's driver


@dataclass
class Card:
    pci: str
    device: str = ""
    name: str = ""
    driver: str = ""            # the kernel driver on it now: nvidia, nvidia_rs, or "" (none)

    @property
    def on_nvdriver(self) -> bool:
        return self.driver == MODULE


@dataclass
class NvdriverStatus:
    checked: bool = False               # nvdriver.sh has written a status at least once
    checked_at: str = ""
    run: str = ""                       # idle / working / done / failed: the last action asked for
    message: str = ""
    installed: bool = False             # nvdriver.sh built and installed it (for some kernel)
    built: bool = False                 # nvidia_rs is there for the running kernel
    built_commit: str = ""
    built_kernel: str = ""
    kernel: str = ""
    version: str = ""                   # the version nvdriver.sh installs (its pin)
    commit: str = ""
    nvidia_needed: str = ""             # the NVIDIA driver version nvdriver works with
    nvidia_version: str = ""            # the one this machine has (its libraries)
    nvidia_loaded: str = ""             # NVIDIA's kernel module running now (older until a reboot after a switch)
    driver_blocker: str = ""            # why nvdriver.sh can't replace NVIDIA's driver here
    driver_replaced: bool = False       # nvdriver.sh installed NVIDIA's driver nvidia_needed itself
    source: bool = False
    bootloader: str = ""
    blocker: str = ""                   # why it can't be installed or turned on here
    conflict: str = ""                  # the tensor unlock is on (filled in by the service, from gpu-unlock's status)
    service: bool = False               # the host service for dashboard requests is installed
    active: bool = False                # this boot asked for nvdriver
    configured: bool = False            # the next boot asks for it
    loaded: bool = False                # nvidia_rs is loaded now
    state: str = "off"
    note: str = ""
    repo: str = ""                      # the clone on the host
    cards: list[Card] = field(default_factory=list)
    pending: str = ""
    pending_stale: bool = False
    age: float = 0.0

    @property
    def busy(self) -> bool:
        working = self.run == "working" and self.age < STUCK
        return working or (bool(self.pending) and not self.pending_stale)

    @property
    def stuck(self) -> bool:
        return self.run == "working" and self.age >= STUCK

    @property
    def reboot_needed(self) -> bool:
        return self.active != self.configured

    @property
    def driver_ok(self) -> bool:
        """NVIDIA's installed driver is the version nvdriver works with."""
        return bool(self.nvidia_needed) and self.nvidia_version == self.nvidia_needed

    @property
    def driver_reboot(self) -> bool:
        """NVIDIA's driver was switched, and the old one still runs until a reboot."""
        return bool(self.nvidia_loaded and self.nvidia_version) and self.nvidia_loaded != self.nvidia_version

    @property
    def in_use(self) -> bool:
        """nvdriver runs now, is set for the next boot, or is being tried: NVIDIA's own module isn't in charge."""
        return self.active or self.configured or self.loaded or self.state in ("armed", "trying", "on")

    @property
    def outdated(self) -> bool:
        """Installed, but for another kernel: install again to use it."""
        return self.installed and not self.built

    @property
    def command(self) -> str:
        return f"sudo {self.repo or '<your clone>'}/nvdriver.sh"

    def card(self, pci: str) -> Card | None:
        pci = normalize_pci(pci)
        return next((c for c in self.cards if c.pci == pci), None)

    def badge(self, pci: str) -> str:
        """Short state for a GPU tile: "" when there is nothing to say."""
        c = self.card(pci)
        if not c:
            return ""
        if c.on_nvdriver:
            return "nvdriver" if self.configured else "nvdriver until reboot"
        if self.configured:
            return "nvdriver after reboot"
        return ""


def normalize_pci(bus_id: str) -> str:
    """nvidia-smi's "00000000:01:00.0" (or "0000:01:00.0", any case) -> "0000:01:00.0"."""
    b = bus_id.strip().lower()
    if re.match(r"^[0-9a-f]{8}:", b):
        b = b[4:]
    return b


def folder(root: Path) -> Path:
    return Path(root) / "nvdriver"


def status(root: Path, now: float | None = None) -> NvdriverStatus:
    from .updates import seconds_since
    st = NvdriverStatus()
    d = folder(root)
    try:
        raw = json.loads((d / "status.json").read_text())
    except (OSError, ValueError):
        raw = None
    if isinstance(raw, dict):
        st.checked = True
        for key in ("checked_at", "run", "message", "built_commit", "built_kernel", "kernel", "version", "commit",
                    "nvidia_needed", "nvidia_version", "nvidia_loaded", "driver_blocker", "bootloader", "blocker",
                    "state", "note", "repo"):
            setattr(st, key, str(raw.get(key) or ""))
        st.state = st.state or "off"
        for key in ("installed", "built", "source", "service", "active", "configured", "loaded", "driver_replaced"):
            setattr(st, key, raw.get(key) is True)
        for c in raw.get("cards") or []:
            if not isinstance(c, dict) or not PCI.match(str(c.get("pci") or "")):
                continue
            st.cards.append(Card(pci=str(c["pci"]), device=str(c.get("device") or ""), name=str(c.get("name") or ""),
                                 driver=str(c.get("driver") or "")))
        st.age = seconds_since(st.checked_at, now)
    req = d / "request"
    try:
        st.pending = req.read_text().split("\n", 1)[0].strip()
        st.pending_stale = (now or time.time()) - req.stat().st_mtime > STALE_REQUEST
    except OSError:
        pass
    return st


def request(root: Path, action: str) -> None:
    """Ask the host for an action; nvdriver.sh deletes the file when it starts."""
    if action not in ACTIONS:
        raise ValueError(f"unknown nvdriver action {action!r}")
    d = folder(root)
    d.mkdir(parents=True, exist_ok=True)
    tmp = d / "request.tmp"
    tmp.write_text(action + "\n")
    tmp.replace(d / "request")


def log_text(root: Path) -> str:
    try:
        return (folder(root) / "log.txt").read_text(errors="replace")[-20000:]
    except OSError:
        return ""


def badges(st: NvdriverStatus, bus_ids: dict[int, str]) -> dict[int, str]:
    """GPU index (nvidia-smi) -> its badge text, for the GPU tiles; only cards with something to show."""
    out = {}
    for index, bus in bus_ids.items():
        text = st.badge(bus) if bus else ""
        if text:
            out[index] = text
    return out
