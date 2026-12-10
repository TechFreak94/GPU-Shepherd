"""Keeping the suggested models current between releases: about once a day the newest
suggested_models.json is fetched from the branch this install follows on GitHub, and offered when
it is newer than the one this version came with (Shepherd.watch_hf_models runs the refresh). An
install whose clone isn't on GitHub, or the published image, follows UPSTREAM's main branch.

The fetched list is saved as suggested-models.json in the data folder, so it is used again after a
restart. It goes through model_library.parse like the bundled one: anything that isn't a list of
.gguf files on Hugging Face, or that was made for a newer version of GPU Shepherd, is ignored, and
the last good list stays. Offline, the bundled list is simply used.
"""
from __future__ import annotations

import json
import logging
import re
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

from . import model_library as ml

log = logging.getLogger(__name__)

UPSTREAM = "TechFreak94/GPU-Shepherd"     # where the list comes from when the clone's remote isn't on GitHub
DEFAULT_BRANCH = "main"
PATH = "gpushepherd/suggested_models.json"
REFRESH_HOURS = 24
RETRY_HOURS = 1
MAX_BYTES = 1 << 20
FUTURE_SLACK = 24 * 3600                  # how far ahead of the clock a list's date may be
OWNER_REPO = re.compile(r"^[A-Za-z0-9][A-Za-z0-9-]{0,38}/[A-Za-z0-9_.-]{1,100}$")
BRANCH = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/-]{0,99}$")


def url(github: str = "", branch: str = "") -> str:
    """The raw file on GitHub for a repository (owner/name) and branch."""
    github = github if OWNER_REPO.match(github or "") else UPSTREAM
    branch = branch if BRANCH.match(branch or "") and ".." not in branch else DEFAULT_BRANCH
    return f"https://raw.githubusercontent.com/{github}/{branch}/{PATH}"


def _get(address: str) -> dict:
    import httpx
    with httpx.stream("GET", address, timeout=20, follow_redirects=True,
                      headers={"User-Agent": "gpu-shepherd (suggested models)"}) as r:
        r.raise_for_status()
        body = bytearray()
        for chunk in r.iter_bytes():           # stop reading as soon as it is too big
            body += chunk
            if len(body) > MAX_BYTES:
                raise ValueError("the list is too big")
    return json.loads(bytes(body))


def _when(iso: str) -> float | None:
    try:
        d = datetime.fromisoformat(iso)
    except (TypeError, ValueError):
        return None
    return (d if d.tzinfo else d.replace(tzinfo=timezone.utc)).timestamp()


def newer(a: ml.SuggestedList, b: ml.SuggestedList, now: float | None = None) -> bool:
    """Whether a is a newer list than b (ISO times compare as text). A list dated more than a day
    ahead of this machine's clock (or not dated at all) never is: it would otherwise stay ahead of
    every list released after it."""
    when = _when(a.updated)
    if when is None or when > (now or time.time()) + FUTURE_SLACK:
        return False
    return a.updated > b.updated


class Lists:
    """suggested-models.json in the data folder: the last list fetched, and when."""

    def __init__(self, root: Path, getter=_get):
        self.path = Path(root) / "suggested-models.json"
        self.getter = getter
        self._lock = threading.Lock()
        self.checked = 0.0
        self.tried = 0.0
        self.source = ""
        self._load()

    def _load(self) -> None:
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            self.checked = float(raw.get("checked") or 0)
            self.source = str(raw.get("source") or "")
            self._apply(ml.parse(raw.get("list")))
        except (OSError, ValueError, TypeError, AttributeError):
            ml.use(ml.BUNDLED)

    def _apply(self, lst: ml.SuggestedList) -> bool:
        """Offer `lst` when it is newer than the bundled list; otherwise the bundled one."""
        if newer(lst, ml.BUNDLED):
            ml.use(lst)
            return True
        ml.use(ml.BUNDLED)
        return False

    def due(self, now: float | None = None) -> bool:
        now = now or time.time()
        # a time after now was saved while the clock was ahead: don't wait for the clock to pass it
        checked = self.checked if self.checked <= now else 0.0
        tried = self.tried if self.tried <= now else 0.0
        return now - checked >= REFRESH_HOURS * 3600 and now - tried >= RETRY_HOURS * 3600

    def refresh(self, github: str = "", branch: str = "") -> bool:
        """Fetch the list again; True when a newer one than the bundled list is now offered."""
        address = url(github, branch)
        with self._lock:
            self.tried = time.time()
            try:
                raw = self.getter(address)
                lst = ml.parse(raw)
            except Exception as err:  # noqa: BLE001 - offline, a private fork or a bad list: keep the last
                log.info("Suggested models list not refreshed from %s: %s", address, err)
                return ml.current() is not ml.BUNDLED
            self.checked, self.source = time.time(), address
            used = self._apply(lst)
            try:
                tmp = self.path.with_suffix(".tmp")
                tmp.write_text(json.dumps({"checked": self.checked, "source": address, "list": raw}), encoding="utf-8")
                tmp.replace(self.path)
            except OSError as err:
                log.info("Suggested models list not saved: %s", err)
            if used:
                log.info("Suggested models: using the list of %s from %s", lst.updated, address)
            return used
