"""What GPU Shepherd can do, in one place: the dashboard, the JSON API (api.py) and the
`gpu-shepherd` command all call these, so the three never drift apart.

Every method checks its input and raises `Problem` with a message a person can act on. The
dashboard shows it as a toast, the API returns it as {"error": ...} with `Problem.status`, and the
command prints it.
"""
from __future__ import annotations

import ipaddress
import logging
import os
import re
import secrets
import shlex
import shutil
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path

import httpx
from pydantic import ValidationError

from . import (app_updates, auth, host as host_mod, budget, downloads, drives, gpu as gpu_mod, image_updates,
               instance_templates as tpl, logins, model_library, moves, pictures as pics, storage, tuning, updates)
from . import gpu_unlock, hf_models, nvdriver, os_updates, suggested_list, tailscale
from .config import (AutoAlias, AutoRule, Catalog, CatalogModel, ConfigError, Instance, Settings, Store,
                     VolumeMap, friendly_errors)
from .connectors import comfyui, instance_url, llamaswap, openwebui
from .backend import BackendError
from .downloads import IMAGE as HELPER_IMAGE, KIND as DOWNLOAD_KIND, Downloads
from .engine import Engine
from .jobs import Busy, Cancelled, Job, JobRunner
from .scheduler import Plan
from .trash import FileOps, Trash

log = logging.getLogger("gpushepherd")
POWER_ACTIONS = ("restart", "reboot", "shutdown")   # the top menu's Power dialog
_LOADING = threading.Lock()   # guards Shepherd.loading (routes run in worker threads)
DRIVE_SCAN_SECONDS = 30       # how long a look at the machine's drives is reused while no drive came or went


def restart_process(delay: float = 1.0) -> None:
    """Start this process again in place, after `delay` seconds so the answer still gets out.
    Same PID and arguments, so it works in the container (PID 1) and outside it; the apps'
    containers are not touched."""
    def again():
        logging.shutdown()
        os.execv(sys.executable, [sys.executable, *sys.orig_argv[1:]])
    threading.Timer(delay, again).start()
ACTIONS = ("start", "stop", "restart")
VERBS = {"start": "Starting", "stop": "Stopping", "restart": "Restarting"}


class Problem(Exception):
    """A request that can't be done as asked. kind is how the dashboard shows it (error / warn /
    info); status is the HTTP status the API answers with."""

    def __init__(self, msg: str, kind: str = "error", status: int = 400, data: dict | None = None):
        super().__init__(msg)
        self.msg, self.kind, self.status, self.data = msg, kind, status, data or {}


def message(err: Exception) -> str:
    return friendly_errors(err) if isinstance(err, ValidationError) else str(err)


def checked(fn):
    """Turn validation errors from the config models into a Problem."""
    def wrapper(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except (ConfigError, ValueError) as err:
            missing = isinstance(err, ConfigError) and str(err).startswith(("no instance", "no template"))
            raise Problem(message(err), status=404 if missing else 400) from err
    wrapper.__name__, wrapper.__doc__ = fn.__name__, fn.__doc__
    return wrapper


@dataclass
class Change:
    """The outcome of asking for start / stop / restart."""
    action: str
    iid: str
    name: str
    plan: Plan
    lines: list[str]                    # what the plan does, in words
    job: Job | None = None              # set once it runs
    noop: bool = False                  # already in that state
    warnings: list[str] = field(default_factory=list)   # memory that may not be enough (budget.py)

    @property
    def needs_confirm(self) -> bool:
        return self.job is None and not self.noop

    @property
    def text(self) -> str:
        if self.noop:
            return f"{self.name} is already {'stopped' if self.action == 'stop' else 'running'}."
        return f"{VERBS[self.action]} {self.name}…"


@dataclass
class Installed:
    inst: Instance
    models: list[CatalogModel]
    bundle: Instance | None = None      # the CUDA-Swap installed alongside it, if one was
    companions: list[Instance] = field(default_factory=list)   # helpers installed with it (its database)
    downloads: list[str] = field(default_factory=list)       # suggested models it started downloading


@dataclass
class Shepherd:
    store: Store
    engine: Engine
    jobs: JobRunner
    llama_client: object                # iid -> llama-swap client (a stand-in in demo mode)
    loading: dict[str, set[str]] = field(default_factory=dict)   # model server -> models loading
    downloads: Downloads | None = None
    trash: Trash | None = None
    peaks: budget.Peaks | None = None
    measurements: tuning.Measurements | None = None
    decisions: tuning.Decisions | None = None
    mover: moves.Mover | None = None
    move_log: moves.History | None = None
    move_interval: float = 5.0          # seconds between looks at a copy
    host_fs: drives.Host | None = None
    drive_log: drives.Memory | None = None
    drive_error: str = ""               # why the machine's drives can't be looked at, if they can't
    image_log: image_updates.Records | None = None
    _metrics_seen: dict[str, float] = field(default_factory=dict)   # server -> newest answer measured
    openwebui_client: object = openwebui.OpenWebUI   # (address, token) -> client; a stand-in in tests
    restarter: object = None            # () -> None: restarts this process (power "restart"); a stand-in in tests
    hf: hf_models.Library | None = None    # suggested models from Hugging Face
    model_lists: suggested_list.Lists | None = None   # the newest built-in suggested models, from GitHub

    def __post_init__(self):
        if self.downloads is None:
            self.downloads = Downloads(self.backend, self.store.settings().container_prefix)
        if self.trash is None:
            self.trash = Trash(self.store.root, HelperFileOps(self.backend))
        if self.peaks is None:
            self.peaks = budget.Peaks(self.store.root)
        if self.measurements is None:
            self.measurements = tuning.Measurements(self.store.root)
        if self.decisions is None:
            self.decisions = tuning.Decisions(self.store.root)
        if self.mover is None:
            self.mover = moves.HelperMover(self.backend, HELPER_IMAGE)
        if self.move_log is None:
            self.move_log = moves.History(self.store.root)
        if self.host_fs is None:
            self.host_fs = drives.HelperHost(self.backend, HELPER_IMAGE)
        if self.drive_log is None:
            self.drive_log = drives.Memory(self.store.root)
        if self.image_log is None:
            self.image_log = image_updates.Records(self.store.root)
        if self.hf is None:
            self.hf = hf_models.Library(self.store.root)
        if self.model_lists is None:
            self.model_lists = suggested_list.Lists(self.store.root)
        if self.restarter is None:
            self.restarter = restart_process
        self._auto_tried: set[tuple[str, str]] = set()     # (instance, version) automatic updates tried
        self._drive_lock = threading.Lock()
        self._drives_seen: set[str] | None = None   # drive IDs at the last scan (None: no scan yet)
        # the last scan, kept while the kernel's list of drives is the same and it is fresh: a scan
        # runs a privileged helper on the host, and the Storage page asks every few seconds
        self._drive_scan: tuple[str, float, list[drives.Drive]] | None = None

    @property
    def backend(self):
        return self.engine.backend

    def names(self) -> dict[str, str]:
        return {i.id: i.name for i in self.store.instances()[0].values()}

    @checked
    def instance(self, iid: str) -> Instance:
        return self.store.instance(iid)

    # ------------------------------------------------------------------ start / stop / restart
    def change(self, action: str, iid: str, confirm: bool = False) -> Change:
        """Plan a start, stop or restart and run it. When it also stops or moves other instances,
        it only runs with confirm; otherwise the Change says what it would do."""
        if action not in ACTIONS:
            raise Problem(f"unknown action '{action}'")
        names = self.names()
        if iid not in names:
            raise Problem(f"no instance '{iid}'", status=404)
        if self.jobs.busy:
            raise Problem("Another change is still running - wait for it to finish.", "warn", 409)
        p = self.engine.plan(action, iid)
        if p.error:
            raise Problem(p.error, status=409)
        if action == "stop" and p.is_noop:
            # a helper (a database) that a running app starts with is kept running by the planner:
            # say so, rather than "already stopped" while it runs on
            states = self.backend.states()
            if states.get(iid) and states[iid].running:
                users = [i.name for i in self.store.instances()[0].values()
                         if iid in i.requires and states.get(i.id) and states[i.id].running]
                if users:
                    raise Problem(f"{names[iid]} is needed by {' and '.join(users)}, which {'is' if len(users) == 1 else 'are'} "
                                  f"running: stop {'it' if len(users) == 1 else 'them'} first.", "warn", 409)
        c = Change(action, iid, names[iid], p, p.describe(names), noop=p.is_noop)
        if not c.noop:
            c.warnings = self.memory_warnings(p)
        if c.noop or ((p.side_effects or c.warnings) and not confirm):
            return c
        try:
            c.job = self.jobs.submit(f"{VERBS[action]} {c.name}", lambda job: self.engine.execute(p, job, job))
        except Busy as err:
            raise Problem(str(err), "warn", 409) from err
        return c

    def memory_warnings(self, p: Plan) -> list[str]:
        """What may not fit once the plan runs: system RAM for what starts, and model server models
        bigger than the GPUs they get. Estimates (see budget.py), so only warnings."""
        try:
            snap = self.engine.snapshot()
            peaks = self.peaks.get()
            vram_of = {g.index: int(g.mem_total * 2**20) for g in snap.gpus}
            out, need, starting = [], 0, []
            for iid in dict.fromkeys(p.to_start + p.to_restart):
                inst = snap.instances.get(iid)
                if not inst:
                    continue
                gpus = p.allocations.get(iid, [])
                vram = sum(vram_of.get(g, 0) for g in gpus)
                if inst.gpu.shares:            # a shared GPU: only its budget is its own
                    vram = min(vram, int(inst.gpu.vram_gb * 2**30))
                cat = self.store.catalog(iid) if inst.kind == "llama-swap" else None
                n = budget.ram_needed(inst, cat, len(gpus), vram, peaks.get(iid, 0))
                if n:
                    need += n
                    starting.append(inst.name)
                if cat and gpus:
                    out += budget.too_big(inst, cat, len(gpus), vram)
            total, available = host_mod.mem_available()
            if need and total:
                leaving = [self.engine.container_name(i) for i in p.to_stop + p.to_restart
                           if snap.states.get(i) and snap.states[i].running]
                freed = sum(s.mem_used for s in self.backend.stats(leaving).values()) if leaving else 0
                free = available + freed
                if need > free - budget.HEADROOM:
                    out.insert(0, f"{', '.join(starting)} may need about {budget.gb(need)} of system RAM, and about "
                                  f"{budget.gb(free)} is free. If the machine runs out, the system stops a "
                                  "container to make room.")
            return out
        except Exception as err:  # noqa: BLE001 - a check that fails must not block a start
            log.warning("memory check skipped: %s", err)
            return []

    def job(self, jid: int) -> Job:
        job = next((j for j in self.jobs.recent() if j.id == jid), None)
        if not job:
            raise Problem("job not found", status=404)
        return job

    def control_job(self, jid: int, op: str) -> str:
        """The buttons shown while a change waits for running work: stop now, or call it off."""
        if op not in ("skip", "cancel"):
            raise Problem("unknown operation")
        job = self.jobs.current
        if not job or job.id != jid:
            raise Problem("That change has already finished.", "info", 409)
        if op == "cancel":
            job.call_off()
            msg = "Calling the change off: nothing is stopped."
        else:
            job.skip.set()
            msg = "Stopping without waiting any longer."
        log.info("job %s: %s pressed", jid, op)
        return msg

    def logs(self, iid: str) -> str:
        self.instance(iid)
        return self.backend.logs(self.engine.container_name(iid))

    # ------------------------------------------------------------------ instances
    @checked
    def save_instance(self, inst: Instance, editing: bool) -> str:
        """Save an instance from the full form (or the API). Returns what to tell the user."""
        inst = Instance.model_validate(inst.model_dump())
        if editing:
            self.store.instance(inst.id)          # must exist
        elif self.store.instance_path(inst.id).exists():
            raise ConfigError(f"an instance called '{inst.id}' already exists")
        self.store.save_instance(inst)
        if inst.app and not editing:              # an App Center app installed by hand: its folders and helpers too
            try:
                t = tpl.get(inst.app)
            except ConfigError:
                t = None
            if t:
                self.add_companions(t, inst)
                self.make_app_folders(inst, t, tpl.seed_files(t, {}, self.machine()))
        if inst.kind == "llama-swap":
            self.store.catalog(inst.id)           # create an empty catalogue with an API key
        st = self.backend.states().get(inst.id)
        note = " Restart it to apply the changes." if st and st.running else ""
        return f"Saved {inst.name}.{note}"

    # ------------------------------------------------------------------ priority
    def priority_list(self) -> list[dict]:
        """The instances that use GPUs, in the order the planner serves them: who keeps the GPUs
        when there are not enough (rank 1 first). Same order as scheduler._priority_order."""
        instances, _ = self.store.instances()
        states = self.backend.states()
        rank = {"fixed": 0, "elastic": 1}
        order = sorted((i for i in instances.values() if i.gpu.mode != "none"),
                       key=lambda i: (-i.gpu.priority, rank[i.gpu.mode], i.id))
        return [{"rank": n, "id": i.id, "name": i.name, "mode": i.gpu.mode, "priority": i.gpu.priority,
                 "running": bool(states.get(i.id) and states[i.id].running),
                 "gpus": states[i.id].gpus if states.get(i.id) and states[i.id].running else []}
                for n, i in enumerate(order, 1)]

    @checked
    def set_priority_order(self, ids: list[str]) -> str:
        """Put the GPU-using instances in this order (first = keeps its GPUs first). Instances left
        out keep their place after the ones named. Each gets its own number from 100 down, so the
        order is never a tie; the numbers stay what the planner and the instance form use."""
        current = [row["id"] for row in self.priority_list()]
        unknown = [i for i in ids if i not in current]
        if unknown:
            raise Problem(f"'{unknown[0]}' is not an instance that uses GPUs.", status=404)
        if len(set(ids)) != len(ids):
            raise Problem("an instance is listed twice")
        order = list(ids) + [i for i in current if i not in ids]
        step = max(1, min(10, 100 // len(order))) if order else 10
        instances, _ = self.store.instances()
        changed = 0
        for n, iid in enumerate(order):
            inst = instances[iid]
            want = max(0, 100 - n * step)
            if inst.gpu.priority != want:
                inst.gpu.priority = want
                self.store.save_instance(inst)
                changed += 1
        return "Priority order saved." if changed else "That is already the order."

    def move_priority(self, iid: str, direction: str) -> str:
        """Move one instance a place up or down the priority list."""
        if direction not in ("up", "down", "top", "bottom"):
            raise Problem("direction must be up, down, top or bottom")
        order = [row["id"] for row in self.priority_list()]
        if iid not in order:
            raise Problem(f"'{iid}' is not an instance that uses GPUs.", status=404)
        at = order.index(iid)
        to = {"up": max(0, at - 1), "down": min(len(order) - 1, at + 1), "top": 0, "bottom": len(order) - 1}[direction]
        order.insert(to, order.pop(at))
        return self.set_priority_order(order)

    def delete_instance(self, iid: str) -> str:
        """Stop an instance the normal way and move it, with its app data folder and the helpers
        that only it uses (its database), to the trash. A running instance is deleted in the
        background, once its running work finishes."""
        inst = self.instance(iid)
        instances, _ = self.store.instances()
        others = [i for i in instances.values() if i.id != iid and iid in i.requires]
        if others:
            raise Problem(f"{others[0].name} needs {inst.name}: delete {others[0].name} first.", status=409)
        ids = [iid] + self.own_helpers(inst, instances)
        st = self.backend.states().get(iid)
        running = bool(st and st.running)
        try:
            job = self.jobs.submit(f"Deleting {inst.name}", lambda job: self._delete(ids, job), wait=not running)
        except Busy as err:
            raise Problem(str(err), "warn", 409) from err
        if job.status == "failed":
            raise Problem(f"Could not delete {inst.name}: {job.error}", status=500)
        extra = f" (with {', '.join(instances[i].name for i in ids[1:])})" if ids[1:] else ""
        if running:
            return f"Deleting {inst.name}{extra}: it stops once its running work finishes, then goes to the trash."
        return f"Deleted {inst.name}{extra}. It is in the trash (Settings, Storage) if you need it back."

    @staticmethod
    def own_helpers(inst: Instance, instances: dict[str, Instance]) -> list[str]:
        """The helper instances an app installed with itself (its database) that nothing else uses."""
        out = []
        for r in inst.requires:
            c = instances.get(r)
            used = any(r in o.requires for o in instances.values() if o.id != inst.id)
            if c and not used and r.startswith(f"{inst.id}-") and c.app:
                out.append(r)
        return out

    def _delete(self, ids: list[str], job: Job) -> None:
        instances, _ = self.store.instances()
        self.engine.remove_containers(ids, job, job)
        paths = self.instance_files(ids, instances)
        entry = self.trash.put(", ".join(instances[i].name for i in ids if i in instances), ids, paths)
        kept = [i.original for i in entry.items if not i.stored]
        job(f"Moved {len(entry.items) - len(kept)} item(s) to the trash")
        for k in kept:
            job(f"Left {k} where it is (it could not be moved to the trash)")
        for iid in ids:               # whatever could not be moved must not stay behind as an instance
            self.store.delete_instance(iid)
            self.peaks.forget(iid)
        self.trash.purge_older(self.store.settings().trash_days)

    def instance_files(self, ids: list[str], instances: dict[str, Instance]) -> list[Path]:
        """What deleting these instances removes: their YAML and model list (with the .prev copies),
        generated files, and app data folders (appdata/<folder>) no other instance uses."""
        root = self.store.root
        paths = []
        for iid in ids:
            for p in (self.store.instance_path(iid), self.store.catalog_path(iid)):
                paths += [p, p.with_suffix(p.suffix + ".prev")]
            paths.append(root / "generated" / iid)
        appdata = root / "appdata"

        def tops(inst: Instance) -> set[Path]:
            out = set()
            for v in inst.volumes:
                host = Path(v.host)
                if host.is_relative_to(appdata) and host != appdata:
                    out.add(appdata / host.relative_to(appdata).parts[0])
            return out
        kept = set().union(*(tops(i) for i in instances.values() if i.id not in ids))
        mine = set().union(*(tops(instances[i]) for i in ids if i in instances))
        return paths + sorted(mine - kept)

    # ------------------------------------------------------------------ trash
    def trash_entries(self) -> list:
        self.trash.purge_older(self.store.settings().trash_days)
        return self.trash.entries()

    def restore_trash(self, eid: str) -> str:
        try:
            e = self.trash.restore(eid)
        except KeyError as err:
            raise Problem(str(err).strip("'\""), status=404) from err
        except FileExistsError as err:
            raise Problem(f"Can't put it back: {err}. Rename or delete that first.", status=409) from err
        except OSError as err:
            raise Problem(f"Could not put it back: {err}", status=500) from err
        return f"Put {e.title} back." + (" Start it from the dashboard when you want it." if e.instances else "")

    def purge_trash(self, eid: str = "") -> str:
        """Delete one trash entry for good, or all of them ("")."""
        sizes = {e.id: e.size for e in self.trash.entries()}     # one walk, not one per entry
        ids = [eid] if eid else list(sizes)
        freed = 0
        for i in ids:
            try:
                freed += sizes.get(i, 0)
                self.trash.purge(i)
            except KeyError as err:
                raise Problem(str(err).strip("'\""), status=404) from err
            except OSError as err:
                raise Problem(f"Could not delete everything: {err}", status=500) from err
        if not ids:
            return "The trash is already empty."
        return f"Deleted {'everything in the trash' if not eid else 'it'} for good, freeing {gb(freed)}."

    @checked
    def set_trash_days(self, days: int) -> str:
        s = self.store.settings()
        s.trash_days = days
        self.store.save_settings(Settings.model_validate(s.model_dump()))
        return f"The trash empties things after {days} days." if days else "The trash keeps things until you empty it."

    # ------------------------------------------------------------------ storage
    def storage(self) -> dict:
        """What takes space (see storage.py), the app images on this machine, containers left
        without an instance, and the trash."""
        instances, _ = self.store.instances()
        catalogs = {}
        for iid, inst in instances.items():
            if inst.kind == "llama-swap":
                cat = self.store.catalog(iid)
                catalogs[iid] = [f for m in cat.models for f in (m.file, m.mmproj, m.mtp_draft) if f]
        scan = storage.scan(self.store.root, instances, catalogs, tpl.MODELS_IN_CONTAINER, self._downloading(instances))
        states = self.backend.states()
        users: dict[str, list[str]] = {}
        for iid, st in states.items():
            users.setdefault(st.image, []).append(instances[iid].name if iid in instances else st.name)
        for inst in instances.values():
            users.setdefault(inst.image, [])
            if inst.name not in users[inst.image]:
                users[inst.image].append(inst.name)
        present = self.backend.images(sorted(self._image_candidates(instances)))
        unreadable = self._unreadable(instances)     # their app data is not left over
        images = [{"image": ref, "size": size, "used_by": sorted(users.get(ref, []))}
                  for ref, size in sorted(present.items())]
        return {"disks": [asdict(d) | {"low": d.low} for d in scan.disks],
                "folders": [asdict(f) for f in scan.folders],
                "hidden": scan.hidden,
                "files": [asdict(f) for f in scan.files],
                "leftover_folders": [asdict(f) for f in scan.leftover_folders if f.label not in unreadable],
                "images": images,
                "orphans": self._orphans(states, instances),
                "trash": [asdict(e) | {"age_days": e.age_days} for e in self.trash_entries()],
                "trash_days": self.store.settings().trash_days,
                "movable": [asdict(m) | {"size": next((f.size for f in scan.folders if f.path == m.path), None)}
                            for m in self.movable(instances)],
                "moves": self.move_history()}

    def _unreadable(self, instances: dict[str, Instance]) -> set[str]:
        """Ids with an instance file that exists but did not load (a hand edit gone wrong): their
        containers and app data still belong to them."""
        return {p.stem for p in (self.store.root / "instances").glob("*.yaml")} - set(instances)

    def _orphans(self, states: dict, instances: dict[str, Instance]) -> list[str]:
        """Containers left without an instance (not ones whose instance file only failed to load)."""
        unreadable = self._unreadable(instances)
        return sorted(st.name for iid, st in states.items() if iid not in instances and iid not in unreadable)

    # ------------------------------------------------------------------ drives and folders (drives.py)
    def scan_drives(self, mount_new: bool = True) -> list[drives.Drive]:
        """The machine's drives. A drive attached since the last scan that has data on it but no mount
        point is mounted now when Settings say so (and it has not failed before): GPU Shepherd never
        formats or writes to one."""
        with self._drive_lock:
            sig, kept = self.host_fs.signature(), self._drive_scan
            if kept and kept[0] == sig and time.monotonic() - kept[1] < DRIVE_SCAN_SECONDS:
                return kept[2]
            try:
                found = self.host_fs.scan()
            except (BackendError, OSError, ValueError) as err:
                self.drive_error = f"The machine's drives can't be looked at from here: {err}"
                log.debug("drive scan failed: %s", err)
                self._drive_scan = None
                return []
            self.drive_error = ""
            memory = self.drive_log.read()
            for d in found:
                if d.uuid in memory["mounted"] and d.state == "mounted":
                    d.by_us = True
                if d.state == "ready" and d.uuid in memory["failed"]:
                    d.state, d.note = "failed", memory["failed"][d.uuid]
            # Only drives attached since the last scan are mounted by themselves: the ones already
            # there when GPU Shepherd starts are left as the owner set them up (Mount on the Storage
            # page does those).
            present = {d.uuid for d in found if d.uuid}
            attached = present - self._drives_seen if self._drives_seen is not None else set()
            self._drives_seen = present
            if mount_new and self.auto_mount():
                for d in found:
                    if d.state == "ready" and d.uuid in attached:
                        self._mount(d, found, persist=True)
            found = sorted(found, key=lambda d: (d.system, d.device))
            self._drive_scan = (sig, time.monotonic(), found)
            return found

    def _mount(self, d: drives.Drive, known: list[drives.Drive], persist: bool) -> None:
        taken = {x.mountpoint for x in known if x.mountpoint}
        try:
            where = self.host_fs.mount(d, drives.mount_name(d, taken), persist)
        except (BackendError, OSError, ValueError) as err:
            d.state, d.note = "failed", f"Could not mount it: {err}"
            self.drive_log.update(d.uuid, failed=d.note)
            log.warning("mounting %s failed: %s", d.device, err)
            return
        d.state, d.mountpoint, d.by_us, d.note = "mounted", where, True, getattr(self.host_fs, "note", "")
        self.drive_log.update(d.uuid, mounted=where)
        log.info("mounted %s (%s) at %s", d.device, d.name, where)

    def drives(self) -> dict:
        found = self.scan_drives()
        return {"drives": [asdict(d) for d in found], "error": self.drive_error,
                "auto_mount": self.auto_mount(), "wsl": host_mod.is_wsl()}

    def auto_mount(self) -> bool:
        """Whether a newly attached drive is mounted by itself. Never on WSL2: every WSL distro's
        disk (and Docker Desktop's) is attached to the same machine, so starting one looks like a
        new drive with data on it."""
        return self.store.settings().auto_mount_drives and not host_mod.is_wsl()

    def mount_drive(self, device: str) -> str:
        """Mount one drive now (also one that failed before, or when automatic mounting is off)."""
        with self._drive_lock:
            try:
                found = self.host_fs.scan()
            except (BackendError, OSError, ValueError) as err:
                raise Problem(f"The machine's drives can't be looked at from here: {err}", status=500) from err
            d = next((x for x in found if x.device == device), None)
            if not d:
                raise Problem(f"{device} is not there any more.", status=404)
            if d.state == "mounted":
                return f"{d.name} is already mounted at {d.mountpoint}."
            if d.state in ("empty", "unsupported"):
                raise Problem(f"{d.name} can't be mounted: {d.note or 'it has no filesystem'}", status=409)
            self._mount(d, found, persist=True)
            self._drive_scan = None               # the next look shows it mounted
            if d.state == "failed":
                raise Problem(d.note, status=500)
            return f"Mounted {d.name} at {d.mountpoint}." + (f" {d.note}" if d.note else "")

    def set_auto_mount(self, on: bool) -> str:
        if on and host_mod.is_wsl():
            raise Problem("On WSL2 new drives are never mounted by themselves: the other WSL distros' "
                             "disks would look like new drives. Use Mount on a drive.")
        s = self.store.settings()
        s.auto_mount_drives = on
        self.store.save_settings(Settings.model_validate(s.model_dump()))
        return ("New drives are mounted as soon as they are attached." if on
                else "New drives are listed, and mounted when you ask.")

    def watch_drives(self, interval: float = 5.0) -> None:
        """Look at the kernel's list of block devices every few seconds, and when it changes (a
        drive was attached) scan and mount it. The scan at start only notes the drives already there."""
        def loop():
            seen = None
            while True:
                sig = drives.proc_signature()
                if sig != seen:
                    seen = sig
                    try:
                        self.scan_drives()
                    except Exception as err:  # noqa: BLE001 - watching must never stop
                        log.debug("drive watch failed: %s", err)
                threading.Event().wait(interval)
        threading.Thread(target=loop, daemon=True, name="drives").start()

    def browse(self, path: str) -> drives.Listing:
        try:
            return self.host_fs.browse(path)
        except (BackendError, OSError, ValueError) as err:
            raise Problem(f"Could not look at {path}: {err}", status=500) from err

    def pick_place(self, source: str, folder: str, name: str) -> dict:
        """The new place for `source` if it goes in `folder` under `name`: the path, whether it
        would be allowed, and how much room the disk has."""
        m = self._movable(source)
        folder = drives.clean_path(folder)
        name = name.strip().strip("/")
        li = self.browse(folder)
        dest = folder.rstrip("/") + "/" + name if name else folder
        err = li.error or ("" if "/" not in name and name not in (".", "..") else "Write just a folder name, without /")
        err = err or moves.check_paths(m.path, dest, str(self.engine.host_data_dir))
        return {"folder": folder, "name": name, "dest": dest, "error": err, "free": li.free, "total": li.total,
                "disk": li.disk}

    # ------------------------------------------------------------------ moving folders (moves.py)
    def movable(self, instances: dict[str, Instance] | None = None) -> list[moves.Movable]:
        instances = instances if instances is not None else self.store.instances()[0]
        return moves.movable(instances, self.appdata_root(),
                             storage.model_folders(instances, tpl.MODELS_IN_CONTAINER), moves.homes(self.move_log.all()))

    def move_history(self) -> list[dict]:
        current = self.jobs.current
        out = []
        for r in self.move_log.all():
            row = asdict(r) | {"age_days": int((time.time() - r.started) // 86400)}
            if r.status == "copying" and not (current and current.id == r.job):
                row["status"] = "interrupted"            # GPU Shepherd restarted while it copied
            out.append(row)
        return out

    def _movable(self, source: str) -> moves.Movable:
        source = source.rstrip("/") or "/"
        m = next((m for m in self.movable() if m.path == source), None)
        if not m:
            raise Problem(f"{source} is not a folder that can be moved: pick one the Storage page lists.", status=404)
        return m

    def home_of(self, source: str) -> str:
        """Where a folder GPU Shepherd moved was first (usually on the drive it was installed on),
        for moving it back there."""
        m = self._movable(source)
        if not m.home:
            raise Problem(f"{m.path} is where it started: GPU Shepherd hasn't moved it.", status=409)
        old = next((r for r in self.move_log.all() if r.status == "done" and r.dest == m.path
                    and r.source == m.home and r.leftover == m.home), None)
        if old:
            raise Problem(f"The old copy is still in {m.home}. Use Move back on that move to point the apps at it "
                          f"again (anything they saved since stays only in {m.path}), or delete the old copy first "
                          "to copy the folder back as it is now.", status=409)
        return m.home

    def check_move(self, source: str, dest: str) -> dict:
        """What moving `source` to `dest` would do, and whether it can: nothing is changed."""
        m = self._movable(source)
        dest = dest.strip().rstrip("/") or dest.strip()
        err = moves.check_paths(m.path, dest, str(self.engine.host_data_dir))
        if err:
            raise Problem(err)
        instances, _ = self.store.instances()
        wider = [i.name for i in instances.values() for v in i.volumes
                 if moves.inside(m.path, v.host) and v.host != m.path and Path(v.host).is_dir()]
        if wider:
            raise Problem(f"{wider[0]} uses a folder that {m.path} is in, so it can't be moved on its own.", status=409)
        busy = [p for p in self._downloading(instances) if moves.inside(p, m.path)]
        if busy:
            raise Problem(f"{Path(busy[0]).name} is still downloading into {m.path}: wait for it, or cancel it.", status=409)
        try:
            c = self.mover.check(m.path, dest)
        except (BackendError, OSError, ValueError) as err:
            raise Problem(f"Could not look at {dest}: {err}", status=500) from err
        c.windows = moves.windows_drive(dest)
        c.hidden = not Path(dest).parent.is_dir()
        if c.error:
            hint = (f" Pick a new folder inside it, such as {dest}/{Path(m.path).name}."
                    if "not an empty folder" in c.error else "")
            raise Problem(f"Can't move there: {c.error}.{hint}", status=409)
        if c.size > c.free and not c.same_disk:
            raise Problem(f"{dest} has {gb(c.free)} free; {m.path} needs {gb(c.size)}.", status=409)
        if c.same_disk and c.size * 2 > c.free + c.size:
            raise Problem(f"{dest} is on the same disk, which has {gb(c.free)} free: not enough to copy "
                          f"{gb(c.size)} (is the other disk mounted?)", status=409)
        states = self.backend.states()
        running = [instances[i].name for i in m.used_by if states.get(i) and states[i].running]
        return {"source": m.path, "dest": dest, "label": m.label, "size": c.size, "free": c.free, "disk": c.disk,
                "same_disk": c.same_disk, "used_by": [instances[i].name for i in m.used_by],
                "stops": running, "warnings": c.warnings}

    def move_folder(self, source: str, dest: str) -> tuple[str, Job]:
        """Move a folder in the background (see moves.py): check, stop its apps, copy, compare,
        switch the apps over, start them again. The old copy is kept."""
        info = self.check_move(source, dest)
        rec = moves.Record(self.move_log.new_id(info["source"]), info["label"], info["source"], info["dest"],
                           self._movable(source).used_by, info["size"])
        try:
            job = self.jobs.submit(f"Moving {rec.source} to {rec.dest}", lambda job: self._move(rec, job))
        except Busy as err:
            raise Problem(str(err), "warn", 409) from err
        return (f"Moving {rec.source} to {rec.dest} ({gb(rec.size)})" +
                (f": {', '.join(info['stops'])} stop{'s' if len(info['stops']) == 1 else ''} until it is done."
                 if info["stops"] else ".")), job

    def _all_running(self) -> set[str]:
        return {i for i, st in self.backend.states().items() if st.running}

    def _stop_users(self, ids: list[str], job: Job) -> None:
        """Stop the instances using a folder the normal way (running work finishes first)."""
        for iid in ids:
            if iid in self._all_running():
                self.engine.execute(self.engine.plan("stop", iid), job, job)

    def _start_again(self, was: set[str], job: Job) -> None:
        instances, _ = self.store.instances()
        again = {i for i in was - self._all_running() if i in instances}
        if again:
            job(f"Starting again: {', '.join(instances[i].name for i in sorted(again))}")
            self.engine.execute(self.engine.plan("rebalance", None, again), job, job)

    def _switch(self, old: str, new: str, job: Job) -> None:
        instances, _ = self.store.instances()
        for inst in instances.values():
            vols = [v.model_copy(update={"host": moves.relocate(v.host, old, new)}) for v in inst.volumes]
            if vols != inst.volumes:
                inst.volumes = vols
                self.store.save_instance(inst)
                job(f"{inst.name} now uses {new}")
        if self.trash.relocate(old, new):
            job("Updated the trash's records of files in it")

    def _move(self, rec: moves.Record, job: Job) -> None:
        rec.job, rec.leftover = job.id, rec.dest       # until it is done, the new copy is the one to delete
        self.move_log.put(rec)
        was, copying, copied = self._all_running(), False, False
        try:
            self._stop_users(rec.used_by, job)
            job(f"Copying {rec.source} to {rec.dest} ({gb(rec.size)})")
            copying = True
            self.mover.start(rec.id, rec.source, rec.dest)
            last = time.time()
            while True:
                running, code, copied = self.mover.poll(rec.id)
                if job.cancel.is_set():
                    raise Cancelled("the copy was stopped; the apps still use the old place")
                if not running:
                    break
                if copied and time.time() - last >= 30:
                    job(f"Copied {gb(copied)} of {gb(rec.size)}")
                    last = time.time()
                time.sleep(self.move_interval)
            self.mover.stop(rec.id)
            if code != 0:
                raise RuntimeError("the copy did not finish" if code is None else
                                   "the copy is not the same as the folder" if code == 5 else
                                   f"the copy failed (exit code {code}); is there room on the new disk?")
            job("Copied: every file is there, with the same size as in the old copy")
            copying, copied = False, True      # from here on the new copy is kept: apps may already use it
            try:
                self._switch(rec.source, rec.dest, job)
            except BaseException:
                try:
                    self._switch(rec.dest, rec.source, job)
                    job(f"Switched the apps back to {rec.source}")
                except Exception as back_err:  # noqa: BLE001 - the new copy is kept either way
                    job(f"Could not switch every app back to {rec.source}: {back_err}")
                raise
            rec.status, rec.leftover = "done", rec.source
            if not Path(rec.dest).is_dir():
                job(f"GPU Shepherd itself can't see {rec.dest}, so the Storage and Models pages can't list the "
                    f"files there. To fix that, add  - {rec.dest}:{rec.dest}  under volumes in its compose.yaml "
                    "and run  docker compose up -d  (the apps work either way).")
        except BaseException as err:
            rec.status = "cancelled" if isinstance(err, Cancelled) else "failed"
            rec.error = str(err) or err.__class__.__name__
            rec.leftover = rec.dest if copied else ""
            if copying:
                try:
                    self.mover.stop(rec.id)
                    job(f"Removing the unfinished copy at {rec.dest}")
                    self.mover.remove(rec.dest)
                except Exception as rm_err:  # noqa: BLE001 - listed on the Storage page to delete later
                    job(f"Could not remove it: {rm_err}")
                    rec.leftover = rec.dest
            raise
        finally:
            rec.finished = time.time()
            self.move_log.put(rec)
            try:
                self._start_again(was, job)
            except Exception as err:  # noqa: BLE001
                job(f"Could not start everything again: {err}")
                if rec.status == "done":
                    raise RuntimeError(f"moved, but could not start everything again: {err}") from err
        job(f"Done. The old copy is still at {rec.source}: delete it from Settings, Storage once the apps work.")

    def _move_record(self, mid: str) -> moves.Record:
        try:
            return self.move_log.get(mid)
        except KeyError as err:
            raise Problem(str(err).strip("'\""), status=404) from err

    def move_back(self, mid: str) -> str:
        """Point the apps at the old copy again (it is still there). Changes made since the move
        stay in the new copy."""
        rec = self._move_record(mid)
        if rec.status != "done" or rec.leftover != rec.source:
            raise Problem("Only a finished move whose old copy is still there can be moved back.", status=409)
        if not self._users_of(rec.dest):
            raise Problem(f"No app uses {rec.dest} any more (it was moved again since), so there is nothing "
                          "to move back.", status=409)

        def back(job: Job) -> None:
            was = self._all_running()
            self._stop_users(rec.used_by, job)
            try:
                self._switch(rec.dest, rec.source, job)
                rec.status, rec.leftover = "moved-back", rec.dest
                self.move_log.put(rec)
                job(f"Done. The copy at {rec.dest} stays until you delete it.")
            finally:
                self._start_again(was, job)
        try:
            self.jobs.submit(f"Moving {rec.dest} back to {rec.source}", back)
        except Busy as err:
            raise Problem(str(err), "warn", 409) from err
        return f"The apps go back to {rec.source}. The copy at {rec.dest} stays until you delete it."

    def _users_of(self, path: str) -> list[str]:
        """The instances with a volume in `path`."""
        instances, _ = self.store.instances()
        return [i.name for i in instances.values() if any(moves.inside(v.host, path) for v in i.volumes)]

    def delete_leftover(self, mid: str) -> str:
        """Delete the copy a move left behind (the old one, or the new one after moving back)."""
        rec = self._move_record(mid)
        path = rec.leftover
        if not path:
            raise Problem("Nothing is left over from that move.", status=409)
        users = self._users_of(path)
        if users:
            raise Problem(f"{users[0]} still uses {path}, so it is not deleted.", status=409)
        if current := self.jobs.current:     # a running move or move back may be about to switch the apps to it
            raise Problem(f"'{current.title}' is still running: delete it when that is done.", "warn", 409)
        other = next((r for r in self.move_log.all() if r.id != rec.id and r.status == "done"
                      and r.leftover == r.source == path and self._users_of(r.dest)), None)
        if other:
            raise Problem(f"The move of {other.source} to {other.dest} can still go back to {path}: "
                          "delete it from that move instead.", status=409)
        try:
            self.mover.stop(rec.id)
            self.mover.remove(path)
        except (BackendError, OSError, ValueError) as err:
            raise Problem(f"Could not delete {path}: {err}", status=500) from err
        rec.leftover = ""
        self.move_log.put(rec)
        return f"Deleted {path}."

    def low_space(self) -> list[dict]:
        """Disks GPU Shepherd uses that are nearly full, for the dashboard's banner. Cheap: no sizes."""
        instances, _ = self.store.instances()
        out, seen = [], set()
        for p in [str(self.store.root)] + storage.model_folders(instances, tpl.MODELS_IN_CONTAINER):
            try:
                dev = os.stat(p).st_dev
                if dev in seen:
                    continue
                seen.add(dev)
                free = shutil.disk_usage(p).free
            except OSError:
                continue
            if free < storage.LOW_GB * 1e9:
                out.append({"path": p, "free": free, "free_text": gb(free)})
        return out

    def _image_candidates(self, instances: dict[str, Instance]) -> set[str]:
        """Images GPU Shepherd may have pulled: the App Center's, the download helper, and the
        instances' own. Other images on the machine are none of its business."""
        return {t.image for t in tpl.TEMPLATES} | {HELPER_IMAGE} | {i.image for i in instances.values()}

    def _downloading(self, instances: dict[str, Instance]) -> set[str]:
        running = {n for n, h in self.backend.helpers(DOWNLOAD_KIND).items() if h.running}
        folders = storage.model_folders(instances, tpl.MODELS_IN_CONTAINER)
        return {str(Path(m) / s.path(f)) for s in model_library.known() + self._extra()
                if self.downloads.name(s) in running
                for f in s.files for m in folders}

    def remove_unused_images(self) -> str:
        rows = [r for r in self.storage()["images"] if not r["used_by"]]
        freed, failed = 0, []
        for r in rows:
            try:
                self.backend.remove_image(r["image"])
                freed += r["size"]
            except BackendError as err:
                failed.append(str(err))
        if not rows:
            return "No unused app images to remove."
        msg = f"Removed {len(rows) - len(failed)} unused image(s), freeing {gb(freed)}."
        if failed:
            msg += " Kept: " + "; ".join(failed)
        return msg + " They download again if an app needs them."

    def trash_files(self, paths: list[str]) -> str:
        """Move model files the Storage page listed (unused, unfinished, duplicate) to the trash."""
        found = {f["path"]: f for f in self.storage()["files"]}
        unknown = [p for p in paths if p not in found]
        if unknown or not paths:
            raise Problem(f"Not a file the Storage page lists: {unknown[0]}" if unknown else "No files picked.",
                          status=404 if unknown else 400)
        by_folder: dict[str, list[str]] = {}
        for p in paths:
            by_folder.setdefault(found[p]["folder"], []).append(p)
        size = sum(found[p]["size"] for p in paths)
        for folder, files in by_folder.items():
            title = Path(files[0]).name if len(files) == 1 else f"{len(files)} model files from {folder}"
            try:
                self.trash.put_files(title, folder, files)
            except (OSError, BackendError) as err:
                raise Problem(f"Could not move the files: {err}", status=500) from err
        return f"Moved {len(paths)} file(s) ({gb(size)}) to the trash. The space is freed when the trash is emptied."

    def trash_leftover(self, name: str) -> str:
        folder = next((f for f in self.storage()["leftover_folders"] if f["label"] == name), None)
        if not folder:
            raise Problem(f"No unused app data folder called '{name}'", status=404)
        entry = self.trash.put(f"App data folder {name}", [], [Path(folder["path"])])
        if not entry.items or not entry.items[0].stored:
            raise Problem(f"Could not move {folder['path']} to the trash", status=500)
        return f"Moved the app data folder {name} to the trash."

    def remove_orphans(self) -> str:
        names = self._orphans(self.backend.states(), self.store.instances()[0])
        for n in names:
            self.backend.remove(n)
        return f"Removed {len(names)} container(s) left without an instance." if names else "Nothing to remove."

    # ------------------------------------------------------------------ ComfyUI's pictures (pictures.py)
    def pictures(self) -> list[dict]:
        """Each app with ComfyUI picture folders, and how many pictures each holds and their size."""
        instances, _ = self.store.instances()
        out = []
        for iid, inst in sorted(instances.items(), key=lambda kv: kv[1].name.lower()):
            found = pics.folders(inst)
            if not found:
                continue
            rows = []
            for kind, label in pics.FOLDERS.items():
                if kind not in found:
                    continue
                visible = Path(found[kind]).is_dir()
                items = pics.scan(found[kind]) if visible else []
                rows.append({"kind": kind, "label": label, "path": found[kind], "visible": visible,
                             "count": len(items), "size": sum(p.size for p in items)})
            out.append({"id": iid, "name": inst.name, "folders": rows})
        return out

    def _picture_folder(self, iid: str, kind: str) -> tuple[Instance, str]:
        instances, _ = self.store.instances()
        inst = instances.get(iid)
        folder = pics.folders(inst).get(kind) if inst else None
        if not folder:
            raise Problem(f"{inst.name if inst else iid} has no ComfyUI {kind} folder" if inst else f"No app called '{iid}'",
                          status=404)
        return inst, folder

    def picture_page(self, iid: str, kind: str, page: int = 1, per_page: int = pics.PER_PAGE) -> dict:
        """One page of an app's pictures in one folder, newest first."""
        inst, folder = self._picture_folder(iid, kind)
        items = pics.scan(folder) if Path(folder).is_dir() else []
        pages = max(1, -(-len(items) // per_page))
        page = min(max(1, page), pages)
        shown = items[(page - 1) * per_page: page * per_page]
        return {"id": iid, "name": inst.name, "kind": kind, "label": pics.FOLDERS[kind], "path": folder,
                "visible": Path(folder).is_dir(), "count": len(items), "size": sum(p.size for p in items),
                "page": page, "pages": pages,
                "pictures": [asdict(p) | {"video": p.video, "age_days": p.age_days} for p in shown]}

    def picture_file(self, iid: str, kind: str, name: str) -> Path:
        """A picture's file, to show or download."""
        _, folder = self._picture_folder(iid, kind)
        p = pics.path(folder, name)
        if not p:
            raise Problem(f"No picture called '{name}'", status=404)
        return p

    @checked
    def trash_pictures(self, iid: str, kind: str, names: list[str] | None = None, older_than: int | None = None) -> str:
        """Move pictures to the trash: the ones named, or all older than a number of days (0 = all)."""
        inst, folder = self._picture_folder(iid, kind)
        if names:
            paths = [pics.path(folder, n) for n in names]
            missing = [n for n, p in zip(names, paths) if not p]
            if missing:
                raise Problem(f"No picture called '{missing[0]}'", status=404)
        elif older_than is not None and older_than >= 0:
            cutoff = time.time() - older_than * pics.DAY
            paths = [Path(folder) / p.name for p in pics.scan(folder) if p.modified < cutoff] if Path(folder).is_dir() else []
        else:
            raise Problem("Pick pictures, or a number of days.")
        if not paths:
            return "No pictures to move."
        size = sum(p.stat().st_size for p in paths)
        label = pics.FOLDERS[kind].lower()
        title = (f"{paths[0].name} from {inst.name}" if len(paths) == 1
                 else f"{len(paths)} {label} pictures from {inst.name}")
        try:
            self.trash.put_files(title, folder, [str(p) for p in paths])
        except (OSError, BackendError) as err:
            raise Problem(f"Could not move the pictures: {err}", status=500) from err
        return (f"Moved {len(paths)} picture(s) ({gb(size)}) to the trash. "
                "The space is freed when the trash is emptied.")

    # ------------------------------------------------------------------ App Center
    def machine(self) -> tpl.Machine:
        instances, _ = self.store.instances()
        servers = {}
        for inst in instances.values():
            if inst.kind != "llama-swap":
                continue
            cat = self.store.catalog(inst.id)
            chat = [m for m in cat.models if m.role == "chat"]
            alias = next((a for a in ("chat", "coder") for m in chat if a in m.aliases or a == m.id), "")
            model = next((m for m in chat if alias in m.aliases or alias == m.id), chat[0] if chat else None)
            embed = next((m for m in cat.models if m.role == "embed"), None)
            servers[inst.id] = {"api_key": cat.api_key, "name": inst.name,
                                "default_model": alias or (model.id if model else ""),
                                "ctx": model.ctx_size if model else 0,
                                "embed": ("embed" if "embed" in embed.aliases else embed.id) if embed else "",
                                "embed_query_prefix": tpl.query_prefix(embed.file) if embed else "",
                                # the name each chat model answers to (its first alias), and its context
                                "models": {(x.aliases or [x.id])[0]: x.ctx_size for x in chat}}
            ctx = {x.id: x.ctx_size for x in chat}
            for auto in cat.auto_aliases:           # "coder" and the like: the smallest context it can land on
                sizes = [ctx[x] for x in [auto.default_model, *(r.model for r in auto.rules)] if x in ctx]
                if sizes:
                    servers[inst.id]["models"].setdefault(auto.alias, min(sizes))
        for inst in instances.values():           # vLLM and Ollama servers: apps ask them for the model chat
            info = tpl.vllm_server(inst) or tpl.ollama_server(inst)
            if info:
                servers[inst.id] = info
        # the GPUs only: a whole snapshot would ask Docker too, and pages call this several times
        gpus, ram = gpu_mod.query()[0], host_mod.ram_gb()
        nvidia = [g.mem_total / 1024 for g in gpus if g.vendor == "nvidia"]
        m = tpl.Machine(gpu_mem_gb=nvidia, instances=instances, servers=servers, model_sizes={}, ram_gb=ram,
                        amd_gpu_mem_gb=[g.mem_total / 1024 for g in gpus if g.vendor == "amd"],
                        gpu_indices=sorted(g.index for g in gpus),
                        suggestions=self.hf_picks(nvidia, ram))
        for cid in tpl.comfyui_instances(m):        # the checkpoints Open WebUI can make pictures with
            v = next((v for v in instances[cid].volumes if v.container.rstrip("/").endswith("ComfyUI/models")), None)
            if v:
                m.checkpoints[cid] = comfyui.checkpoints(v.host)
            u = next((v for v in instances[cid].volumes if v.container.rstrip("/").endswith("ComfyUI/user")), None)
            own = comfyui.custom(u.host) if u else {}
            if own:
                m.comfy_workflows[cid] = own
        return m

    def default_models_dir(self, instances: dict[str, Instance]) -> str:
        """Where this machine keeps models: the folder another model server already uses, a common
        place that exists, or a folder inside the data folder."""
        for inst in instances.values():
            for v in inst.volumes:
                if inst.kind == "llama-swap" and v.container == tpl.MODELS_IN_CONTAINER:
                    return v.host
                if v.container.endswith("ComfyUI/models") and v.host.endswith("/comfyui"):
                    return v.host.removesuffix("/comfyui")
        for d in ("/srv/models", "/opt/models", "/data/models"):
            if Path(d).is_dir():
                return d
        return str(self.engine.host_data_dir / "models")

    def model_files(self, models_dir: str) -> tuple[list[dict], list[str]]:
        probe = Instance(id="probe", name="probe", image="probe",
                         volumes=[VolumeMap(host=models_dir, container=tpl.MODELS_IN_CONTAINER)])
        return llamaswap.local_model_files(probe)

    def has_model_server(self) -> bool:
        """Whether any model server an app can connect to is installed (Llama Swap, vLLM, Ollama)."""
        return any(i.kind == "llama-swap" or tpl.vllm_server(i) or tpl.ollama_server(i)
                   for i in self.store.instances()[0].values())

    def appdata_root(self) -> str:
        return str(self.engine.host_data_dir / "appdata")

    @checked
    def app_defaults(self, key: str) -> tuple[tpl.Template, dict, tpl.Machine]:
        """An app and the answers its install form starts with."""
        t = tpl.get(key)
        m = self.machine()
        return t, tpl.defaults(t, m, self.default_models_dir(m.instances), self.appdata_root()), m

    @checked
    def app_instance(self, key: str, answers: dict | None = None) -> Instance:
        """What a manual install starts from: the instance the answers (or the defaults) build,
        with a model server picked rather than made."""
        t, f, m = self.app_defaults(key)
        f |= answers or {}
        if f["server"] == tpl.NEW_SERVER:
            f["server"] = ""
        return tpl.build(t, f, m)[0]

    @checked
    def install(self, key: str, answers: dict, fill_defaults: bool = False) -> Installed:
        """Install an App Center app from its install form's answers. With fill_defaults, the
        answers only need what differs from the form's defaults (for the API and the command)."""
        t = tpl.get(key)
        m = self.machine()
        if fill_defaults:
            if answers.get("id") and "appdata_dir" not in answers:    # its own folder, not the default id's
                answers = answers | {"appdata_dir": str(Path(self.appdata_root()) / str(answers["id"]))}
            answers = tpl.defaults(t, m, self.default_models_dir(m.instances), self.appdata_root()) | answers
            answers["autostart"] = answers.get("autostart") in (True, "true", "on", "1", "yes")
        slot_fields = [f"{x.key}_file" for x in tpl.slots(t)]
        if slot_fields and answers.get("models_dir"):
            m.model_sizes = {x["container_path"]: x["size_gb"] for x in self.model_files(str(answers["models_dir"]))[0]}
        bundle = tpl.bundled_server(answers, m, self.appdata_root(), t.bundled_slot) if t.connects else None
        answers = answers | {"server": bundle[0].id} if bundle else answers
        inst, models = tpl.build(t, answers, m)
        seeds = tpl.seed_files(t, answers, m)
        if bundle:
            self.store.save_instance(bundle[0])
            self.store.save_catalog(bundle[1])
        self.store.save_instance(inst)
        helpers = self.add_companions(t, inst)
        self.make_app_folders(inst, t, seeds)
        if inst.kind == "llama-swap":
            cat = self.store.catalog(inst.id)
            if models:
                cat.models += models
                self.store.save_catalog(Catalog.model_validate(cat.model_dump()))
        server = inst if inst.kind == "llama-swap" else bundle[0] if bundle else None
        fetching = self.fetch_suggested(server, models if server is inst else bundle[1].models) if server else []
        return Installed(inst, models, bundle[0] if bundle else None, helpers, fetching)

    def fetch_suggested(self, server: Instance, models: list[CatalogModel]) -> list[str]:
        """Start downloading the suggested models among `models` that aren't in the models folder yet."""
        out, folder = [], self.models_dir(server)
        for m in models:
            s = model_library.for_file(m.file, tpl.MODELS_IN_CONTAINER, self._extra())
            if s and folder and self.downloads.status(s, folder).state != "ready":
                try:
                    self.downloads.start(s, folder)
                    self.hf.keep(s)
                    out.append(s.name)
                except (ValueError, BackendError) as err:
                    log.warning("not downloading %s: %s", s.key, err)
        return out

    def add_companions(self, t: tpl.Template, inst: Instance) -> list[Instance]:
        """Save the helper instances an app requires (its database) that don't exist yet."""
        made = []
        for c in tpl.companions(t, inst):
            if self.store.instance_path(c.id).exists():
                continue
            self.store.save_instance(c)
            ct = tpl.get(c.app)
            self.make_app_folders(c, ct, tpl.seed_files(ct, {}, self.machine()))
            made.append(c)
        return made

    def make_app_folders(self, inst: Instance, t: tpl.Template, seeds: dict[str, str]) -> None:
        """Make a new app's own folders (so Docker doesn't make them as root) and its first settings
        files. Only folders inside the data folder, which GPU Shepherd can see."""
        appdata = {sub: v.host for (sub, inside) in t.appdata for v in inst.volumes if v.container == inside}
        files = {name: v.host for (name, inside) in t.files for v in inst.volumes if v.container == inside}
        for v in inst.volumes:
            host = Path(v.host)
            if v.read_only or not host.is_relative_to(self.store.root):
                continue
            if v.host in files.values():          # a settings file: its folder, then the file below
                host = host.parent
            try:
                host.mkdir(parents=True, exist_ok=True)
                if t.data_owner and os.geteuid() == 0:
                    os.chown(host, *t.data_owner)
            except OSError as err:
                log.warning("could not prepare %s for %s: %s", host, inst.id, err)
        for rel, text in seeds.items():
            sub, _, name = rel.partition("/")
            if rel in files:
                path = Path(files[rel])
            elif sub in appdata:
                path = Path(appdata[sub]) / name
            else:
                continue
            if path.exists() or not path.parent.is_dir() or not path.is_relative_to(self.store.root):
                continue
            try:
                path.write_text(text, encoding="utf-8")
                path.chmod(0o600)                 # it may hold the model server's API key
                if t.data_owner and os.geteuid() == 0:
                    os.chown(path, *t.data_owner)
            except OSError as err:
                log.warning("could not write %s for %s: %s", path, inst.id, err)

    # ------------------------------------------------------------------ app updates
    def _settings_file(self, inst: Instance) -> Path | None:
        """An app's own settings file on this machine (AnythingLLM's server.env, OpenCode's
        opencode.json, Hermes Agent's config.yaml), when GPU Shepherd can see it."""
        if inst.app == "anythingllm":
            inside = dict(tpl.get("anythingllm").files).get(app_updates.ANYTHINGLLM_FILE)
            v = next((v for v in inst.volumes if v.container == inside), None)
            path = Path(v.host) if v else None
        elif inst.app in app_updates.SETTINGS_FILES:
            folder, name = app_updates.SETTINGS_FILES[inst.app]
            v = next((v for v in inst.volumes if v.container.rstrip("/") == folder), None)
            path = Path(v.host) / name if v else None
        else:
            return None
        # only inside the data folder, or a folder of it moved to another disk from the Storage page
        roots = [self.store.root, *(Path(r.dest) for r in self.move_log.all() if r.status == "done")]
        return path if path and any(path.is_relative_to(r) for r in roots) and path.is_file() else None

    def app_updates(self) -> list[app_updates.Update]:
        """What installed apps are missing of what their app sets up today, model servers first
        (an embeddings model there is what the chat apps' updates then point at)."""
        m = self.machine()
        out = []
        for inst in sorted(m.instances.values(), key=lambda i: (i.kind != "llama-swap", i.name.lower())):
            cat = self.store.catalog(inst.id) if inst.kind == "llama-swap" else None
            path = self._settings_file(inst)
            try:
                text = path.read_text(encoding="utf-8") if path else None
            except OSError:
                text = None
            out += app_updates.for_instance(inst, m, cat, text)
        return out

    def _app_update(self, iid: str, key: str) -> app_updates.Update:
        self.instance(iid)
        u = next((u for u in self.app_updates() if u.iid == iid and u.key == key), None)
        if not u:
            raise Problem(f"no update '{key}' for {iid} (already applied or skipped?)", "info", 404)
        return u

    @checked
    def apply_app_update(self, iid: str, key: str) -> str:
        """Apply one app update. Nothing restarts: a running instance shows it needs a restart."""
        u = self._app_update(iid, key)
        inst = self.store.instance(iid)
        if u.kind == "embed-model":
            return self.add_suggestion(iid, app_updates.EMBED_MODEL)
        if u.kind == "model":
            msg = self.save_model(iid, u.model, check=False)
        elif u.kind == "file":
            path = self._settings_file(inst)
            if not path:
                raise Problem(f"can't find {inst.name}'s settings file any more", status=409)
            path.write_text(u.file_text, encoding="utf-8")
            msg = f"Updated {inst.name}'s {path.name}."
        else:
            inst.env = inst.env | u.env
            self.store.save_instance(inst)
            msg = f"Updated {inst.name}'s settings."
            if u.kind == "images":
                return msg + " " + self._send_images(inst) + (" " + " ".join(u.manual) if u.manual else "")
        st = self.backend.states().get(iid)
        if st and st.running and not msg.endswith("to use it."):
            msg += " Restart it to use them."
        return msg + (" " + " ".join(u.manual) if u.manual else "")

    def apply_all_app_updates(self) -> str:
        """Apply every app update. An embeddings model added to a model server brings the chat
        apps' updates that use it, so this looks again until nothing new turns up."""
        done: set[tuple[str, str]] = set()
        names, restart = self.names(), set()
        for _ in range(5):
            todo = [u for u in self.app_updates() if (u.iid, u.key) not in done]
            if not todo:
                break
            for u in todo:
                done.add((u.iid, u.key))
                msg = self.apply_app_update(u.iid, u.key)
                if "Restart" in msg:
                    restart.add(names.get(u.iid, u.iid))
        if not done:
            return "Every installed app is up to date with what its app sets up."
        apps = sorted({names.get(i, i) for i, _ in done})
        msg = f"Applied {len(done)} update{'s' if len(done) != 1 else ''} to {', '.join(apps)}."
        return msg + (f" Restart {', '.join(sorted(restart))} to use them." if restart else "")

    @checked
    def skip_app_update(self, iid: str, key: str) -> str:
        """Don't offer this update again for this instance."""
        u = self._app_update(iid, key)
        inst = self.store.instance(iid)
        inst.skipped_updates = sorted(set(inst.skipped_updates) | {u.key})
        self._save_setting(inst)
        return f"Skipped \"{u.title}\" for {inst.name}."

    def _save_setting(self, inst: Instance) -> None:
        """Save a setting that only matters to GPU Shepherd, keeping the name in the file as it was
        (config._named), so the card doesn't ask for a restart."""
        if inst._file_name is not None:
            inst.name = inst._file_name
        self.store.save_instance(inst)

    # ------------------------------------------------------------------ new app releases (image_updates.py)
    def check_images(self) -> str:
        """Ask the registries which image each instance's tag points at now."""
        refs = sorted({i.image for i in self.store.instances()[0].values()})
        try:
            here = self.backend.image_info(refs)
        except BackendError as err:
            raise Problem(f"Could not look at the images on this machine: {err}", status=503) from err
        found = {}
        for ref in refs:
            image_id, local = here.get(ref, ("", []))
            local = image_updates.digests(local)
            if not (image_id and local):      # not downloaded yet (its first start gets the newest), or built here
                continue
            rec = {"id": image_id, "local": local, "remote": "", "error": ""}
            try:
                rec["remote"] = self.backend.registry_digest(ref)
            except BackendError as err:
                rec["error"] = str(err)
            found[ref] = rec
        self.image_log.checked(found)
        names = self.names()
        new = [names[i] for i, st in self.image_status().items() if st.available]
        failed = sum(1 for r in found.values() if r["error"])
        msg = (f"New version available for {', '.join(sorted(new))}." if new
               else "Every app is on the newest version of its image.")
        return msg + (f" {failed} image{'s' if failed != 1 else ''} could not be checked." if failed else "")

    def image_status(self, states: dict | None = None) -> dict[str, image_updates.Status]:
        """Instance -> how up to date its image is, from the last check."""
        data = self.image_log.read()
        states = self.backend.states() if states is None else states
        out = {}
        for iid, inst in self.store.instances()[0].items():
            st = states.get(iid)
            out[iid] = image_updates.status(inst, st.image_id if st else "", bool(st and st.running),
                                            data["images"].get(inst.image),
                                            float((data["updated"].get(iid) or {}).get("at") or 0))
        return out

    def image_checked(self) -> float:
        return self.image_log.read()["checked"]

    @checked
    def set_auto_update(self, iid: str, on: bool) -> str:
        """Update an app's image by itself, or only when asked. What starts with it follows."""
        inst = self.store.instance(iid)
        instances = self.store.instances()[0]
        for x in [inst, *(instances[r] for r in inst.requires if r in instances)]:
            x.auto_update = on
            self._save_setting(x)
        return (f"{inst.name} now installs new versions by itself, after waiting for running work." if on
                else f"{inst.name} now waits for you to press Update when a new version is out.")

    def update_image(self, iid: str) -> tuple[str, Job]:
        """Download an app's new version and restart it on it (only it: a restart that would move
        other instances is left to the user)."""
        return self.update_images([iid])

    def image_updatable(self) -> list[str]:
        """Instances with a new version to download, or downloaded and waiting for a restart."""
        return [iid for iid, st in sorted(self.image_status().items()) if st.state in ("available", "restart")]

    def update_images(self, iids: list[str] | None = None) -> tuple[str, Job]:
        """Update several apps in one change (all that have a new version when `iids` is None).
        The downloads run side by side, since they don't touch the GPUs; the restarts then go one
        at a time, each waiting for its own running work, so no two of them swap GPUs at once."""
        status = self.image_status()
        if iids is None:
            iids = self.image_updatable()
            if not iids:
                raise Problem("Every app already runs the newest version GPU Shepherd knows of. "
                              "Check for updates first if a release just came out.", "info", 409)
        todo = {}
        for iid in dict.fromkeys(iids):
            inst = self.instance(iid)
            st = status.get(iid)
            if not st or st.state not in ("available", "restart"):
                raise Problem(f"{inst.name} already runs the newest version GPU Shepherd knows of. "
                              "Check for updates first if a release just came out.", "info", 409)
            todo[iid] = st.state == "available"
        names = self.names()
        title = (f"Updating {names[iids[0]]}" if len(todo) == 1
                 else f"Updating {len(todo)} apps")
        try:
            job = self.jobs.submit(title, lambda job: self._update_images(todo, job))
        except Busy as err:
            raise Problem(str(err), "warn", 409) from err
        return f"{title}…", job

    def _update_images(self, todo: dict[str, bool], job: Job) -> None:
        """todo: instance -> whether its image needs downloading first."""
        instances = self.store.instances()[0]
        states = self.backend.states()
        old = {}
        for iid in todo:
            st = states.get(iid)
            image = instances[iid].image
            old[iid] = (st.image_id if st else "") or self.backend.image_info([image]).get(image, ("", []))[0]
        failed: dict[str, str] = {}
        images = sorted({instances[iid].image for iid, pull in todo.items() if pull})

        def pull(image: str) -> None:
            job(f"Downloading the new version of {image}")
            try:
                self.backend.pull(image, job)
                new, local = self.backend.image_info([image]).get(image, ("", []))
                self.image_log.downloaded(image, new, image_updates.digests(local))
                job(f"Downloaded {image}")
            except BackendError as err:
                job(f"Could not download {image}: {err}")
                for iid, p in todo.items():
                    if p and instances[iid].image == image:
                        failed[iid] = f"could not download {image}"

        if len(images) > 1:
            with ThreadPoolExecutor(max_workers=min(3, len(images)), thread_name_prefix="pull") as pool:
                list(pool.map(pull, images))
        elif images:
            pull(images[0])
        names = self.names()
        for iid in todo:
            if iid in failed:
                continue
            inst = instances[iid]
            if len(todo) > 1:
                job(f"— {inst.name}")
            state = self.backend.states().get(iid)
            if not (state and state.running):
                job(f"{inst.name} is stopped: it runs the new version from its next start.")
                self.image_log.updated(iid, old[iid])
                continue
            p = self.engine.plan("restart", iid)
            if p.error or p.side_effects:
                job(f"Not restarted: {p.error or 'that would also stop or move other instances'}. "
                    f"Restart {inst.name} when it suits you to use the new version.")
                continue
            try:
                self.engine.execute(p, job, job)
            except Cancelled:
                raise
            except Exception as err:  # noqa: BLE001 - the other apps still get their update
                if len(todo) == 1:
                    raise
                job(f"Could not restart {inst.name}: {err}")
                failed[iid] = f"could not restart: {err}"
                continue
            self.image_log.updated(iid, old[iid])
            new = self.backend.states().get(iid)
            new_id = new.image_id if new else ""
            if old[iid] and new_id and old[iid] != new_id:   # the old version, unless something else still uses it
                try:
                    self.backend.remove_image(old[iid])
                    job("Removed the old version")
                except BackendError:
                    pass
        if failed:
            raise RuntimeError("; ".join(f"{names.get(i, i)} {why}" for i, why in failed.items()))

    def auto_update(self) -> None:
        """Check when it is time, then update every app that updates by itself in one change
        (downloads side by side, restarts one at a time)."""
        hours = self.store.settings().image_check_hours
        if hours and time.time() - self.image_checked() >= hours * 3600:
            log.info("checking for new app versions: %s", self.check_images())
        if self.jobs.busy:
            return
        instances = self.store.instances()[0]
        data = self.image_log.read()["images"]
        picked = []
        for iid, st in self.image_status().items():
            inst = instances.get(iid)
            if not (inst and inst.auto_update and st.state in ("available", "restart")):
                continue
            rec = data.get(inst.image) or {}
            tried = (iid, rec.get("remote", "") if st.available else rec.get("id", ""))
            if tried in self._auto_tried:     # tried this version already: the card says what is left
                continue
            if not st.available:
                p = self.engine.plan("restart", iid)
                if p.error or p.side_effects:
                    continue
            self._auto_tried.add(tried)
            picked.append(iid)
        if picked:
            try:
                self.update_images(picked)
            except Problem as err:
                log.info("automatic update of %s skipped: %s", ", ".join(picked), err.msg)

    def watch_images(self, interval: float = 300.0, first: float = 10.0) -> None:
        def loop():
            threading.Event().wait(first)
            while True:
                try:
                    self.auto_update()
                except Exception as err:  # noqa: BLE001 - watching must never stop
                    log.warning("app update check failed: %s", getattr(err, "msg", err))
                threading.Event().wait(interval)
        threading.Thread(target=loop, daemon=True, name="images").start()

    @checked
    def set_image_check_hours(self, hours: int) -> str:
        s = self.store.settings()
        s.image_check_hours = hours
        self.store.save_settings(Settings.model_validate(s.model_dump()))
        return (f"Looking for new app versions every {hours} hour{'s' if hours != 1 else ''}." if hours
                else "New app versions are only looked for when you press Check now.")

    # ------------------------------------------------------------------ app logins
    def _login_method(self, iid: str) -> tuple[Instance, logins.Method]:
        inst = self.instance(iid)
        m = logins.method(inst)
        if m is None:
            raise Problem(f"GPU Shepherd doesn't know how {inst.name} keeps its logins.", status=404)
        return inst, m

    def _running(self, iid: str) -> bool:
        st = self.backend.states().get(iid)
        return bool(st and st.running)

    def _login_script(self, inst: Instance, m: logins.Method, user: str = "", password: str = "") -> str:
        ex = logins.script(m, user, password)
        try:
            code, out = self.backend.exec(self.engine.container_name(inst.id), ex.cmd, ex.env, ex.workdir)
        except BackendError as err:
            raise Problem(f"couldn't reach {inst.name}: {err}", status=409) from err
        if code:
            raise Problem(f"{inst.name} couldn't {'set the password' if user else 'list its accounts'}: "
                          f"{logins.last_line(out)}", status=409)
        return out

    @checked
    def logins(self, iid: str) -> dict:
        """An app's logins: its accounts, with their passwords where GPU Shepherd can read them."""
        inst, m = self._login_method(iid)
        path = self._settings_file(inst) if m.app == "anythingllm" else None
        settings = path.read_text(encoding="utf-8") if path else None
        api_key = self.store.catalog(iid).api_key if m.app == "llm-server" else ""
        accounts, running, multi = logins.readable(m, inst, settings, api_key), self._running(iid), False
        if m.in_container and running:
            listed, multi = logins.parse_accounts(self._login_script(inst, m))
            if m.app != "anythingllm" or multi:
                accounts = listed
        status = ""
        if m.in_container and not running and m.app != "anythingllm":
            status = f"Start {inst.name} to see the accounts in {m.where}."
        elif not accounts:
            status = (f"{inst.name} has no password yet." if m.app in ("anythingllm", *logins.ENV_LOGINS)
                      else f"No accounts yet: the first one is made in {inst.name} itself.")
        return {"instance": iid, "name": inst.name, "where": m.where, "note": m.note, "running": running,
                "multi_user": multi, "status": status, "accounts": [asdict(a) for a in accounts],
                "can_reset": m.app != "llm-server" and (not m.in_container or running or m.app == "anythingllm")}

    @checked
    def reset_login(self, iid: str, user: str = "", password: str = "") -> tuple[str, str]:
        """Give an app account a new password (a made-up one when none is given). Returns what to
        tell the user and the password."""
        inst, m = self._login_method(iid)
        if m.app == "llm-server":
            raise Problem(f"{inst.name}'s password is its API key: give it a new one with Generate a new key "
                          "on its Models page, under Server settings.", status=409)
        password = password.strip() or secrets.token_urlsafe(12)
        logins.check_password(password)
        user = user.strip()
        running = self._running(iid)
        if m.app in logins.ENV_LOGINS:
            user_var, password_var = tpl.get(m.app).login
            inst.env = inst.env | ({user_var: user or inst.env.get(user_var) or "admin"} if user_var else {}) \
                | {password_var: password}
            self.store.save_instance(inst)
            return self._restart_for_login(inst, running), password
        multi = False
        if m.app == "anythingllm" and running:
            multi = logins.parse_accounts(self._login_script(inst, m))[1]
        if m.app == "anythingllm" and not running and user and user != logins.SINGLE_USER:
            raise Problem(f"Start {inst.name} first: accounts with a user name are in its database, which "
                          "can only be changed while it runs.", status=409)
        if m.app == "anythingllm" and not multi:
            path = self._settings_file(inst)
            if not path:
                raise Problem(f"can't find {inst.name}'s {app_updates.ANYTHINGLLM_FILE}", status=409)
            text = logins.set_env_value(path.read_text(encoding="utf-8"), "AUTH_TOKEN", password)
            if not logins.env_value(text, "JWT_SECRET"):            # it signs logins with this
                text = logins.set_env_value(text, "JWT_SECRET", secrets.token_hex(32))
            path.write_text(text, encoding="utf-8")
            return self._restart_for_login(inst, running), password
        if not user:
            raise Problem("Which account? Give its user name or email.")
        if not running:
            raise Problem(f"Start {inst.name} first: its accounts are in {m.where}.", status=409)
        if not logins.parse_updated(self._login_script(inst, m, user, password)):
            raise Problem(f"{inst.name} has no account '{user}'.", status=404)
        return f"Set a new password for {user} on {inst.name}.", password

    def _restart_for_login(self, inst: Instance, running: bool) -> str:
        if not running:
            return f"Saved {inst.name}'s new password: it is used from its next start."
        try:
            self.change("restart", inst.id, confirm=True)
        except Problem:
            return f"Saved {inst.name}'s new password. Restart it to use it."
        return f"Saved {inst.name}'s new password and restarting it."

    # ------------------------------------------------------------------ model catalogue
    @checked
    def server(self, iid: str) -> tuple[Instance, Catalog]:
        inst = self.store.instance(iid)
        if inst.kind != "llama-swap":
            raise ConfigError(f"{inst.name} is not a model server")
        return inst, self.store.catalog(iid)

    def loaded(self, iid: str, cat: Catalog, states: dict | None = None) -> tuple[dict[str, str], str]:
        """The models a running model server has loaded (id -> state), or why that's unknown.
        `states` is backend.states() when the caller has just read it (one Docker call per page)."""
        st = (self.backend.states() if states is None else states).get(iid)
        if not (st and st.running):
            return {}, ""
        try:
            return self.llama_client(iid).running({m.id for m in cat.models}), ""
        except Exception:  # noqa: BLE001
            return {}, "The model server is not answering yet (it may still be starting)."

    # ------------------------------------------------------------------ tuning (tuning.py)
    def measure(self) -> None:
        """Note how much GPU memory and speed the running model servers' models use (called every
        minute or so). A model's memory is only counted while nothing else shares its GPUs."""
        states = self.backend.states()
        gpus = {g.index: g for g in gpu_mod.query()[0]}
        for iid, inst in self.store.instances()[0].items():
            st = states.get(iid)
            if inst.kind != "llama-swap" or not (st and st.running and st.gpus):
                continue
            try:
                cat = self.store.catalog(iid)
                client = self.llama_client(iid)
                loaded = {m for m, s in client.running({m.id for m in cat.models}).items() if s == "ready"}
                placed = self.engine.placement(inst, cat, st.gpus)
                on = {m.id: [st.gpus[p] for p in placed.get(m.id, range(len(st.gpus)))] for m in cat.models
                      if m.id in loaded}
                for mid, its in on.items():
                    if any(set(its) & set(o) for other, o in on.items() if other != mid):
                        continue
                    used = sum(int(gpus[g].mem_used * 2**20) for g in its if g in gpus)
                    if used:
                        self.measurements.record(iid, mid, len(its), vram=used)
                speeds, newest = tuning.metrics_speeds(client.metrics(), self._metrics_seen.get(iid, -1.0))
                self._metrics_seen[iid] = newest
                for mid, tps in speeds:
                    if mid in {m.id for m in cat.models}:
                        k = len(placed.get(mid, [])) or len(st.gpus)
                        self.measurements.record(iid, mid, k, tps=tps)
                if cat.auto_tune:
                    for s in self.tuning(iid):
                        if s["status"] == "new":
                            self.tuning_decide(iid, s["key"], "apply")
            except Exception as err:  # noqa: BLE001 - measuring must never get in the way
                log.debug("measuring %s failed: %s", iid, err)

    def start_measuring(self, interval: float = 60.0) -> threading.Event:
        """Measure the running model servers every interval seconds; set the returned event to stop."""
        stop = threading.Event()

        def loop():
            while not stop.wait(interval):
                try:
                    self.measure()
                except Exception as err:  # noqa: BLE001 - measuring must never stop (Docker restarting...)
                    log.warning("measuring the models failed: %s", getattr(err, "msg", err))
        threading.Thread(target=loop, daemon=True, name="measure").start()
        return stop

    def _suggestions(self, iid: str) -> tuple[Instance, Catalog, list[tuning.Suggestion]]:
        inst, cat = self.server(iid)
        gpus = sorted((g for g in gpu_mod.query()[0] if inst.gpu.takes(g.index)), key=lambda g: g.index)
        if inst.gpu.mode == "fixed":
            gpus = [g for g in gpus if g.index in inst.gpu.gpus]
        elif inst.gpu.max_gpus:
            gpus = gpus[:inst.gpu.max_gpus]
        mem = [int(g.mem_total * 2**20) for g in gpus]
        current = tuning.suggest(cat, self.measurements.get(iid), self.engine.model_needs(inst, cat), mem)
        return inst, cat, tuning.listing(current, self.decisions.for_server(iid))

    @checked
    def tuning(self, iid: str) -> list[dict]:
        """Suggested adjustments for a model server: new ones, applied ones (with what they replaced,
        to undo) and dismissed ones (to apply after all)."""
        return [s.as_dict() for s in self._suggestions(iid)[2]]

    @checked
    def tuning_decide(self, iid: str, key: str, action: str) -> str:
        """apply, dismiss or undo a suggestion."""
        if action not in ("apply", "dismiss", "undo"):
            raise Problem(f"unknown action '{action}': use apply, dismiss or undo")
        inst, cat, listed = self._suggestions(iid)
        s = next((x for x in listed if x.key == key), None)
        if s is None:
            raise Problem(f"no suggestion '{key}' (it may no longer apply)", status=404)
        if action == "dismiss":
            self.decisions.put(s, "dismissed")
            return f"Dismissed: {s.title}. It stays listed, so you can apply it later."
        if action == "undo" and s.status != "applied":
            raise Problem("only an applied suggestion can be undone")
        value = s.old if action == "undo" else s.value
        if action == "apply":
            s.old = cat.fit_gpus if s.field == "fit_gpus" else next(
                (m.gpus for m in cat.models if m.id == s.model), s.old)
        if s.field == "fit_gpus":
            cat.fit_gpus = value
        else:
            model = next((m for m in cat.models if m.id == s.model), None)
            if model is None:
                raise Problem(f"{s.model} is no longer on {inst.name}", status=404)
            model.gpus = int(value or 0)
        self.store.save_catalog(Catalog.model_validate(cat.model_dump()))
        self.decisions.put(s, "dismissed" if action == "undo" else "applied")
        st = self.backend.states().get(iid)
        later = " It takes effect when the server restarts." if st and st.running else ""
        return (f"Undone: {s.title}. It stays listed, so you can apply it again." if action == "undo"
                else f"Applied: {s.title}.") + later

    def placement(self, iid: str, cat: Catalog, states: dict | None = None) -> dict[str, list[int]]:
        """For a running model server: model id -> the GPUs (machine numbering) it runs on, for the
        models that use fewer than all of the server's GPUs."""
        st = (self.backend.states() if states is None else states).get(iid)
        if not (st and st.running and st.gpus):
            return {}
        try:
            inst = self.store.instance(iid)
            return {mid: [st.gpus[p] for p in pos]
                    for mid, pos in self.engine.placement(inst, cat, st.gpus).items()}
        except Exception:  # noqa: BLE001 - only shown
            return {}

    @checked
    def save_model(self, iid: str, model: CatalogModel, original: str = "", check: bool = True) -> str:
        """Add a model, or replace `original` (renaming it when the ID changed; auto tags follow).
        A tag another model has moves to this one; so does an auto tag without GPU rules.
        A model set up by hand is checked against this machine first (see check_model)."""
        inst, cat = self.server(iid)
        model = CatalogModel.model_validate(model.model_dump())
        before = next((m for m in cat.models if m.id == (original or model.id)), None)
        notes = self.check_model(inst, model, new_file=not before or before.file != model.file) if check else []
        if not original and any(m.id == model.id for m in cat.models):
            original = model.id
        elif original and not any(m.id == original for m in cat.models):
            raise Problem(f"no model '{original}'", status=404)
        models = [m.model_copy(deep=True) for m in cat.models if m.id != (original or model.id)]
        moved = []
        for auto in cat.auto_aliases:            # an auto tag given here points at this model from now on
            if auto.alias not in model.aliases:
                continue
            if auto.rules:
                raise Problem(f"'{auto.alias}' is an auto tag that picks a model by how many GPUs there are. "
                              "Change its models under Auto tags, near the bottom of the Models page.", "warn", 422)
            model.aliases = [a for a in model.aliases if a != auto.alias]
            if auto.default_model != (original or model.id):
                moved.append(f"Auto tag {auto.alias} now points at {model.id} (was {auto.default_model}).")
            auto.default_model = original or model.id   # a rename below follows it
        for m in models:                         # a tag moves here from the model that had it
            if taken := [a for a in m.aliases if a in model.aliases]:
                m.aliases = [a for a in m.aliases if a not in taken]
                moved.append(f"Moved {', '.join(taken)} from {m.id}.")
        if original and original != model.id:
            for auto in cat.auto_aliases:        # follow a rename
                if auto.default_model == original:
                    auto.default_model = model.id
                for r in auto.rules:
                    if r.model == original:
                        r.model = model.id
        pos = next((n for n, m in enumerate(cat.models) if m.id == original), len(models))
        models.insert(min(pos, len(models)), model)
        cat = Catalog.model_validate({**cat.model_dump(), "models": [m.model_dump() for m in models],
                                      "auto_aliases": [a.model_dump() for a in cat.auto_aliases]})
        self.store.save_catalog(cat)
        return " ".join([f"Saved {model.id}.", *moved, *notes])

    def model_resources(self, iid: str) -> dict[str, dict]:
        """For each model in the catalogue: its size on disk, the memory it needs to run whole
        (weights plus its context's cache) and how that fits this machine's GPUs and RAM."""
        inst, cat = self.server(iid)
        m = self.machine()
        gpus = sorted(int(g * 2**30) for g in m.gpu_mem_gb)
        ram = int(m.ram_gb * 2**30)
        out = {}
        for x in cat.models:
            disk, need = budget.model_size(inst, x), budget.model_memory(inst, x)
            if not disk:
                out[x.id] = {"disk_gb": 0, "need_gb": 0, "ok": True, "text": "File not found, size unknown"}
                continue
            gb = lambda b: round(b / 2**30, 1)  # noqa: E731
            if not gpus:
                text, ok = f"Needs about {gb(need)} GB of GPU memory", True
            else:
                n = next((n for n in range(1, len(gpus) + 1) if sum(gpus[:n]) >= need), 0)
                if n:
                    text, ok = f"Fits on {'one GPU' if n == 1 else f'{n} GPUs'}", True
                else:
                    over = need - sum(gpus)
                    ok = not ram or over <= ram * 0.8
                    text = (f"All GPUs + about {gb(over)} GB of RAM" if ok
                            else f"Too big: needs about {gb(over)} GB of RAM beside your GPUs")
            out[x.id] = {"disk_gb": gb(disk), "need_gb": gb(need), "ok": ok, "text": text}
        return out

    def check_model(self, inst: Instance, model: CatalogModel, new_file: bool = True) -> list[str]:
        """Warnings for a model added or changed by hand: its file isn't there, it is bigger than the
        GPUs, or it has a setting that breaks llama.cpp's own GPU split. A new file too big for the
        GPUs and RAM together is refused, as it can never load."""
        m = self.machine()
        gpu_mem = [int(g * 2**30) for g in m.gpu_mem_gb]
        size = budget.model_size(inst, model)
        cpu_moe = any(r.cpu_moe and (r.min_gpus > 1 or len(gpu_mem) > 1) for r in model.offload)
        refusal, notes = budget.model_check(model.id, size, gpu_mem, int(m.ram_gb * 2**30), cpu_moe)
        if refusal and new_file:
            raise Problem(refusal, "warn", 422)
        if not budget.file_size(inst, model.file) and _volume_visible(inst, model.file) \
                and str(budget.host_path(inst, model.file)) not in self._downloading({inst.id: inst}):
            notes.insert(0, f"{model.file} isn't in the models folder yet, so {model.id} can't load until it is.")
        return notes

    def delete_model(self, iid: str, mid: str, files: bool = False) -> str:
        """Take a model out of the catalogue. With `files`, also delete its .gguf files (and vision
        projector / MTP draft) from the models folder, except any another model still uses."""
        inst, cat = self.server(iid)
        model = next((m for m in cat.models if m.id == mid), None)
        if not model:
            raise Problem(f"no model '{mid}'", status=404)
        if files and mid in self.loaded(iid, cat)[0]:
            raise Problem(f"{mid} is loaded. Unload it first, then delete its files.", "warn", 409)
        try:
            new = Catalog.model_validate({**cat.model_dump(), "models": [m.model_dump() for m in cat.models if m.id != mid]})
        except ValidationError as err:
            raise Problem(f"Cannot delete {mid}: {friendly_errors(err)}", status=409) from err
        doomed, kept = (self._model_files_to_delete(inst, model, mid) if files else ([], []))
        self.store.save_catalog(new)
        if not files:
            return f"Deleted {mid}."
        try:
            for host, rels in doomed:
                self.downloads.delete_files(host, rels)
        except BackendError as err:
            raise Problem(f"Removed {mid} from the catalogue, but could not delete its files: {err}", status=500) from err
        n = sum(len(r) for _, r in doomed)
        text = f"Deleted {mid} and its {n} file{'s' if n != 1 else ''}." if n else f"Deleted {mid}."
        return text + (f" Kept {', '.join(kept)}: another model uses it." if kept else "")

    def _model_files_to_delete(self, inst: Instance, model: CatalogModel, mid: str) -> tuple[list[tuple[str, list[str]]], list[str]]:
        """([(models folder, [paths inside it])], files kept) for deleting `model`'s files: only
        files in a folder mounted into the server, and none another model (on any server) uses."""
        used: set[str] = set()
        for other, ocat in ((i, self.store.catalog(i.id)) for i in self.store.instances()[0].values() if i.kind == "llama-swap"):
            for m in ocat.models:
                if other.id == inst.id and m.id == mid:
                    continue
                used |= {str(p) for f in (m.file, m.mmproj, m.mtp_draft) if f and (p := budget.host_path(other, f))}
        by_host: dict[str, list[str]] = {}
        kept = []
        for f in dict.fromkeys(x for x in (model.file, model.mmproj, model.mtp_draft) if x):
            p = budget.host_path(inst, f)
            vol = next((v for v in inst.volumes if f.startswith(v.container.rstrip("/") + "/")), None)
            rel = f[len(vol.container.rstrip("/")) + 1:] if vol else ""
            if not p or not vol or ".." in Path(rel).parts or not rel.endswith(".gguf"):
                continue
            if str(p) in used:
                kept.append(Path(f).name)
            else:
                by_host.setdefault(vol.host, []).append(rel)
        return list(by_host.items()), kept

    # ------------------------------------------------------------------ suggested models
    @staticmethod
    def models_dir(inst: Instance) -> str:
        """The models folder on this machine that a model server sees at /models ("" if none)."""
        return next((v.host for v in inst.volumes if v.container == tpl.MODELS_IN_CONTAINER), "")

    def suggestions(self, iid: str) -> list[dict]:
        """The suggested models, what runs best on this machine first, with whether each is
        downloaded and already in this server's catalogue."""
        inst, cat = self.server(iid)
        m = self.machine()
        folder = self.models_dir(inst)
        files = {x.file for x in cat.models}
        out = []
        linked = self._linked()
        hf = self.hf_picks(m.gpu_mem_gb, m.ram_gb)
        helpers = self.downloads.helpers()        # one Docker listing for the whole list
        for s in model_library.suggestions() + linked + hf:
            f = model_library.fit(s, m.gpu_mem_gb, m.ram_gb)
            st = self.downloads.status(s, folder, helpers)
            out.append({"key": s.key, "name": s.name, "blurb": s.blurb, "uses": list(s.uses), "page": s.page,
                        "vision": s.vision, "moe": s.moe, "mtp": bool(s.mtp), "download_gb": s.download_gb,
                        "fits": f.ok, "fit": f.text, "rank": f.rank, "state": st.state, "status": st.text,
                        "pct": st.pct, "partial": st.partial, "linked": s in linked, "hf": s in hf, "license": s.license,
                        "in_catalog": f"{tpl.MODELS_IN_CONTAINER}/{s.path(s.model)}" in files,
                        "files": [{"path": f"{tpl.MODELS_IN_CONTAINER}/{s.path(x)}", "url": x.url, "gb": x.gb}
                                  for x in s.files]})
        return sorted(out, key=lambda x: x.pop("rank"))

    def _suggestion(self, key: str) -> model_library.Suggestion:
        s = model_library.get(key, self._extra())
        if not s:
            raise Problem(f"no suggested model '{key}'", status=404)
        return s

    def hf_picks(self, gpu_mem_gb: list[float], ram_gb: float) -> tuple[model_library.Suggestion, ...]:
        """Models from Hugging Face that run well on this machine (hf_models.py), and the ones kept
        because they were added or downloaded. With the setting off, only the kept ones."""
        models, kept = self.hf.state()
        if not self.store.settings().hf_suggestions:
            models = []
        return hf_models.picks(models, kept, gpu_mem_gb, ram_gb, model_library.known() + self._linked())

    def _extra(self) -> tuple[model_library.Suggestion, ...]:
        """Every suggestion besides the built-in ones: added from a link, and from Hugging Face."""
        return self._linked() + self.hf_picks([g.mem_total / 1024 for g in gpu_mod.query()[0]], host_mod.ram_gb())

    def hf_checked(self) -> float:
        return self.hf.checked

    def refresh_hf_models(self, wait: bool = False) -> str:
        """Ask Hugging Face for its trending models now (in the background unless `wait`)."""
        if not wait:
            threading.Thread(target=self.hf.refresh, daemon=True, name="hf-models-now").start()
            return "Asking Hugging Face; the suggested models update within a minute or two."
        n = self.hf.refresh()
        return (f"Found {n} models trending on Hugging Face." if n
                else "Could not reach Hugging Face; the last list (or the built-in picks) stays.")

    def watch_hf_models(self, interval: float = 600.0, first: float = 30.0) -> None:
        """Refresh the Hugging Face list about once a day, while the setting is on, and the built-in
        suggestions from the branch this install follows (suggested_list.py)."""
        def loop():
            threading.Event().wait(first)
            while True:
                try:
                    if self.model_lists.due():
                        self.refresh_model_list()
                except Exception as err:  # noqa: BLE001 - watching must never stop
                    log.warning("Suggested models list: %s", err)
                try:
                    if self.store.settings().hf_suggestions and self.hf.due():
                        self.hf.refresh()
                except Exception as err:  # noqa: BLE001 - watching must never stop
                    log.warning("Hugging Face model list: %s", err)
                threading.Event().wait(interval)
        threading.Thread(target=loop, daemon=True, name="hf-models").start()

    def refresh_model_list(self) -> bool:
        """Fetch the newest suggested models list from the repository and branch this install follows."""
        u = updates.status(self.store.root)
        return self.model_lists.refresh(u.github, u.branch or str(u.running.get("branch") or ""))

    @checked
    def set_hf_suggestions(self, on: bool) -> str:
        s = self.store.settings()
        s.hf_suggestions = on
        self.store.save_settings(Settings.model_validate(s.model_dump()))
        if on and self.hf.due():
            threading.Thread(target=self.hf.refresh, daemon=True, name="hf-models-now").start()
        return ("Suggesting models trending on Hugging Face that fit this machine." if on
                else "Only the built-in model suggestions are shown now (and Hugging Face models you added).")

    def _linked(self) -> tuple[model_library.Suggestion, ...]:
        """The models added from a link, set up like suggested ones."""
        out = []
        for x in self.store.linked_models():
            try:
                out.append(model_library.from_link(str(x["url"]), str(x.get("name", "")), float(x.get("gb") or 0),
                                                   str(x.get("mmproj_url", "")), float(x.get("mmproj_gb") or 0),
                                                   key=str(x.get("key", ""))))
            except (ValueError, TypeError):
                log.warning("linked-models.yaml: skipping %s", x.get("url"))
        return tuple(out)

    def add_from_link(self, iid: str, url: str, name: str = "", mmproj_url: str = "") -> str:
        """Add a model by the download link of its .gguf file (and optionally its vision projector's):
        it is listed with the suggested models, added to this server's catalogue and downloaded."""
        try:
            s = model_library.from_link(url, name, mmproj_url=mmproj_url)
        except ValueError as err:
            raise Problem(str(err)) from err
        rows = self.store.linked_models()
        same = next((x for x in rows if x.get("url") == s.model.url), None)
        if same:
            key = str(same.get("key"))       # the same link again
        else:
            taken = {x.key for x in model_library.known() + self._extra()}
            key = tpl.free_id(s.key, taken)
            sizes = (_remote_gb(s.model.url), _remote_gb(s.mmproj.url) if s.mmproj else 0)
            m = self.machine()
            refusal, _ = budget.model_check(s.name, int(sum(sizes) * 1e9), [int(g * 2**30) for g in m.gpu_mem_gb],
                                            int(m.ram_gb * 2**30))
            if refusal:
                raise Problem(refusal, "warn", 422)
            rows.append({"key": key, "name": s.name, "url": s.model.url, "gb": sizes[0],
                         "mmproj_url": s.mmproj.url if s.mmproj else "", "mmproj_gb": sizes[1]})
            self.store.save_linked_models(rows)
        return self.add_suggestion(iid, key)

    def forget_link(self, iid: str, key: str) -> str:
        """Take a model added from a link off the list (its files and catalogue entry stay)."""
        self.server(iid)
        rows = self.store.linked_models()
        left = [x for x in rows if x.get("key") != key]
        if len(left) == len(rows):
            raise Problem(f"no model added from a link as '{key}'", status=404)
        self.store.save_linked_models(left)
        return "Taken off the list. Its files and catalogue entry are kept."

    def download_suggestion(self, iid: str, key: str) -> str:
        inst, _ = self.server(iid)
        s = self._suggestion(key)
        folder = self.models_dir(inst)
        if not folder:
            raise Problem(f"{inst.name} has no models folder (a volume mounted at {tpl.MODELS_IN_CONTAINER}): "
                          "add one under Edit first.")
        if self.downloads.status(s, folder).state == "ready":
            return f"{s.name} is already downloaded."
        try:
            msg = self.downloads.start(s, folder)
            self.hf.keep(s)
            return msg
        except ValueError as err:
            raise Problem(str(err), "warn", 507) from err
        except BackendError as err:
            raise Problem(f"Could not start the download: {err}", status=500) from err

    def cancel_download(self, iid: str, key: str) -> str:
        self.server(iid)
        return self.downloads.cancel(self._suggestion(key))

    def discard_download(self, iid: str, key: str) -> str:
        inst, _ = self.server(iid)
        try:
            return self.downloads.discard(self._suggestion(key), self.models_dir(inst))
        except BackendError as err:
            raise Problem(f"Could not delete the partial files: {err}", status=500) from err

    def delete_download(self, iid: str, key: str) -> str:
        """Delete a downloaded suggested model's files, when no model in a catalogue uses them."""
        inst, _ = self.server(iid)
        s = self._suggestion(key)
        folder = self.models_dir(inst)
        if self.downloads.status(s, folder).state != "ready":
            raise Problem(f"{s.name} is not downloaded.", "info", 409)
        for other in (i for i in self.store.instances()[0].values() if i.kind == "llama-swap"):
            for m in self.store.catalog(other.id).models:
                if {m.file, m.mmproj, m.mtp_draft} & {f"{tpl.MODELS_IN_CONTAINER}/{s.path(x)}" for x in s.files}:
                    raise Problem(f"{m.id} on {other.name} uses it: delete it from the catalogue (with its file) instead.", "warn", 409)
        try:
            self.downloads.delete_files(folder, [s.path(x) for x in s.files])
        except BackendError as err:
            raise Problem(f"Could not delete the files: {err}", status=500) from err
        try:                    # the finished download helper would still say "Downloaded"
            self.downloads.cancel(s)
        except BackendError as err:
            log.warning("could not remove the download helper of %s: %s", s.key, err)
        return f"Deleted {s.name} from disk."

    @checked
    def add_suggestion(self, iid: str, key: str) -> str:
        """Add a suggested model to the catalogue with its makers' settings, and download it if it
        isn't there yet. An embeddings model also gets the name "embed" when that is free."""
        inst, cat = self.server(iid)
        s = self._suggestion(key)
        m = self.machine()
        model = model_library.catalog_model(s, m.gpu_mem_gb, tpl.MODELS_IN_CONTAINER)
        if any(x.file == model.file for x in cat.models):
            raise Problem(f"{s.name} is already on {inst.name}.", "info", 409)
        taken = {x.id for x in cat.models} | {a for x in cat.models for a in x.aliases} | \
            {a.alias for a in cat.auto_aliases}
        model.id = tpl.free_id(model.id, taken)
        if s.role == "embed" and "embed" not in taken:
            model.aliases = ["embed"]
        self.save_model(iid, model, check=False)
        self.hf.keep(s)
        fetching = self.fetch_suggested(inst, [model])
        st = self.backend.states().get(iid)
        note = " Restart the server to use it." if st and st.running else ""
        return f"Added {model.id}" + (f"; downloading it ({s.download_gb:.1f} GB)." if fetching else ".") + note

    def start_failures(self, iid: str, states: dict | None = None) -> dict[str, str]:
        """Model id -> why it last failed to start on this running server (from its log), for
        loads asked for from the Models page and from chat apps alike."""
        inst, cat = self.server(iid)
        st = (self.backend.states() if states is None else states).get(iid)
        if not (st and st.running):
            return {}
        text = self.backend.logs(self.engine.container_name(iid), tail=3000)
        return llamaswap.start_failures(text, {m.id for m in cat.models})

    def missing_files(self, iid: str) -> dict[str, list[str]]:
        """Model id -> its files (paths inside the container) that aren't on disk. llama-server quits
        straight away without them, which chat apps only show as "upstream command exited
        prematurely". Files still downloading, and folders GPU Shepherd can't see, aren't counted."""
        inst, cat = self.server(iid)
        downloading = self._downloading({iid: inst})
        missing: dict[str, list[str]] = {}
        for m in cat.models:
            for f in (m.file, m.mmproj, m.mtp_draft):
                p = budget.host_path(inst, f) if f else None
                if p is None or str(p) in downloading or not _volume_visible(inst, f):   # both are paths on this machine
                    continue
                if not p.is_file():
                    missing.setdefault(m.id, []).append(f)
        return missing

    def load_model(self, iid: str, mid: str) -> str:
        """Load a model in the background (large ones take minutes from disk)."""
        _, cat = self.server(iid)
        if mid not in {m.id for m in cat.models}:
            raise Problem(f"unknown model {mid}", status=404)
        if gone := self.missing_files(iid).get(mid):
            raise Problem(f"{mid} can't load: {', '.join(gone)} is not in the models folder. Download it, "
                          "or fix the path with Edit.", "warn", 409)
        client = self.llama_client(iid)
        with _LOADING:                        # two clicks at once start one load, not two
            busy = self.loading.setdefault(iid, set())
            if mid in busy:
                raise Problem(f"{mid} is already loading.", "info", 409)
            busy.add(mid)

        def worker():
            try:
                client.load(mid)
            except Exception as err:  # noqa: BLE001
                log.warning("loading %s failed: %s", mid, err)
            finally:
                busy.discard(mid)
        threading.Thread(target=worker, daemon=True).start()
        return f"Loading {mid} - large models take a few minutes from disk."

    def unload_model(self, iid: str, mid: str = "") -> str:
        """Unload one model, or every model with mid "" (or "_all")."""
        _, cat = self.server(iid)
        mid = "" if mid == "_all" else mid
        if mid and mid not in {m.id for m in cat.models}:
            raise Problem(f"unknown model {mid}", status=404)
        # llama-swap cuts off the requests a model is answering when it is unloaded
        act = self.engine.activity(self.store.instance(iid))
        if act.busy:
            raise Problem(f"Still answering {act.detail}. Unloading now would cut that off: try again when it "
                          "finishes, or use Stop on the dashboard, which waits for it.", "warn", 409)
        try:
            self.llama_client(iid).unload(mid or None)
        except Exception as err:  # noqa: BLE001
            raise Problem(str(err), status=502) from err
        return "Model unloaded."

    @checked
    def server_settings(self, iid: str, threads: int | None = None, llama_server: str | None = None,
                        health_timeout: int | None = None, new_key: bool = False,
                        fit_gpus: bool | None = None, auto_tune: bool | None = None) -> str:
        """The model server's own settings; None leaves a setting as it is."""
        _, cat = self.server(iid)
        if threads is not None:
            cat.threads = int(threads)
        if llama_server is not None:
            cat.llama_server = str(llama_server).strip()
        if health_timeout is not None:
            cat.health_timeout = int(health_timeout)
        if fit_gpus is not None:
            cat.fit_gpus = bool(fit_gpus)
        if auto_tune is not None:
            cat.auto_tune = bool(auto_tune)
        if new_key:
            cat.api_key = "sk-" + secrets.token_hex(20)
        self.store.save_catalog(Catalog.model_validate(cat.model_dump()))
        return "Settings saved."

    @checked
    def set_auto_aliases(self, iid: str, autos: list[AutoAlias]) -> str:
        """Replace all of a model server's auto tags."""
        _, cat = self.server(iid)
        cat = Catalog.model_validate({**cat.model_dump(), "auto_aliases": [a.model_dump() for a in autos]})
        self.store.save_catalog(cat)
        return "Auto tags saved."

    # ------------------------------------------------------------------ settings
    def check_containers(self, bind_address: str | None = None, network: str | None = None) -> tuple[str, str]:
        """The bind address and Docker network set_containers would save (None keeps the current one)."""
        s = self.store.settings()
        bind = s.bind_address if bind_address is None else str(bind_address).strip()
        net = s.network if network is None else str(network).strip()
        try:
            ipaddress.ip_address(bind)
        except ValueError as err:
            raise Problem("Bind address must be an IP address, e.g. 0.0.0.0") from err
        if not re.match(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,62}$", net):
            raise Problem("Invalid Docker network name.")
        return bind, net

    def set_containers(self, bind_address: str | None = None, network: str | None = None) -> str:
        bind, net = self.check_containers(bind_address, network)
        s = self.store.settings()
        s.bind_address, s.network = bind, net
        self.store.save_settings(s)
        return "Saved. Restart instances to apply."

    def change_password(self, current: str, new: str, again: str | None = None) -> str:
        s = self.store.settings()
        if not auth.verify_password(current, s.password_hash):
            raise Problem("The current password is wrong.", status=403)
        if len(new) < auth.MIN_LENGTH:
            raise Problem(f"Use at least {auth.MIN_LENGTH} characters.")
        if again is not None and new != again:
            raise Problem("The new passwords do not match.")
        s.password_hash = auth.hash_password(new)
        self.store.save_settings(s)
        auth.initial_password_file(self.store).unlink(missing_ok=True)
        return "Password changed."

    # ------------------------------------------------------------------ updates (done by update.sh on the host)
    def request_update(self, action: str) -> str:
        if action not in updates.ACTIONS:
            raise Problem("unknown action")
        u = updates.status(self.store.root)
        if not u.dashboard_updates:
            raise Problem(f"Updating from the dashboard is off. On the server run: {u.command}", "warn", 409)
        if u.busy:
            raise Problem("An update or check is already running.", "warn", 409)
        if action == "update" and self.jobs.busy:
            raise Problem("Wait for the current change to finish, then update.", "warn", 409)
        if action == "update" and u.local_changes:
            raise Problem(f"Files in the clone were changed by hand. Run {u.command} --stash on the server.", status=409)
        updates.request(self.store.root, action)
        log.info("update: %s requested", action)
        return "Checking for updates…" if action == "check" else "Updating…"

    def switch_branch(self, name: str) -> str:
        """Follow another branch of the repository (to try changes before they are released)."""
        name = name.strip()
        u = updates.status(self.store.root)
        if not u.dashboard_updates:
            raise Problem(f"Switching branches from the dashboard needs the update service. On the server run: {u.command} --branch {name or 'NAME'}",
                          "warn", 409)
        if u.busy:
            raise Problem("An update or check is already running.", "warn", 409)
        if self.jobs.busy:
            raise Problem("Wait for the current change to finish, then switch.", "warn", 409)
        if u.local_changes:
            raise Problem(f"Files in the clone were changed by hand. Run {u.command} --stash on the server.", status=409)
        if name == u.branch:
            raise Problem(f"Already following {name}.", "info", 409)
        if name not in u.branches:
            raise Problem(f"There is no branch '{name}' on the remote (check for updates to refresh the list).", status=404)
        try:
            updates.request_branch(self.store.root, name)
        except ValueError as err:
            raise Problem(str(err)) from err
        log.info("update: switch to branch %s requested", name)
        return f"Switching to {name} and rebuilding…"

    def update_credentials(self, user: str = "", token: str = "", clear: bool = False) -> str:
        u = updates.status(self.store.root)
        if not u.dashboard_updates:
            raise Problem(f"Saving a token needs the update service. On the server run: {u.command} --set-token <user>",
                          "warn", 409)
        if u.busy:
            raise Problem("An update or check is running; try again when it is done.", "warn", 409)
        try:
            updates.request_credentials(self.store.root, user.strip(), token.strip(), clear=clear)
        except ValueError as err:
            raise Problem(str(err)) from err
        log.info("update: GitHub token %s", "removal requested" if clear else "handed to the host")
        return "Token removed." if clear else "Token saved; checking for updates with it."

    # ------------------------------------------------------------------ power (the top menu)
    def power_status(self) -> dict:
        """What the Power dialog can do: restart GPU Shepherd itself (always), and restart or shut
        down the server (through update.sh's service on the host, like updates)."""
        u = updates.status(self.store.root)
        instances, _ = self.store.instances()
        running = sorted(instances[i].name for i in self._all_running() if i in instances)
        downloading = sorted(n for n, h in self.backend.helpers(DOWNLOAD_KIND).items() if h.running)
        if u.image:
            hint = "This install has no update service, so the server can't be restarted from here. On the server run: sudo reboot"
        elif not u.dashboard_updates:
            hint = (f"Restarting the server from here needs the update service. On the server run: "
                    f"{u.command} --enable-dashboard-updates (or just sudo reboot)")
        else:
            hint = ""
        return {"host": not hint, "hint": hint, "busy": u.busy, "change": self.jobs.busy,
                "running": running, "downloads": len(downloading)}

    def power(self, action: str) -> str:
        """restart: GPU Shepherd only (the apps keep running); reboot / shutdown: the whole server."""
        if action not in POWER_ACTIONS:
            raise Problem("unknown action")
        st = self.power_status()
        if st["change"]:
            raise Problem("Wait for the current change to finish (or cancel it) first.", "warn", 409)
        if action == "restart":
            log.info("power: restarting GPU Shepherd")
            self.restarter()
            return "Restarting GPU Shepherd: the dashboard is back in a few seconds."
        if not st["host"]:
            raise Problem(st["hint"], "warn", 409)
        if st["busy"]:
            raise Problem("An update or check is running; wait for it to finish.", "warn", 409)
        updates.request(self.store.root, "reboot" if action == "reboot" else "poweroff")
        log.info("power: server %s requested", action)
        return ("Restarting the server: the dashboard is back once it has started again." if action == "reboot"
                else "Shutting down the server. Turn it back on to use GPU Shepherd again.")

    # ------------------------------------------------------------------ tensor unlock (gpu-unlock.sh on the host)
    def unlock_status(self) -> gpu_unlock.UnlockStatus:
        st = gpu_unlock.status(self.store.root)
        if not st.repo:
            st.repo = updates.status(self.store.root).repo
        if nvdriver.status(self.store.root).in_use:
            st.conflict = ("The community NVIDIA driver (nvdriver) is in use or set for the next boot. Tensor unlock works "
                           "only with NVIDIA's own driver: choose Back to NVIDIA's driver under Community NVIDIA driver, "
                           "and reboot first.")
        return st

    def request_unlock(self, action: str, cards: list[str] | None = None) -> str:
        """Experimental: install gpu-unlock, choose the cards it unlocks from the next boot, or
        remove it. The host does the work (gpu-unlock.sh); every change needs a reboot."""
        if action not in gpu_unlock.ACTIONS:
            raise Problem("unknown action")
        st = self.unlock_status()
        if not st.service:
            raise Problem(f"The dashboard can't reach gpu-unlock.sh on the server yet. Turn on dashboard updates, or on the "
                          f"server run: {st.command} --install-service", "warn", 409)
        if st.busy:
            raise Problem("gpu-unlock is already being changed; wait for it to finish.", "warn", 409)
        if action in ("install", "set") and st.blocker:
            raise Problem(st.blocker, "warn", 409)
        if st.conflict and (action == "install" or (action == "set" and any(c.strip() for c in cards or []))):
            raise Problem(st.conflict, "warn", 409)
        if action == "install" and not st.supported and st.source:
            raise Problem("None of this machine's NVIDIA cards is supported by gpu-unlock (RTX 20, 30 and 40 are; RTX 50 isn't).",
                          "warn", 409)
        if action == "set":
            cards = [gpu_unlock.normalize_pci(c) for c in cards or [] if c.strip()]
            if cards and not st.installed:
                raise Problem("Install gpu-unlock first.", "warn", 409)
            known = {c.pci for c in st.supported}
            for c in cards:
                if c not in known:
                    raise Problem(f"{c} is not a card gpu-unlock supports on this machine.", status=404)
            if sorted(cards) == sorted(st.configured):
                raise Problem("That is already what the next boot does.", "info", 409)
        if action == "uninstall" and not st.installed and not st.configured:
            raise Problem("gpu-unlock is not installed.", "info", 409)
        try:
            gpu_unlock.request(self.store.root, action, cards)
        except ValueError as err:
            raise Problem(str(err)) from err
        log.info("gpu-unlock: %s %s requested", action, ",".join(cards or []))
        return {"check": "Checking this machine…",
                "install": "Installing gpu-unlock (this takes a few minutes)…",
                "set": (f"Saving: {len(cards or [])} card(s) unlocked from the next boot. Reboot to apply it." if cards
                        else "Saving: no card unlocked from the next boot. Reboot to put the cards back to normal."),
                "uninstall": "Removing gpu-unlock. Reboot afterwards to put the cards back to normal."}[action]

    # ------------------------------------------------------------------ community driver (nvdriver.sh on the host)
    def nvdriver_status(self) -> nvdriver.NvdriverStatus:
        st = nvdriver.status(self.store.root)
        if not st.repo:
            st.repo = updates.status(self.store.root).repo
        if gpu_unlock.status(self.store.root).in_use:
            st.conflict = ("The tensor unlock is on or set for the next boot. It needs NVIDIA's own driver, so the two don't "
                           "go together: turn it off for every card under Tensor unlock, and reboot first.")
        return st

    def request_nvdriver(self, action: str) -> str:
        """Experimental: install nvdriver (a community replacement for NVIDIA's kernel driver), use it
        or NVIDIA's own driver from the next boot, or remove it. The host does the work (nvdriver.sh)."""
        if action not in nvdriver.ACTIONS:
            raise Problem("unknown action")
        st = self.nvdriver_status()
        if not st.service:
            raise Problem(f"The dashboard can't reach nvdriver.sh on the server yet. Turn on dashboard updates, or on the "
                          f"server run: {st.command} --install-service", "warn", 409)
        if st.busy:
            raise Problem("nvdriver is already being changed; wait for it to finish.", "warn", 409)
        if action in ("driver", "install", "on") and st.blocker:
            raise Problem(st.blocker, "warn", 409)
        if action in ("driver", "install", "on") and st.conflict:
            raise Problem(st.conflict, "warn", 409)
        if action == "driver":
            if st.driver_blocker:
                raise Problem(st.driver_blocker, "warn", 409)
            if st.driver_ok:
                raise Problem(f"NVIDIA's driver {st.nvidia_needed} is already installed.", "info", 409)
        if action in ("install", "on") and st.checked and not st.driver_ok:
            raise Problem(f"nvdriver works with NVIDIA's driver {st.nvidia_needed} only, and the server has "
                          f"{st.nvidia_version or 'none'}. Replace NVIDIA's driver first.", "warn", 409)
        if action == "on":
            if not st.built:
                raise Problem("Install nvdriver first." if not st.installed else
                              f"nvdriver was built for kernel {st.built_kernel}, and the server now runs {st.kernel}: "
                              "install it again.", "warn", 409)
            if st.configured:
                raise Problem("nvdriver is already set for the next boot.", "info", 409)
        if action == "off" and not st.configured:
            raise Problem("The next boot already uses NVIDIA's own driver.", "info", 409)
        if action == "uninstall":
            if not st.installed and not st.configured:
                raise Problem("nvdriver is not installed.", "info", 409)
            if st.active:
                raise Problem("The server runs nvdriver right now. Turn it off and reboot first, then remove it.", "warn", 409)
        nvdriver.request(self.store.root, action)
        log.info("nvdriver: %s requested", action)
        return {"check": "Checking this machine…",
                "driver": (f"Replacing NVIDIA's driver with {st.nvidia_needed or 'the version nvdriver needs'} "
                           "(several minutes). Reboot afterwards to use it."),
                "install": "Installing nvdriver (the first build installs Rust and can take a while)…",
                "on": "Saving: nvdriver from the next boot. Reboot to switch.",
                "off": "Saving: NVIDIA's own driver from the next boot.",
                "uninstall": "Removing nvdriver…"}[action]

    # ------------------------------------------------------------------ system updates (on the host, through update.sh)
    def os_updates_status(self, refresh: bool = False) -> os_updates.OsUpdates:
        """The host's waiting operating system updates as it last reported them; with refresh, ask
        the host for a new list when the last one is missing or old (and nothing else is waiting)."""
        st = os_updates.status(self.store.root)
        if refresh and os_updates.needs_refresh(st) and not updates.request_waiting(self.store.root):
            os_updates.request(self.store.root, "refresh")
            st = os_updates.status(self.store.root)
        return st

    def request_os_updates(self, action: str) -> str:
        """check (ask the package mirrors), install (everything but the held NVIDIA driver) or
        install-all (the driver too; GPU apps then need a restart). update.sh's service does it."""
        if action not in os_updates.ACTIONS:
            raise Problem("unknown action")
        st = os_updates.status(self.store.root)
        if st.image:
            raise Problem("This install has no update service, so system updates can't be installed from here. "
                          "On the server run: sudo apt update && sudo apt upgrade", "warn", 409)
        if not st.service:
            raise Problem(f"Installing system updates from here needs dashboard updates. On the server run: "
                          f"{st.command} --enable-dashboard-updates", "warn", 409)
        if st.checked and not st.supported and action != "refresh":
            raise Problem(f"System updates from the dashboard only work with apt (Debian, Ubuntu) so far. "
                          f"On the server run: {st.other_command}", "warn", 409)
        if st.busy:
            raise Problem("System updates are already being checked or installed; wait for them to finish.", "warn", 409)
        if updates.status(self.store.root).busy:
            raise Problem("A GPU Shepherd update or check is running; wait for it to finish.", "warn", 409)
        if action.startswith("install"):
            if self.jobs.busy:
                raise Problem("Wait for the current change to finish, then install updates.", "warn", 409)
            if st.checked and not (st.packages if action == "install-all" else st.installable):
                raise Problem("Nothing to install." + (" Only held NVIDIA driver updates are waiting: use Install everything."
                                                        if st.held and action == "install" else ""), "info", 409)
        os_updates.request(self.store.root, action)
        log.info("system updates: %s requested", action)
        return {"refresh": "Asking the server…",
                "check": "Checking for system updates…",
                "install": "Installing system updates…",
                "install-all": "Installing every system update, the NVIDIA driver too…"}[action]

    # ------------------------------------------------------------------ Tailscale (on the host, through update.sh)
    def tailscale_status(self, refresh: bool = False) -> tailscale.TailscaleStatus:
        """This machine's Tailscale state as the host last reported it; with refresh, ask the host
        for a new report when the last one is missing or old (and nothing else is waiting)."""
        st = tailscale.status(self.store.root)
        if refresh and tailscale.needs_refresh(st) and not updates.request_waiting(self.store.root):
            tailscale.request(self.store.root, "refresh")
            st = tailscale.status(self.store.root)
        return st

    def request_tailscale(self, action: str) -> str:
        """Install Tailscale and log this machine in to a tailnet, serve the dashboard over HTTPS on
        its Tailscale name, disconnect, or log out. update.sh's service on the host does the work."""
        if action not in tailscale.ACTIONS:
            raise Problem("unknown action")
        st = tailscale.status(self.store.root)
        if st.image:
            raise Problem("This install has no update service, so Tailscale can't be set up from here. Install Tailscale "
                          "on the server (https://tailscale.com/download) and run: sudo tailscale up", "warn", 409)
        if not st.service:
            raise Problem(f"Setting up Tailscale from here needs dashboard updates. On the server run: "
                          f"{st.command} --enable-dashboard-updates (or install it with: install.sh --tailscale)", "warn", 409)
        if st.wsl and action in ("install", "up"):
            raise Problem("In WSL2, install Tailscale for Windows instead: the apps answer on the Windows machine's "
                          "Tailscale address.", "warn", 409)
        if st.busy:
            raise Problem("Tailscale is already being changed; wait for it to finish.", "warn", 409)
        u = updates.status(self.store.root)
        if u.busy:
            raise Problem("An update or check is running; wait for it to finish.", "warn", 409)
        if action != "install" and action != "refresh" and not st.installed:
            raise Problem("Install Tailscale first.", "warn", 409)
        if action == "https-on" and st.checked and st.connected and not st.cert_domains:
            raise Problem("Turn on HTTPS certificates in Tailscale's admin console (DNS page) first, then try again.",
                          "warn", 409)
        tailscale.request(self.store.root, action)
        log.info("tailscale: %s requested", action)
        return {"refresh": "Asking the server…",
                "install": "Installing Tailscale; a login link appears here in a minute.",
                "up": "Connecting; if a login is needed, a link appears here.",
                "down": "Disconnecting from your tailnet…",
                "https-on": "Serving the dashboard over HTTPS…",
                "https-off": "Turning HTTPS off…",
                "logout": "Logging out of Tailscale…"}[action]

    # Open WebUI
    def _openwebui(self, inst: Instance) -> openwebui.OpenWebUI:
        try:
            code, out = self.backend.exec(self.engine.container_name(inst.id), ["python3", "-c", openwebui.TOKEN_SCRIPT])
        except BackendError as err:
            raise Problem(f"couldn't reach {inst.name}: {err}", status=409) from err
        data = logins._last_json(out) or {}
        if code or not data.get("token"):
            raise Problem(f"couldn't sign in to {inst.name}: {data.get('error') or logins.last_line(out)}", status=409)
        port = inst.ports[0].container if inst.ports else openwebui.CONTAINER_PORT
        return self.openwebui_client(instance_url(inst, port), data["token"])

    def _send_images(self, inst: Instance) -> str:
        """Hand a running Open WebUI the image settings in its environment through its API: it reads
        the variables only until its image settings are first saved."""
        if not self._running(inst.id):
            return (f"Start {inst.name} to use them; if it saved picture settings of its own before, press Pictures "
                    "on its card once it runs, so it gets these.")
        try:
            self._openwebui(inst).use_images(comfyui.from_env(inst.env))
        except (Problem, openwebui.OpenWebUIError) as err:
            return (f"Restart {inst.name} to use them. GPU Shepherd couldn't also set them in Open WebUI "
                    f"({err}), so if pictures don't work after the restart, set them in Open WebUI: "
                    "Admin Panel, Settings, Images.")
        return f"{inst.name} makes and edits pictures now: turn on Image in a chat's message box."

    @checked
    def send_images(self, iid: str) -> str:
        """Send the picture settings GPU Shepherd keeps for an Open WebUI (its ComfyUI workflows, model,
        size and steps) to it again, for when it has others saved: Open WebUI ignores the variables
        once its image settings are saved, so an update applied while it was stopped never reached it."""
        inst = self.instance(iid)
        if not tpl.matches(tpl.get("open-webui"), inst) or not inst.env.get("COMFYUI_BASE_URL"):
            raise Problem(f"{inst.name} isn't an Open WebUI connected to ComfyUI.")
        if not self._running(iid):
            raise Problem(f"Start {inst.name} first.", status=409)
        try:
            self._openwebui(inst).use_images(comfyui.from_env(inst.env))
        except openwebui.OpenWebUIError as err:
            raise Problem(f"couldn't set {inst.name}'s picture settings: {err}", status=409) from err
        model = inst.env.get("IMAGE_GENERATION_MODEL")
        return f"Sent {inst.name} its picture settings" + (f" (model {model})." if model else ".")


class HelperFileOps(FileOps):
    """Trash moves in a models folder: directly when GPU Shepherd can write it, otherwise in a
    helper container with the folder mounted (models folders are often mounted read-only here)."""

    def __init__(self, backend):
        self.backend = backend

    def _inside(self, folder: str, path: str) -> str:
        return "/f/" + str(Path(path).relative_to(folder))

    def _run(self, folder: str, lines: list[str]) -> None:
        self.backend.run_task(HELPER_IMAGE, "set -e\n" + "\n".join(lines), [(folder, "/f", False)],
                              downloads._owner(folder))

    def move(self, folder: str, pairs: list[tuple[str, str]]) -> None:
        if os.access(folder, os.W_OK):
            return super().move(folder, pairs)
        self._run(folder, [f"mkdir -p {shlex.quote(os.path.dirname(self._inside(folder, d)))} && "
                           f"mv -n {shlex.quote(self._inside(folder, s))} {shlex.quote(self._inside(folder, d))}"
                           for s, d in pairs])

    def remove(self, folder: str, paths: list[str]) -> None:
        if os.access(folder, os.W_OK):
            return super().remove(folder, paths)
        self._run(folder, ["rm -rf " + " ".join(shlex.quote(self._inside(folder, p)) for p in paths)])


def gb(n: int | float) -> str:
    """Bytes as a short size, e.g. 3.2 GB or 140 MB."""
    if n >= 1e9:
        return f"{n / 1e9:.1f} GB"
    return f"{n / 1e6:.0f} MB" if n >= 1e6 else f"{n / 1e3:.0f} KB"


def parse_auto_rules(text: str) -> list[AutoRule]:
    """'2=big-model, 3=bigger' (or one per line): with N or more GPUs, use that model."""
    parsed = []
    for part in re.split(r"[,\n]", str(text)):
        part = part.strip()
        if not part:
            continue
        m = re.match(r"^(\d+)\s*\+?\s*(?:gpus?)?\s*[=:]\s*(\S+)$", part, re.I)
        if not m:
            raise Problem(f"rule '{part}': write it as 2=model-id (2 or more GPUs use model-id)")
        parsed.append(AutoRule(min_gpus=int(m.group(1)), model=m.group(2)))
    return parsed



def _volume_visible(inst: Instance, inside: str) -> bool:
    """Whether GPU Shepherd can see the host folder of the volume a container path is in."""
    for v in inst.volumes:
        if inside.startswith(v.container.rstrip("/") + "/"):
            return Path(v.host).is_dir()
    return False


def _remote_gb(url: str) -> float:
    """A file's size from its server, in GB (0 when it doesn't say)."""
    try:
        r = httpx.head(url, follow_redirects=True, timeout=10)
        size = int(r.headers.get("x-linked-size") or r.headers.get("content-length") or 0) if r.status_code < 400 else 0
    except (httpx.HTTPError, ValueError):
        size = 0
    return round(size / 1e9, 2)
