"""Suggested models: a short list of GGUF models that work well with the Llama Swap, each with
its download links and the settings its makers recommend.

Picking one (in the install form or on a model server's Models page) downloads it into the
models folder and adds it to the catalogue already set up: sampling, thinking, vision projector,
MTP and how it is split between GPUs and system RAM. Every model here is a public download that
runs on any NVIDIA machine; whether it fits is worked out from the machine's GPUs and RAM.

The list itself is suggested_models.json beside this file. scripts/model_updates.py proposes newer
versions of each model's family there (a GitHub Action opens a pull request with them every two
weeks), and suggested_list.py fetches the list from the branch an install follows, so a merged
change reaches installs without waiting for a release. A model a newer one replaced is kept as
"retired": no longer offered, but still known, so a copy already downloaded keeps its settings.

Each model lives in its own subfolder of the models folder, so files that share a name
(mmproj-F16.gguf) don't overwrite each other.

This module is pure: callers pass in the GPUs' memory and the RAM size.
"""
from __future__ import annotations

import json
import logging
import math
import re
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import parse_qs, quote, urlsplit, urlunsplit

from .config import CatalogModel, OffloadRule

log = logging.getLogger(__name__)

HF = "https://huggingface.co"
# how much bigger than its files a model is once loaded (context, buffers); as instance_templates
LOAD_OVERHEAD = 1.2
RAM_HEADROOM = 0.75          # share of the RAM a model may use; the rest is for everything else
GPU_SHARE = 0.75             # share of the GPUs' memory a MoE model's layers may fill (the rest: context)
DENSE_ON_GPU = 0.8           # a dense model that keeps this share of its layers on the GPUs is still quick

# the makers' recommended sampling, by model family and mode: suggested_models.json spells out its own;
# hf_models._sampling uses these for trending models (not all of them are used any more)
QWEN_THINKING = "--temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0"
QWEN_INSTRUCT = "--temp 0.7 --top-p 0.8 --top-k 20 --min-p 0.0 --presence-penalty 1.5"
QWEN_CODER = "--temp 0.7 --top-p 0.8 --top-k 20 --repeat-penalty 1.05"
QWEN_CODER_NEXT = "--temp 1.0 --top-p 0.95 --top-k 40 --min-p 0.01"
GEMMA = "--temp 1.0 --top-p 0.95 --top-k 64"
DEVSTRAL = "--temp 0.15"
DEEPSEEK_R1 = "--temp 0.6 --top-p 0.95"


@dataclass(frozen=True)
class File:
    name: str                # file name, in the suggestion's own subfolder
    url: str
    gb: float                # download size


@dataclass(frozen=True)
class Suggestion:
    key: str                 # also the model's ID and its subfolder
    name: str
    blurb: str
    uses: tuple[str, ...]    # install-form slots it suits: chat, coder, embed
    model: File              # for a model split into several .gguf files, the first part
    page: str                # the model's download page
    license: str = ""        # the model's license, from its model card
    moe: bool = False        # mixture of experts: expert layers can live in system RAM at good speed
    layers: int = 0          # its layer count: MoE expert layers that can go to RAM; dense, set it to
                             # let a few layers go to RAM when the GPUs are just too small
    mmproj: File | None = None     # vision projector: lets it read images
    draft: File | None = None      # MTP draft file; with it, mtp is turned on
    mtp: int = 0
    sampling: str = ""
    thinking: str = "auto"
    ctx_size: int = 32768
    kv_cache: str = "q8_0"
    role: str = "chat"
    keep_loaded: bool = False
    preload: bool = False          # loaded as soon as the server starts
    gpu_layers: int | None = None  # set for models that should stay off the GPUs (embeddings: 0)
    extra_args: str = ""
    slow_ok: bool = False          # dense, but offered with most of its layers in RAM anyway (slow; said so)
    shards: tuple[File, ...] = ()  # the other parts of a split model: llama.cpp loads them from beside the first

    @property
    def files(self) -> tuple[File, ...]:
        return tuple(f for f in (self.model, *self.shards, self.mmproj, self.draft) if f)

    @property
    def model_gb(self) -> float:
        """The model's own size, every part of it."""
        return self.model.gb + sum(f.gb for f in self.shards)

    @property
    def download_gb(self) -> float:
        return round(sum(f.gb for f in self.files), 1)

    def path(self, f: File) -> str:
        """Where a file goes, relative to the models folder."""
        return f"{self.key}/{f.name}"

    @property
    def vision(self) -> bool:
        return self.mmproj is not None


def _hf(repo: str, name: str, gb: float) -> File:
    return File(name=name.rsplit("/", 1)[-1], url=f"{HF}/{repo}/resolve/main/{name}", gb=gb)


# --------------------------------------------------------------------------- the list (suggested_models.json)
DATA = Path(__file__).with_name("suggested_models.json")
SCHEMA = 1                   # the newest list format this version reads
KEY = re.compile(r"^[a-z0-9][a-z0-9._-]{0,79}$")
REPO = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,95}/[A-Za-z0-9][A-Za-z0-9_.-]{0,95}$")
PATH = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.+-]*(?:/[A-Za-z0-9_][A-Za-z0-9_.+-]*)*\.gguf$")
_FIELDS = {"moe": bool, "layers": int, "mtp": int, "sampling": str, "thinking": str, "ctx_size": int,
           "kv_cache": str, "role": str, "keep_loaded": bool, "preload": bool, "extra_args": str, "slow_ok": bool}


@dataclass(frozen=True)
class SuggestedList:
    """The suggested models (offered), and the ones a newer version replaced (no longer offered, but
    still known, so models already downloaded keep their settings)."""
    updated: str
    models: tuple[Suggestion, ...]
    retired: tuple[Suggestion, ...] = ()


def _file(repo: str, x) -> File:
    if not isinstance(x, dict) or not isinstance(x.get("path"), str) or not PATH.match(x["path"]) \
            or ".." in x["path"]:
        raise ValueError(f"bad file in {repo}: {x!r}")
    gb = x.get("gb")
    if not isinstance(gb, (int, float)) or isinstance(gb, bool) or not 0 <= gb < 2000:
        raise ValueError(f"bad size for {x['path']}")
    return _hf(repo, x["path"], float(gb))


def _entry(e) -> Suggestion:
    if not isinstance(e, dict):
        raise ValueError("a model must be an object")
    key, repo = e.get("key"), e.get("repo")
    if not isinstance(key, str) or not KEY.match(key) or not isinstance(repo, str) or not REPO.match(repo):
        raise ValueError(f"bad key or repo: {key!r} {repo!r}")
    uses = e.get("uses")
    if not isinstance(uses, list) or not uses or not set(uses) <= {"chat", "coder", "embed"}:
        raise ValueError(f"{key}: bad uses")
    files = e.get("files")
    if not isinstance(files, list) or not files:
        raise ValueError(f"{key}: no files")
    parts = tuple(_file(repo, x) for x in files)
    kw = {}
    for k, kind in _FIELDS.items():
        if k in e:
            if type(e[k]) is not kind:
                raise ValueError(f"{key}: {k} must be {kind.__name__}")
            kw[k] = e[k]
    if "gpu_layers" in e:
        if type(e["gpu_layers"]) is not int:
            raise ValueError(f"{key}: gpu_layers must be int")
        kw["gpu_layers"] = e["gpu_layers"]
    for k in ("name", "blurb", "license"):
        if not isinstance(e.get(k, ""), str):
            raise ValueError(f"{key}: {k} must be text")
    return Suggestion(
        key=key, name=e.get("name") or key, blurb=e.get("blurb", ""), uses=tuple(uses), license=e.get("license", ""),
        page=f"{HF}/{repo}", model=parts[0], shards=parts[1:],
        mmproj=_file(repo, e["mmproj"]) if e.get("mmproj") else None,
        draft=_file(repo, e["draft"]) if e.get("draft") else None, **kw)


def _usable(entries) -> tuple[Suggestion, ...]:
    """The entries whose settings make a catalogue entry. A list made by a newer version can hold a
    value this one doesn't know (a new KV cache type, say): that model is left out, not offered
    and then refused when it is picked."""
    out = []
    for s in entries:
        try:
            catalog_model(s, [])
        except ValueError as err:          # pydantic's ValidationError is a ValueError
            log.warning("Suggested model %s left out: its settings don't work in this version (%s)",
                        s.key, str(err).splitlines()[0])
            continue
        out.append(s)
    return tuple(out)


def parse(data) -> SuggestedList:
    """A suggested_models.json, checked: every download is a .gguf file on Hugging Face. Raises
    ValueError for anything else, or for a list made for a newer version of GPU Shepherd."""
    if not isinstance(data, dict) or not isinstance(data.get("models"), list):
        raise ValueError("not a list of suggested models")
    if not isinstance(data.get("schema"), int) or not 1 <= data["schema"] <= SCHEMA:
        raise ValueError("the list is for another version of GPU Shepherd")
    models = _usable(_entry(e) for e in data["models"])
    retired = _usable(_entry(e) for e in data.get("retired") or [])
    keys = [s.key for s in models + retired]
    if not models or len(keys) != len(set(keys)):
        raise ValueError("empty list, or a key used twice")
    return SuggestedList(str(data.get("updated", "")), models, retired)


def use(lst: SuggestedList) -> None:
    """Offer this list from now on (a newer one fetched by suggested_list.py)."""
    global _current
    _current = lst


def current() -> SuggestedList:
    return _current


def suggestions() -> tuple[Suggestion, ...]:
    """The models offered now."""
    return _current.models


def known() -> tuple[Suggestion, ...]:
    """Every suggested model this install knows, the replaced ones too (they may be downloaded)."""
    return _current.models + _current.retired + tuple(
        s for s in BUNDLED.models + BUNDLED.retired if s.key not in {x.key for x in _current.models + _current.retired})


def get(key: str, extra: tuple[Suggestion, ...] = ()) -> Suggestion | None:
    """A suggestion by key (a replaced one too); `extra` are the user's own, added from a link."""
    return next((s for s in known() + tuple(extra) if s.key == key), None)


def for_file(path: str, models_root: str = "/models", extra: tuple[Suggestion, ...] = ()) -> Suggestion | None:
    """The suggestion a model file (path inside the container) was downloaded for, if any."""
    return next((s for s in known() + tuple(extra) if path == f"{models_root}/{s.path(s.model)}"), None)


# --------------------------------------------------------------------------- models added from a link
LINKED = "Added from a link."           # the blurb of a model added from a link
ACTIVE = re.compile(r"(?:^|[-_.])A\d+(?:\.\d+)?B(?:$|[-_.])", re.I)   # "30B-A3B": a mixture of experts
SPLIT = re.compile(r"-\d{5}-of-\d{5}\.gguf$", re.I)


HF_HOSTS = ("huggingface.co", "www.huggingface.co", "hf.co")


def gguf_link(url: str) -> str:
    """A download link for a .gguf file, from what people copy off Hugging Face: the file's page
    (/blob/<rev>/ or /raw/<rev>/), the model page with a file picked (?show_file_info=<file>) or
    the download link itself (/resolve/<rev>/), all become /resolve/; ?download=true and the like
    are dropped."""
    parts = urlsplit(url.strip())
    if parts.scheme not in ("https", "http") or not parts.netloc:
        raise ValueError("The link must start with https:// (or http://)")
    scheme, host, path = parts.scheme, parts.netloc, parts.path
    if host.lower() in HF_HOSTS:
        scheme, host = "https", "huggingface.co"
        path = re.sub(r"/{2,}", "/", path)
        picked = parse_qs(parts.query).get("show_file_info", [""])[0].strip("/")
        repo = re.match(r"^/([^/]+)/([^/]+)/?$", path)
        if repo and picked and repo.group(1) not in ("datasets", "spaces"):
            path = f"{repo.group(0).rstrip('/')}/resolve/main/{quote(picked)}"
        path = re.sub(r"^(/[^/]+/[^/]+)/(?:blob|raw)/", r"\1/resolve/", path)
        if "/resolve/" not in path:
            raise ValueError("Use the link of the .gguf file itself (on the model page: Files, then the file), "
                             "not the model page.")
    if not path.lower().endswith(".gguf"):
        raise ValueError("The link must point at a .gguf file.")
    if SPLIT.search(path):
        raise ValueError("That model is split into several .gguf files; models in one file are supported.")
    return urlunsplit((scheme, host, path, "", ""))


def _slug(text: str) -> str:
    return re.sub(r"-+", "-", re.sub(r"[^a-z0-9.]+", "-", text.lower())).strip("-.")[:60] or "model"


def from_link(url: str, name: str = "", gb: float = 0.0, mmproj_url: str = "", mmproj_gb: float = 0.0,
              key: str = "") -> Suggestion:
    """A model the user added by its download link, set up like a suggested one: its own folder,
    downloaded the same way. Its settings are llama.cpp's defaults, to tune on the Models page."""
    url = gguf_link(url)
    file = url.rsplit("/", 1)[1]
    stem = file[:-5]
    parts = urlsplit(url)
    m = re.match(r"^(/[^/]+/[^/]+)/resolve/", parts.path)
    page = urlunsplit((parts.scheme, parts.netloc, m.group(1), "", "")) if m else url.rsplit("/", 1)[0]
    mmproj = None
    if mmproj_url.strip():
        mmproj_url = gguf_link(mmproj_url)
        mmproj = File(name=mmproj_url.rsplit("/", 1)[1], url=mmproj_url, gb=round(mmproj_gb, 2))
        if mmproj.name == file:
            raise ValueError("The vision projector must be a different file from the model.")
    return Suggestion(key=key or _slug(stem), name=name.strip() or stem, blurb=LINKED, uses=("chat", "coder"),
                      model=File(name=file, url=url, gb=round(gb, 2)), page=page, mmproj=mmproj,
                      moe=bool(ACTIVE.search(stem)), slow_ok=True)


@dataclass(frozen=True)
class Fit:
    ok: bool                 # runs on this machine
    gpus: int                # GPUs it needs (or uses, with RAM) - 0 when the machine has none
    ram_gb: float            # system RAM it needs beside them
    text: str                # what to tell the user
    slow: bool = False       # runs, but mostly from RAM: listed after everything that runs well

    @property
    def rank(self) -> tuple:
        """Sort key: what runs best on this machine first."""
        return (not self.ok, self.slow, self.ram_gb > 0, self.gpus)


def _need(s: Suggestion) -> float:
    """GPU memory to keep the whole model on the GPUs."""
    return s.model_gb * LOAD_OVERHEAD + (s.draft.gb if s.draft else 0)


def _in_ram(s: Suggestion, vram: float) -> float:
    """GB of a MoE model's expert layers that go to system RAM beside `vram` GB of GPUs. A quarter
    of the GPUs' memory is kept for the context and llama.cpp's buffers."""
    return max(s.model_gb + (s.draft.gb if s.draft else 0) - vram * GPU_SHARE + 1, 0)


def _dense_layers(s: Suggestion, vram: float) -> int:
    """How many layers of a dense model fit in `vram` GB of GPUs, keeping room for the context."""
    return min(s.layers, math.floor(s.layers * vram / _need(s)))


def fit(s: Suggestion, gpu_mem_gb: list[float], ram_gb: float) -> Fit:
    """Whether a suggestion runs here, and how: on the fewest GPUs it fits (the smallest ones, as the
    planner may hand out any), or for a mixture-of-experts model, on every GPU with its experts
    partly in system RAM. A dense model split that way is too slow to recommend, unless only a few
    of its layers (a fifth at most) have to go to RAM."""
    need = _need(s)
    if not s.model_gb:                       # added from a link whose size wasn't known
        return Fit(True, 0, 0, "Size not known")
    if s.gpu_layers == 0:                    # runs on the CPU
        return Fit(True, 0, round(need, 1), f"Runs on the CPU, about {max(round(need), 1)} GB of RAM")
    if not gpu_mem_gb:
        return Fit(True, 0, 0, f"Needs about {round(need)} GB of GPU memory")
    smallest = sorted(gpu_mem_gb)
    for n in range(1, len(smallest) + 1):
        if sum(smallest[:n]) >= need:
            return Fit(True, n, 0, f"Fits on {_gpus(n)}")
    if not s.moe:
        n, on_gpu = len(smallest), _dense_layers(s, sum(smallest)) if s.layers else 0
        if not s.layers and s.slow_ok:       # layer count unknown (added from a link): the rest goes to RAM
            ram = max(round(need - sum(smallest)), 1)
            if ram_gb and ram > ram_gb * RAM_HEADROOM:
                return Fit(False, n, ram, f"Too big: needs about {ram} GB of RAM beside your GPUs")
            return Fit(True, n, ram, f"{_gpus(n)[0].upper()}{_gpus(n)[1:]} + about {ram} GB of RAM: "
                       "slow unless it is a mixture of experts", True)
        if not s.layers or on_gpu < s.layers * DENSE_ON_GPU and not s.slow_ok:
            return Fit(False, n, 0, f"Too big for your GPUs (needs about {round(need)} GB)")
        ram = max(round(s.model_gb * (s.layers - on_gpu) / s.layers), 1)
        if ram_gb and ram > ram_gb * RAM_HEADROOM:
            return Fit(False, n, ram, f"Too big: needs about {ram} GB of RAM beside your GPUs")
        text = f"{_gpus(n)} with {on_gpu} of its {s.layers} layers, the rest (about {ram} GB) in RAM"
        slow = on_gpu < s.layers * DENSE_ON_GPU
        if slow:
            text += ": slow, a few words a second"
        return Fit(True, n, ram, text[0].upper() + text[1:], slow)
    n = len(smallest)
    ram = round(_in_ram(s, sum(smallest)))
    ok = not ram_gb or ram <= ram_gb * RAM_HEADROOM
    if not ok:
        return Fit(False, n, ram, f"Too big: needs about {ram} GB of RAM beside your GPUs")
    text = f"{_gpus(n)} + about {ram} GB of RAM"
    if n > 1:
        text += f" (one GPU: about {round(_in_ram(s, smallest[0]))} GB)"
    return Fit(True, n, ram, text[0].upper() + text[1:])


def _gpus(n: int) -> str:
    return "one GPU" if n == 1 else f"{n} GPUs"


def offload(s: Suggestion, gpu_mem_gb: list[float]) -> list[OffloadRule]:
    """GPU / RAM rules for each number of GPUs the server may get. A MoE model gets none: llama.cpp
    fits it to the GPUs' free memory itself, keeping just enough expert tensors in RAM and spreading
    the rest evenly over the GPUs. (--n-cpu-moe turns that off and moves the experts of the first
    layers, which all sit on the first GPU, so the last GPU overflowed.)"""
    if s.gpu_layers is not None:
        return [OffloadRule(min_gpus=1, gpu_layers=s.gpu_layers)]
    if not s.layers or not gpu_mem_gb or s.moe:
        return []
    smallest = sorted(gpu_mem_gb)            # dense: the layers that don't fit stay in RAM
    rules = [OffloadRule(min_gpus=n, gpu_layers=None if sum(smallest[:n]) >= _need(s)
                         else _dense_layers(s, sum(smallest[:n]))) for n in range(1, len(smallest) + 1)]
    return [] if all(r.gpu_layers is None for r in rules) else rules


def catalog_model(s: Suggestion, gpu_mem_gb: list[float], models_root: str = "/models",
                  aliases: list[str] | None = None, ctx_size: int | None = None) -> CatalogModel:
    """The catalogue entry for a suggestion, with its makers' settings."""
    return CatalogModel(
        id=s.key, name=s.name, description=s.blurb.split(". ")[0].rstrip(".") + ".",
        file=f"{models_root}/{s.path(s.model)}", ctx_size=ctx_size or s.ctx_size, kv_cache=s.kv_cache,
        sampling=s.sampling, extra_args=s.extra_args, thinking=s.thinking, role=s.role,
        mmproj=f"{models_root}/{s.path(s.mmproj)}" if s.mmproj else "",
        mtp=s.mtp, mtp_draft=f"{models_root}/{s.path(s.draft)}" if s.draft else "",
        keep_loaded=s.keep_loaded, preload=s.preload, aliases=list(aliases or []), offload=offload(s, gpu_mem_gb))


def for_slot(slot: str, gpu_mem_gb: list[float], ram_gb: float) -> list[tuple[Suggestion, Fit]]:
    """Suggestions for an install-form slot, what runs best here first."""
    out = [(s, fit(s, gpu_mem_gb, ram_gb)) for s in suggestions() if slot in s.uses]
    return sorted(out, key=lambda x: x[1].rank)


# read last: parse() builds each model's catalogue entry, so it needs everything above
BUNDLED = parse(json.loads(DATA.read_text(encoding="utf-8")))
_current = BUNDLED
