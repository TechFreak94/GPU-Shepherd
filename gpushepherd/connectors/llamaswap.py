"""llama-swap connector.

GPU Shepherd owns llama-swap's config file: it is rendered from the model catalogue that you
edit in the UI (catalogs/<id>.yaml) every time the container is (re)created. The container
only sees the GPUs it was given, numbered from 0.

"Auto aliases" are model names that resolve to different models depending on how many GPUs
the server currently has - e.g. "coder" = a big MoE model with 2 GPUs, a smaller one with 1.

A model that needs fewer GPUs than the server has runs on just those (CUDA_VISIBLE_DEVICES in
its llama-swap entry, or GGML_VK_VISIBLE_DEVICES on AMD GPUs; see placement.py for which ones).

A server on NVIDIA and AMD GPUs together (GpuPolicy vendor "mixed", llama.cpp's Vulkan build) runs
every model through ORDER_SCRIPT, which asks llama-server for its devices and puts the main GPU
first. A MoE model then keeps all its layers (attention, context) on the main GPU and its experts
on the other GPUs, a run of layers on each, sized by their memory: only a few KB of activations
cross between the cards per layer, instead of weights (Mixed).
"""
from __future__ import annotations

import json
import re
import shlex
import time
from dataclasses import dataclass, field
from pathlib import Path

import httpx
import yaml

from ..config import Catalog, CatalogModel, Instance
from . import instance_url

CONTAINER_PORT = 8080
CONFIG_PATHS = ("/app/config.yaml", "/etc/llama-swap/config/config.yaml")   # older and newer images
API_KEY_ENV = "LLAMA_SWAP_API_KEY"
DETECT_SCRIPT = ("command -v llama-server || { [ -x /app/llama-server ] && echo /app/llama-server; } "
                 "|| find / -name llama-server -type f 2>/dev/null | head -n 1")


ORDER_SCRIPT = "/shepherd/vk-order.sh"      # where the container sees ORDER_SCRIPT_TEXT
ORDER_SCRIPT_TEXT = r"""#!/bin/sh
# Written by GPU Shepherd for a model server on NVIDIA and AMD GPUs together. Do not edit: it is
# rewritten whenever the server starts.
#
#   vk-order.sh MAIN-GPU-NAME N RANGE1 ... RANGEN -- LLAMA-SERVER ARGS...
#
# Asks llama-server for its Vulkan devices, puts the one called MAIN-GPU-NAME first (else the first
# NVIDIA one), then the others, biggest first. With N ranges (a MoE model), all layers stay on the
# main GPU and the experts of RANGEi's layers ("3|4|5", or "-" for none) go to the i-th other GPU.
main=$1; n=$2; shift 2
ranges=""
i=0
while [ "$i" -lt "$n" ]; do ranges="$ranges $1"; shift; i=$((i + 1)); done
[ "$1" = "--" ] && shift
unset GGML_VK_VISIBLE_DEVICES
order=$("$1" --list-devices 2>/dev/null | awk -v want="$main" '
  match($0, /^[ 	]*Vulkan[0-9]+: /) {
    dev = $1; sub(/:$/, "", dev); rest = substr($0, RSTART + RLENGTH)
    mib = rest; sub(/.*\(/, "", mib); sub(/ MiB.*/, "", mib); name = rest; sub(/ \([0-9]+ MiB.*/, "", name)
    k++; devs[k] = dev; mibs[k] = mib + 0; names[k] = name
  }
  END {
    for (j = 1; j <= k; j++) if (!p && index(names[j], want)) p = j
    for (j = 1; j <= k; j++) if (!p && index(names[j], "NVIDIA")) p = j
    if (!p) exit 1
    print devs[p]
    m = 0
    for (j = 1; j <= k; j++) if (j != p) { m++; od[m] = devs[j]; om[m] = mibs[j] }
    for (a = 1; a <= m; a++) for (b = a + 1; b <= m; b++) if (om[b] > om[a]) {
      t = od[a]; od[a] = od[b]; od[b] = t; t = om[a]; om[a] = om[b]; om[b] = t }
    for (a = 1; a <= m; a++) print od[a]
  }')
if [ -z "$order" ]; then
  echo "GPU Shepherd: llama-server found no NVIDIA GPU through Vulkan (does the container have the NVIDIA driver's graphics part?)" >&2
  exit 1
fi
devices=$(printf '%s\n' "$order" | paste -sd, -)
set -- "$@" --device "$devices"
if [ "$n" -gt 0 ]; then
  others=$(printf '%s\n' "$order" | sed 1d)
  if [ "$(printf '%s\n' "$others" | grep -c .)" -lt "$n" ]; then
    echo "GPU Shepherd: expected $n other GPUs besides the main one, llama-server sees: $devices" >&2
    exit 1
  fi
  split=1
  for d in $others; do split="$split,0"; done
  set -- "$@" --tensor-split "$split"
  i=1
  for r in $ranges; do
    d=$(printf '%s\n' "$others" | sed -n "${i}p")
    [ "$r" != "-" ] && set -- "$@" --override-tensor "blk\.($r)\.ffn_.*_exps\.=$d"
    i=$((i + 1))
  done
fi
exec "$@"
"""



def agent_context(ctx: int) -> int:
    """The context an agent app is told a model has: a tenth less than the server's, so its token
    count (which differs a little from the server's) and its own summary request still fit when it
    compacts a long session just in time."""
    return ctx - ctx // 10


def capabilities(m: CatalogModel, ctx: int, efforts: tuple[str, ...]) -> dict:
    """What llama-swap lists a chat model with before it is loaded. llama-swap finds the rest out from
    llama-server, but only once the model has run: an agent app that reads the list before that would
    miss its thinking levels and context, and refuse a session that uses them."""
    out: dict = {"context": ctx}
    own = f"{m.sampling} {m.extra_args}"       # the user's own template or thinking flags decide then
    if efforts and m.thinking != "off" and "--chat-template" not in own and "--reasoning" not in own:
        out |= {"reasoning": True, "reasoning_efforts": list(efforts)}
    return out


def agent_limits(ctx: int) -> dict[str, int]:
    """A chat model's limits for agent apps, as llama-swap lists them under meta.llamaswap in
    /v1/models: OpenCode's model discovery plugin (opencode-models-discovery) reads them, so a
    model it finds there gets the right context even before it is loaded."""
    return {"max_input_tokens": agent_context(ctx), "max_output_tokens": min(ctx // 4, 16384)}

@dataclass
class Mixed:
    """A server on NVIDIA and AMD GPUs together (see the module docstring)."""
    main: str                                   # the main GPU's name (Vulkan calls NVIDIA GPUs as nvidia-smi does)
    others_mib: list[int]                       # the other GPUs' memory in MiB, biggest first
    moe_layers: dict[str, int] = field(default_factory=dict)   # model id -> its layers, for MoE models


def expert_ranges(layers: int, skip: int, others_mib: list[int]) -> list[str]:
    """Which layers' experts go to each of the other GPUs: layers `skip` (those kept in system RAM by
    --n-cpu-moe) to the last, split by the GPUs' memory, as "3|4|5" ("-" for a GPU that gets none)."""
    todo = list(range(min(skip, layers), layers))
    total = sum(others_mib)
    if not todo or not total:
        return ["-"] * len(others_mib)
    exact = [len(todo) * m / total for m in others_mib]
    counts = [int(x) for x in exact]
    for k in sorted(range(len(exact)), key=lambda k: counts[k] - exact[k])[:len(todo) - sum(counts)]:
        counts[k] += 1
    out, at = [], 0
    for c in counts:
        out.append("|".join(str(n) for n in todo[at:at + c]) or "-")
        at += c
    return out


def render(catalog: Catalog, gpu_count: int, threads: int, devices: dict[str, list[int]] | None = None,
           names: list[str] | None = None, visible_env: str = "CUDA_VISIBLE_DEVICES",
           mixed: Mixed | None = None, efforts: dict[str, tuple[str, ...]] | None = None) -> str:
    """llama-swap's config. `devices`: model id -> the GPUs (0 = the server's first) it runs on,
    for models that use fewer than all of them (placement.place). `names`: what CUDA calls the
    server's GPUs, in order (their UUIDs on WSL2, where the container can see every GPU); without
    them a model's GPUs are numbered from 0. `visible_env`: what tells llama.cpp which GPUs a model
    uses (GGML_VK_VISIBLE_DEVICES for the Vulkan build on AMD GPUs). `mixed`: the server runs on
    NVIDIA and AMD GPUs together (every model goes through ORDER_SCRIPT). `efforts`: model id -> the
    thinking levels its chat template lists."""
    server = catalog.llama_server or "/app/llama-server"
    auto_for: dict[str, list[str]] = {}
    for auto in catalog.auto_aliases:
        auto_for.setdefault(auto.resolve(gpu_count), []).append(auto.alias)

    models = {}
    for m in catalog.models:
        args = [shlex.quote(server), "--host", "127.0.0.1", "--port", "${PORT}", "--jinja",
                "--threads", str(threads), "--model", shlex.quote(m.file),
                "--ctx-size", str(m.ctx_size), "--parallel", str(m.parallel)]
        if m.kv_cache != "f16":
            args += ["--cache-type-k", m.kv_cache, "--cache-type-v", m.kv_cache]
        if m.mmproj:
            args += ["--mmproj", shlex.quote(m.mmproj), "--no-mmproj-offload"]
        if m.role == "embed":
            args.append("--embeddings")
        elif m.role == "rerank":
            args.append("--reranking")
        if m.thinking != "auto" and m.role == "chat":
            kwargs = json.dumps({"enable_thinking": m.thinking == "on"})
            args += ["--chat-template-kwargs", shlex.quote(kwargs)]
        if m.mtp and m.role == "chat":
            if m.mtp_draft:
                args += ["--model-draft", shlex.quote(m.mtp_draft)]
            args += ["--spec-type", "draft-mtp", "--spec-draft-n-max", str(m.mtp)]
        own = (devices or {}).get(m.id)
        used = len(own) if own else gpu_count
        if used > 1 and m.split_mode != "layer":
            args += ["--split-mode", m.split_mode]
        if used > 1 and m.tensor_split:
            shares = m.tensor_split.split(",")
            if len(shares) >= gpu_count:     # one share per GPU it has now; the first ones when it has fewer
                args += ["--tensor-split", ",".join(shares[p] for p in (own or range(gpu_count)))]
        rule = m.offload_for(used)          # the split for the GPUs it runs on, not all the server's
        if not gpu_count:                    # no GPU (it fell back to the CPU): everything in RAM
            args += ["--n-gpu-layers", "0"]
        elif rule and rule.gpu_layers is not None:
            args += ["--n-gpu-layers", str(rule.gpu_layers)]
        if gpu_count and rule and rule.cpu_moe:
            args += ["--n-cpu-moe", str(rule.cpu_moe)]
        if m.sampling:
            args.append(m.sampling)
        if m.extra_args:
            args.append(m.extra_args)
        if mixed is not None and gpu_count:
            ranges = []
            if m.spread_experts and mixed.moe_layers.get(m.id) and not m.tensor_split and mixed.others_mib:
                skip = rule.cpu_moe if rule else 0
                ranges = expert_ranges(mixed.moe_layers[m.id], skip, mixed.others_mib)
            args = ["/bin/sh", ORDER_SCRIPT, shlex.quote(mixed.main), str(len(ranges)),
                    *(shlex.quote(r) for r in ranges), "--"] + args
        entry: dict = {"name": m.name or m.id, "cmd": " ".join(args)}
        if m.description:
            entry["description"] = m.description
        if m.role == "chat":                 # read from /v1/models by agent apps that list the server's models
            slot = m.ctx_size // m.parallel    # each request's share of the context
            entry["metadata"] = agent_limits(slot)
            entry["capabilities"] = capabilities(m, slot, (efforts or {}).get(m.id, ()))
        aliases = list(m.aliases) + auto_for.get(m.id, [])
        if aliases:
            entry["aliases"] = aliases
        if m.ttl:
            entry["ttl"] = m.ttl
        if own:                              # the container sees only the server's GPUs, numbered from 0
            entry["env"] = [f"{visible_env}=" + ",".join(names[p] if names else str(p) for p in own)]
        models[m.id] = entry

    cfg = {
        "healthCheckTimeout": catalog.health_timeout,
        "logLevel": "info",
        # llama-server's own output too, so the container log says why a model failed to start
        "logToStdout": "proxy,upstream",
        "sendLoadingState": True,
        "globalTTL": 0,
        "apiKeys": ["${env.%s}" % API_KEY_ENV],
        "models": models,
    }
    # Models are swapped one at a time; a model kept loaded (an embedding model) sits in its own
    # group beside them, which loading another model never unloads.
    kept = [m.id for m in catalog.models if m.keep_loaded]
    if kept:
        cfg["groups"] = {
            "models": {"swap": True, "exclusive": False,
                       "members": [m.id for m in catalog.models if not m.keep_loaded]},
            "kept-loaded": {"swap": False, "exclusive": False, "persistent": True, "members": kept},
        }
        if not cfg["groups"]["models"]["members"]:
            del cfg["groups"]["models"]
    preload = [m.id for m in catalog.models if m.preload]
    if preload:
        cfg["hooks"] = {"on_startup": {"preload": preload}}
    header = (f"# Generated by GPU Shepherd from catalogs/{catalog.instance_id}.yaml for {gpu_count} GPU(s).\n"
              "# Do not edit: it is rewritten whenever the instance starts. Edit the catalogue in the UI.\n")
    return header + yaml.safe_dump(cfg, sort_keys=False, width=4000, allow_unicode=True)


_STARTING = re.compile(r"starting (\S+) failed: (.*)")
_HEALTHY = re.compile(r"<(\S+)> Health check passed")
_ERROR = re.compile(r"^\s*[\d.]+ E (?:\w+\s+)?(.*)$")


def start_failures(log_text: str, known: set[str]) -> dict[str, str]:
    """Model id -> why it last failed to start, from the server's log (llama-server's own lines
    are in it, see logToStdout). A model that started fine after its last failure isn't listed.
    Covers loads from chat apps too, which GPU Shepherd never sees."""
    failed: dict[str, str] = {}
    errors: list[str] = []
    for line in log_text.splitlines():
        if m := _ERROR.match(line):
            errors.append(m.group(1).strip())
        elif m := _STARTING.search(line):
            mid = m.group(1)
            if mid in known:
                failed[mid] = _reason(errors) or m.group(2).strip()
            errors = []
        elif (m := _HEALTHY.search(line)) and m.group(1) in known:
            failed.pop(m.group(1), None)
            errors = []
    return failed


def _reason(errors: list[str]) -> str:
    """The line of a failed start that says what went wrong, in words a user can act on."""
    for e in errors:
        if "out of memory" in e:
            m = re.search(r"allocating ([\d.]+) MiB", e)
            size = f": it needed {float(m.group(1)) * 2**20 / 1e9:.1f} GB more on one GPU" if m else ""
            return (f"Out of GPU memory{size}. Keep more of it in system RAM (GPU / RAM split under Edit), "
                    "lower its context size, or give the server more GPUs.")
    for e in errors:
        if "No such file" in e or "failed to open" in e:
            return e
    picked = [e for e in errors if "exiting" not in e and "cleaning up" not in e]
    return picked[0] if picked else ""


def resolved_aliases(catalog: Catalog, gpu_count: int) -> dict[str, str]:
    return {a.alias: a.resolve(gpu_count) for a in catalog.auto_aliases}


def local_model_files(inst: Instance, limit: int = 300) -> tuple[list[dict], list[str]]:
    """.gguf files in the instance's volumes that GPU Shepherd can see (mounted at the same path).
    Returns ([{container_path, size_gb}], notes)."""
    files, notes = [], []
    for vol in inst.volumes:
        host = Path(vol.host)
        if not host.is_dir():
            notes.append(f"{vol.host} is not visible to GPU Shepherd - mount it into its container at the "
                         "same path to browse the model files there.")
            continue
        for path in sorted(host.rglob("*.gguf")):
            rel = path.relative_to(host)
            if len(rel.parts) > 4:
                continue
            try:
                size = path.stat().st_size / 1_073_741_824
            except OSError:
                continue
            files.append({"container_path": str(Path(vol.container) / rel), "size_gb": round(size, 1),
                          "name": path.name})
            if len(files) >= limit:
                return files, notes
    return files, notes


class LlamaSwapClient:
    def __init__(self, base_url: str, api_key: str, timeout: float = 5.0):
        self.base = base_url.rstrip("/")
        self.headers = {"Authorization": f"Bearer {api_key}"}
        self.timeout = timeout

    def _get(self, path: str):
        r = httpx.get(self.base + path, headers=self.headers, timeout=self.timeout)
        r.raise_for_status()
        return r.json()

    def models(self) -> list[dict]:
        return [m for m in self._get("/v1/models").get("data", []) if m.get("id")]

    def running(self, known: set[str]) -> dict[str, str]:
        """Model id -> state for loaded models. llama-swap's /running format is not documented,
        so walk whatever JSON comes back and pick out known model ids."""
        try:
            data = self._get("/running")
        except (httpx.HTTPError, ValueError):
            return {}
        found: dict[str, str] = {}

        def walk(node):
            if isinstance(node, dict):
                mid = node.get("model") or node.get("id") or node.get("name")
                if isinstance(mid, str) and mid in known:
                    found[mid] = str(node.get("state", "ready"))
                for v in node.values():
                    walk(v)
            elif isinstance(node, list):
                for v in node:
                    walk(v)
        walk(data)
        return found

    def in_flight(self, known: set[str], wait: float = 3.0) -> tuple[int, dict[str, int]] | None:
        """Requests llama-swap is still answering: (total, per model), or None if it can't say.

        Newer llama-swap sends a snapshot of its in-flight requests as soon as /api/events is
        opened. Older ones don't, so then ask llama-server's /slots of each loaded model."""
        found = self._events_in_flight(wait)
        if found is None:
            found = self._slots_in_flight(known)
        if found is None:
            return None
        return sum(found.values()), found

    def _events_in_flight(self, wait: float) -> dict[str, int] | None:
        data = self._event("inflight", wait)
        return None if data is None else _count_in_flight(data)

    def metrics(self, wait: float = 3.0) -> list[dict]:
        """llama-swap's recent answers (model, tokens_per_second, output_tokens, timestamp...),
        which it sends as soon as /api/events is opened. [] if it doesn't."""
        data = self._event("metrics", wait)
        if isinstance(data, dict):
            data = data.get("metrics", [data])
        return data if isinstance(data, list) else []

    def _event(self, kind: str, wait: float):
        """The data of the first /api/events message of this type, or None."""
        deadline = time.monotonic() + wait
        try:
            with httpx.stream("GET", self.base + "/api/events", headers=self.headers,
                              timeout=httpx.Timeout(wait, connect=self.timeout)) as r:
                if r.status_code >= 400:
                    return None
                for line in r.iter_lines():
                    if line.startswith("data:"):
                        msg = json.loads(line[5:])
                        if isinstance(msg, dict) and msg.get("type") == kind:
                            data = msg.get("data") or "{}"
                            return json.loads(data) if isinstance(data, str) else data
                    if time.monotonic() > deadline:
                        break
        except (httpx.HTTPError, ValueError):
            pass
        return None

    def _slots_in_flight(self, known: set[str]) -> dict[str, int] | None:
        found = {}
        for mid, state in self.running(known).items():
            if state != "ready":
                continue
            try:
                busy = busy_slots(self._get(f"/upstream/{mid}/slots"))
            except (httpx.HTTPError, ValueError, TypeError):
                return None
            if busy:
                found[mid] = busy
        return found

    def load(self, model: str, timeout: float = 1800) -> None:
        """llama-swap has no documented 'load' call; a 1-token request loads the model."""
        r = httpx.post(self.base + "/v1/chat/completions", headers=self.headers, timeout=timeout,
                       json={"model": model, "max_tokens": 1, "messages": [{"role": "user", "content": "hi"}]})
        r.raise_for_status()

    def unload(self, model: str | None = None) -> None:
        attempts = []
        if model:
            attempts.append(("POST", f"/api/models/unload/{model}"))
        attempts += [("POST", "/api/models/unload"), ("GET", "/unload"), ("POST", "/unload")]
        last = None
        for method, path in attempts:
            try:
                r = httpx.request(method, self.base + path, headers=self.headers, timeout=60)
                if r.status_code < 400:
                    return
                last = f"HTTP {r.status_code}"
            except httpx.HTTPError as err:
                last = str(err)
        raise RuntimeError(f"unload failed ({last})")


def _count_in_flight(data) -> dict[str, int]:
    """Per-model counts from llama-swap's in-flight snapshot ({"requests": [{"model": ...}]})."""
    found: dict[str, int] = {}
    if isinstance(data, dict) and isinstance(data.get("requests"), list):
        for req in data["requests"]:
            mid = str(req.get("model") or "?") if isinstance(req, dict) else "?"
            found[mid] = found.get(mid, 0) + 1
    elif isinstance(data, dict) and isinstance(data.get("total"), int) and data["total"] > 0:
        found["?"] = data["total"]
    return found


def busy_slots(slots) -> int:
    """How many llama-server slots are working (is_processing in new builds, state 1 in old ones)."""
    if not isinstance(slots, list):
        raise TypeError("unexpected /slots answer")
    return sum(1 for s in slots if isinstance(s, dict) and (s.get("is_processing") or s.get("state", 0) != 0))


def client_for(inst: Instance, catalog: Catalog) -> LlamaSwapClient:
    return LlamaSwapClient(instance_url(inst, CONTAINER_PORT), catalog.api_key)
