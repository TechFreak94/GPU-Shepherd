"""A Llama Swap on NVIDIA and AMD GPUs together ("mixed"): its policy, how the planner gives it
GPUs of both kinds, and how llama-swap's config puts a MoE model's experts on the other GPUs."""
import shutil
import subprocess

import pytest
import yaml
from test_app import stack  # noqa: F401 - the app fixture
from gpushepherd import gpu as gpu_mod, instance_templates as tpl
from gpushepherd.backend import FakeBackend
from gpushepherd.config import Catalog, CatalogModel, ConfigError, GpuPolicy, Instance, Store
from gpushepherd.connectors import llamaswap
from gpushepherd.engine import Engine
from gpushepherd.scheduler import plan


def _mixed(iid="mx", gpus=(0, 100, 101), **kw):
    return Instance(id=iid, name=iid.upper(), image="x", kind="llama-swap",
                    gpu=GpuPolicy(mode="fixed", gpus=list(gpus), vendor="mixed", **kw))


def test_a_mixed_policy_needs_fixed_gpus_of_both_kinds():
    assert _mixed().gpu.primary == 0
    assert _mixed(gpus=(1, 0, 100), primary_gpu=1).gpu.primary == 1
    for bad in (dict(mode="elastic"), dict(mode="fixed", gpus=[0, 1]), dict(mode="fixed", gpus=[100, 101]),
                dict(mode="fixed", gpus=[0, 100], primary_gpu=100), dict(mode="fixed", gpus=[0, 100], primary_gpu=2)):
        with pytest.raises(ValueError):
            GpuPolicy(vendor="mixed", **bad)
    with pytest.raises(ValueError, match="main GPU"):
        GpuPolicy(mode="fixed", gpus=[0], primary_gpu=0)
    with pytest.raises(ValueError, match="only a Llama Swap"):
        Instance(id="c", name="C", image="x", gpu=GpuPolicy(mode="fixed", gpus=[0, 100], vendor="mixed"))
    pol = _mixed().gpu
    assert pol.takes(0) and pol.takes(101) and not GpuPolicy(vendor="amd").takes(0)


def _app(iid, vendor, **kw):
    return Instance(id=iid, name=iid, image="x", gpu=GpuPolicy(vendor=vendor, **kw))


def test_planner_gives_a_mixed_server_gpus_of_both_kinds():
    gpus = [0, 1, 100, 101, 102]
    insts = {"mx": _mixed(), "cuda": _app("cuda", "nvidia", mode="elastic"),
             "vk": _app("vk", "amd", mode="elastic")}
    p = plan(gpus, insts, {}, "start", "mx")
    assert p.allocations["mx"] == [0, 100, 101] and not p.error
    p = plan(gpus, insts, {"mx": [0, 100, 101]}, "start", "cuda")
    assert p.allocations["cuda"] == [1] and p.allocations["mx"] == [0, 100, 101]
    p = plan(gpus, insts, {"mx": [0, 100, 101], "cuda": [1]}, "start", "vk")
    assert p.allocations["vk"] == [102]
    # an NVIDIA app that needs the main GPU pushes the whole server out, AMD GPUs too
    insts["pin"] = _app("pin", "nvidia", mode="fixed", gpus=[0], priority=90)
    p = plan(gpus, insts, {"mx": [0, 100, 101], "vk": [102]}, "start", "pin")
    assert "mx" not in p.allocations and p.preempted == ["mx"] and p.allocations["pin"] == [0]
    assert p.allocations["vk"] == [100, 101, 102]          # its AMD GPUs go back to the AMD app
    # missing GPUs: the target gets an error, nothing else
    p = plan([0, 100], {"mx": _mixed()}, {}, "start", "mx")
    assert "does not have" in p.error


def test_expert_ranges_follow_memory_and_skip_layers_in_ram():
    assert llamaswap.expert_ranges(10, 2, [8192, 4096]) == ["2|3|4|5|6", "7|8|9"]
    assert llamaswap.expert_ranges(5, 0, [8, 8, 8]) == ["0|1", "2|3", "4"]
    assert llamaswap.expert_ranges(4, 4, [8, 8]) == ["-", "-"]
    assert llamaswap.expert_ranges(2, 0, [8, 8, 8]) in (["0", "1", "-"], ["0", "-", "1"], ["-", "0", "1"])


def _render(models, moe):
    cat = Catalog(instance_id="mx", llama_server="/app/llama-server", models=models)
    mixed = llamaswap.Mixed(main="NVIDIA GeForce RTX 3070", others_mib=[8192, 8192], moe_layers=moe)
    return yaml.safe_load(llamaswap.render(cat, 3, 8, None, None, "GGML_VK_VISIBLE_DEVICES", mixed))["models"]


def test_render_spreads_moe_experts_and_leaves_dense_models_split():
    from gpushepherd.config import OffloadRule
    cfg = _render([CatalogModel(id="moe", file="/models/moe.gguf",
                                offload=[OffloadRule(min_gpus=1, cpu_moe=4)]),
                   CatalogModel(id="dense", file="/models/dense.gguf"),
                   CatalogModel(id="off", file="/models/off.gguf", spread_experts=False)],
                  {"moe": 12, "off": 12})
    moe = cfg["moe"]["cmd"]
    assert moe.startswith(f"/bin/sh {llamaswap.ORDER_SCRIPT} 'NVIDIA GeForce RTX 3070' 2 '4|5|6|7' '8|9|10|11' -- ")
    assert "--n-cpu-moe 4" in moe
    assert cfg["dense"]["cmd"].startswith(f"/bin/sh {llamaswap.ORDER_SCRIPT} 'NVIDIA GeForce RTX 3070' 0 -- ")
    assert " 0 -- " in cfg["off"]["cmd"] and "env" not in cfg["dense"]


FAKE_SERVER = """#!/bin/sh
if [ "$1" = "--list-devices" ]; then
  echo "Available devices:"
  echo "  Vulkan0: AMD Radeon RX 580 Series (RADV POLARIS10) (8192 MiB, 8000 MiB free)"
  echo "  Vulkan1: NVIDIA GeForce RTX 3070 (8192 MiB, 7900 MiB free)"
  echo "  Vulkan2: AMD Radeon RX 570 Series (RADV POLARIS10) (4096 MiB, 4000 MiB free)"
  echo "  Vulkan3: AMD Radeon RX 580 Series (RADV POLARIS10) (8192 MiB, 8000 MiB free)"
  exit 0
fi
for a in "$@"; do printf '%s\\n' "$a"; done
"""


@pytest.mark.skipif(not shutil.which("sh") or not shutil.which("awk"), reason="needs sh and awk")
def test_order_script_puts_the_main_gpu_first(tmp_path):
    script = tmp_path / "vk-order.sh"
    script.write_text(llamaswap.ORDER_SCRIPT_TEXT)
    server = tmp_path / "llama-server"
    server.write_text(FAKE_SERVER)
    server.chmod(0o755)

    def run(*args):
        return subprocess.run(["sh", str(script), *args, "--", str(server), "-m", "x.gguf"],
                              capture_output=True, text=True)
    out = run("NVIDIA GeForce RTX 3070", "3", "0|1|2", "3|4", "-")
    assert out.returncode == 0, out.stderr
    assert out.stdout.splitlines() == ["-m", "x.gguf", "--device", "Vulkan1,Vulkan0,Vulkan3,Vulkan2",
                                       "--tensor-split", "1,0,0,0",
                                       "--override-tensor", r"blk\.(0|1|2)\.ffn_.*_exps\.=Vulkan0",
                                       "--override-tensor", r"blk\.(3|4)\.ffn_.*_exps\.=Vulkan3"]
    out = run("Some other name", "0")         # no name match: the first NVIDIA GPU, and no expert rules
    assert out.stdout.splitlines() == ["-m", "x.gguf", "--device", "Vulkan1,Vulkan0,Vulkan3,Vulkan2"]
    out = run("NVIDIA GeForce RTX 3070", "4", "0", "1", "2", "3")
    assert out.returncode == 1 and "expected 4 other GPUs" in out.stderr


def test_engine_builds_a_mixed_server(tmp_path, monkeypatch):
    monkeypatch.setenv("SHEPHERD_FAKE_GPUS", "1x8192:NVIDIA GeForce RTX 3070")
    monkeypatch.setenv("SHEPHERD_FAKE_AMD_GPUS", "2x8192:AMD Radeon RX 580")
    monkeypatch.setattr(gpu_mod, "_cache", (0.0, [], ""))
    store = Store(str(tmp_path / "data"))
    inst = _mixed(gpus=(0, 100, 101))
    store.save_instance(inst)
    store.save_catalog(Catalog(instance_id="mx", llama_server="/app/llama-server", fit_gpus=True,
                               models=[CatalogModel(id="m", file="/models/m.gguf")]))
    engine = Engine(store, FakeBackend())
    monkeypatch.setattr(engine, "moe_layers", lambda i, c: {"m": 10})
    spec = engine.build_spec(inst, [0, 100, 101])
    assert spec.env["NVIDIA_DRIVER_CAPABILITIES"] == "compute,utility,graphics"
    assert spec.gpus == [0, 100, 101] and len(spec.devices) == 2          # the AMD GPUs' render nodes
    assert any(inside == llamaswap.ORDER_SCRIPT for _h, inside, _ro in spec.volumes)
    assert (store.generated_dir("mx") / "vk-order.sh").read_text() == llamaswap.ORDER_SCRIPT_TEXT
    cmd = yaml.safe_load((store.generated_dir("mx") / "llama-swap.yaml").read_text())["models"]["m"]["cmd"]
    assert "'NVIDIA GeForce RTX 3070' 2 '0|1|2|3|4' '5|6|7|8|9' --" in cmd


def test_new_fields_dont_restart_existing_servers(tmp_path):
    store = Store(str(tmp_path))
    engine = Engine(store, FakeBackend())
    inst = Instance(id="l", name="L", image="x", kind="llama-swap")
    store.save_catalog(Catalog(instance_id="l", models=[CatalogModel(id="m", file="/models/m.gguf")]))
    before = engine.config_hash(inst)
    import hashlib
    import json
    data = inst.model_dump(mode="json", exclude={"drain": True, "app": True, "requires": True,
                                                 "skipped_updates": True, "auto_update": True,
                                                 "gpu": {"cpu_fallback", "vram_gb", "vendor", "priority",
                                                         "primary_gpu"}})
    del data["devices"]
    cat = store.catalog("l").model_dump(mode="json")
    del cat["models"][0]["spread_experts"]
    data["_catalog"] = cat
    assert before == hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()[:12]


def test_template_installs_on_every_gpu():
    t = tpl.get("llm-server-mixed")
    m = tpl.Machine(gpu_mem_gb=[8.0], amd_gpu_mem_gb=[8.0, 8.0], gpu_indices=[0, 100, 101],
                    instances={}, servers={}, model_sizes={})
    f = tpl.defaults(t, m, "/srv/models", "/a")
    inst, _models = tpl.build(t, f | {"chat_file": "chat.gguf"}, m)
    assert (inst.gpu.mode, inst.gpu.vendor, inst.gpu.gpus) == ("fixed", "mixed", [0, 100, 101])
    assert inst.image == tpl.LLAMA_SWAP_VULKAN_IMAGE and tpl.gpu_mem_gb(t, m) == [8.0, 8.0, 8.0]
    assert list(tpl.gpu_choices([], t)) == ["all"]
    with pytest.raises(ConfigError, match="needs an NVIDIA GPU and an AMD GPU"):
        tpl.build(t, f, tpl.Machine(gpu_mem_gb=[8.0], gpu_indices=[0], instances={}, servers={}, model_sizes={}))


def test_mixed_forms_round_trip(stack, monkeypatch): # noqa: F811 - the fixture
    from test_app import HX, login
    monkeypatch.setenv("SHEPHERD_FAKE_AMD_GPUS", "2x8192:AMD Radeon RX 580")
    monkeypatch.setattr(gpu_mod, "_cache", (0.0, [], ""))
    _app, client, _backend, data = stack
    login(client)
    form = {"editing": "0", "kind": "llama-swap", "id": "mx", "name": "MX", "image": "x", "ports": "8099:8080",
            "gpu_mode": "fixed", "gpu_vendor": "mixed", "primary_gpu": "1", "gpu_list": ["0", "1", "100", "101"],
            "priority": "50", "min_gpus": "1", "max_gpus": "0", "open_path": "/"}
    assert client.post("/instances/save", headers=HX, data=form).status_code == 204
    saved = yaml.safe_load((data / "instances" / "mx.yaml").read_text())["gpu"]
    assert saved["vendor"] == "mixed" and saved["primary_gpu"] == 1

    page = client.get("/instances/mx/edit").text
    assert 'value="mixed" selected' in page and 'value="1" selected' in page and "Main GPU" in page
    assert "Every NVIDIA and AMD GPU" in client.get("/apps").text
    assert "GPU 1 is the main one" in client.get("/").text

    # an empty main GPU means the first NVIDIA one; another kind drops it
    assert client.post("/instances/save", headers=HX, data=dict(form, editing="1", primary_gpu="")).status_code == 204
    assert yaml.safe_load((data / "instances" / "mx.yaml").read_text())["gpu"]["primary_gpu"] is None
    assert client.post("/instances/save", headers=HX, data=dict(form, editing="1", gpu_vendor="amd",
                                                                gpu_list=["100"])).status_code == 204
    assert yaml.safe_load((data / "instances" / "mx.yaml").read_text())["gpu"]["primary_gpu"] is None

    # ordinary servers show neither the mixed option nor the main GPU choice
    assert "NVIDIA + AMD together" not in client.get("/instances/comfyui/edit").text

    # the experts box shows on a mixed server only, and a server of another kind keeps the stored value
    client.post("/instances/save", headers=HX, data=dict(form, editing="1", gpu_vendor="mixed"))
    model = {"original_id": "", "id": "m", "name": "M", "file": "/models/m.gguf", "ctx_size": "4096"}
    assert "Experts on the other GPUs" in client.get("/instances/mx/models/edit").text
    assert client.post("/instances/mx/models/save", headers=HX, data=model).status_code == 204
    cat = lambda: yaml.safe_load((data / "catalogs" / "mx.yaml").read_text())["models"][0]  # noqa: E731
    assert cat()["spread_experts"] is False                      # the box was left empty
    assert client.post("/instances/mx/models/save", headers=HX,
                       data=dict(model, original_id="m", spread_experts="on")).status_code == 204
    assert cat()["spread_experts"] is True
    assert "Experts on the other GPUs" not in client.get("/instances/llm/models/edit").text
    client.post("/instances/save", headers=HX, data=dict(form, editing="1", gpu_vendor="amd", gpu_list=["100"]))
    assert "Experts on the other GPUs" not in client.get("/instances/mx/models/edit").text
    client.post("/instances/mx/models/save", headers=HX, data=dict(model, original_id="m"))
    assert cat()["spread_experts"] is True
