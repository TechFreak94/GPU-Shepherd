"""ROCm-Swap (llama.cpp's ROCm build on newer AMD GPUs) and the Llama Swaps' names."""
import yaml

from gpushepherd import first_run, gpu as gpu_mod, instance_templates as tpl
from gpushepherd.backend import FakeBackend
from gpushepherd.config import Catalog, CatalogModel, GpuPolicy, Instance, Store
from gpushepherd.engine import Engine


def _node(root, n, props):
    d = root / str(n)
    d.mkdir(parents=True)
    (d / "properties").write_text("".join(f"{k} {v}\n" for k, v in props.items()))


def test_kfd_topology_names_each_gpus_architecture(tmp_path):
    _node(tmp_path, 0, {"cpu_cores_count": 16, "gfx_target_version": 0, "drm_render_minor": 0})   # the CPU
    _node(tmp_path, 1, {"gfx_target_version": 110000, "drm_render_minor": 128})
    _node(tmp_path, 2, {"gfx_target_version": 90010, "drm_render_minor": 129})
    _node(tmp_path, 3, {"gfx_target_version": 80003, "drm_render_minor": 130})
    assert gpu_mod.kfd_targets(str(tmp_path)) == {128: "gfx1100", 129: "gfx90a", 130: "gfx803"}
    assert gpu_mod.kfd_targets(str(tmp_path / "missing")) == {}


def test_rocm_needs_every_amd_gpu_to_be_supported():
    g = lambda i, gfx: gpu_mod.Gpu(i, "x", 0.0, 16384.0, 0.0, gfx=gfx)     # noqa: E731
    assert gpu_mod.rocm_ok([g(100, "gfx1100"), g(101, "gfx1201")])
    assert not gpu_mod.rocm_ok([g(100, "gfx1100"), g(101, "gfx803")])
    assert not gpu_mod.rocm_ok([g(100, "")]) and not gpu_mod.rocm_ok([])
    assert first_run.gpu_variant([g(100, "gfx1100")]) == ("gpu-rocm", [])
    assert first_run.gpu_variant([g(100, "gfx1100"), g(101, "gfx803")]) == ("gpu-amd", [])
    assert first_run.gpu_variant([g(0, ""), g(100, "gfx1100")]) == ("gpu-mixed", [0, 100])


def test_rocm_server_installs_on_the_amd_gpus():
    t = tpl.get("llm-server-rocm")
    assert t.title == "ROCm-Swap" and t.experimental and t.vendor == "amd"
    m = tpl.Machine(gpu_mem_gb=[], amd_gpu_mem_gb=[24.0], instances={}, servers={}, model_sizes={})
    inst, models = tpl.build(t, tpl.defaults(t, m, "/srv/models", "/a") | {"chat_file": "chat.gguf"}, m)
    assert inst.image == tpl.LLAMA_SWAP_ROCM_IMAGE and inst.app == "llm-server-rocm" and inst.name == "ROCm-Swap"
    assert (inst.gpu.vendor, inst.gpu.cpu_fallback) == ("amd", True) and models[0].ctx_size == 32768
    assert tpl.matches(t, inst) and not tpl.matches(tpl.get("llm-server"), inst)


def test_engine_gives_rocm_its_compute_device_and_hip_order(tmp_path, monkeypatch):
    monkeypatch.setenv("SHEPHERD_FAKE_GPUS", "1x8192:Test GPU")
    monkeypatch.setenv("SHEPHERD_FAKE_AMD_GPUS", "2x16384:AMD Radeon RX 7800 XT")
    monkeypatch.setattr(gpu_mod, "_cache", (0.0, [], ""))
    store = Store(str(tmp_path / "data"))
    inst = Instance(id="ro", name="RO", image=tpl.LLAMA_SWAP_ROCM_IMAGE, kind="llama-swap",
                    gpu=GpuPolicy(mode="elastic", vendor="amd"))
    store.save_instance(inst)
    store.save_catalog(Catalog(instance_id="ro", llama_server="/app/llama-server", fit_gpus=True,
                               models=[CatalogModel(id="big", file="/models/big.gguf"),
                                       CatalogModel(id="small", file="/models/small.gguf", gpus=1)]))
    spec = Engine(store, FakeBackend()).build_spec(inst, [100, 101])
    assert spec.devices == ["/dev/dri/renderD128", "/dev/dri/renderD129", "/dev/kfd"]
    cfg = yaml.safe_load((store.generated_dir("ro") / "llama-swap.yaml").read_text())["models"]
    assert cfg["small"]["env"][0].startswith("HIP_VISIBLE_DEVICES=")
    # the Vulkan image gets no /dev/kfd
    vk = inst.model_copy(update={"image": tpl.LLAMA_SWAP_VULKAN_IMAGE})
    assert "/dev/kfd" not in Engine(store, FakeBackend()).build_spec(vk, [100]).devices


def test_llama_swaps_old_default_names_show_as_the_new_ones():
    def shown(app, name, iid="llm"):
        return tpl.app_name(Instance(id=iid, name=name, image="x", kind="llama-swap", app=app))
    assert shown("llm-server", "Llama Swap") == "CUDA-Swap"
    assert shown("", "Llama Swap") == "CUDA-Swap"                        # made by hand or a preset
    assert shown("llm-server", "Llama Swap 2", "llm-2") == "CUDA-Swap 2"
    assert shown("llm-server-vulkan", "Llama Swap (Vulkan)") == "Vulkan-Swap"
    assert shown("llm-server-mixed", "Llama Swap (NVIDIA + AMD)") == "Omni-Swap"
    assert shown("llm-server", "My chat box") == "My chat box"           # the user's own name stays
    titles = {t.key: t.title for t in tpl.TEMPLATES}
    assert [titles[k] for k in ("llm-server", "llm-server-vulkan", "llm-server-mixed", "llm-server-rocm")] == \
        ["CUDA-Swap", "Vulkan-Swap", "Omni-Swap", "ROCm-Swap"]
