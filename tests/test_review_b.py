"""Runtime fixes: split model sizes, broken model lists, nvidia-smi placeholders, unreadable YAML,
damaged GGUF headers, llama-server detection and core counts."""
import logging
import shutil
import struct
import time
from pathlib import Path

import pytest

import gpushepherd.gpu as gpu_mod
from gpushepherd import budget, gguf
from gpushepherd.backend import FakeBackend
from gpushepherd.config import CatalogModel, ConfigError, Instance, Store
from gpushepherd.engine import Engine

EXAMPLE = Path(__file__).parent / "fixtures" / "stack"   # ComfyUI on GPU 0, elastic LLM, Hermes, Open WebUI


def _sized(path: Path, n: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as fh:
        fh.truncate(n)


def _server(models: Path) -> Instance:
    return Instance(id="llm", name="LLM", kind="llama-swap", image="x",
                    volumes=[{"host": str(models), "container": "/models"}])


# B1
def test_split_model_counts_every_part(tmp_path):
    for i in (1, 2, 3):
        _sized(tmp_path / "big" / f"q-0000{i}-of-00003.gguf", 1000)
    _sized(tmp_path / "big" / "other-00002-of-00003.gguf", 5000)      # another model's part
    inst = _server(tmp_path)
    assert budget.file_size(inst, "/models/big/q-00001-of-00003.gguf") == 3000
    m = CatalogModel(id="q", file="/models/big/q-00001-of-00003.gguf", ctx_size=4096)
    assert budget.model_size(inst, m) == 3000 and budget.model_memory(inst, m) > 3000


def test_split_model_with_missing_parts_counts_what_is_there(tmp_path):
    _sized(tmp_path / "q-00001-of-00003.gguf", 1000)
    _sized(tmp_path / "q-00003-of-00003.gguf", 700)
    inst = _server(tmp_path)
    assert budget.file_size(inst, "/models/q-00001-of-00003.gguf") == 1700
    assert budget.file_size(inst, "/models/gone-00001-of-00002.gguf") == 0
    _sized(tmp_path / "single.gguf", 42)
    assert budget.file_size(inst, "/models/single.gguf") == 42


# B2
def test_broken_model_list_does_not_block_a_stop(tmp_path, monkeypatch):
    monkeypatch.setenv("SHEPHERD_FAKE_GPUS", "1x8192:Test GPU")
    monkeypatch.setattr(gpu_mod, "_cache", (0.0, [], ""))
    store = Store(str(tmp_path))
    store.save_instance(Instance(id="llm", name="LLM", kind="llama-swap", image="llama-swap:cuda",
                                 ports=[{"host": 18080, "container": 8080}],
                                 gpu={"mode": "elastic", "cpu_fallback": True}))
    backend = FakeBackend()
    engine = Engine(store, backend)
    engine.execute(engine.plan("start", "llm"), lambda _m: None)
    (tmp_path / "catalogs" / "llm.yaml").write_text("models: [oops\n")
    act = engine._probe(store.instance("llm"))
    assert act.busy is None and "can't be read" in act.detail
    engine.execute(engine.plan("stop", "llm"), lambda _m: None, None)
    assert not backend.states()["llm"].running


# B3
def test_autostart_logs_apps_left_out(tmp_path, monkeypatch, caplog):
    from gpushepherd.app import create_app
    monkeypatch.setenv("SHEPHERD_FAKE_GPUS", "1x8192:Test GPU")
    monkeypatch.setenv("SHEPHERD_ADMIN_PASSWORD", "correct-horse")
    monkeypatch.setattr(gpu_mod, "_cache", (0.0, [], ""))
    shutil.copytree(EXAMPLE, tmp_path, dirs_exist_ok=True)
    engine = Engine(Store(str(tmp_path)), FakeBackend())
    left = engine.autostart_left_out(engine.autostart_plan())
    assert left                    # one GPU: the model server gets it first
    with caplog.at_level(logging.WARNING, logger="gpushepherd"):
        app = create_app(data_dir=str(tmp_path), backend=FakeBackend(), demo=True, autostart=True)
        for _ in range(500):
            if not app.state.jobs.busy:
                break
            time.sleep(0.01)
    assert any("autostart: not starting" in r.getMessage() and left[0] in r.getMessage()
               for r in caplog.records)


# B4
def test_unsupported_nvidia_smi_fields_keep_the_gpu(tmp_path, monkeypatch):
    bindir = tmp_path / "bin"
    bindir.mkdir()
    smi = bindir / "nvidia-smi"
    smi.write_text("#!/bin/sh\n"
                   "echo '0, Board A, [Not Supported], [Not Supported], [Not Supported], 00000000:01:00.0, GPU-a'\n"
                   "echo '1, Board B, 100, 24576, [Insufficient Permissions], 00000000:02:00.0, GPU-b'\n")
    smi.chmod(0o755)
    monkeypatch.delenv("SHEPHERD_FAKE_GPUS", raising=False)
    monkeypatch.setenv("PATH", f"{bindir}:/usr/bin:/bin")
    monkeypatch.setattr(gpu_mod, "_cache", (0.0, [], ""))
    gpus, err = gpu_mod.query()
    assert err == "" and [g.index for g in gpus] == [0, 1]
    assert gpus[0].mem_total == 0 and gpus[0].mem_pct == 0 and gpus[1].mem_total == 24576 and gpus[1].util == 0


# B5
def test_undecodable_instance_file_is_a_problem_not_a_crash(tmp_path):
    store = Store(str(tmp_path))
    (tmp_path / "instances").mkdir(exist_ok=True)
    (tmp_path / "instances" / "a.yaml").write_bytes(b"id: a\nname: Caf\xe9\nimage: x\n")
    found, problems = store.instances()
    assert "a" not in found and any("a.yaml" in p and "can't be read" in p for p in problems)


def test_undecodable_settings_recover_from_prev(tmp_path):
    store = Store(str(tmp_path))
    store.save_settings(store.settings())
    store.save_settings(store.settings())          # leaves settings.yaml.prev
    assert (tmp_path / "settings.yaml.prev").exists()
    (tmp_path / "settings.yaml").write_bytes(b"container_prefix: caf\xe9\n")
    with pytest.raises(ConfigError):
        store.settings()
    assert "went back" in store.recover_settings()
    store.settings()


# B7
def _s(x: str) -> bytes:
    b = x.encode()
    return struct.pack("<Q", len(b)) + b


def _header(*kvs: bytes) -> bytes:
    return b"GGUF" + struct.pack("<IQQ", 3, 0, len(kvs)) + b"".join(kvs)


def test_wrongly_typed_gguf_metadata_reads_as_unknown(tmp_path):
    arch = _s("general.architecture") + struct.pack("<I", 8) + _s("llama")
    blocks = _s("llama.block_count") + struct.pack("<I", 8) + _s("32")          # a string
    interval = _s("llama.full_attention_interval") + struct.pack("<II", 4, 4)
    heads = _s("llama.attention.head_count") + struct.pack("<II", 4, 8)
    p = tmp_path / "bad.gguf"
    p.write_bytes(_header(arch, blocks, interval, heads))
    assert gguf.shape(str(p)) is None
    assert gguf.kv_bytes(str(p), 4096) > 0                  # the fallback guess


def test_nested_or_huge_gguf_arrays_are_refused(tmp_path):
    arch = _s("general.architecture") + struct.pack("<I", 8) + _s("llama")
    nested = _s("x.junk") + struct.pack("<I", 9) + struct.pack("<IQ", 9, 1) * 5000
    p = tmp_path / "nested.gguf"
    p.write_bytes(_header(arch, nested))
    assert gguf.shape(str(p)) is None
    huge = _s("llama.attention.head_count") + struct.pack("<I", 9) + struct.pack("<IQ", 4, 1 << 40)
    p2 = tmp_path / "huge.gguf"
    p2.write_bytes(_header(arch, huge))
    assert gguf.shape(str(p2)) is None


# B10
def test_llama_server_detection_keeps_models_saved_meanwhile(tmp_path, monkeypatch):
    monkeypatch.setenv("SHEPHERD_FAKE_GPUS", "1x8192:Test GPU")
    store = Store(str(tmp_path))
    store.save_instance(Instance(id="llm", name="LLM", kind="llama-swap", image="x"))
    stale = store.catalog("llm")

    class SlowBackend(FakeBackend):
        def probe(self, image, script):
            cat = store.catalog("llm")           # a model is added while the probe runs
            cat.models.append(CatalogModel(id="new", file="/models/new.gguf"))
            store.save_catalog(cat)
            return "/opt/llama-server\n"

    engine = Engine(store, SlowBackend())
    got = engine._ensure_llama_server(store.instance("llm"), stale, lambda _m: None)
    saved = store.catalog("llm")
    assert got.llama_server == saved.llama_server == "/opt/llama-server"
    assert [m.id for m in saved.models] == ["new"]


# B12
def test_physical_cores_on_arm_reads_sysfs(tmp_path):
    info = tmp_path / "cpuinfo"
    info.write_text("".join(f"processor\t: {i}\nBogoMIPS\t: 50.00\n\n" for i in range(4)))
    sysfs = tmp_path / "cpu"
    for i in range(4):
        topo = sysfs / f"cpu{i}" / "topology"
        topo.mkdir(parents=True)
        (topo / "physical_package_id").write_text("0\n")
        (topo / "core_id").write_text(f"{i}\n")
    assert gpu_mod.physical_cores(str(info), str(sysfs)) == 4


def test_physical_cores_without_topology_does_not_halve(tmp_path, monkeypatch):
    monkeypatch.setattr(gpu_mod.os, "cpu_count", lambda: 6)
    assert gpu_mod.physical_cores(str(tmp_path / "none"), str(tmp_path / "none")) == 6


def test_physical_cores_x86_cpuinfo(tmp_path):
    info = tmp_path / "cpuinfo"
    info.write_text("".join(f"processor\t: {i}\nphysical id\t: 0\ncore id\t: {i % 2}\n\n" for i in range(4)))
    assert gpu_mod.physical_cores(str(info), str(tmp_path / "none")) == 2
