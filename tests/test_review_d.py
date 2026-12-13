"""Fixes from review D (models, connectors, the model-updates script) and C4/C5 (templates)."""
import importlib.util
import json
import time
from pathlib import Path

import httpx
import jinja2
import pytest

from gpushepherd import app as app_mod, drives, hf_models as hf, model_library as ml, suggested_list as sl
from gpushepherd.config import Catalog, CatalogModel, OffloadRule
from gpushepherd.connectors import comfyui, llamaswap

ROOT = Path(__file__).parent.parent
TEMPLATES = ROOT / "gpushepherd" / "templates"


@pytest.fixture(autouse=True)
def _bundled():
    yield
    ml.use(ml.BUNDLED)


def _doc():
    return json.loads(ml.DATA.read_text(encoding="utf-8"))


def _script():
    spec = importlib.util.spec_from_file_location("model_updates", ROOT / "scripts" / "model_updates.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# --------------------------------------------------------------------------- D1

def test_offload_follows_the_gpus_the_model_runs_on():
    m = CatalogModel(id="big", file="/models/big.gguf", gpus=1,
                     offload=[OffloadRule(min_gpus=1, gpu_layers=30), OffloadRule(min_gpus=2, gpu_layers=60)])
    cat = Catalog(instance_id="x", models=[m])
    cmd = next(line for line in llamaswap.render(cat, 2, 8, {"big": [0]}).splitlines() if "cmd" in line)
    assert "--n-gpu-layers 30" in cmd and "--n-gpu-layers 60" not in cmd
    both = next(line for line in llamaswap.render(cat, 2, 8).splitlines() if "cmd" in line)
    assert "--n-gpu-layers 60" in both


# --------------------------------------------------------------------------- D3

def test_a_wired_steps_input_is_treated_as_unknown(tmp_path):
    d = tmp_path / comfyui.CUSTOM_DIR
    d.mkdir(parents=True)
    flow = {"3": {"class_type": "KSampler", "inputs": {"steps": ["10", 0], "seed": 1}},
            "6": {"class_type": "CLIPTextEncode", "inputs": {"text": ""}},
            "5": {"class_type": "EmptyLatentImage", "inputs": {"width": ["11", 0], "height": 768}},
            "4": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": ["12", 0]}}}
    nodes = [{"type": "prompt", "node_ids": ["6"]}, {"type": "steps", "node_ids": ["3"]},
             {"type": "width", "node_ids": ["5"]}, {"type": "height", "node_ids": ["5"]},
             {"type": "model", "node_ids": ["4"], "key": "ckpt_name"}]
    (d / "generate.json").write_text(json.dumps(flow))
    (d / "generate-nodes.json").write_text(json.dumps(nodes))
    own = comfyui.custom(tmp_path)
    out = comfyui.settings("http://comfy:8188", "", own)
    assert out["IMAGE_STEPS"] == 25 and out["IMAGE_SIZE"] == "1024x1024"
    assert "IMAGE_GENERATION_MODEL" not in out


# --------------------------------------------------------------------------- D4

@pytest.mark.parametrize("field,value", [("kv_cache", "q4_9"), ("thinking", "very"), ("ctx_size", 100)])
def test_a_fetched_entry_this_version_cant_use_is_left_out(field, value):
    doc = _doc()
    bad = doc["models"][1]
    bad[field] = value
    lst = ml.parse(doc)
    keys = [s.key for s in lst.models]
    assert bad["key"] not in keys and doc["models"][0]["key"] in keys
    for s in lst.models:                                   # everything offered can be picked
        ml.catalog_model(s, [24.0])


# --------------------------------------------------------------------------- D9, D10

def test_times_saved_while_the_clock_was_ahead_count_as_due(tmp_path):
    lists = sl.Lists(tmp_path, getter=lambda url: _doc())
    now = time.time()
    lists.checked = lists.tried = now + 30 * 24 * 3600
    assert lists.due(now=now)
    lib = hf.Library(tmp_path / "hf", fetcher=lambda: [])
    lib._read().update(checked=now + 30 * 24 * 3600, tried=now + 30 * 24 * 3600)
    assert lib.due(now=now)
    lib._read().update(checked=now - 3600, tried=now - 3600)          # a normal recent check: not due
    assert not lib.due(now=now)


def test_a_list_dated_in_the_future_doesnt_beat_the_bundled_one():
    doc = _doc()
    doc["updated"] = "2999-01-01T00:00:00Z"
    assert not sl.newer(ml.parse(doc), ml.BUNDLED)
    doc["updated"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() + 3600))   # a little ahead: fine
    assert sl.newer(ml.parse(doc), ml.BUNDLED)


def test_the_list_download_stops_past_the_cap(monkeypatch):
    sent = []

    def handler(request):
        def body():
            for _ in range(64):
                sent.append(1)
                yield b"x" * (64 << 10)
        return httpx.Response(200, content=body())
    client = httpx.Client(transport=httpx.MockTransport(handler))
    monkeypatch.setattr(httpx, "stream", lambda method, url, **kw: client.stream(method, url, **kw))
    with pytest.raises(ValueError, match="too big"):
        sl._get("https://example.invalid/list.json")
    assert len(sent) < 64


# --------------------------------------------------------------------------- D5, D7, D8 (the script)

class _Resp:
    def __init__(self, data=None, content=b""):
        self._data, self.content = data, content

    def json(self):
        return self._data


def _devstral_hf(url, params=None, headers=None):
    m = _script()
    if url == m.API:
        return _Resp([{"id": "unsloth/Devstral-3-123B-Instruct-2606-GGUF", "lastModified": "2026-12-01",
                       "tags": ["license:other"]}])
    if url.endswith("/tree/main"):
        f = lambda p, gb: {"type": "file", "path": p, "size": int(gb * 1e9)}   # noqa: E731
        return _Resp([f("IQ4_XS/Devstral-3-123B-Instruct-2606-IQ4_XS-00001-of-00002.gguf", 40),
                      f("IQ4_XS/Devstral-3-123B-Instruct-2606-IQ4_XS-00002-of-00002.gguf", 30),
                      f("Devstral-3-123B-Instruct-2606-UD-IQ3_XXS.gguf", 48)])
    raise OSError("no header here")


def test_two_entries_of_one_family_both_move_on():
    m = _script()
    doc = _doc()
    doc["models"] = [e for e in doc["models"] if e["key"].startswith("devstral-2-123b")]
    assert len(doc["models"]) == 2
    licenses = {e["key"]: e["license"] for e in doc["models"]}
    changes = m.update(doc, get=_devstral_hf)
    assert sorted(c["key"] for c in changes if "new" in c) == sorted(licenses)
    text = m.summary(changes)
    for key in licenses:
        assert any(c["key"] == key for c in changes)
    assert text.count(" -> Devstral 3 123B") == 2
    for e in doc["models"]:                                # "other" says nothing: the list's name stays
        assert e["license"] in licenses.values()
    assert "license changed" not in text


def test_licenses_and_built_in_mtp_are_kept():
    m = _script()
    assert m._license("Apache-2.0", "apache-2.0") == "Apache-2.0"
    assert m._license("Modified MIT", "other") == "Modified MIT"
    assert m._license("", "mit") == "mit"
    assert m._license("Apache-2.0", "mit") == "mit"
    entry = {"key": "x-2-9b", "name": "X 2 9B", "repo": "o/X-2-9B-GGUF", "follow": "X-{v}-9B", "uses": ["chat"],
             "license": "Apache-2.0", "mtp": 3, "files": [{"path": "X-2-9B-Q4_K_M.gguf", "gb": 6}]}
    found = {"repo": "o/X-3-9B-GGUF", "version": "3", "old_version": "2", "license": "apache-2.0"}

    def get(url, params=None, headers=None):
        return _Resp([{"type": "file", "path": "X-3-9B-Q4_K_M.gguf", "size": 6 * 10**9}])
    new, notes = m.successor(entry, found, get)
    assert new["mtp"] == 3 and "draft" not in new and new["license"] == "Apache-2.0"
    assert any("MTP is kept" in n for n in notes) and not any("license" in n for n in notes)


# --------------------------------------------------------------------------- C4, C5 (templates)

def _env():
    env = jinja2.Environment(loader=jinja2.FileSystemLoader(str(TEMPLATES)), autoescape=True)
    env.filters["gb"] = app_mod.gb
    env.filters["by_disk"] = drives.group_by_disk
    return env


def test_no_template_has_an_inline_handler():
    for p in TEMPLATES.rglob("*.html"):
        text = p.read_text(encoding="utf-8")
        assert " onclick=" not in text and " onchange=" not in text, p
    js = (ROOT / "gpushepherd" / "static" / "app.js").read_text(encoding="utf-8")
    assert "[data-copy]" in js and "pick-drives" in js


def test_the_pickers_drive_list_has_its_own_id():
    d = drives.Drive("/dev/sdb1", "Disk", size=10**12, fstype="ext4", state="ready")
    t = _env().get_template("partials/drives.html")
    page = t.render(found=[d], drives_error="", source="", picking=False)
    pick = t.render(found=[d], drives_error="", source="/x", picking=True)
    assert 'id="drives"' in page and 'hx-target="#drives"' in page and "every 10s" in page
    assert 'id="pick-drives"' in pick and 'hx-target="#pick-drives"' in pick and 'id="drives"' not in pick
    assert "every 5s" in pick and "[" not in pick.split('hx-trigger="', 1)[1].split('"', 1)[0]


def test_the_copy_button_uses_a_data_attribute():
    t = _env().get_template("partials/logins.html")
    info = {"name": "App", "where": "its database", "status": "", "accounts": [], "can_reset": False, "instance": "a"}
    html = t.render(result=("Done.", "s3cret&"), info=info, title="Logins")
    assert 'data-copy="s3cret&amp;"' in html and "onclick" not in html


def test_notice_is_taken_out_of_the_address_after_showing():
    """?msg= notices are shown once: app.js strips the parameter so a refresh doesn't bring them back."""
    js = (ROOT / "gpushepherd" / "static" / "app.js").read_text(encoding="utf-8")
    assert 'searchParams.has("msg")' in js and "history.replaceState" in js
