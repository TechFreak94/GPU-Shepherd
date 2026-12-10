"""Keeping the suggested models current: the list file, fetching a newer one, and the script that
proposes newer versions (scripts/model_updates.py)."""
import copy
import importlib.util
import io
import json
import struct
from datetime import datetime, timezone
from pathlib import Path

import pytest

from gpushepherd import model_library as ml, suggested_list as sl

ROOT = Path(__file__).parent.parent
GB = 10**9


@pytest.fixture(autouse=True)
def _bundled():
    yield
    ml.use(ml.BUNDLED)


def _doc():
    return json.loads(ml.DATA.read_text(encoding="utf-8"))


def _newer(doc=None):
    doc = doc or _doc()
    old = doc["models"][0]
    new = {**copy.deepcopy(old), "key": "qwen9-9b", "name": "Qwen9 9B", "repo": "unsloth/Qwen9-9B-GGUF",
           "files": [{"path": "Qwen9-9B-UD-Q4_K_XL.gguf", "gb": 6.1}]}
    doc["models"][0] = new
    doc["retired"] = [{**{k: v for k, v in old.items() if k != "follow"}, "replaced_by": "qwen9-9b"}]
    doc["updated"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    return doc


def test_the_bundled_list_reads_and_is_tidy():
    doc = _doc()
    assert doc["schema"] == ml.SCHEMA and ml.BUNDLED.updated == doc["updated"]
    for e in doc["models"]:
        if "follow" in e:                                   # each family pattern matches its own model
            assert _script().pattern(e["follow"]).match(e["repo"].split("/", 1)[1]), e["key"]


@pytest.mark.parametrize("change", [
    lambda d: d["models"][0]["files"][0].update(path="../../etc/passwd.gguf"),
    lambda d: d["models"][0]["files"][0].update(path="model.bin"),
    lambda d: d["models"][0].update(repo="evil.example/x/y"),
    lambda d: d["models"][0].update(uses=["miner"]),
    lambda d: d["models"][0].update(layers="40"),
    lambda d: d.update(schema=ml.SCHEMA + 1),
    lambda d: d["models"].append(copy.deepcopy(d["models"][0])),
    lambda d: d.update(models=[]),
])
def test_a_bad_list_is_refused(change):
    doc = _doc()
    change(doc)
    with pytest.raises(ValueError):
        ml.parse(doc)


def test_every_download_is_on_hugging_face():
    for s in ml.known():
        assert all(f.url.startswith(f"{ml.HF}/") and f.name.endswith(".gguf") for f in s.files)


def test_a_newer_list_is_fetched_offered_and_kept(tmp_path):
    asked = []
    lists = sl.Lists(tmp_path, getter=lambda url: asked.append(url) or _newer())
    assert lists.due() and lists.refresh("someone/GPU-Shepherd", "testing")
    assert asked == ["https://raw.githubusercontent.com/someone/GPU-Shepherd/testing/gpushepherd/suggested_models.json"]
    keys = [s.key for s in ml.suggestions()]
    assert "qwen9-9b" in keys and "qwen3.5-9b" not in keys
    old = ml.get("qwen3.5-9b")                              # replaced, but a downloaded copy keeps its settings
    assert old and ml.for_file(f"/models/{old.path(old.model)}") is old
    assert not lists.due()
    ml.use(ml.BUNDLED)
    sl.Lists(tmp_path)                                     # after a restart, the saved list is used again
    assert "qwen9-9b" in [s.key for s in ml.suggestions()]


def test_an_older_or_broken_list_leaves_the_bundled_one(tmp_path):
    old = _doc()
    old["updated"] = "2000-01-01T00:00:00Z"
    assert not sl.Lists(tmp_path, getter=lambda url: old).refresh()
    assert ml.current() is ml.BUNDLED

    def offline(url):
        raise OSError("offline")
    lists = sl.Lists(tmp_path / "x", getter=offline)
    assert not lists.refresh() and ml.current() is ml.BUNDLED and lists.due(now=lists.tried + 2 * 3600)
    bad = _newer()
    bad["models"][0]["files"][0]["path"] = "x.exe"
    assert not sl.Lists(tmp_path / "y", getter=lambda url: bad).refresh()
    assert ml.current() is ml.BUNDLED


def test_the_list_address():
    assert sl.url() == f"https://raw.githubusercontent.com/{sl.UPSTREAM}/main/{sl.PATH}"
    assert sl.url("not a repo", "../x") == sl.url()


def test_hugging_face_picks_skip_replaced_models():
    from gpushepherd import hf_models as hf
    ml.use(ml.parse(_newer()))
    cand = {"repo": "unsloth/Qwen3.5-9B-GGUF", "params": 9 * GB, "arch": "qwen35", "ctx": 131072, "downloads": 1,
            "license": "", "files": [{"path": "Qwen3.5-9B-Q4_K_M.gguf", "size": 6 * GB}]}
    assert hf.picks([cand], {}, [8.0], 32) == ()


# --------------------------------------------------------------------------- scripts/model_updates.py

def _script():
    spec = importlib.util.spec_from_file_location("model_updates", ROOT / "scripts" / "model_updates.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _gguf_header(arch: str, blocks: int) -> bytes:
    def s(x):
        b = x.encode()
        return struct.pack("<Q", len(b)) + b
    kv = s("general.architecture") + struct.pack("<I", 8) + s(arch)
    kv += s(f"{arch}.block_count") + struct.pack("<I", 4) + struct.pack("<I", blocks)
    return b"GGUF" + struct.pack("<IQQ", 3, 0, 2) + kv


class _Resp:
    def __init__(self, data=None, content=b""):
        self._data, self.content = data, content

    def json(self):
        return self._data


def _f(path, gb):
    return {"type": "file", "path": path, "size": 1, "lfs": {"size": int(gb * GB)}}


def fake_hf(url, params=None, headers=None):
    if url.endswith("/tree/main"):
        repo = url.split("/api/models/", 1)[1].rsplit("/tree/", 1)[0]
        return _Resp({
            "unsloth/Qwen4-35B-A3B-GGUF": [_f("Qwen4-35B-A3B-UD-Q3_K_XL.gguf", 17.2), _f("mmproj-F16.gguf", 0.9),
                                           _f("mmproj-BF16.gguf", 0.9), _f("Qwen4-35B-A3B-UD-Q4_K_XL.gguf", 21)],
            "unsloth/Qwen4-9B-GGUF": [_f("Qwen4-9B-Q8_0.gguf", 9.5)],
        }.get(repo, []))
    if "/resolve/" in url:
        return _Resp(content=_gguf_header("qwen4moe", 44) + b"\0" * 64)
    term = dict(params)["search"]
    rows = [{"id": "unsloth/Qwen4-35B-A3B-GGUF", "lastModified": "2026-12-04", "tags": ["license:apache-2.0"]},
            {"id": "unsloth/Qwen3.7-35B-A3B-GGUF", "lastModified": "2026-10-01", "tags": []},
            {"id": "unsloth/Qwen4-9B-GGUF", "lastModified": "2026-12-04", "tags": []},
            {"id": "someoneelse/Qwen5-35B-A3B-GGUF", "lastModified": "2026-12-05", "tags": []},
            {"id": "unsloth/Qwen4-35B-A3B-Thinking-GGUF", "lastModified": "2026-12-05", "tags": []}]
    return _Resp([r for r in rows if term.lower() in r["id"].lower()])


def test_the_script_proposes_the_newest_version_of_a_family():
    m = _script()
    doc = _doc()
    changes = m.update(doc, get=fake_hf)
    done = {c["key"]: c for c in changes if "new" in c}
    assert set(done) == {"qwen3.6-35b-a3b"}
    new = next(e for e in doc["models"] if e["key"] == "qwen4-35b-a3b")
    assert new["name"] == "Qwen4 35B-A3B" and new["repo"] == "unsloth/Qwen4-35B-A3B-GGUF"
    assert new["files"] == [{"path": "Qwen4-35B-A3B-UD-Q3_K_XL.gguf", "gb": 17.2}]    # the same quantization
    assert new["mmproj"]["path"] == "mmproj-F16.gguf" and new["layers"] == 44 and new["moe"]
    assert new["follow"] == "Qwen{v}-35B-A3B" and list(new)[:3] == ["key", "name", "repo"]
    old = next(e for e in doc["retired"] if e["key"] == "qwen3.6-35b-a3b")
    assert old["replaced_by"] == "qwen4-35b-a3b" and "follow" not in old
    waiting = next(c for c in changes if c["key"] == "qwen3.5-9b")      # no 4-bit file yet: not swapped
    assert "waiting" in waiting and doc["models"][0]["key"] == "qwen3.5-9b"
    lst = ml.parse(doc)
    assert ml.get("qwen4-35b-a3b") is None and "qwen4-35b-a3b" in [s.key for s in lst.models]
    text = m.summary(changes)
    assert "Qwen3.6 35B-A3B -> Qwen4 35B-A3B" in text and "## Changelog" in text
    assert not [c for c in m.update(doc, get=fake_hf) if "new" in c]


def test_the_layer_count_is_read_from_the_file_header():
    assert _script().gguf.metadata(io.BytesIO(_gguf_header("llama", 32)))["llama.block_count"] == 32
