"""Fixes from review A: service, API, MCP, CLI, trash and downloads."""
import json
import shutil
import threading
import time
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

import gpushepherd.gpu as gpu_mod
from gpushepherd import auth, cli, downloads as dl, mcp, model_library
from gpushepherd.__main__ import main
from gpushepherd.app import DemoLlamaClient, create_app
from gpushepherd.backend import BackendError, FakeBackend
from gpushepherd.config import Store
from gpushepherd.service import Problem
from gpushepherd.trash import Trash

EXAMPLE = Path(__file__).parent / "fixtures" / "stack"


@pytest.fixture
def stack(tmp_path, monkeypatch):
    monkeypatch.setenv("SHEPHERD_FAKE_GPUS", "2x8192:Test GPU")
    monkeypatch.setenv("SHEPHERD_ADMIN_PASSWORD", "correct-horse")
    monkeypatch.setattr(gpu_mod, "_cache", (0.0, [], ""))
    shutil.copytree(EXAMPLE, tmp_path, dirs_exist_ok=True)
    backend = FakeBackend()
    app = create_app(data_dir=str(tmp_path), backend=backend, demo=True, autostart=False)
    app.state.svc.move_interval = 0.01
    DemoLlamaClient.loaded.clear()
    client = TestClient(app, headers={"Authorization": f"Bearer {auth.api_token(Store(tmp_path))}"})
    return app, client, backend, tmp_path


def wait(app):
    for _ in range(500):
        if not app.state.jobs.busy:
            return app.state.jobs.recent()[0]
        time.sleep(0.01)
    raise AssertionError("job did not finish")


def call(client, name, **args):
    r = client.post("/api/v1/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                                         "params": {"name": name, "arguments": args}})
    assert r.status_code == 200, r.text
    res = r.json()["result"]
    text = res["content"][0]["text"]
    return (json.loads(text) if text[:1] in "[{" else text), res["isError"]


def hosts(client, iid):
    return [v["host"] for v in client.get(f"/api/v1/instances/{iid}").json()["volumes"]]


# ------------------------------------------------------------------ A1
def test_install_with_its_own_id_gets_its_own_app_data_folder(stack):
    _, client, _, data = stack
    r = client.post("/api/v1/apps/comfyui/install", json={"id": "studio"})
    assert r.status_code == 201, r.text
    used = {v["host"] for v in r.json()["instance"]["volumes"] if "/appdata/" in v["host"]}
    assert used and all("/appdata/studio" in h for h in used), used


# ------------------------------------------------------------------ A2, A3, A8
def test_mcp_ids_cannot_reach_another_endpoint(stack):
    _, client, _, _ = stack
    for bad in ("hermes/logins", "a%2Fb", "..", ""):
        with pytest.raises(ValueError):
            mcp.seg(bad)
    answer, err = call(client, "get_instance", id="hermes/logins")
    assert err and "invalid arguments" in answer and "password" not in answer


def test_mcp_hides_new_apps_secrets_and_the_api_key(stack):
    _, client, _, _ = stack
    answer, err = call(client, "install_app", key="hermes", answers={"id": "agent", "server": "llm"})
    assert not err, answer
    env = answer["instance"]["env"]
    hidden = [k for k in env if mcp.SECRET_NAME.search(k) and env[k]]
    assert hidden and all(env[k] == "(hidden: see the dashboard)" for k in hidden)
    shaped = mcp.hide_api_key({"settings": {"api_key": "sk-secret", "threads": 4}})
    assert shaped["settings"] == {"api_key": "(hidden: see the dashboard)", "threads": 4}
    models, err = call(client, "list_models", id="llm")
    assert not err and "settings" in models


def test_mcp_logs_with_bad_lines_is_an_invalid_argument(stack):
    _, client, _, _ = stack
    answer, err = call(client, "get_logs", id="llm", lines="abc")
    assert err and "invalid arguments" in answer


# ------------------------------------------------------------------ A4
def test_unreadable_instance_file_is_not_an_orphan(stack):
    app, client, backend, data = stack
    assert client.post("/api/v1/instances/comfyui/start", json={"confirm": True}).status_code == 202
    wait(app)
    (data / "appdata" / "comfyui").mkdir(parents=True, exist_ok=True)
    with open(data / "instances" / "comfyui.yaml", "a") as f:
        f.write("\n  : [broken\n")
    svc = app.state.svc
    page = svc.storage()
    assert page["orphans"] == []
    assert "comfyui" not in [f["label"] for f in page["leftover_folders"]]
    assert svc.remove_orphans() == "Nothing to remove."
    assert backend.states()["comfyui"].running


# ------------------------------------------------------------------ moves: A5, C1, C2
@pytest.fixture
def moved(stack, tmp_path_factory):
    app, client, backend, data = stack
    models, disk2 = data / "models", tmp_path_factory.mktemp("disk") / "disk2"
    (models / "qwen").mkdir(parents=True)
    (models / "qwen" / "qwen.gguf").write_bytes(b"q" * 4000)
    disk2.mkdir()
    llm = {"name": "LLM", "image": "ghcr.io/mostlygeek/llama-swap:cuda", "kind": "llama-swap",
           "volumes": [{"host": str(models), "container": "/models", "read_only": True}]}
    assert client.put("/api/v1/instances/llm", json=llm).status_code == 200
    return app, client, models, disk2


def move(app, client, source, dest):
    r = client.post("/api/v1/storage/move", json={"source": str(source), "dest": str(dest), "confirm": True})
    assert r.status_code == 202, r.text
    return wait(app)


def test_delete_old_copy_waits_for_a_running_change(moved):
    app, client, models, disk2 = moved
    assert move(app, client, models, disk2 / "models").status == "done"
    [rec] = client.get("/api/v1/moves").json()
    gate = threading.Event()
    app.state.jobs.submit("Something slow", lambda job: gate.wait(5))
    try:
        r = client.delete(f"/api/v1/moves/{rec['id']}/leftover")
        assert r.status_code == 409 and "still running" in r.json()["error"]
    finally:
        gate.set()
        wait(app)
    assert models.is_dir()


def test_move_back_needs_an_app_on_the_new_copy(moved):
    app, client, models, disk2 = moved
    assert move(app, client, models, disk2 / "models").status == "done"
    assert move(app, client, disk2 / "models", disk2 / "again").status == "done"
    first = next(r for r in client.get("/api/v1/moves").json() if r["source"] == str(models))
    r = client.post(f"/api/v1/moves/{first['id']}/back")
    assert r.status_code == 409 and "nothing to move back" in r.json()["error"]
    assert hosts(client, "llm") == [str(disk2 / "again")]


def test_a_failed_switch_keeps_the_new_copy_and_switches_back(moved, monkeypatch):
    app, client, models, disk2 = moved
    svc = app.state.svc

    def full(old, new):
        raise OSError(28, "No space left on device")
    monkeypatch.setattr(svc.trash, "relocate", full)
    job = move(app, client, models, disk2 / "models")
    assert job.status == "failed"
    assert hosts(client, "llm") == [str(models)]                   # back on the old copy
    assert (disk2 / "models" / "qwen" / "qwen.gguf").exists()      # the copy is kept, listed to delete
    [rec] = client.get("/api/v1/moves").json()
    assert rec["status"] == "failed" and rec["leftover"] == str(disk2 / "models")


# ------------------------------------------------------------------ C3
def test_trash_move_failing_partway_puts_files_back(tmp_path):
    folder = tmp_path / "models"
    folder.mkdir()
    (folder / "a.gguf").write_bytes(b"a")
    trash = Trash(tmp_path / "data")
    with pytest.raises(OSError):
        trash.put_files("two", str(folder), [str(folder / "a.gguf"), str(folder / "gone.gguf")])
    assert (folder / "a.gguf").read_bytes() == b"a"
    assert trash.entries() == []
    assert not any((folder / ".shepherd-trash").glob("*/*"))


# ------------------------------------------------------------------ A6
def test_measuring_keeps_going_after_an_error(stack, monkeypatch):
    app, _, _, _ = stack
    svc = app.state.svc
    calls = []

    def boom():
        calls.append(1)
        raise BackendError("Docker is restarting")
    monkeypatch.setattr(svc, "measure", boom)
    stop = svc.start_measuring(interval=0.01)
    try:
        for _ in range(200):
            if len(calls) >= 3:
                break
            time.sleep(0.01)
    finally:
        stop.set()    # a thread left running would keep querying GPUs after this test's fake ones are gone
    assert len(calls) >= 3


# ------------------------------------------------------------------ A7
def test_emptying_the_trash_measures_it_once(stack, monkeypatch):
    app, client, _, data = stack
    svc = app.state.svc
    for n in range(3):
        p = data / f"junk{n}"
        p.write_text("x" * 10)
        svc.trash.put(f"junk {n}", [], [p])
    walks = []
    real = svc.trash.entries
    monkeypatch.setattr(svc.trash, "entries", lambda sizes=True: walks.append(sizes) or real(sizes))
    assert "Deleted everything" in svc.purge_trash()
    assert walks.count(True) == 1
    assert client.get("/api/v1/trash").json() == []


# ------------------------------------------------------------------ A9
def test_settings_patch_saves_nothing_when_one_field_is_bad(stack):
    _, client, _, _ = stack
    before = client.get("/api/v1/settings").json()["trash_days"]
    r = client.patch("/api/v1/settings", json={"trash_days": before + 5, "bind_address": "nope"})
    assert r.status_code == 400
    r = client.patch("/api/v1/settings", json={"image_check_hours": 3, "trash_days": 99999})
    assert r.status_code == 400
    after = client.get("/api/v1/settings").json()
    assert after["trash_days"] == before and after["image_check_hours"] != 3


# ------------------------------------------------------------------ A11
def test_cli_bad_offload_number_is_a_plain_error(stack, monkeypatch, capsys):
    app, client, _, data = stack

    def request(method, url, json=None, timeout=None, headers=None):
        return client.request(method, url.removeprefix("http://127.0.0.1:8090"), json=json)
    monkeypatch.setattr(httpx, "request", request)
    monkeypatch.setattr(cli, "ask", lambda q: False)
    monkeypatch.setattr("sys.argv", ["gpu-shepherd", "--data-dir", str(data), "models", "set", "llm", "newmodel",
                                     "offload.2.gpu_layers=abc"])
    with pytest.raises(SystemExit) as err:
        main()
    res = capsys.readouterr()
    assert err.value.code != 0 and "not a whole number" in res.out + res.err
    assert "Traceback" not in res.out + res.err


# ------------------------------------------------------------------ B8
def test_instance_list_survives_a_broken_model_list(stack):
    app, client, _, data = stack
    r = client.post("/api/v1/instances/llm/start", json={"confirm": True})
    assert r.status_code == 202, r.text
    wait(app)
    (data / "catalogs" / "llm.yaml").write_text("models: [ {id: : broken\n")
    r = client.get("/api/v1/instances")
    assert r.status_code == 200, r.text
    assert next(i for i in r.json() if i["id"] == "llm")["state"]["restart_needed"] is False


# ------------------------------------------------------------------ C9
def test_anythingllm_account_reset_while_stopped_needs_it_running(stack):
    app, client, _, data = stack
    assert client.post("/api/v1/apps/anythingllm/install", json={"id": "allm", "server": "llm"}).status_code == 201
    with pytest.raises(Problem) as err:
        app.state.svc.reset_login("allm", "someone", "a-long-password-1")
    assert err.value.status == 409 and "Start" in err.value.msg


# ------------------------------------------------------------------ D2, D6
def test_download_start_failure_does_not_stay_starting(monkeypatch, tmp_path):
    backend = FakeBackend()
    d = dl.Downloads(backend)
    s = model_library.known()[0]
    monkeypatch.setattr(dl, "room_short", lambda s, folder: "")

    def down(kind=None):
        raise BackendError("Docker is restarting")
    monkeypatch.setattr(backend, "helpers", down)
    with pytest.raises(BackendError):
        d.start(s, str(tmp_path))
    assert d._starting.get(d.name(s)) is None


def test_deleting_a_download_clears_its_finished_helper(stack, monkeypatch):
    app, _, _, _ = stack
    svc = app.state.svc
    used = {m.file for m in svc.store.catalog("llm").models}
    s = next(x for x in model_library.known()
             if not any(f"/models/{x.path(f)}" in used for f in x.files))
    monkeypatch.setattr(svc.downloads, "status", lambda s, folder, helpers=None: dl.Status("ready", 1, 1))
    monkeypatch.setattr(svc.downloads, "delete_files", lambda folder, rels: None)
    cancelled = []
    monkeypatch.setattr(svc.downloads, "cancel", lambda x: cancelled.append(x.key) or "")
    assert "Deleted" in svc.delete_download("llm", s.key)
    assert cancelled == [s.key]
