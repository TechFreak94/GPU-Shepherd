"""Logins that end when they should, the limit on wrong logins, and files only their owner reads."""
import stat

from gpushepherd import auth
from gpushepherd.config import Store

import test_app
from test_app import HX, login

stack = test_app.stack          # the same app fixture


def test_a_password_change_ends_other_logins_but_not_this_one(stack):
    app, client, backend, data = stack
    login(client)
    other = dict(client.cookies)                       # a second browser, or a copied cookie
    r = client.post("/settings/password", headers=HX,
                    data={"current": "correct-horse", "new": "another-password", "again": "another-password"})
    assert r.status_code == 204
    assert client.get("/settings", follow_redirects=False).status_code == 200
    client.cookies.clear()
    client.cookies.update(other)
    assert client.get("/settings", follow_redirects=False).status_code == 303


def test_a_password_reset_ends_every_login(stack):
    app, client, backend, data = stack
    login(client)
    auth.reset_admin(Store(data))
    assert client.get("/settings", follow_redirects=False).status_code == 303


def test_a_cookie_copied_before_logout_stops_working(stack):
    app, client, backend, data = stack
    login(client)
    copied = dict(client.cookies)
    assert client.post("/logout", headers=HX).status_code == 204
    client.cookies.clear()
    client.cookies.update(copied)
    assert client.get("/settings", follow_redirects=False).status_code == 303
    assert client.get("/api/v1/settings").status_code == 401
    login(client)                                      # a new login works as before
    assert client.get("/settings", follow_redirects=False).status_code == 200


def test_wrong_logins_are_limited(stack):
    app, client, backend, data = stack
    for _ in range(auth.LoginLimiter.MAX):
        assert client.post("/login", data={"user": "admin", "password": "nope"}).status_code == 401
    r = client.post("/login", data={"user": "admin", "password": "correct-horse"}, follow_redirects=False)
    assert r.status_code == 429 and "Too many wrong logins" in r.text


def test_login_limiter_forgets_after_the_window_and_after_a_good_login():
    now = [0.0]
    lim = auth.LoginLimiter(clock=lambda: now[0])
    for _ in range(lim.MAX):
        assert lim.wait("a") == 0
        lim.failed("a")
    assert lim.wait("a") > 0 and lim.wait("b") == 0   # another address is not held up
    now[0] = lim.WINDOW + 1
    assert lim.wait("a") == 0
    lim.failed("a")
    lim.passed("a")
    assert lim._failed == {}
    for i in range(lim.MAX_ALL):                       # many addresses, a few tries each
        lim.failed(f"c{i}")
    assert lim.wait("new") > 0


def test_a_user_name_with_other_letters_is_just_wrong(stack):
    app, client, backend, data = stack
    assert client.post("/login", data={"user": "ädmin", "password": "x"}).status_code == 401


def test_back_only_takes_this_sites_paths(stack):
    app, client, backend, data = stack
    login(client)
    r = client.post("/ui/instances/webui/start", headers=HX, data={"back": "//example.com"})
    assert "example.com" not in r.headers.get("HX-Redirect", "")


def test_instance_files_are_owner_only(stack):
    app, client, backend, data = stack
    store = Store(data)
    path = store.instance_path("webui")
    path.chmod(0o644)                                  # as older versions wrote it
    assert store.tighten() >= 1
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    store.save_instance(store.instance("webui"))
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert stat.S_IMODE(path.with_suffix(".yaml.prev").stat().st_mode) == 0o600


def test_gpu_shepherds_own_folders_are_owner_only(stack):
    app, client, backend, data = stack
    store = Store(data)
    for sub in ("instances", "generated"):
        (data / sub).chmod(0o755)
    store.tighten()
    for sub in ("instances", "generated"):
        assert stat.S_IMODE((data / sub).stat().st_mode) == 0o700


def test_the_first_password_stays_out_of_the_log(tmp_path, monkeypatch, caplog):
    import logging
    from gpushepherd.app import create_app
    from gpushepherd.backend import FakeBackend
    monkeypatch.delenv("SHEPHERD_ADMIN_PASSWORD", raising=False)
    with caplog.at_level(logging.INFO):
        create_app(data_dir=str(tmp_path), backend=FakeBackend(), demo=False, autostart=False)
    path = auth.initial_password_file(Store(tmp_path))
    password = path.read_text().split("password: ")[1].split()[0]
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert "INITIAL_PASSWORD.txt" in caplog.text and password not in caplog.text


def test_a_wrong_user_name_is_not_logged(stack, caplog):
    app, client, backend, data = stack
    client.post("/login", data={"user": "my-secret-password", "password": "x"})
    assert "my-secret-password" not in caplog.text and "unknown user name" in caplog.text


def test_password_hashing_meets_owasp_and_old_hashes_are_upgraded_at_login(stack, monkeypatch):
    assert auth.COST == 2 ** 17 and auth.R == 8 and auth.P == 1
    app, client, backend, data = stack
    store = Store(data)
    monkeypatch.setattr(auth, "N", 2 ** 8)            # what an older version did, at a test's cost
    s = store.settings()
    s.password_hash = auth.hash_password("correct-horse")
    store.save_settings(s)
    monkeypatch.setattr(auth, "N", 2 ** 10)           # "today"
    assert auth.needs_rehash(s.password_hash)
    login(client)
    new = store.settings().password_hash
    assert new.startswith(f"scrypt${2 ** 10}$") and auth.verify_password("correct-horse", new)
    assert client.get("/settings", follow_redirects=False).status_code == 200   # still logged in


def test_hashing_at_full_cost_works():
    # hashlib refuses 128 MB without a larger maxmem: make sure today's cost really runs
    assert len(auth._scrypt("x", b"s" * 16, auth.COST, 8, 1, 32)) == 32


def test_a_hand_edited_hash_cant_ask_for_gigabytes():
    assert not auth.verify_password("x", "scrypt$1073741824$8$1$c2FsdA==$ZGlnZXN0")


def test_the_settings_page_holds_no_token(stack):
    app, client, backend, data = stack
    login(client)
    token = auth.api_token(Store(data))
    assert token not in client.get("/settings").text
    r = client.post("/settings/api-token/show", headers=HX)
    assert token in r.text and r.headers["Cache-Control"] == "no-store"


def test_the_agent_token_works_only_for_the_mcp_server(stack):
    app, client, backend, data = stack
    login(client)
    r = client.post("/settings/agent-token", headers=HX)
    token = r.text.split("gsa-")[1].split("<")[0].strip()
    token = "gsa-" + token
    assert r.headers["Cache-Control"] == "no-store"
    kept = auth.agent_token_file(Store(data)).read_text()
    assert token not in kept                                    # only its fingerprint is kept
    assert "An agent token is set" in client.get("/settings").text
    from fastapi.testclient import TestClient
    agent = TestClient(app, headers={"Authorization": f"Bearer {token}"})
    assert agent.get("/api/v1/state").status_code == 403
    assert agent.get("/api/v1/instances/webui/logins").status_code == 403
    assert agent.put("/api/v1/instances/x", json={}).status_code == 403
    assert agent.post("/api/v1/updates/branch", json={"branch": "x"}).status_code == 403
    assert agent.post("/api/v1/token").status_code == 403
    rpc = {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "get_status", "arguments": {}}}
    r = agent.post("/api/v1/mcp", json=rpc)
    assert r.status_code == 200 and r.json()["result"]["isError"] is False
    assert client.post("/settings/agent-token/remove", headers=HX).status_code == 204
    assert agent.post("/api/v1/mcp", json=rpc).status_code == 401
