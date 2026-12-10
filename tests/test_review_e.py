"""Release and host-script fixes from review E: promotion levels, compose.yaml parsing, update units."""
import importlib.util
import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("release_e", ROOT / "scripts" / "release.py")
release = importlib.util.module_from_spec(spec)
spec.loader.exec_module(release)


def promotion(labels=()):
    return {"number": 70, "merged_at": "x", "title": "testing", "body": "", "labels": [{"name": n} for n in labels],
            "head": {"ref": "testing"}, "base": {"ref": "main"}}


def brought(*labels):
    return [{"number": 60 + i, "title": f"Change {i}", "body": "", "labels": [{"name": n} for n in ls]}
            for i, ls in enumerate(labels)]


@pytest.fixture
def repo(tmp_path, monkeypatch):
    (tmp_path / "v.py").write_text('__version__ = "1.2.3"\n')
    (tmp_path / "CHANGELOG.md").write_text("# Changelog\n\n## 1.2.3 - 2026-10-23\n\n- Old (#9)\n")
    monkeypatch.setattr(release, "VERSION_FILE", tmp_path / "v.py")
    monkeypatch.setattr(release, "CHANGELOG", tmp_path / "CHANGELOG.md")
    return tmp_path


def run(repo, capsys, prs, included):
    (repo / "pr.json").write_text(json.dumps(prs))
    (repo / "inc.json").write_text(json.dumps(included))
    assert release.main(["--pr-json", str(repo / "pr.json"), "--included-json", str(repo / "inc.json"),
                         "--date", "2026-10-24", "--subject", "Merge pull request #70"]) == 0
    return dict(line.split("=", 1) for line in capsys.readouterr().out.split())


def test_highest_level():
    assert release.highest_level("patch", brought([], ["minor"])) == "minor"
    assert release.highest_level("minor", brought(["major"], [])) == "major"
    assert release.highest_level("major", brought(["minor"])) == "major"
    assert release.highest_level("patch", brought(["no release", "major"])) == "patch"   # not released, doesn't count
    assert release.highest_level("patch", [None, "x"]) == "patch"


@pytest.mark.parametrize(("own", "theirs", "version"), [
    ((), ([], ["major"]), "2.0.0"),
    ((), (["minor"], []), "1.3.0"),
    (("minor",), (["patch"],), "1.3.0"),
    ((), ([], []), "1.2.4"),
])
def test_a_promotion_takes_the_biggest_label_it_brings(repo, capsys, own, theirs, version):
    out = run(repo, capsys, [promotion(own)], brought(*theirs))
    assert out["version"] == version


def test_no_release_on_the_promotion_still_wins(repo, capsys):
    assert run(repo, capsys, [promotion(["no release"])], brought(["major"]))["skip"] == "true"


def test_an_unrecorded_promotion_takes_the_biggest_label_too(repo, capsys):
    assert run(repo, capsys, [], brought([], ["minor"]))["version"] == "1.3.0"


# ------------------------------------------------------------------ compose.yaml parsing (E1)

def sh_func(script: str, name: str) -> str:
    text = (ROOT / script).read_text()
    start = text.index(f"{name}() {{")
    return text[start:text.index("\n}\n", start) + 3]


needs_bash = pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")


def call(script, name, tmp_path, line):
    (tmp_path / "compose.yaml").write_text(f"services:\n  gpu-shepherd:\n    x:\n{line}\n")
    code = sh_func(script, name) + f'\n{name} "$1"\n'
    return subprocess.run(["bash", "-c", code, "x", str(tmp_path / "compose.yaml")],
                          capture_output=True, text=True, check=True).stdout.strip()


@needs_bash
@pytest.mark.parametrize("script", ["update.sh", "install.sh", "gpu-unlock.sh", "nvdriver.sh"])
@pytest.mark.parametrize(("line", "want"), [
    ("      SHEPHERD_DATA_DIR: /srv/gs", "/srv/gs"),
    ('      SHEPHERD_DATA_DIR: "/srv/gs"', "/srv/gs"),
    ("      SHEPHERD_DATA_DIR: '/srv/g s'   # mine", "/srv/g s"),
    ("      - SHEPHERD_DATA_DIR=/srv/gs", "/srv/gs"),
    ('      - "SHEPHERD_DATA_DIR=/srv/gs"  # x', "/srv/gs"),
    ("      OTHER: 1", ""),
])
def test_compose_data_dir(tmp_path, script, line, want):
    assert call(script, "compose_data_dir", tmp_path, line) == want


@needs_bash
@pytest.mark.parametrize("script", ["update.sh", "install.sh"])
@pytest.mark.parametrize(("line", "want"), [
    ('      - "8090:8090"', "8090"),
    ('      - "9000:8090"', "9000"),
    ("      - 9000:8090", "9000"),
    ("      - '9000:8090'", "9000"),
    ('      - "127.0.0.1:9000:8090"', "9000"),
    ('      - "9000:8090/tcp"  # mine', "9000"),
    ('      - "[::1]:9001:8090"', "9001"),
    ("      - /srv/gs:/srv/gs", ""),
    ('      - "9000:80"', ""),
])
def test_compose_port(tmp_path, script, line, want):
    assert call(script, "compose_port", tmp_path, line) == want


def test_the_scripts_share_one_parser():
    for name, scripts in (("compose_data_dir", ["install.sh", "gpu-unlock.sh", "nvdriver.sh"]),
                          ("compose_port", ["install.sh"])):
        assert all(sh_func(s, name) == sh_func("update.sh", name) for s in scripts)


# ------------------------------------------------------------------ update.sh (E7, E12)

def git(*args, cwd):
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True,
                   env={**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t",
                        "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@t"})


def head(cwd) -> str:
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=cwd, check=True, capture_output=True,
                          text=True).stdout.strip()


def update_setup(tmp_path, build: str, new_exec_bit: bool = True):
    """A clone one commit behind its remote, with fake docker/curl. BUILD is the shell run for
    `docker compose up --build`."""
    bin_dir, data = tmp_path / "bin", tmp_path / "data"
    bin_dir.mkdir(); data.mkdir()
    (data / "settings.yaml").write_text("network: before\n")
    (bin_dir / "docker").write_text(f"""#!/bin/sh
case "$*" in
  *"{{{{.Image}}}}"*) echo sha256:old ;;
  *"{{{{.Config.Image}}}}"*) echo gpu-shepherd:local ;;
  "image inspect"*) exit 0 ;;
  *--no-build*) exit 0 ;;
  *--build*) {build} ;;
esac
""")
    (bin_dir / "curl").write_text("#!/bin/sh\nexit 0\n")
    (bin_dir / "sleep").write_text("#!/bin/sh\n")
    for f in bin_dir.iterdir():
        f.chmod(0o755)
    seed, remote, clone = tmp_path / "seed", tmp_path / "remote.git", tmp_path / "clone"
    seed.mkdir()
    shutil.copy(ROOT / "update.sh", seed / "update.sh")
    (seed / "update.sh").chmod(0o755)
    (seed / ".gitignore").write_text("compose.yaml\n")
    git("init", "-q", "-b", "main", cwd=seed)
    git("add", "-A", cwd=seed)
    git("commit", "-qm", "first", cwd=seed)
    git("clone", "-q", "--bare", str(seed), str(remote), cwd=tmp_path)
    git("clone", "-q", str(remote), str(clone), cwd=tmp_path)
    (clone / "compose.yaml").write_text(f'    environment:\n      SHEPHERD_DATA_DIR: "{data}"  # quoted\n')
    (seed / "NEW").write_text("x")
    git("add", "NEW", cwd=seed)
    if not new_exec_bit:
        git("update-index", "--chmod=-x", "update.sh", cwd=seed)
    git("commit", "-qm", "Next release", cwd=seed)
    git("push", "-q", str(remote), "main", cwd=seed)
    env = {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}"}
    return clone, data, env


needs_git = pytest.mark.skipif(shutil.which("git") is None or shutil.which("bash") is None, reason="needs git and bash")


@needs_git
def test_a_failed_build_keeps_the_settings_changed_meanwhile(tmp_path):
    clone, data, env = update_setup(tmp_path, f'echo "network: edited" > {tmp_path}/data/settings.yaml; exit 1')
    first = head(clone)
    r = subprocess.run([str(clone / "update.sh"), "--yes"], env=env, capture_output=True, text=True)
    out = r.stdout + r.stderr
    assert r.returncode == 1 and "Recovered" in out, out
    assert head(clone) == first
    assert (data / "settings.yaml").read_text() == "network: edited\n"     # the new version never ran
    assert not (data / "settings.yaml.before-restore").exists()
    assert json.loads((data / "update" / "status.json").read_text())["step"] == "rebuild"


@needs_git
def test_the_new_update_sh_runs_without_its_exec_bit(tmp_path):
    clone, data, env = update_setup(tmp_path, "exit 0", new_exec_bit=False)
    r = subprocess.run([str(clone / "update.sh"), "--yes"], env=env, capture_output=True, text=True)
    out = r.stdout + r.stderr
    assert r.returncode == 0 and "is running" in out, out
    assert (clone / "NEW").exists() and not os.access(clone / "update.sh", os.X_OK)


# ------------------------------------------------------------------ gpu-unlock.sh --set (E2)

@needs_bash
def test_a_failed_update_grub_leaves_no_unguarded_unlock(tmp_path):
    gu_spec = importlib.util.spec_from_file_location("gpu_unlock_script_e", ROOT / "tests" / "test_gpu_unlock_script.py")
    gu = importlib.util.module_from_spec(gu_spec)
    gu_spec.loader.exec_module(gu)
    CARDS, Machine = gu.CARDS, gu.Machine

    m = Machine(tmp_path)
    (tmp_path / "installed").touch()
    grub = tmp_path / "bin" / "update-grub"
    m.run("--set", CARDS[0])                       # armed for card 0, through a working update-grub
    grub.write_text("#!/bin/bash\nexit 1\n")
    assert m.run("--set", ",".join(CARDS), check=False).returncode == 1
    assert m.configured() == CARDS[0] and m.state() == "armed"     # the earlier drop-in is back
    grub.write_text("#!/bin/bash\nexit 0\n")
    m.run("--set", "none")
    grub.write_text("#!/bin/bash\nexit 1\n")
    assert m.run("--set", CARDS[1], check=False).returncode == 1
    assert m.configured() == "" and m.state() == "off"             # no drop-in left behind
