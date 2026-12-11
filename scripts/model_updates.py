#!/usr/bin/env python3
"""Propose newer versions of the suggested models (gpushepherd/suggested_models.json).

Each model with a "follow" pattern, such as "Qwen{v}-35B-A3B", is looked up at its publisher on
Hugging Face: a repository named like it with a higher version ({v}), for example
unsloth/Qwen4-35B-A3B-GGUF after unsloth/Qwen3.6-35B-A3B-GGUF, replaces it in the list. The new
entry gets the same quantization (UD-Q4_K_XL stays UD-Q4_K_XL), the new file sizes, vision
projector and MTP draft when the new repository has them, and the layer count from its GGUF header;
sampling and the other settings are copied and should be checked by whoever reviews the change. The
old entry moves to "retired", so installs that downloaded it keep its settings.

The GitHub Action .github/workflows/model-updates.yml runs this every two weeks and opens a pull
request into testing with the result. By hand:

    python3 scripts/model_updates.py              # rewrite the list, print what changed
    python3 scripts/model_updates.py --dry-run    # only print what would change
    python3 scripts/model_updates.py --summary FILE   # also write the summary (Markdown) for the pull request
"""
from __future__ import annotations

import argparse
import io
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from gpushepherd import gguf, hf_models as hf, model_library as ml  # noqa: E402

DATA = ROOT / "gpushepherd" / "suggested_models.json"
STARTER = ROOT / "gpushepherd" / "presets" / "starter" / "downloads.txt"
API = "https://huggingface.co/api/models"
VERSION = r"(\d+(?:\.\d+)*)"
HEADER_BYTES = 32 << 20          # enough of a GGUF file to read its metadata (the vocabulary is skipped)


def _get(url: str, params=None, headers=None):
    import httpx
    r = httpx.get(url, params=params, timeout=60, follow_redirects=True,
                  headers={"User-Agent": "gpu-shepherd (model updates)", **(headers or {})})
    r.raise_for_status()
    return r


def pattern(follow: str) -> re.Pattern:
    """"Qwen{v}-35B-A3B" -> a regex for the repository name (with -GGUF), the version captured."""
    if follow.count("{v}") != 1:
        raise ValueError(f"follow pattern needs one {{v}}: {follow}")
    rx = re.escape(follow).replace(r"\{v\}", VERSION).replace(r"\*", r"[A-Za-z0-9._-]*")
    return re.compile(f"^{rx}-GGUF$", re.I)


def version(text: str) -> tuple[int, ...]:
    return tuple(int(x) for x in text.split("."))


def search_term(follow: str) -> str:
    """The longest plain part of the pattern, for Hugging Face's search."""
    return max(re.split(r"\{v\}|\*", follow), key=len).strip("-_.") or follow


def newest(entry: dict, get=_get) -> dict | None:
    """The newest repository of the entry's family at its publisher, if newer than the entry's."""
    rx = pattern(entry["follow"])
    owner, name = entry["repo"].split("/", 1)
    m = rx.match(name)
    if not m:
        raise ValueError(f"{entry['key']}: {entry['repo']} doesn't match its own pattern {entry['follow']}")
    have = version(m.group(1))
    rows = get(API, [("author", owner), ("search", search_term(entry["follow"])), ("filter", "gguf"),
                     ("sort", "lastModified"), ("direction", "-1"), ("limit", "100"),
                     ("expand[]", "lastModified"), ("expand[]", "tags"), ("expand[]", "gguf")]).json()
    best = None
    for row in rows if isinstance(rows, list) else []:
        repo = str(row.get("id", ""))
        if not repo.startswith(owner + "/"):
            continue
        found = rx.match(repo.split("/", 1)[1])
        if not found or version(found.group(1)) <= have:
            continue
        key = (version(found.group(1)), str(row.get("lastModified", "")))
        if best is None or key > best[0]:
            best = (key, {"repo": repo, "version": found.group(1), "old_version": m.group(1),
                          "license": hf._license(row.get("tags")), "gguf": row.get("gguf") or {}})
    return best[1] if best else None


def files(repo: str, get=_get) -> list[dict]:
    tree = get(f"{API}/{repo}/tree/main", {"recursive": "true"}).json()
    return [{"path": f["path"], "size": int((f.get("lfs") or {}).get("size") or f.get("size") or 0)}
            for f in tree if isinstance(f, dict) and f.get("type") == "file"
            and ml.PATH.match(str(f.get("path", ""))) and ".." not in str(f["path"])]


def layers(repo: str, path: str, get=_get) -> int:
    """The model's layer count, from the start of its first file (0 if it can't be read)."""
    try:
        r = get(f"{ml.HF}/{repo}/resolve/main/{path}", headers={"Range": f"bytes=0-{HEADER_BYTES - 1}"})
        meta = gguf.metadata(io.BytesIO(r.content))
        n = meta.get(f"{meta.get('general.architecture')}.block_count")
        return int(n) if isinstance(n, int) else 0
    except Exception as err:  # noqa: BLE001 - reported; the old count is kept
        print(f"  could not read the layer count of {repo}/{path}: {err}", file=sys.stderr)
        return 0


def _swap(text: str, old: str, new: str) -> str:
    """The first stand-alone `old` version in text becomes `new` (qwen3.6-35b-a3b -> qwen4-35b-a3b)."""
    return re.sub(rf"(?<![\d.]){re.escape(old)}(?![\d])", new, text, count=1)


def _same_license(a: str, b: str) -> bool:
    """"Apache-2.0" (the list's name) and "apache-2.0" (Hugging Face's tag) are the same license."""
    def norm(x):
        return re.sub(r"[^a-z0-9]", "", x.casefold())
    return norm(a) == norm(b)


def _license(have: str, tag: str) -> str:
    """The new entry's license: the list's own name unless Hugging Face names a different one.
    Its "other" (a custom license) says nothing about which, so the list's name stays."""
    if not tag or tag.casefold() == "other" or (have and _same_license(have, tag)):
        return have or tag
    return tag


def successor(entry: dict, found: dict, get=_get) -> tuple[dict | None, list[str]]:
    """The new entry for `found`, and notes for the reviewer (None when it has no matching file yet)."""
    repo, notes = found["repo"], []
    have = files(repo, get)
    cand = {"files": have}
    q = hf.quant(entry["files"][0]["path"])
    parts = hf._groups(cand).get(q)
    if not parts:
        return None, [f"{repo} has no complete {q or 'matching'} file yet; checked again next time"]
    # MTP from a draft file is set again below if the new repository has one; MTP built into the
    # model file (mtp without a draft) stays
    drop = ("files", "mmproj", "draft", "mtp") if entry.get("draft") else ("files", "mmproj", "draft")
    new = {k: v for k, v in entry.items() if k not in drop}
    old_v, new_v = found["old_version"], found["version"]
    new["key"] = _swap(entry["key"], old_v.lower(), new_v.lower())
    if new["key"] == entry["key"]:
        new["key"] = ml._slug(hf.base_name(repo))
    new["name"] = _swap(entry["name"], old_v, new_v)
    new["repo"] = repo
    new["license"] = _license(entry.get("license", ""), found["license"])
    new["files"] = [{"path": f["path"], "gb": hf._gb(f["size"])} for f in parts]
    proj = hf._mmproj(cand)
    if proj:
        new["mmproj"] = {"path": proj["path"], "gb": hf._gb(proj["size"])}
    elif entry.get("mmproj"):
        notes.append("no vision projector (mmproj) in the new repository: it may not read images")
    draft = next((f for f in have if f["path"].rsplit("/", 1)[-1].lower().startswith("mtp-")), None)
    if entry.get("draft") and draft:
        new["draft"], new["mtp"] = {"path": draft["path"], "gb": hf._gb(draft["size"])}, entry.get("mtp", 2)
    elif entry.get("draft"):
        notes.append("no MTP draft file in the new repository: MTP is off")
    elif entry.get("mtp"):
        notes.append("MTP is kept on (built into the model file): check the new model still has MTP layers")
    if entry.get("layers"):
        n = layers(repo, parts[0]["path"], get)
        if n:
            new["layers"] = n
        else:
            notes.append(f"layer count not read; kept {entry['layers']}")
    if entry.get("license") and new["license"] != entry["license"]:
        notes.append(f"license changed: {entry.get('license')} -> {new['license']}")
    notes.append("check the blurb, sampling and thinking settings against the model card")
    order = list(entry) + [k for k in new if k not in entry]
    return {k: new[k] for k in order if k in new}, notes


def update(doc: dict, get=_get) -> list[dict]:
    """Replace every model that has a newer version; returns what changed (for the summary)."""
    changes = []
    taken = {e["key"] for e in doc["models"] + doc.get("retired", [])}
    # repositories already in the list before this run: two entries that follow the same family
    # (two quantizations of one model) both move to the new repository
    repos = frozenset(e["repo"].lower() for e in doc["models"] + doc.get("retired", []))
    for i, entry in enumerate(list(doc["models"])):
        if not entry.get("follow"):
            continue
        try:
            found = newest(entry, get)
        except Exception as err:  # noqa: BLE001 - one model failing leaves the others
            changes.append({"key": entry["key"], "error": str(err)})
            continue
        if not found or found["repo"].lower() in repos:
            continue
        new, notes = successor(entry, found, get)
        if not new:
            changes.append({"key": entry["key"], "waiting": found["repo"], "notes": notes})
            continue
        if new["key"] in taken:
            changes.append({"key": entry["key"], "error": f"key {new['key']} is already used"})
            continue
        taken.add(new["key"])
        old = {k: v for k, v in entry.items() if k != "follow"}
        old["replaced_by"] = new["key"]
        doc["models"][i] = new
        doc.setdefault("retired", []).append(old)
        changes.append({"key": entry["key"], "new": new["key"], "from": entry["repo"], "to": found["repo"],
                        "name": new["name"], "old_name": entry["name"], "notes": notes})
    return changes


def summary(changes: list[dict]) -> str:
    starter = STARTER.read_text() if STARTER.exists() else ""
    lines = []
    done = [c for c in changes if "new" in c]
    if done:
        lines.append("Newer versions of suggested models were found on Hugging Face:\n")
        for c in done:
            lines.append(f"- **{c['old_name']} -> {c['name']}** "
                         f"([{c['from']}]({ml.HF}/{c['from']}) -> [{c['to']}]({ml.HF}/{c['to']}))")
            lines += [f"  - {n}" for n in c["notes"]]
            if f" {c['key']}/" in starter:
                lines.append("  - the starter preset (presets/starter) still downloads the old one")
        lines.append("\nBefore merging: check that llama.cpp in the Llama Swap image supports the new models, "
                     "and that each model card's recommended settings match.")
        lines.append("\n## Changelog\n")
        lines += [f"- Suggested models: {c['old_name']} is now {c['name']}." for c in done]
    other = [c for c in changes if "new" not in c]
    if other:
        lines.append("\nNot changed:\n")
        for c in other:
            lines.append(f"- {c['key']}: {c.get('error') or '; '.join(c.get('notes', []))}")
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dry-run", action="store_true", help="only print what would change")
    ap.add_argument("--summary", help="also write the summary (markdown) to this file")
    args = ap.parse_args(argv)
    doc = json.loads(DATA.read_text(encoding="utf-8"))
    changes = update(doc)
    text = summary(changes)
    print(text)
    if args.summary:
        Path(args.summary).write_text(text, encoding="utf-8")
    if any("new" in c for c in changes) and not args.dry_run:
        doc["updated"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        ml.parse(doc)                                   # the app must still read it
        DATA.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
