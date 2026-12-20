"""Check a downloaded CPU kit or Hub snapshot offline, without running its contents."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
from zipfile import ZipFile


def require(condition, label):
    if not condition:
        raise ValueError(label)


def digest(data):
    return {"bytes": len(data), "sha256": sha256(data).hexdigest()}


def check_name(name):
    parts = name.split("/")
    require(all(p not in {"", ".", ".."} and re.fullmatch(r"[A-Za-z0-9_.-]+", p)
                and not p.endswith(".") for p in parts), f"Unsafe path {name!r}")


def read_local(root, name, limit):
    check_name(name)
    path = root / name
    require(root in path.resolve(strict=True).parents and path.is_file(), name)
    require(path.stat().st_size <= limit, f"Size exceeds limit for {name}")
    return path.read_bytes()


def verify_index(raw, pin, scope):
    require(len(raw) <= 1_000_000, "Excessive index length")
    if pin:
        require(sha256(raw).hexdigest() == pin.lower(), "Index digest mismatch")
    index = json.loads(raw)
    require(index["format"] == f"axiom-{scope}-v1", "Index format mismatch")
    entries = index["files"]
    require(1 <= len(entries) <= 200, "Unexpected file count")
    for name, info in entries.items():
        check_name(name)
        require(0 < info["bytes"] <= 110_000_000, name)
    require(sum(v["bytes"] for v in entries.values()) <= 120_000_000, "Release too large")
    require(len(set(k.lower() for k in entries)) == len(entries), "Duplicate path")
    return entries


def verify(target, pin=None):
    target = target.resolve(strict=True)
    if target.is_dir():
        # Also works in a partially used directory. Only indexed paths are checked.
        hub = (target / "release-index.json").is_file()
        scope = "release" if hub else "kit"
        raw = read_local(target, scope + "-index.json", 1_000_000)
        entries = verify_index(raw, pin, scope)
        for name, expected in entries.items():
            require(digest(read_local(target, name, expected["bytes"])) == expected, name)
    else:
        with ZipFile(target) as archive:
            require(archive.getinfo("kit-index.json").file_size <= 1_000_000, "Large index")
            raw = archive.read("kit-index.json")
            entries = verify_index(raw, pin, "kit")
            require(sorted(archive.namelist()) == sorted([*entries, "kit-index.json"]),
                    "Extra, duplicate or missing archive member")
            for name, expected in entries.items():
                member = archive.getinfo(name)
                require(member.file_size == expected["bytes"], name)
                require(digest(archive.read(member)) == expected, name)
    return {"files": len(entries), "bytes": sum(v["bytes"] for v in entries.values()),
            "index_sha256": sha256(raw).hexdigest(), "pinned": bool(pin)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", nargs="?", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--index-sha256", help="expected digest from an independent trusted record")
    params = parser.parse_args()
    print(json.dumps(verify(params.target, params.index_sha256), sort_keys=True))
