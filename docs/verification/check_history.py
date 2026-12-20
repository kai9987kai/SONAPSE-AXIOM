"""Resolve recorded source hashes against the current tree and the history supplement.

This verifier reads bytes, never imports or runs archived code and does not
require Git. The index predates the recovery of the pilot web source.
"""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
INDEX = ROOT/"reports/research-index.json"
INDEX_SHA = "d85d6d52f57b3d8b8368c1fd942b298c4591fc2bc7d11c8827184ef4252a1394"
BUNDLE = HERE/"historical-sources.zip"
RECOVERY = "dae0a466e88eb1295f02d17ac6e18a80a303c7a7857deafb0ee64145b5f6383c"


def require(condition, name):
    if not condition:
        raise ValueError("source evidence differs for "+str(name))


def sha(data):
    return sha256(data).hexdigest()


def references(obj):
    if isinstance(obj, dict):
        for key, item in obj.items():
            if key == "source_sha256" and isinstance(item, dict):
                yield from item.items()
            elif key in ("source", "provenance", "runtime", "environment"):
                yield from references(item)


def verify():
    require(sha(INDEX.read_bytes()) == INDEX_SHA, INDEX.name)
    index = json.loads(INDEX.read_bytes())
    manifest = json.loads((HERE/"source-resolution.json").read_bytes())
    require(sha(BUNDLE.read_bytes()) == manifest["archive_sha256"], BUNDLE.name)
    require(manifest["index_sha256"] == INDEX_SHA and manifest["checker_sha256"] == sha(Path(__file__).read_bytes()),
            "supplement digests")
    tracked = index["files"]
    cache = {}

    def load(name):
        if name not in cache:
            p = ROOT/name
            require(name in tracked and not p.is_symlink() and ROOT in p.resolve().parents, name)
            data = p.read_bytes()
            if sha(data) != tracked[name]["sha256"]:
                alternate = index["original_crlf_copies"].get(name)
                require(alternate and sha(data) == alternate["sha256"], name)
                data = data.replace(b"\r\n", b"\n")
            require(sha(data) == tracked[name]["sha256"], name)
            cache[name] = data
        return cache[name]

    old = Counter((d["receipt"], d["source"], d["original_sha256"]) for d in index["historical_source_differences"])
    expected = {k[2] for k in old}
    counts = Counter()
    resolved = Counter()
    with ZipFile(BUNDLE) as z:
        require(len(z.namelist()) == len(expected) and set(z.namelist()) == {k+".txt" for k in expected},
                "supplement members")
        for digest in expected:
            require(sha(z.read(digest+".txt")) == digest, digest)
        for name, campaign in index["campaigns"].items():
            found = 0
            for receipt in campaign["receipts"]:
                obj = json.loads(load(receipt))
                counts["receipts"] += 1
                for path, digest in references(obj):
                    found += 1
                    if sha(load(path)) == digest:
                        counts["current"] += 1
                    else:
                        key = receipt, path, digest
                        require(key in old and digest in expected, key)
                        resolved[key] += 1
                        counts["recovered" if digest == RECOVERY else "historical_git"] += 1
            require(found == campaign["source_entries"], name)
    require(old == resolved, "historical references")
    require(counts == Counter(manifest["counts"]), "reference totals")
    require(manifest["sources"] == index["historical_source_differences"], "identity mapping")
    total = sum(counts[key] for key in ("current", "historical_git", "recovered"))
    print("Verified", total, "recorded source references,", len(expected), "distinct historical files")
    print(dict(counts))


if __name__ == "__main__":
    verify()
