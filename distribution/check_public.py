"""Download the pinned Motion release anonymously without executing any downloaded code."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from http.client import IncompleteRead
import json
from pathlib import Path
import time
from urllib.error import URLError
from urllib.request import Request, urlopen
from zipfile import ZipFile

from verify_release import digest, require, verify, verify_index

HUB = "https://huggingface.co/"
REPO = "Kai9987kai/SONAPSE-AXIOM-Motion"
REV = "af3394a82a11d0cb2b79bc74cd45cc8e311f3376"
PIN = "15667e584cd3ec175b7f76c7af1d59054d440c42fe6174e0e0b38d5262aa0dfe"
HERE = Path(__file__).resolve().parent


def get(relative, limit):
    request = Request(HUB + relative, headers={"User-Agent": "SONAPSE-AXIOM-Motion-verification",
                                              "Accept-Encoding": "identity"})
    for attempt in range(4):
        try:
            with urlopen(request, timeout=120) as response:
                require(response.status == 200, relative)
                data = response.read(limit + 1)
                require(len(data) <= limit, relative)
                if len(data) < int(response.headers.get("Content-Length", 0)):
                    raise ConnectionError("Short response")
                return data
        except (URLError, IncompleteRead, ConnectionError, TimeoutError):
            if attempt == 3:
                raise ConnectionError("Failed to fetch " + relative) from None
            time.sleep(2 ** attempt)


def check_source(path, inventory, revision):
    data = json.loads(inventory.read_bytes())
    require(data["revision"] == revision, "Wrong source revision")
    files = data["files"]
    with ZipFile(path) as z:
        require(z.comment.decode() == revision, "Wrong ZIP revision")
        members = [m.filename for m in z.infolist() if not m.is_dir()]
        require(sorted(members) == sorted("SONAPSE-AXIOM/" + k for k in files), "Source member list")
        for name, info in files.items():
            require(digest(z.read("SONAPSE-AXIOM/" + name)) == info, name)
    return {"members": len(files), "unpacked_bytes": sum(v["bytes"] for v in files.values())}


def download(out):
    raw = (HERE / "release-index.json").read_bytes()
    files = verify_index(raw, PIN, "release")
    index = json.loads(raw)
    require(index["repository"] == REPO, "Repository mismatch")
    files["release-index.json"] = digest(raw)
    details = json.loads(get("api/models/" + REPO + "/revision/" + REV + "?blobs=true", 1_000_000))
    require(details["sha"] == REV and not details["private"] and not details.get("gated"),
            "Release not accessible")
    remote = {r["rfilename"]: r for r in details["siblings"] if r["rfilename"] != ".gitattributes"}
    require(remote.keys() == files.keys(), "Public file set differs")
    for name, meta in remote.items():
        require(files[name]["bytes"] == meta["size"], name)
        if meta.get("lfs"):
            require(files[name]["sha256"] == meta["lfs"]["sha256"], name)
    out.mkdir(parents=True, exist_ok=False)

    def fetch(name):
        path = out / name
        expected = files[name]
        data = get(REPO + "/resolve/" + REV + "/" + name, expected["bytes"])
        require(digest(data) == expected, name)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as fp:
            fp.write(data)
        return name

    with ThreadPoolExecutor(max_workers=4) as pool:
        for i, name in enumerate(pool.map(fetch, sorted(files)), 1):
            if i % 10 == 0 or i == len(files):
                print(i, "/", len(files), name, flush=True)
    verify(out, PIN)
    kit = verify(out / "SONAPSE-AXIOM-CPU-kit.zip", files["kit-index.json"]["sha256"])
    source = check_source(out / index["source_archive"], out / "source/github-main.json",
                          index["git_commit"])
    require(source["members"] == index["source_files"], "Source count")
    return {"format": "axiom-release-downloads-v1", "repository": REPO, "revision": REV,
            "git_commit": index["git_commit"], "index": digest(raw),
            "scope": "Anonymous HTTPS GET of every authored file at the specified revision. "
                     "SHA-256 and length matched the GitHub release index. Hub .gitattributes excluded.",
            "files": len(files), "bytes": sum(v["bytes"] for v in files.values()),
            "source": source, "kit": kit, "utc": datetime.now(timezone.utc).isoformat()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_directory", type=Path, help="new directory, about 98 MB")
    parser.add_argument("--record", type=Path, help="optional fresh JSON path")
    args = parser.parse_args()
    if args.output_directory.exists() or (args.record and args.record.exists()):
        parser.error("choose fresh paths")
    report = json.dumps(download(args.output_directory), sort_keys=True, indent=2) + "\n"
    print(report, end="")
    if args.record:
        with args.record.open("x", encoding="utf-8", newline="\n") as fp:
            fp.write(report)
