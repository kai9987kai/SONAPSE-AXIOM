"""Bounded, read-only upstream inventory. No weights or datasets are downloaded."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import urllib.error
import urllib.request

OWNER = "kai9987kai"
NAMES = """SONAPSE-central SUPERMIX-central supermix-dataproject SONAPSE-PICO SONAPSE-PICO2
SONAPSE-PICO-ASCENT SONAPSE-PLATONIC SONAPSE-MICROLEX SONAPSE-SUPERMIX-PROMETHEAN
SONAPSE-RECURSION SONAPSE-MORPHOGENESIS SONAPSE-ONEIRIS SONAPSE-NEXUS
SONAPSE-NEXUS-Dashboard NEXUS-Local-Workspace SONAPSE-CONNECTOME SONAPSE-FRACTAL
NEUROWEAVE-LAB NEUROWEAVE-ANALOG Supermix-Poseidon supermix-archimedes
Supermix-Tether Supermix-expanse SONAPSE-CONFLUENCE CausalScope""".split()
KEYWORDS = ("q-labs", "q labs", "plato", "ai village", "int4", "ego-consensus", "bias",
            "wordnet", "c99", "license", "receipt", "reproduc", "benchmark", "connectome")
SKIP_SUFFIXES = (".bin", ".pt", ".pth", ".pico", ".pico2", ".safetensors")


def fetch(url):
    request = urllib.request.Request(url, headers={"User-Agent": "SONAPSE-AXIOM-research"})
    with urllib.request.urlopen(request, timeout=12) as response:
        data = response.read(4_000_001)
        if len(data) > 4_000_000:
            raise ValueError("response exceeds audit limit")
        return data


def safe_json(url):
    try:
        return json.loads(fetch(url))
    except (OSError, ValueError) as exc:
        return {"error": str(exc)}


def audit(item):
    name, meta = item
    url = f"https://github.com/{OWNER}/{name}"
    record = {"name": name, "url": url}
    if meta is None:
        record["status"] = "absent from authenticated owner inventory"
        return record
    record.update(branch=meta["defaultBranchRef"]["name"], visibility=meta["visibility"],
                  github_license=(meta.get("licenseInfo") or {}).get("spdxId"))
    result = subprocess.run(["git", "ls-remote", url + ".git", "refs/heads/" + record["branch"]],
                            capture_output=True, text=True, timeout=30, check=False)
    if not result.stdout.strip():
        record["status"] = "revision probe failed"
        return record
    revision = result.stdout.split()[0]
    record.update(revision=revision, status="revision verified")
    if record["visibility"] != "PUBLIC":
        return record
    root = f"https://raw.githubusercontent.com/{OWNER}/{name}/{revision}/"
    for file in ("README.md", "LICENSE", "LICENSE.md"):
        try:
            data = fetch(root + file)
        except (OSError, ValueError):
            continue
        body = data.decode("utf-8", errors="replace")
        record[file] = {"url": root + file, "sha256": hashlib.sha256(data).hexdigest(),
                        "bytes": len(data), "first_lines": body.splitlines()[:6]}
        if file == "README.md":
            record[file]["evidence_lines"] = [
                {"line": i, "text": line[:260]} for i, line in enumerate(body.splitlines(), 1)
                if any(key in line.lower() for key in KEYWORDS)
            ][:28]
        else:
            break
    tree_url = f"https://api.github.com/repos/{OWNER}/{name}/git/trees/{revision}?recursive=1"
    tree = safe_json(tree_url)
    paths = [x["path"] for x in tree.get("tree", []) if x["type"] == "blob"]
    record["tree"] = {"truncated": tree.get("truncated"), "files": len(paths),
                      "error": tree.get("error"), "candidate_paths": [
        path for path in paths if not path.endswith(SKIP_SUFFIXES)
        and any(key in path.lower() for key in KEYWORDS + ("quant", "native", "parity", "schema"))
    ][:25]}
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("research/upstream.json"))
    args = parser.parse_args()
    data = subprocess.check_output(["gh", "repo", "list", OWNER, "--limit", "300",
                                    "--json", "name,defaultBranchRef,licenseInfo,url,visibility"])
    repos = {item["name"].lower(): item for item in json.loads(data)}
    with ThreadPoolExecutor(max_workers=8) as pool:
        github = list(pool.map(audit, [(name, repos.get(name.lower())) for name in NAMES]))
    hf = {}
    for kind in ("models", "datasets"):
        items = safe_json(f"https://huggingface.co/api/{kind}?author=Kai9987kai&limit=200&full=true")
        if isinstance(items, list):
            hf[kind] = {"listed": len(items), "relevant": [
                {k: item.get(k) for k in ("id", "sha", "tags", "lastModified")}
                for item in items if any(x in item["id"].lower() for x in
                                         ("pico", "connectome", "supermix", "sonapse", "causal", "plato"))
            ]}
        else:
            hf[kind] = items
    receipt = {"observed_utc": datetime.now(timezone.utc).isoformat(),
               "github": github, "huggingface": hf}
    args.output.write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
