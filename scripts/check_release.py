"""Re-run finite checks and native substitution from an isolated Windows archive extraction."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
import zipfile

PROBE = """
import json
from pathlib import Path
import sys
import numpy as np
from axiom.auditing import check_trace, exhaust, verify_package
from axiom.quantisation import load
from axiom.router import Router
from axiom.runtime import Native, ROOT
from datasets import load as read, digest

folder = ROOT / "exports" / "AXIOM-NANO"
assert ROOT == Path.cwd()
assert verify_package(folder)["ok"]
report = json.loads((ROOT / "reports" / "pilot" / "receipt.json").read_text())
tasks = read("composition", report["config"]["eval"])
assert digest(tasks) == report["dataset"]["evaluation_hashes"]["composition"]
path = folder / "decoder.axm"
decoder = load(path)
runtime = Native(ROOT / "runtime" / "axiom.dll")
reference = Router(decoder, "A11")
packed = np.memmap(path, dtype=np.uint8, mode="r")

class NativeAdapter:
    parameters = decoder.parameters
    b1, b2 = decoder.b1, decoder.b2
    def __call__(self, observation):
        return runtime.scores(packed, observation[None])[0]

native = Router(NativeAdapter(), "A11")
count = 0
for t in tasks:
    a = reference.run(t.sensor, t.values, detail=True)
    b = native.run(t.sensor, t.values, detail=True)
    assert check_trace(a, reference.enabled) and check_trace(b, native.enabled)
    assert (a.answer, a.operations) == (b.answer, b.operations)
    count += a.answer == t.answer
first = report["config"]["seeds"][0]
expected = next(row["correct"] for row in report["rows"] if row["variant"] == "A11"
                and row["seed"] == first and row["split"] == "composition")
assert count == expected
assert exhaust()["ok"]
packed._mmap.close()
if sys.platform == "win32":
    from _ctypes import FreeLibrary
    FreeLibrary(runtime.lib._handle)
print(json.dumps({"replayed_tasks": len(tasks), "correct": count, "matches_report": True,
                  "native_action_mismatches": 0, "input_cases_checked": exhaust()["operand_cases"]}))
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exports", type=Path, default=Path("exports"))
    args = parser.parse_args()
    manifest = json.loads((args.exports / "release-manifest.json").read_text())
    archive = args.exports / "SONAPSE-AXIOM-nano-windows-x64.zip"
    if hashlib.sha256(archive.read_bytes()).hexdigest() != manifest["windows_archive"]["sha256"]:
        raise ValueError("release archive hash mismatch")
    temp = TemporaryDirectory(prefix="axiom-release-")
    try:
        with zipfile.ZipFile(archive) as z:
            if z.testzip() is not None:
                raise ValueError("malformed archive")
            for entry in z.infolist():
                relative = Path(entry.filename)
                if relative.is_absolute() or relative.drive or ".." in relative.parts:
                    raise ValueError("invalid archive member")
            for name, expected in manifest.get("supplementary_runtimes", {}).items():
                binary = z.read("runtime/" + name)
                if expected != {"bytes": len(binary), "sha256": hashlib.sha256(binary).hexdigest()}:
                    raise ValueError("invalid supplementary runtime digest")
            z.extractall(temp.name)
        subprocess.run([sys.executable, "-E", "-c", PROBE], check=True, cwd=temp.name, timeout=30)
    finally:
        for attempt in range(6):
            try:
                temp.cleanup()
                break
            except PermissionError:
                if attempt == 5:
                    raise
                time.sleep(0.2)


if __name__ == "__main__":
    main()
