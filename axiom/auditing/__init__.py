"""Independent manifest, tensor and finite circuit inspection."""
from itertools import product
from pathlib import Path
import hashlib
import json
import numpy as np
from axiom.compiler import SYMBOLS, bits_of, compile_program, from_bits, reference
from axiom.quantisation import load

SCHEMA = "sonapse-axiom-package-v1"
FILES = {"decoder.axm", "contract.json"}


def hash_file(path):
    with Path(path).open("rb") as file:
        h = hashlib.sha256()
        for chunk in iter(lambda: file.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def write_manifest(folder):
    folder = Path(folder)
    manifest = {"schema": SCHEMA,
                "assets": {name: {"sha256": hash_file(folder / name),
                                  "bytes": (folder / name).stat().st_size}
                           for name in sorted(FILES)}}
    path = folder / "manifest.json"
    path.write_text(json.dumps(manifest, separators=(",", ":"), sort_keys=True) + "\n",
                    encoding="utf-8", newline="\r\n")
    return sum((folder / name).stat().st_size for name in FILES | {"manifest.json"})


def contract(variant="A11"):
    from axiom.connectome import Connectome
    from axiom.router import VARIANTS
    return {"architecture": variant, "sensor": [16, 4], "integer_width": 3,
            "operators": list(SYMBOLS), "modules": sorted(VARIANTS[variant]),
            "topology": Connectome().describe(), "observed_only": True,
            "compiler": "AXIOM restricted Boolean lowering v1"}


def verify_package(folder):
    folder = Path(folder)
    try:
        manifest_file = folder / "manifest.json"
        if manifest_file.stat().st_size > 8192 or manifest_file.is_symlink():
            raise ValueError("invalid manifest file")
        manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
        if set(manifest) != {"schema", "assets"} or manifest["schema"] != SCHEMA or set(manifest["assets"]) != FILES:
            raise ValueError("invalid manifest schema or asset list")
        for name, expected in manifest["assets"].items():
            path = folder / name
            if path.is_symlink() or path.stat().st_size > 16384:
                raise ValueError(f"invalid asset {name}")
            if expected != {"bytes": path.stat().st_size, "sha256": hash_file(path)}:
                raise ValueError(f"integrity mismatch for {name}")
        configuration = json.loads((folder / "contract.json").read_text(encoding="utf-8"))
        if configuration != contract():
            raise ValueError("unexpected module or topology contract")
        known = FILES | {"manifest.json", "README.md"}
        if extras := {p.name for p in folder.iterdir()} - known:
            raise ValueError(f"unregistered package files: {sorted(extras)}")
        decoder = load(folder / "decoder.axm")
    except (OSError, ValueError, KeyError, TypeError) as error:
        return {"ok": False, "failure": str(error)}
    tensors = {name: {"shape": list(x.shape), "min": float(x.min()), "max": float(x.max()),
                      "zero": int(np.count_nonzero(x == 0))}
               for name, x in vars(decoder).items()}
    return {"ok": True, "manifest": manifest, "weights": tensors, "contract": configuration}


def exhaust(width=3, max_steps=2):
    if not 1 <= width <= 4 or not 1 <= max_steps <= 2:
        raise ValueError("bounded audit supports widths 1–4 and at most two steps")
    audited, failures = [], []
    for length in range(1, max_steps + 1):
        operands = np.asarray(list(product(range(1 << width), repeat=length + 1)))
        bits = bits_of(operands, width).reshape(len(operands), -1)
        for operations in product(SYMBOLS, repeat=length):
            circuit = compile_program(operations, width)
            expected = np.asarray([reference(operations, x, width) for x in operands])
            for mode in ("boolean", "threshold", "int8", "soft"):
                observed = from_bits(circuit(bits, mode) >= 0.5)
                different = np.flatnonzero(observed != expected)
                if len(different):
                    failures.append({"operations": operations, "mode": mode,
                                     "first_operand_tuple": operands[different[0]].tolist(),
                                     "disagree": len(different)})
            audited.append({"operations": operations, "inputs": len(operands),
                            "gates": len(circuit.nodes), "depth": circuit.describe()["depth"]})
    return {"ok": not failures, "scope": "exhaustive unsigned modular word programs",
            "width": width, "max_steps": max_steps, "programs": audited,
            "operand_cases": sum(x["inputs"] for x in audited), "failures": failures}


def check_trace(decision, enabled):
    """Check declared execution events and stage order in a supplied trace."""
    execution = {"compiler", "software", "default"}
    records = decision.records
    return bool(records and records[-1]["module"] in execution
                and all(r["module"] in set(enabled) | {"default"} and r["work"] >= 0 for r in records)
                and sum(r["work"] for r in records) == decision.work)
