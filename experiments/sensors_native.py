"""Rebuild and audit complete speech + visual inference, including uncertain ordering."""
import argparse
from functools import lru_cache
from hashlib import sha256
import os
from pathlib import Path
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from axiom.auditing import hash_file
from axiom.compiler.binding import execute_shared, fuse
from axiom.quantisation import speech, glyph
from axiom.router.alignment import combine, answers
from axiom.runtime import ROOT
from axiom.runtime.sensors import KEYS, pair
from datasets.utterances import corpus
from datasets.handwriting import population
from experiments.binding import world_table
from experiments.lab_native import FLAGS, cli, machine
from experiments.evidence import provenance, read, space, write

NATIVE = ["native/c99/" + k + ".c" for k in ("sensors_cli", "glyph", "voice", "orbits", "parallel")]
SOURCES = NATIVE + ["native/c99/orbits.h", "axiom/learning/speech.py", "axiom/learning/glyph.py",
    "axiom/runtime/sensors.py", "axiom/quantisation/glyph.py", "axiom/quantisation/speech.py",
    "axiom/compiler/binding.py", "axiom/router/alignment.py", "datasets/utterances.py",
    "datasets/handwriting.py", "experiments/binding.py", "experiments/lab_native.py",
    "experiments/sensors_native.py", "reports/binding-v1/receipt.json", "reports/alignment-v1/receipt.json"]
BIND = ROOT/"reports/binding-v1"
ORBIT = ROOT/"reports/alignment-v1"
EXPORTS = ROOT/"exports"
TOLERANCE = 5e-5


def build(cc, exe, arm=False):
    with TemporaryDirectory(prefix="axs-cc-") as tmp:
        env = dict(os.environ, ZIG_GLOBAL_CACHE_DIR=tmp, ZIG_LOCAL_CACHE_DIR=tmp)
        cmd = [str(cc)]
        flags = list(FLAGS)
        if arm:
            cmd = [sys.executable, "-m", "ziglang", "cc", "-target", "aarch64-windows-gnu"]
        else:
            if Path(cc).is_file():
                cmd = [str(Path(cc).resolve())]
                env["PATH"] = str(Path(cc).resolve().parent) + os.pathsep + env.get("PATH", "")
            if os.name == "nt":
                flags.append("-Wl,--no-insert-timestamp")
        version = subprocess.check_output([*cmd, "--version"], env=env, text=True, timeout=30).splitlines()[0]
        binary = Path(tmp)/exe.name
        subprocess.run([*cmd, *flags, *(str(ROOT/s) for s in NATIVE), "-lm", "-o", str(binary)],
                       cwd=tmp, env=env, check=True, timeout=540)
        with exe.open("xb") as f:
            f.write(binary.read_bytes())
        if os.name != "nt":
            exe.chmod(0o755)
    return {"compiler": version, "flags": flags}


def paths(key, root=EXPORTS):
    return (root/f"AXIOM-VOICE-{key}/voice.axs",
            root/("AXIOM-GLYPH" if key == "0123" else f"AXIOM-GLYPH-{key}")/"glyph.axg")


def line(row):
    return " ".join(map(str, row))


@lru_cache(maxsize=2)
def sensor_rows(key):
    rows, _, _ = corpus(int(key[0]), False)
    counts, _, _ = population(list(map(int, key)), train=False)
    voices = [" ".join(format(float(t), ".9g") for t in row) for row in rows]
    images = [line(row) for row in counts]
    return voices, images


def packet(key, cases, layout, visual="visual_ids", count=None):
    voices, images = sensor_rows(key)
    prefix = line(layout)
    return "".join(" ".join([prefix, line(x), *(voices[i] for i in a), *(images[i] for i in b)]) + "\n"
        for x, a, b in zip(cases["x"][:count], cases["voice_ids"][:count], cases[visual][:count]))


def checked(path, expected):
    if hash_file(path) != expected:
        raise ValueError("unexpected fixture")
    with np.load(path, allow_pickle=False) as f:
        return dict(f)


def check_choices(data, saved, truth):
    if not np.isfinite(data).all() or not np.array_equal(data[:, 0], saved):
        bad = np.flatnonzero(data[:, 0] != saved)
        raise ArithmeticError(f"unexpected actions at {len(bad)} rows, first {bad[:10]}")
    return {"cases": len(data), "mismatches": 0, "correct": int((saved == truth).sum()),
            "choice_sha256": sha256(saved.astype("u1").tobytes()).hexdigest()}


def evaluate(exe, key, root=EXPORTS):
    first = int(key[0])
    speech_bytes, visual_bytes = pair(key, root)
    paths_ = paths(key, root)
    bind, orbit = read(BIND/"receipt.json"), read(ORBIT/"receipt.json")
    model = {"seed": 211, "voice": sha256(speech_bytes).hexdigest(), "visual": sha256(visual_bytes).hexdigest()}
    if any(model != r["groups"][key]["population"]["models"][0] for r in (bind, orbit)):
        raise ValueError("wrong pairing")
    x, y, _ = corpus(first, False)
    a = speech.decode(speech_bytes).probabilities(x)
    images = population(list(map(int, key)), train=False)[0]
    b = glyph.decode(visual_bytes).probabilities(images)
    raw = cli(exe, ["voice", paths_[0]], "\n".join(sensor_rows(key)[0]) + "\n")
    out = np.fromstring(raw, sep=" ").reshape(-1, 5)
    voice = check_choices(out, first+a.argmax(1), first+y)
    voice["max_abs_error"] = float(np.abs(out[:, 1:]-a).max())
    if voice["max_abs_error"] > TOLERANCE:
        raise ArithmeticError("voice probability discrepancy")
    a, b = .99*a + .0025, .99*b + .0025
    control, uncertain = {}, {}
    for name, layout in bind["config"]["layouts"].items():
        file = BIND / f"{key}-{name}.npz"
        cases = checked(file, bind["archive_sha256"][file.name])
        stream = packet(key, cases, layout)
        values = np.fromstring(cli(exe, ["bind", *paths_], stream), sep=" ").reshape(-1, 4)
        expected = cases["predictions"][0, bind["methods"].index("shared_fused")]
        row = check_choices(values, expected, cases["truth"])
        ref = execute_shared(fuse(a[cases["voice_ids"]], b[cases["visual_ids"]]), cases["x"], layout)
        ordered = np.sort(ref, axis=1)
        violation = max(0., float((values[:, 2]-ordered[:, -1]).max()),
                        float((ordered[:, -2]-values[:, 3]).max()))
        if (violation > TOLERANCE or not np.isin(values[:, 1], [0, 1, 2]).all()
                or (values[:, 2] + TOLERANCE < values[:, 3]).any()):
            raise ArithmeticError("invalid decision evidence")
        row["max_bound_slack_required"] = violation
        row["routes"] = np.bincount(values[:, 1].astype(int), minlength=3).tolist()
        control[name] = row
    data = checked(ORBIT / f"{key}.npz", orbit["groups"][key]["archive_sha256"])
    layout = orbit["config"]["layout"]
    table = world_table(data["x"], layout)
    for i, name in enumerate(orbit["config"]["regimes"]):
        field = name if i else "visual_ids"
        stream = packet(key, data, layout, field)
        out = np.fromstring(cli(exe, ["orbit", *paths_], stream), sep=" ").reshape(-1, 13)
        expected = data["predictions"][0, i, orbit["methods"].index("mixture")]
        row = check_choices(out, expected, data["truth"])
        d, belief = combine(a[data["voice_ids"]], b[data[field]])
        ref = answers(d["mixture"], table)
        row["max_regime_error"] = float(np.abs(out[:, 1:5] - belief).max())
        row["max_answer_error"] = float(np.abs(out[:, 5:] - ref).max())
        if (max(row["max_regime_error"], row["max_answer_error"]) > TOLERANCE
                or not np.allclose(out[:, 5:].sum(1), 1, rtol=0, atol=1e-11)
                or not np.allclose(out[:, 1:5].sum(1), 1, rtol=0, atol=1e-11)):
            raise ArithmeticError("orbit posterior mismatch")
        uncertain[name] = row
    return {"model": model, "voice": voice, "bind": control, "orbit": uncertain}


def malformed(exe):
    voice, glyph_path = paths("0123")
    sample = sensor_rows("0123")[0][0]
    with TemporaryDirectory(prefix="axs-neg-") as directory:
        path = Path(directory)/"invalid.axs"
        r = voice.read_bytes()
        invalid = [r[:7], r+b"!", b"AXG1"+r[4:], r[:4]+b"\2"+r[5:], r[:5]+b"\3"+r[6:],
                   r[:1032]+b"\x80"+r[1033:], r[:-1]+b"\x80"]
        for i in (8, 424, 840, 936, 3528, 3544):
            invalid.append(r[:i]+struct.pack("<f", float("nan"))+r[i+4:])
        for i in (424, 840, 3528):
            invalid.append(r[:i]+bytes(4)+r[i+4:])
        for v in invalid:
            path.write_bytes(v)
            cli(exe, ["voice", path], invalid=True)
        rows = ["1", sample+" 1", sample+"a", "nan", "0 "*103+"33", "0 "*103+"1e100",
                " "*32769+sample, sample+"\0"+"1", "0 "*103+"1.3.1", "0 "*103+"1e-9999"]
        for row in rows:
            cli(exe, ["voice", voice], row, invalid=True)
        cli(exe, ["bind", voice, glyph_path], "4 0 0", invalid=True)
        cli(exe, ["orbit", voice, glyph_path], "0 "*16+"8", invalid=True)
        cli(exe, ["bind", voice, voice], invalid=True)
        cli(exe, ["voice", glyph_path], invalid=True)
        return len(invalid) + len(rows) + 4


def verify(exe):
    results = {}
    for key in KEYS:
        results[key] = evaluate(exe, key)
        print(exe.name, key, "checked", flush=True)
    return {"file": exe.name, "machine": machine(exe), "bytes": exe.stat().st_size, "sha256": hash_file(exe),
            "alphabets": results, "invalid_rejected": malformed(exe)}


def run(output, cc="gcc", arm64=False, check=False):
    start = perf_counter()
    if check:
        report = read(output/"receipt.json")
        for row in report["verified"]:
            if row["file"] not in ("axiom-sensors.exe", "axiom-sensors-arm64.exe", "axiom-sensors"):
                raise ValueError("unknown executable")
            exe = output/row["file"]
            if exe.is_symlink() or hash_file(exe) != row["sha256"] or verify(exe) != row:
                raise ValueError("sensors replay mismatch")
    else:
        space(ROOT)
        output.mkdir(parents=True, exist_ok=False)
        if arm64 and os.name != "nt":
            raise ValueError("ARM64 replay requires compatible Windows host")
        compilers, verified = [], []
        for cross in ([False, True] if arm64 else [False]):
            exe = output / ("axiom-sensors-arm64.exe" if cross else
                            "axiom-sensors.exe" if os.name == "nt" else "axiom-sensors")
            compilers.append(build(cc, exe, cross))
            if cross and machine(exe) != "arm64":
                raise ValueError("wrong target")
            verified.append(verify(exe))
        report = {"protocol": "axiom-native-sensors-v1", "verified": verified,
                  "tolerance": TOLERANCE, "seconds": perf_counter()-start,
                  "compilers": compilers, "source": provenance(SOURCES)}
        write(output/"receipt.json", report)
    print("verified", [(r["machine"], r["bytes"]) for r in report["verified"]])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cc", default="gcc")
    p.add_argument("--arm64", action="store_true")
    p.add_argument("--check", action="store_true")
    p.add_argument("--output", type=Path, required=True)
    run(**vars(p.parse_args()))
