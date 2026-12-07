# Reproduction guide

Run commands in the SONAPSE-AXIOM checkout. Python 3.10+ and NumPy run inference and the dashboard. Training requires CPU PyTorch. Pytest and Playwright are optional checks. The bounded native kernel builds with GCC or Clang and uses IEEE 754 binary32. The command-line tool is available in-place via `python -m axiom`.

```powershell
python -m pip install -e ".[train,test]"
python -m pytest -q
python -m axiom audit
python -m axiom audit exports/AXIOM-NANO
python -m axiom serve --port 8788
```

Open `http://127.0.0.1:8788`. The dashboard runs on loopback and uses local files. No installation is needed on a machine with the listed dependencies already available.

## CPU campaign

```powershell
python -m axiom benchmark --profile smoke --output reports/smoke-local --cc C:/msys64/ucrt64/bin/gcc.exe
python -m axiom benchmark --profile pilot --output reports/pilot-local --cc C:/msys64/ucrt64/bin/gcc.exe
python -m axiom benchmark --profile full --output reports/full-local --cc C:/msys64/ucrt64/bin/gcc.exe
```

Provide a compiler on your machine, or omit `--cc` for a Python-only campaign. The C99 receipt includes native action checks and the disk experiment. Default configs are versioned in `configs/`. Each run refuses to reuse a nonempty output directory. Training checkpoint writes are atomic and enforce a 100 MB free disk floor. Inference checkpoints can be reloaded. Interrupted optimizer-state continuation is outside this release's support.

```powershell
python -m experiments.mechanisms research reports/pilot/seed-11/decoder.npz reports/replay-mechanisms.json
python -m experiments.adaptation --output reports/replay-adaptation
python -m experiments.matched_compute --output reports/replay-compute.json
python -m experiments.native_graph --output reports/replay-graph --cc C:/msys64/ucrt64/bin/gcc.exe
python -m scripts.check_receipts reports/pilot --retrain
python scripts/check_release.py
python scripts/check_dashboard.py --browser "C:/Program Files/Google/Chrome/Application/chrome.exe"
```

For the optional networked upstream audit, run the following. It fetches pinned revisions or metadata within declared bounds. The main inference and benchmarks have no network dependency after installing packages.

```powershell
python scripts/audit_upstream.py --output research/upstream-local.json
python scripts/reproduce_upstream.py reports/replay-upstream.json
python -m experiments.lexical --output reports/replay-lexical.json
python -m experiments.topology --output reports/replay-topology.json
python scripts/reproduce_ascent.py --cc C:/msys64/ucrt64/bin/gcc.exe --output reports/replay-ascent.json
```

Compare frozen dataset digests, predictions aggregated per split, package digests and parity counts. Runtime timings, RSS, page faults, hardware fields and some serialized training checkpoint digests are host-specific. Mathematical and deployment checks are run against the bundled seed-11 artifact in addition to replaying the source. An outside reproduction remains open.

The bundled pilot and full campaigns launched at core revision `869c834b72e01dd239214800cdaeed5f9a73f243`. The original recorder captured the workspace revision at the end. The full receipt therefore reports `a02548e`, the later workbench and packaging commit. New runs capture source hashes and revision before training. The evidence files preserve the original receipts and checkpoint digests.

The archive includes a standalone ARM64 C99 decoder. It takes a packed model path and reads a whitespace-separated stream of 16 floats per observation, writing four logits per observation. Rebuild and check it on Windows ARM64 with Zig installed in the Python environment.

```powershell
python -m scripts.verify_native_cli --target arm64 --output reports/replay-arm64
```
