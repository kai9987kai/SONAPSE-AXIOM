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

## Native motion and paired replay

For the latest motion work use a checkout of `codex/outcome-learning`. The Hub snapshots contain the earlier model experiments. No new model is needed. Save the [offline comparison](https://raw.githubusercontent.com/kai9987kai/SONAPSE-AXIOM/0d2fb47571a64c4240d8093c77201217109d9baa/exports/SONAPSE-AXIOM-deliveries.html) as `SONAPSE-AXIOM-deliveries.html` and open the saved file. It includes the full CSV and three 128-trip recordings under both schedules. No server is required. For native inference, [download the Windows package](https://raw.githubusercontent.com/kai9987kai/SONAPSE-AXIOM/64a0dd689f5dc961276d24058b19ce3343ad4e6e/exports/SONAPSE-AXIOM-motion-windows.zip), compare its SHA-256 with `3a7e7e949fc361f5dd36da3bdef79a0aad8fd79bed6c52ef83f7367591df853f` and follow the [packet and map examples](docs/NATIVE_MOTION.md). The programs are unsigned.

### Recalculate a pair of streams

Use Python with NumPy in the source tree. Each output directory must be new. The following commands open at the positions of the two return disagreements, plus the first illustrated rescue.

```powershell
python -m scripts.route_stream 142 --digits 6789 --trip 94 --output build/trip-18142
python -m scripts.route_stream 122 --digits 6789 --trip 110 --schedule independent --output build/trip-15598
python -m scripts.route_stream 1 --digits 0123 --trip 49 --output build/trip-49
```

Open `replay.html` in any of the three directories. Choose a wiring schedule, motion policy and trip. Use 1–160 for the stream and 1–128 for the starting position. The global trip number is `128 × (stream − 1) + position`. Both schedules use the same requests and boards. The Python runner regenerates all 256 predictions sequentially, resetting each schedule to 154. It checks all 2,048 paths against the archive. The HTML file uses recorded predictions and repeats motion in JavaScript.

`stream.json` includes the scores, requested words and SHA-256 digests. `drift.txt` and `independent.txt` contain the feature packets. `boards.axn` contains the shared boards. Compare native output with the corresponding `.predictions` and `.routes` files after normalising line endings. For the first command above use the following example from the checkout, with the extracted Windows bundle in `build/motion`. Review the executables before opting in. Check the exit status of each command. Replace the two executable names with the `-arm64.exe` versions on ARM64.

```powershell
$run = "build/trip-18142"
$model = "build/motion/models/AXIOM-GATE-6789"
$orders = Get-Content "$run/drift.txt" | & "build/motion/bin/axiom-gate.exe" "$model/model.axf" "$model/rank.exg" 154 128
if ($LASTEXITCODE -ne 0) { throw "Prediction failed" }
$paths = $orders | & "build/motion/bin/axiom-route.exe" all "$run/boards.axn"
if ($LASTEXITCODE -ne 0) { throw "Motion failed" }
if (($orders -join "`n") -cne ((Get-Content "$run/drift.predictions") -join "`n")) { throw "Different orders" }
if (($paths -join "`n") -cne ((Get-Content "$run/drift.routes") -join "`n")) { throw "Different paths" }
```

### Verify the study

The first command below checks study membership, earlier sources, both motion recounts, contact witnesses, [all deployment rows](reports/route-results-v1/streams.csv), the paired HTML files and the native ZIP. It runs no Windows programs. Add `--git` from a full clone to reconstruct the inventory from the recorded revision. The default verifies recorded JavaScript and Windows results. The corresponding live reruns are opt-in.

```powershell
python -m scripts.check_navigation
python -m scripts.check_navigation --arch both --js --record ../navigation-check.json
python -m scripts.check_navigation --full --cc gcc --tests --arch both --js --list
```

`--arch` runs the packaged native examples and an end-to-end sample, with `x64`, `arm64` or `both`. The last option needs Windows ARM64 with x64 support. `--js` requires Node and checks a batch of 1,024 missions per input mode. Remove `--list` on the final line to regenerate all Python trajectories, compare to freshly built C99, run the tests, exercise every deployed Windows path and run the full JavaScript solver. This can take hours on a laptop. Omit optional dependencies and their flags as needed. The evidence files are read-only. Supply a fresh name for each `--record` output.

To run individual checks, use `python -m scripts.route_report --check`, `python -m scripts.stream_samples --check`, `python -m scripts.deployment_report --check`, `python -m scripts.package_motion --check` and `python -m experiments.route_parity --arch both --check`. The last one executes both native programs on both targets. The JavaScript checks are `python -m docs.verification.check_route_js --phase assigned` and `python -m docs.verification.check_route_js --phase neural`. The phase names identify where the orders came from. Node does not run the neural networks.

### Verify the interfaces

With Git, the training and test extras, Playwright and installed Chrome, run the commands below from a trusted checkout. The first checks the current commit in a temporary Git archive, launches a separate loopback server on an OS-assigned port, exercises all seven workbenches, runs one bounded smoke training and verifies byte preservation. The second checks the self-contained deployment report including its four downloads and rejection of a duplicate stream. Supply local browser paths as appropriate.

```powershell
$chrome = "C:/Program Files/Google/Chrome/Application/chrome.exe"
python -m docs.verification.check_workbenches --browser $chrome --tests --train --record ../workbenches.json
python -m docs.verification.check_delivery_ui --browser $chrome
```

## Contact lab

Use the current GitHub branch. The [second navigation study](research/CONTACT_RESULTS.md) postdates the EXG1 model archive. Python and NumPy suffice for the reports and server. The syntax below is for a C99 compiler named `gcc` on PATH. Omit both `--cc gcc` pairs for Python-only replay. All check commands are read-only on existing records.

```powershell
python -m scripts.contact_report --check
python -m scripts.contact_witnesses --check
python -m experiments.contact_checks --check --cc gcc
python -m experiments.contact --output reports/contact-v1 --check --cc gcc
python -m axiom.contact_lab --port 8806
```

The last command serves [Contact lab](http://127.0.0.1:8806/contacts) and all earlier workbenches. In a second terminal run `python scripts/check_contacts.py --browser "C:/Program Files/Google/Chrome/Application/chrome.exe"` with Playwright and local Chrome. For a console replay run `python -c "from axiom.contact_lab import replay; print(replay(320)['arms']['first']['witness'])"`. Expect label 19 at ticks 25, 29 and 33. The test compares eight regenerated action sequences with a pinned archive. The contact controls switch before their triggering action. Six moves switches after its triggering action.

The [raw index](reports/contact-v1/receipt.json) defines the column order for cases, policies and metrics. Shards hold 1,024 rows and use the same tick codes as Motion lab. Each mission includes the zero-based starting phase, gate period and a static shortest-distance bound. Replaying the full action sweep took about six minutes on the recorded machine. The additional [witness audit](scripts/contact_witnesses.py) independently recomputes labels from the original routes and checks hidden state only after the fact.

## Motion lab

Use the current GitHub branch. The earlier Hugging Face EXG1 snapshot contains the trained models used here. The [motion comparison](research/LOOP_RESULTS.md) is a later experiment on unchanged predictions. Its [data recount](scripts/loop_report.py) works with Python and NumPy only. The full check regenerates the 32,768 original benchmark maps of this study and 40,960 archived neural missions. Under `--cc` it builds an independent C99 implementation in a temporary directory. Its controller runs in a child process so Windows can release the mapped file. Omit `--cc gcc` to use only Python. Each recording command requires an unused output name.

```powershell
python -m scripts.check_motion
python -m scripts.check_motion --tests --full --cc gcc --record ../motion-local.json
python -m axiom.loop_lab --port 8805
```

The last command starts the server. Open [Motion lab](http://127.0.0.1:8805/loops). With Playwright and local Chrome installed, run `python scripts/check_loops.py --browser "C:/Program Files/Google/Chrome/Application/chrome.exe"` in a second terminal. To reproduce one path without a browser use `python -c "from axiom.loop_lab import replay; print(replay('fresh',14)['arms']['six']['trigger'])"`. The expected detection tick is 17.

The saved arrays group cases in chunks of 1,024. Each case row contains block or stream, side, world seed and four requested stations. The metric order is in the corresponding receipt. The last dimension of `tape` contains south, east, north, west, wait or collect as 0 through 5. Code 255 pads to 240 entries. Recorded mission numbers in the dashboard start at 1. Block and array indices start at 0. Current timing samples and native binary hashes can vary. The replay compares the actual input arrays, action sequences and outcomes.

## Reproduce the EXG1 addendum

To try the two released models without the research checkout, use the [60,854-byte NumPy ZIP](docs/GATE_NUMPY.md) or the [166,086-byte Windows archive](docs/GATE.md). To check these packages from a source tree, use the following commands.

```powershell
python -m scripts.package_gate_numpy --check
python -m scripts.package_gate --check
python -m docs.verification.check_numpy --check
```

The first command reconstructs the Python package and runs it in isolation against recorded decisions. The second checks the Windows archive without launching its binaries. The third runs the isolated Python application across 81,920 evaluation rows and compares its exact outputs to the recorded Python and Windows results. Use a few minutes for that replay. Inference, verification and the demonstrations never train on the supplied test packets.

To verify the file inventory and build the C99 commands from source, run the following commands on a trusted copy.

```powershell
python -m docs.verification.exchange_preflight
python docs/verification/rebuild_gate.py --cc C:/msys64/ucrt64/bin/gcc.exe --arm64 --record ../gate-local-build.json
```

The first command checks the original research index, the EX1 and EXG1 index and the additional verification files in the [preflight record](docs/verification/exchange-preflight.json). In a full Git clone, append `--git` to verify historical sources and compare the original model and report files with the recorded snapshot. A source ZIP lacks the Git objects needed for that additional step.

The second command extracts only C sources, model files and example data from the Windows ZIP. It compiles the programs and runs both example streams, every nonempty resumed suffix and a reset test. Omit `--arm64` on a Windows x64 machine. The dual build used an ARM64 Windows host with x64 support, MSYS2 UCRT64 GCC and the Python `ziglang` package. Use a fresh output path. The POSIX host option needs a local compiler and OpenSSL development files and remains untested. See the [recorded build](docs/verification/rebuilt-gate.json) for the exact flags and compiler versions.

Use this branch or the [EXG1 release](https://huggingface.co/Kai9987kai/SONAPSE-AXIOM-EXG1). Its Python packaging base remains 0.2.0. Run from source so relative paths resolve to the bundled datasets and evidence. The original 0.2 snapshot predates the new commands. Use the exact Python 3.12.10 and NumPy 2.4.3 environment for the recorded numeric comparisons. No remote API or further data download is required once the dependencies and archive are local.

```powershell
python -m scripts.check_exchange
python -m docs.verification.exchange_tables --check
python -m docs.verification.recovery --check
python -m axiom.gate serve --port 8804
```

The first command verifies the original index, historical source recovery and [69 new files](docs/verification/exchange-index.json), repeats the finite checks, independently recounts all 11 policies, and reconstructs both model and ZIP payloads. The next two check the CSV exports and retrospective switch analysis. The last command starts [Memory lab](http://127.0.0.1:8804/gate). For one packet see the [model README](exports/AXIOM-GATE-0123/README.md) and [native instructions](docs/GATE.md). The risk explorer is a [single offline HTML file](docs/verification/recovery-lab.html). Browser regression commands are `python scripts/check_gate.py` with the server running and `python -m docs.verification.check_recovery_ui`. Both accept `--browser` with an installed Chromium path.

### Retrain the rules and replay all new tests

```powershell
python -m scripts.check_exchange --full --tests --legacy --list
python -m scripts.check_exchange --full --tests --legacy --record ../exchange-replay.json
```

Choose a new record name for each run. Add `--native` only for a trusted Windows ARM64 distribution with x64 support. This exercises the shipped binaries for both architectures, including the earlier native suites with `--legacy`. The test option requires the training and test extras. Put GCC on PATH for the six optional compilation tests. The replay takes tens of minutes on the publication machine. The runner sets the three numerical thread counts to one. It reports before and after evidence integrity and preserves any failed jobs.

`--full` here regenerates the EX1 experiment, fits both families of rules on frozen recognisers and recreates the EXG1 worlds, actions, histories, outcomes and statistics. Use `python -m docs.verification.suite --full --native --retrain` separately to cover training of the original recognisers and earlier experiments. The historical index initially reports a missing historical server source. The [separate recovery check](docs/verification/check_history.py) verifies those exact bytes from the archived snapshot without importing it.

To rebuild just the Windows commands, use `python -m experiments.exg_native --output build/new-exg-native --arm64` in a new directory with GCC and Zig available. This builds and measures against the frozen predictions. The [compiler record](reports/exg-native-v1/build.json) pins flags and source digests. Rebuilding can change executable bytes with a different toolchain. To check the original unmodified distribution, use `python -m scripts.package_gate --check --execute both`. No native executable is needed for the default Python verifier.

## Verify a complete checkout or source archive

For the exact 0.2 distribution, [check the source ZIP or the complete Hub snapshot](docs/verification/README.md#published-release-02) first. Extract into a new directory and run the commands below in its `SONAPSE-AXIOM` folder. The [distribution record](docs/verification/distribution-check.json) covers the ZIP, offline suite, 153 tests and browser checks on the publication machine.

Use the **combined suite** for a new checkout. It runs the frozen research suite and the later decision, compact-package and history checks. Each optional `--record` target must be a fresh path. The output lists core checks separately from the supplement. The original index reports a source absent from Git history. Look for the final successful resolution of all 589 recorded references.

```powershell
python -m docs.verification.suite
python -m docs.verification.suite --full --retrain --record ../all-portable.json
```

Use `python -m docs.verification.suite --full --native --retrain --list` to review all 46 checks. On **Windows ARM64 with x64 compatibility**, only after trusting the distributed binaries, replace `--list` with `--record ../all-windows.json` to execute every check. To repeat only the supplemental checks on that host, use `python -m docs.verification.suite --supplement-only --native`. Unit tests, UI checks and rebuilding from source remain separate so they do not add a compiler or browser dependency to routine verification.

### Core suite and frozen measurements

The [two recorded passes](docs/verification/README.md#relating-the-runs-to-the-release) cover all 46 checks on one machine. They preserve the individual commands, return codes, output digests and timings. The core pass took about 55 minutes. Repeating it verifies the same data and protocols. It does not add independent training seeds or test subjects.

Keep the full directory tree, including `reports`, `datasets` and `exports`. An installed wheel by itself lacks those resources. The replay uses no network. The tested environment used Python 3.12.10 x64 on Windows 11 ARM64, NumPy 2.4.3, PyTorch 2.11.0 CPU, pytest 8.4.2 and Playwright 1.65.2. BLAS, OpenMP and MKL thread counts are set to one inside the replay. Exact rounding and byte-identical retraining on different stacks remain open.

```powershell
python -m scripts.check_research --list --full --native --retrain
python -m scripts.check_research
python -m scripts.check_research --full --retrain --record ../portable-check.json
```

The quick command verifies the [index](reports/research-index.json), the pilot and full archives, two original workbench runs and the three sensor bundles. The longer command adds the finite checks and recomputes the portable study results. `--retrain` regenerates 17 original packed decoders, 20 selected optical INT8 decoders and all 400 speech networks. Other optical models are evaluated from stored weights. No command claims to repeat upstream downloads, repeat the timing samples or independently reproduce the project outside the authors' environment.

For the complete 41-part suite, **only on a trusted distribution and a compatible Windows ARM64 host with x64 support**, run the following command. This executes bundled native code. On a Windows x64 machine use the portable command and check the x64 ZIP examples individually, as described in [Lab](docs/SENSORS.md), [Courier](docs/COURIER.md) and [Faces](docs/FACES.md). The file `docs/LAB_RELEASE.md` is the template for the lab ZIP's top-level README. Its internal links resolve from the extracted ZIP root.

```powershell
python -m scripts.check_research --full --native --retrain --record ../full-check.json
```

Each subprocess has a 5,400-second limit. Allow at least 150 MB free beyond the extracted files. Use a fresh record filename. The output records command arguments, exit codes, elapsed times, a log hash per job and the index digest. To narrow the replay, append `--only faces fixed_faces observability` to the full portable command and use a new record path. To rerun just the sensor bank, use `python -m scripts.check_research --retrain --only speech`.

### What the hashes establish

* The index checks 1,145 files against a committed snapshot. It does not cover its own bytes, local sessions or subsequent publication notes. Its presence alone cannot authenticate a download. Compare its digest to the pinned release. Eleven early JSON reports had LF endings committed and CRLF in the original working copy. The exact two byte sequences are pinned for those files only.
* Twenty recorder entries reference earlier source content. Nineteen have matching revisions in Git. The original index reports one missing Git snapshot for `axiom/server.py` in `reports/pilot/receipt.json`. A later recovery located the exact 9,471 bytes from the original project edit, before subsequent modifications were committed. The [recovery record](docs/verification/source-resolution.json) and [nine archived source versions](docs/verification/historical-sources.zip) resolve all 20 entries without changing that index or the live server. Run `python docs/verification/check_history.py` to check the 122 indexed JSON records and all 589 source references offline. This verifies the contents of the recorded files. It does not reconstruct unrecorded environment state.
* The original campaigns and their receipts remain frozen. A later entry point or a different source hash is a reason to inspect the recorded code, even when computations reproduce. Use `--check` for experiments with an existing folder. Never train into a historical results directory.

The [study map](research/RESULTS.md) links the individual protocols and evidence. Open `/lab`, `/studio` and `/courier` on the same server for the new pages. The default dashboard stays at `/`.

### Decision supplement

The [action-code verification](docs/verification/ACTION_CODES.md) is an independent supplement outside the original 41 jobs and research index. The first two commands below use only Python's standard library. The third requires Playwright and a local installation of Chrome. You can also open `docs/verification/decision-lab.html` from disk without a server.

```powershell
python docs/verification/action_codes.py --check
python docs/verification/action_value.py --check
python docs/verification/check_action_ui.py --browser "C:/Program Files/Google/Chrome/Application/chrome.exe"
```

### Build only from the Windows ZIP sources

The [rebuild checker](docs/verification/rebuild.py) checks the three archive digests before unpacking the source code, model assets and examples into fresh temporary directories. The original commands stay inside their ZIPs. The script builds and runs each command with the sample inputs and compares predictions and resume states against the archived targets. Use only a trusted checkout and compiler.

```powershell
python docs/verification/rebuild.py --arch x64 --cc C:/msys64/ucrt64/bin/gcc.exe --record ../new-builds.json
```

On a Windows ARM64 machine with x64 support, use `--arch both` and install the Python `ziglang` package to include native ARM64 execution. The test host used GCC 15.2.0 (MSYS2 UCRT64) and ziglang 0.17.1. The POSIX `--arch host` recipe expects a compatible C99 compiler and OpenSSL development libraries. It was not validated on the Windows test host. The default temporary working-space floor is 500 MB.

The [clean builds](docs/verification/rebuilt-commands.json) matched 36 sensor, 40 ordinal and 24 fixed-controller output rows on **each** architecture. Ten executables had the same bytes as the released files. Two smaller optical builds used the common stripping flags. These sample checks are distinct from the larger campaigns with the originally shipped commands.

The [compact optical deployment](docs/verification/GLYPH.md) has a separate archive check and full comparison with the original optical executables. Use the following commands on Windows ARM64 with x64 support. For a portable integrity check omit `--execute both` and skip the second command.

```powershell
python docs/verification/package_compact.py --check --execute both
python -m docs.verification.compact_glyph --check
```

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
