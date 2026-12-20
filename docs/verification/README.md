# SONAPSE-AXIOM · verification records

The [combined Motion release](../../distribution/README.md) includes the public download checks, replay of all eight runtime archives, offline viewer results and commands to repeat the checks. Its [release index](../../distribution/release-index.json) covers the deployed models, the complete research snapshot and the release evidence.

These checks are separated from the model-building experiments. They do not add independent samples to the published results. For commands and dependency versions see the [reproduction guide](../../REPRODUCTION_GUIDE.md). Start with `python -m scripts.check_navigation` for the latest deployment or `python -m docs.verification.suite` for the earlier sensor suite.

## From released models to motion

The [navigation inventory](navigation-index.json) covers all 300 files added between the [EXG1 source snapshot](https://github.com/kai9987kai/SONAPSE-AXIOM/tree/50807a114a11ca0fe04c8253f9509f21556dd557) and [8713bc0](https://github.com/kai9987kai/SONAPSE-AXIOM/tree/8713bc040545baa69dd075185431d9ca9dc4789e), totalling 15,043,316 bytes. Existing paths changed only in Markdown. The index SHA-256 is `7b2c7a1471b91890d1f9891979f2976f55d22d05aa3630815af7fd702e1414aa`. The index and [local check record](navigation-local.json) follow the indexed revision to avoid circular dependencies.

`python -m scripts.check_navigation --git --arch both --js` passed 12 jobs in 206.00 s. The checks recreated the inventory from Git, reviewed the earlier releases, recounted the results and reconstructed the examples, report and package. They verified the complete saved JavaScript and native comparison records, then exercised fresh samples with both Windows builds and Node. The full reruns and test suite have separate receipts below. [How to repeat the checks](../../REPRODUCTION_GUIDE.md#native-motion-and-paired-replay)

[Windows x64 and ARM64 package](https://raw.githubusercontent.com/kai9987kai/SONAPSE-AXIOM/64a0dd689f5dc961276d24058b19ce3343ad4e6e/exports/SONAPSE-AXIOM-motion-windows.zip) · [One-file interactive results](https://raw.githubusercontent.com/kai9987kai/SONAPSE-AXIOM/0d2fb47571a64c4240d8093c77201217109d9baa/exports/SONAPSE-AXIOM-deliveries.html) · [Study report](../../research/ROUTE_RESULTS.md) · [Run the checks](../../REPRODUCTION_GUIDE.md#native-motion-and-paired-replay)

| Record | Scope |
|---|---|
| [Final integrated browser and test run](combined-ui.json) | [ace955a](https://github.com/kai9987kai/SONAPSE-AXIOM/tree/ace955a2b162c635fbd78b7d72d025feb9e3b3ba) passed all 16 jobs, including **204 tests with no skips**, all seven workbenches, offline viewers, exported files, a real smoke training run and a duplicate-stream fixture. All 1,597 archive files matched afterward. Elapsed time was 251.88 s. |
| [Public model identity](hub-to-motion.json) | An anonymous check confirmed the three revision IDs, then compared all 42 model assets, cards and associated files in the two new model directories plus the EXG1 Windows and NumPy ZIPs. All 340,368 bytes matched. The original pilot was checked by revision. Both gate binaries and all six model files including the cards matched their counterparts in the motion package. |
| [Windows package download](motion-public.json) | All 20 selected files at [64a0dd6](https://github.com/kai9987kai/SONAPSE-AXIOM/tree/64a0dd689f5dc961276d24058b19ce3343ad4e6e) matched after anonymous download, including the complete ZIP, route viewer, source and build record. |
| [Source rebuild](rebuilt-motion.json) | Compiling only the supplied sources reproduced all four binaries byte for byte with the recorded toolchain. Both rebuilt command pairs matched all 600 sample routes with 41,954 actions. |
| [End-to-end records](../../reports/route-parity-v1/receipt.json) | For each of the two architectures, 655,360 paths from the sensor model and 262,144 paths from assigned orders matched completely. Wrong orders remain in the [score table](../../reports/route-results-v1/streams.csv). |
| [Workbench verification](workbench-replay.json) | A clean archive of [14d24d1](https://github.com/kai9987kai/SONAPSE-AXIOM/tree/14d24d1afb10fe7e62ec04216d324ae306d7a3c5) passed 200 tests and all 15 jobs in 208.50 s. The checks included all seven local workbenches, a CPU smoke run, a checkpoint round trip and standalone recording checks. All 1,584 source and evidence files were unchanged. |
| [Delivery explorer](delivery-ui.json) | A later offline Chrome run checked all 40 group and policy selections against the saved counts, 18 viewport widths, all three embedded recordings and four exact downloads. A deliberately duplicated stream was rejected. No network requests were observed. |

Use `python -m docs.verification.published_models` to check the archived hashes and bundle identities locally. Passing `--public` additionally checks the live public revisions and downloads the bounded subset above. A later release tip will require review even if the old pinned files remain intact. This optional command uses no credentials and does not execute the downloaded contents.

The [assigned](route-js-assigned.json) and [sensor-order](route-js-neural.json) checks ran the exact JavaScript solver embedded in the HTML file under Node 24.13.1. They covered 32 and 80 batches in 424.58 and 1,599.17 seconds respectively. The initial assigned-order run encountered a reporting error after processing the last batch because the count and its digest used the same field name. The corrected checker stores digests separately. The recorded result comes from a complete rerun. The solver matched all 59,432,016 actions after sharing the Python board generator and saved order inputs.

## Motion checks

* The [first clean replay](motion-replay.json) used [6441bd2](https://github.com/kai9987kai/SONAPSE-AXIOM/tree/6441bd2172857aacbbbeada487976e9abff14780). Six jobs passed in 880.35 s, including 180 tests and Python/C99 checks of 32,768 assigned and 40,960 transfer missions. All 1,401 extracted files still matched.
* The [random-phase replay](contact-replay.json) used [d7c4f93](https://github.com/kai9987kai/SONAPSE-AXIOM/tree/d7c4f93707e7c7cb017339967601bbaa70565389). The encoding check, recount and regeneration of all eight action tapes per mission passed in 378.76 s including file verification. All 1,450 extracted files still matched. The primary efficacy criterion [failed](../../research/CONTACT_RESULTS.md). The independent [full-state check](../../reports/contact-witnesses-v1/receipt.json) was added afterward.

Both replays used clean Git archives on the same machine. No model in the two Hub releases was changed.

## EXG1 publication

The [Hugging Face revision](https://huggingface.co/Kai9987kai/SONAPSE-AXIOM-EXG1/tree/4ee1d951bd3fcbbc0f7e03046b61f18f12f90899) contains two models, both runtimes, the proof explorer and [all 1,299 files](https://huggingface.co/Kai9987kai/SONAPSE-AXIOM-EXG1/resolve/4ee1d951bd3fcbbc0f7e03046b61f18f12f90899/source/SONAPSE-AXIOM-50807a114a11.zip?download=true) from [GitHub 50807a1](https://github.com/kai9987kai/SONAPSE-AXIOM/tree/50807a114a11ca0fe04c8253f9509f21556dd557). The two receipts in this section were added after publication.

* [Distribution checks](exg-distribution-check.json) ran 17 jobs on a fresh extraction of the exact source ZIP. They included 171 tests, both model cards, both offline proof explorers, the five local interfaces, an isolated smoke training run and a checkpoint round trip. All 1,237 indexed study files and supplements still matched after the checks.
* [Anonymous downloads](exg-public-downloads.json) retrieved all 37 authored Hub files (82,958,120 bytes) and 30 selected GitHub files at the two pinned revisions. Each matched its expected size and SHA-256. The Hub-managed `.gitattributes` is separate. Both previous model repositories still pointed to their published revisions at the time of the check.

The source ZIP is 79,425,843 bytes. Compare its SHA-256 with `508932b9b96b2cb0725044ea50f62f2408cf6dd791b79b883b870d329249ded2` before extraction. To check a complete EXG1 snapshot, use the command below from the directory containing the Hub's `release-index.json` and `verify_release.py`. Review downloaded code before running it.

```powershell
python verify_release.py --index-sha256 93f8e5d4d2916aa7f804df704876d0c9373c8ae6dc16229769a51b62d8624d81
```

For individual downloads see the [Python ZIP](https://huggingface.co/Kai9987kai/SONAPSE-AXIOM-EXG1/resolve/4ee1d951bd3fcbbc0f7e03046b61f18f12f90899/releases/SONAPSE-AXIOM-gate-numpy.zip?download=true) and its [checksum](../../exports/gate-numpy.json), or the [Windows ZIP](https://huggingface.co/Kai9987kai/SONAPSE-AXIOM-EXG1/resolve/4ee1d951bd3fcbbc0f7e03046b61f18f12f90899/releases/SONAPSE-AXIOM-gate-windows.zip?download=true) and its [checksum](../../exports/gate-release.json).

## EXG1 checks

The [clean replay](exchange-replay.json) ran from [e3f62c6](https://github.com/kai9987kai/SONAPSE-AXIOM/tree/e3f62c66ec1d56a9307ffe8b7f8bf0b104158a33). Its 12 jobs passed in 2,623.88 seconds. They included 19 earlier checks, both gate searches, the full test set, native replay and the two integer studies. All 1,276 original archive members matched after the run. The first test invocation skipped six optional compiler tests. With GCC on PATH, 171 passed with no skips. Later executable additions have separate checks, including the isolated Python ZIP and the C99 source rebuild.

The [study](../../research/EXCHANGE_RESULTS.md) distinguishes the original fixed gate, its learned successor and controls. The **two trained model pairs** in this release are the prespecified seed 211. The larger test used 20 seeds and reused the same simulated missions across policies. [Individual measurements](exchange-seeds.csv) · [Paired comparisons](exchange-comparisons.csv) · [Checks for numerical summaries](exchange_tables.py)

| Evidence | How to interpret it |
|---|---|
| [NumPy ZIP](numpy-replay.json) | An isolated copy of the 60,854-byte application returned the expected outputs on all 81,920 deployed cases. The four groups have 20,480 predictions each. The host provides Python and NumPy. |
| [C99 rebuild](rebuilt-gate.json) | Using only the Windows ZIP sources, GCC reproduced the 36,864-byte x64 program and Clang reproduced the 34,304-byte ARM64 program byte for byte. Both matched all 1,184 sample outputs including restarts. The [checker](rebuild_gate.py) never extracts the original binaries. These are repeated samples, not additional test missions. |
| [Native parity](../../reports/exg-native-v1/receipt.json) | The batch comparison includes all 20 fits. Each deployed program was also tested on both alphabets, restored decisions and malformed inputs. |
| [Trust after a switch](RECOVERY.md) | The [interactive proof](recovery-lab.html) runs from a file. Its [browser checks](recovery-ui.json) cover all legal instructions. The bound applies to a specific probabilistic model. |

Run `python -m docs.verification.exchange_preflight` to check the release files without running either native executable. The [reproduction guide](../../REPRODUCTION_GUIDE.md#reproduce-the-exg1-addendum) covers cold builds, the optional history check and independent reruns. Each run recorded here used the same Windows machine.

## Published release 0.2

The [public Lab snapshot](https://huggingface.co/Kai9987kai/SONAPSE-AXIOM-Lab/tree/dde6470cd7c414b8c7ab50fe11a7597e14591a79) contains twelve specialist packages, four Windows bundles, a decision explorer and the [complete source archive](https://huggingface.co/Kai9987kai/SONAPSE-AXIOM-Lab/resolve/dde6470cd7c414b8c7ab50fe11a7597e14591a79/source/SONAPSE-AXIOM-882cb07606d9.zip). It pins [GitHub source 882cb07](https://github.com/kai9987kai/SONAPSE-AXIOM/tree/882cb07606d90761d2fd89d1b757f086ec827b7d). The publication checks and these links were added to GitHub after the upload. The [original pilot](https://huggingface.co/Kai9987kai/SONAPSE-AXIOM/tree/e2b09557583a6a4b92aa03e5ec6293658b9e6b69) remains separately available.

* [Distribution check](distribution-check.json) used a new directory for the exact 1,204-file source ZIP. It checked imports, the eight offline checks, all 153 unit tests and five Chrome interfaces. The temporary workbench trained a smoke model, displayed the report and exercised checkpoint import. All 1,145 indexed files matched after the tests.
* [Public downloads](public-downloads.json) records unauthenticated HTTPS downloads of all 64 authored Hub files (63,940,754 bytes) and 28 GitHub files at the two pinned revisions. Length and SHA-256 matched for each file. The Hub-managed `.gitattributes` is excluded. Total download size includes duplicate copies inside archives, documentation, examples and checkpoints.

Check the 62,879,767-byte source ZIP before extraction. Its SHA-256 is `13dac216b806427aaa6e0066de8130b7c73d5fbb4d2680c16b945e8fc800aaf4`. To check a full, locally downloaded Lab snapshot, use the following command **from that snapshot's root**, with the files stored directly under it. The verifier uses the Python standard library. Inspect downloaded code before running it.

```powershell
python verify_release.py --index-sha256 3b57a8d95af1fc43c5579346f5784871aa383c3b45e4d334252cf24053771b04
```

That command checks the index digest and all 63 files described by the index. For a partial download, append a path such as `models/AXIOM-FACES-0123`. Exact bytes establish file identity relative to the recorded release. They cannot establish the correctness or safety of a program.

## Experiment verification

| Evidence | Check and limits |
|---|---|
| [Preservation](preservation.json) | All original 537 report files and 6 exports matched the original Git blobs. No tracked file disappeared. The schema, source, readmes and workbench did evolve. |
| [Offline check](offline-checks.json) | Four core and four supplemental checks on the working tree with no native executables requested. |
| [Archive preflight](archived-preflight.json) | The four core preflight checks passed in an extracted Git archive of `5c7aef204c42c1c2b933448c4c68be3582b89542`. All 153 unit tests also passed from that extraction in 51.55 seconds. |
| [Full core replay](core-replay.json) | All 41 checks passed in 3,288.32 seconds in an extracted Git archive on Windows 11 ARM64 with x64 compatibility. This included CPU retraining, packaged model checks, finite enumerations, stream replay and native execution. All 1,145 indexed files still matched their digests on completion. |
| [Source resolution](source-resolution.json) | 569 source references match the indexed files, 19 match earlier Git versions and one matches the recovered pre-commit server. The [supplement](historical-sources.zip) stores nine distinct snapshots as plain text, named by digest. [Offline checker](check_history.py) |
| [Model examples](model-examples.json) | All 13 directories passed the individual asset audit. All 12 follow-up model cards' Python examples ran from an extracted checkout. Output digests describe this environment. |
| [Fresh C99 builds](rebuilt-commands.json) | The verifier extracted only models, source and sample inputs from the three Windows ZIPs. Commands built in a temporary directory matched 100 packaged decisions per architecture. Ten binaries matched the original file hashes. Two stripped optical commands were smaller. |
| [Compact glyph](GLYPH.md) | Across two alphabets, two architectures and two search modes, the smaller builds matched the original output streams and 24,576 NumPy actions. Full scores are compared by digest in `parity.json` in the [compact ZIP](SONAPSE-AXIOM-glyph-compact-windows.zip). |
| [Decision supplement](ACTION_CODES.md) | [Independent arithmetic](action-code-result.json), [approximation examples](action-value-result.json), [offline explorer](decision-lab.html) and [browser checks](action-ui-result.json). The exact forecast is a freely supplied input to this analysis. |
| [Five supplemental checks](supplement-checks.json) | Both arithmetic checks, compact archive reconstruction and samples on both platforms, extended glyph comparison and historical resolution. |

## Relating the runs to the release

The core and supplemental receipts describe **two passes on the same computer**. Together they cover all 46 checks listed by `python -m docs.verification.suite --full --native --retrain --list`. The five supplemental checks took 32.93 seconds. The times describe those runs, including other load on the machine. They are unsuitable as standalone latency measurements.

The core run used `python -m scripts.check_research --full --native --retrain --record ../full-run.json` in a fresh extraction of [d7871c3](https://github.com/kai9987kai/SONAPSE-AXIOM/tree/d7871c3f3e09b36dc754ea30a78c18418f8649b2), with 1,176 files. Its Git archive SHA-256 was `3e218f751671bce0e1f6ce5d9acf8c3c10120a8d180e7722bb2787345dfd1b40`. The `source_revision` field identifies the revision recorded **inside** the [research index](../../reports/research-index.json). The two runs used the same index, SHA-256 `d85d6d52f57b3d8b8368c1fd942b298c4591fc2bc7d11c8827184ef4252a1394`. Later documentation and supplements left every indexed file unchanged.

The research index is frozen at its original creation. These later notes, test programs, compact archive, historical recovery and their records live outside the index. The source archive and release inventory cover the combined distribution. No archived historical source is loaded at runtime. Independent external reproduction remains open.
