# Resource accounting

## Native packet-to-path distribution

The [Windows bundle](exports/motion-release.json) is **243,491 bytes compressed**, 671,416 bytes across 51 unpacked files, with both 4,996-byte model pairs and C99 sources. The gate and route executables occupy 36,864 + 24,576 bytes on x64 or 34,304 + 19,968 on ARM64. The archive includes the 117,111-byte route viewer. The later [offline delivery report](exports/deliveries.json) is a separate 1,284,586-byte research artifact with its own copies of the CSV and three interactive recordings.

The [deployment evidence](reports/route-parity-v1/receipt.json) occupies 4,755,834 bytes including 80 compressed arrays, runtime record and index. The [derived table and summary](reports/route-results-v1/receipt.json) add 306,125 bytes. Neither set is needed for native inference. The 1,652.61-second validation time covers both architectures, Python trajectories and I/O. It is not per-trip latency. The two Windows targets ran on one ARM64 computer.

## Optional motion policies

The [movement comparison](research/LOOP_RESULTS.md) counts five bits of logical detection state. The [contact comparison](research/CONTACT_RESULTS.md#resource-accounting) uses one byte per scalar detector or 3–12 bytes in a packed bank. Shared C99 code reserves 12 bytes of counter workspace. The contact library measured 18,432 bytes in the x64 build. The armed detector can require two path searches per tick on a blocked step. Maps, routes, program text, Python objects, instrumentation and model assets are separate. The 32 new contact archives occupy 1,952,722 bytes compressed. Both studies retain earlier model packages intact.

## EXG1 readout

The [directly runnable Python distribution](exports/gate-numpy.json) occupies 60,854 bytes compressed and 122,070 uncompressed, including both model pairs, inference code, metadata, examples and licences. It depends on the Python interpreter and NumPy. The separate [native Windows bundle](exports/gate-release.json) takes 166,086 bytes compressed and includes its own example sets and C99 sources. Neither distribution size is a RAM measurement or an indication that a larger model tier has been validated.

Each [EXG1 deployment](exports/gate-release.json) contains 4,976 AXF1 bytes and 20 additional bytes for format, four learned bytes and the binding digest. A stream retains one byte. The generated C tables occupy 10,956 bytes and the scratch structure 2,760 bytes. Peak RAM also depends on input buffers, stack, process, feature extraction and planner. The Windows x64 and ARM64 commands are 36,864 and 34,304 bytes respectively. The two search families each score 485,990,400 candidate transitions in addition to shared feature generation and certification. [Raw timings and costs](research/EXCHANGE_RESULTS.md#compute-and-portability) distinguish combined fitting time, simulation and native microbenchmarks.

## Sensor and memory packages

The totals below count required model files, contracts, scales, biases, statistics and integrity data. Separate model cards, training banks, sample inputs, executables and state are excluded. Each entry is a complete specialist within its declared runtime. The tiny models share code and reuse weights across tasks. Summing the packages double-counts sensors. None supplies a self-contained autonomous vehicle.

| Role and format | Required bytes, 0–3 / 6–9 | Other resources |
|---|---:|---|
| Optical AXG1 | 1,852 / 1,848 | 1,256-byte INT8 core and two JSON files |
| Pen AXK1 | 2,510 / 2,550 | Includes 93 / 95 support points, coefficients and metadata |
| Speech AXS1 | 4,299 / 4,299 | 3,656-byte core, 208 feature statistics included |
| Uncertain pairing AXJ1 | 4,992 / 4,992 | Both cores, 48-byte header and 32-byte digest |
| Ordinal assignment AXW1 | 4,976 / 4,976 | 3 B retained per stream. Windows commands 30,720 B x64 and 29,184 B ARM64 |
| Fixed assignment AXF1 | 4,976 / 4,976 | 1 B retained per stream. Windows commands 30,720 B x64 and 27,648 B ARM64 |

AXF1 counts both complete sensor sections (3,728 trainable scalars and 208 statistics), a 32-byte contract and a 32-byte digest. Its generated tables take 8,880 B and score workspace 2,760 B in the measured implementation. Process RAM also includes feature arrays, stack, runtime and I/O buffers. The simulator separately tracks the room, local map, planner and traces. The 192 B numeric Bayesian comparison is 24 binary64 entries only. Equal **persistent** bytes for the two one-byte methods do not establish equal total RAM, effort, package size or latency.

The Windows ZIPs include source, receipts, examples and multiple architectures. [Sensor lab](exports/lab-release.json) totals 372,711 bytes, [ordinal courier](exports/courier-release.json) 87,231 and [fixed courier](exports/faces-release.json) 95,900. [Timing boundaries](research/RESULTS.md#stage-4--correcting-a-numerical-reproducibility-issue) and [native samples](reports/fixed-native-v1/receipt.json) distinguish batches from CLI startup or simulation. No power measurements were taken. Paired speedups refer to the reported host and inputs only.

### Smaller optical commands

The [source rebuilds](docs/verification/rebuilt-commands.json) matched all lab ZIP samples. Ten commands reproduced the release bytes. The two glyph commands built with the common stripped settings took **22,016 B x64** and **18,432 B ARM64**, reductions of 84.95% and 90.35% from the original 146,242 and 190,976 B. These savings concern deployment files. The 1,852 and 1,848 B model assets remain unchanged. The [separate archive](docs/verification/compact-glyph.json) totals 37,694 B and contains the new executables, models, source, verifier and evidence.

For each combination of architecture, alphabet and search mode we used the original evaluation generator with 1,024 problems per length (2, 4 and 8). All 24,576 answers across 6,144 distinct rows agreed with NumPy. Both reduced commands returned byte-identical score streams to their same-architecture originals. The maximum absolute deviation from NumPy marginal scores was below 6.5 × 10⁻⁷. [Protocol and scope](docs/verification/GLYPH.md)

## Original pilot

| AXIOM-NANO inference asset | Bytes |
|---|---:|
| Packed AXM1 decoder including header, scales and biases | 256 |
| Operator, sensor and topology contract | 837 |
| Asset integrity manifest | 260 |
| Required inference assets | **1,353** |
| Separate C99 Windows x64 library | 96,396 |
| Separate native threshold graph Windows x64 library | 96,373 |
| Separate standalone C99 Windows ARM64 executable | 190,464 |

AXIOM-NANO has 256 decoder parameters. The x64 library ran on Windows 11 on a Qualcomm ARM64 host, via x64 CPython. The standalone ARM64 executable ran natively and matched the NumPy action on all 320 frozen observations. Python, NumPy, the dashboard, training weights, code, tests, optional corpora and persistent exemplars are separate resource categories. See [release manifest](exports/release-manifest.json) for ZIP size and checksums. The archive includes the runtimes, reference source and receipts. The measured 1,353-byte package alone requires an existing AXIOM runtime.

The measured baseline deployable storage ceiling used 1,353 bytes. The resulting MLP, GRU, Transformer and shared-decoder predictor occupied **1,347**, **1,035**, **1,271** and **1,259** bytes. The 1,800-parameter ceiling suite occupied 1,752, 1,793, 1,700, and 1,783 parameters. The near-hybrid weights occupied 226, 168, and 215 parameters under a ceiling of 256. Structural constraints cause different amounts of headroom. Baseline AXB1 files package weights and their architecture schema; AXM1 also carries a standalone manifest and topology contract. Runtime code is accounted separately for both.

In the five-seed composition pilot, median single-task times included A3 **0.038 ms**, A3-L **0.066 ms**, A6 **0.506 ms**, A9 **0.751 ms**, and A11 **0.737 ms**. These were local Python loop timings. Training receipts report samples, updates, elapsed time, parameter counts and estimates of MAC-like work. The separate budget assay charges teacher training and teacher inference. Operation proxies are distinct from physical CPU cycles.

On four paired comparisons of a 16 MiB model bank with 1,024 sparse lookups, reading bytes increased resident working set by a median **16.0 MiB** immediately after open. Mapping increased it by **68 KiB**. At the end of the lookup workload the median increases were **19.6 MiB** and **7.1 MiB**. Median query times were **34.6 ms** eager and **39.7 ms** mapped. Median total process page faults changed by **5,114** eager and **1,926.5** mapped, including startup and lookup. Both paths returned identical selected indices. OS file cache state was uncontrolled. These process counters do not identify physical storage reads. The receipt includes each timing and counter snapshot.

The PICO-1 replay verified its distinct **131,557-byte** model-plus-manifest package. Its runtime and task contract differ from AXIOM-NANO's. This release fills the AXIOM-NANO specialist tier. No larger tiers were built.
