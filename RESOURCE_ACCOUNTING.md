# Resource accounting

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
