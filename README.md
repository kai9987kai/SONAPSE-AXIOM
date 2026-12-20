# SONAPSE-AXIOM

**Algorithmically Compiled, Plastic, Adaptive and Verifiable Neural Intelligence**

Principal investigator · Kai William Piper (kai9987kai)

A CPU-first laboratory for a specific question. When does it pay to build a computation into a small model, and when does ordinary software do the same job better? The original synthetic pilot and the follow-up studies are independently runnable. They cover noisy instructions, handwritten digits, speech features, arithmetic and simulated deliveries.

[Scientific report](SCIENTIFIC_REPORT.md) · [Reproduction guide](REPRODUCTION_GUIDE.md) · [Implementation status](docs/IMPLEMENTATION_STATUS.md) · [Research dependency graph](research/SOURCES.md) · [Model card](MODEL_CARD.md) · [Central integration](docs/CENTRAL_INTEGRATION.md)

## New in the sensor and memory studies

**One byte of memory can be more useful when it stores a set of plausible connections.** A courier hears two of four destinations. A second sensor sees all four in an unknown order. On 40 simulated streams with occasional rewiring, retaining a group of plausible connections improved deliveries by **3.91 and 4.26 percentage points** over storing the best wiring and its confidence in the same byte. Both used the same trained classifiers. A 192-byte probability filter did better, and prior experience could hurt when connections changed every trip.

| Delivery under 8% redraw | Digits 0–3 | Digits 6–9 | Wiring state |
|---|---:|---:|---:|
| No history | 56.69% | 53.85% | 0 B |
| Top wiring and confidence | 82.51% | 77.27% | 1 B |
| 251 groups | 86.41% | 81.53% | 1 B |
| Graph of allowed links | 87.18% | 82.54% | 2 B |
| Unrestricted uniform set | 87.38% | 82.63% | 3 B |
| Full Bayesian filter | 87.44% | 83.28% | 192 B |

There were 20 sensor pairs and 5,120 trips per alphabet, with shared missions across methods. State excludes the recognisers, generated tables, planner and temporary arrays. [Design](research/FACES_PROTOCOL.md) · [Raw comparisons](reports/faces-v1a/receipt.json) · [Failures and uncertainty](NEGATIVE_RESULTS.md)

Three finite results motivate the implementation. A [single extra feedback bit](research/ONE_EXTRA_BIT.md) suffices for an idealised remapping problem. The [reply channel](research/REPLY_CHANNEL.md) has different optima per bit and per interaction. [Twenty bits](research/WIRING_THEOREM.md) suffice and are necessary for a specified exact four-slot history problem. Each result depends on a particular alphabet, task and observation model.

![The Courier lab with a real AXW1 prediction, editable wiring and a simulated path](docs/images/courier.png)

## Run the workbench

```powershell
python -m axiom audit exports/AXIOM-NANO
python -m axiom audit exports/AXIOM-COURIER-0123
python -m axiom serve --port 8788
```

Open [the local workbench](http://127.0.0.1:8788). It shows exact decisions and circuit activations, paired module interventions, a procedurally generated grid rollout, memory and routing estimates, checkpoints, precision settings and historical comparisons. Python and NumPy are the local inference prerequisites. The workbench can launch a bounded smoke experiment with PyTorch installed.

Run from the checkout. All pages work without network access or paid services.

* [Calibration lab](http://127.0.0.1:8788/lab) lets you inspect arithmetic feedback, label remapping and corruption.
* [Sensor studio](http://127.0.0.1:8788/studio) combines real UCI features in simulated programs. Swap images, test when the model can skip an input or teach it with final answers.
* [Courier](http://127.0.0.1:8788/courier) runs nine controllers, including the released ordinal decoder. Compare trip 4 against no history. Block a link, clear memory, or select 40 streams to inspect where the smaller methods lost. Export individual traces.

## Train and evaluate

```powershell
python -m axiom benchmark --profile pilot --output reports/new-pilot --cc C:/msys64/ucrt64/bin/gcc.exe
```

Use any installed compatible compiler or omit that flag for Python-only evaluation. The documented CPU campaign includes smoke, pilot and full profiles. The [ten-seed receipt](reports/full/receipt.json) and [five-seed pilot](reports/pilot/receipt.json) contain individual runs, uncertainty, ablations, dataset hashes, operation proxies, latency, failures and package integrity. [Checkpoint index](checkpoints/README.md)

## Original synthetic pilot

Across ten seeds, the learned decoder and compiled graph reached **99.82%** on unseen two-step compositions. End-to-end MLP, GRU and Transformer variants at a 1,800-parameter ceiling achieved 25.33%, 43.96% and 36.56%. An ordinary software interpreter fed the same decoder tied **99.82%** and ran about **7.7× faster** at the median single-task latency. The conventional matched filter given the synthetic codebook achieved 100%.

Calibration and associative retrieval helped during sensor shift. The ten-seed adaptive software control still led the complete hybrid, **70.74% to 68.54%**. The additional prototype fallback hurt the hybrid on both campaigns. The grid controller's memory for local obstacles helped, and the conventional controller with the same map matched completion.

## Release artifacts

- [Sensor lab ZIP](exports/SONAPSE-AXIOM-lab-windows.zip) with eight specialists, C99 source, x64 and ARM64 executables, sample inputs and an offline verifier. [Usage](docs/LAB_RELEASE.md) · [Checksums](exports/lab-release.json)
- [Courier ZIP](exports/SONAPSE-AXIOM-courier-windows.zip) with two 4,976-byte AXW1 models and both Windows runtimes. These models use the three-byte ordinal algorithm. The 251-group method is a separate experiment. [Stream format](docs/COURIER.md) · [Checksums](exports/courier-release.json)

- [Hugging Face model release](https://huggingface.co/Kai9987kai/SONAPSE-AXIOM) includes the reference AXIOM-NANO package and individually indexed pilot and full campaign seed exports.
- [AXIOM-NANO model directory](exports/AXIOM-NANO/) has a Hugging Face-ready card and 1,353 bytes of required inference assets.
- [Windows runtime archive](exports/SONAPSE-AXIOM-nano-windows-x64.zip) provides source, the local dashboard, verified x64 decoder and graph libraries, and a standalone ARM64 decoder.
- [Release manifest](exports/release-manifest.json) pins model and runtime hashes. [Resource accounting](RESOURCE_ACCOUNTING.md)

See [negative results](NEGATIVE_RESULTS.md), [ablation results](ABLATION_RESULTS.md), and [future research](FUTURE_RESEARCH.md) for the current coverage and open comparisons.

Source code is MIT licensed. Model-specific terms and the attribution for each CC BY 4.0 dataset are in the [individual cards](exports/) and [dataset card](DATASET_CARD.md). The results concern closed sets, synthetic pairing and procedural tasks. No general-purpose model, biological fidelity or broad efficiency advantage is established.
