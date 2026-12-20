# SONAPSE-AXIOM

**Algorithmically Compiled, Plastic, Adaptive and Verifiable Neural Intelligence**

Principal investigator · Kai William Piper (kai9987kai)

**[Download the CPU kit](https://huggingface.co/Kai9987kai/SONAPSE-AXIOM-Motion/resolve/af3394a82a11d0cb2b79bc74cd45cc8e311f3376/SONAPSE-AXIOM-CPU-kit.zip?download=true)** · [Hugging Face models and runtimes](https://huggingface.co/Kai9987kai/SONAPSE-AXIOM-Motion) · [Quick start](distribution/START.md) · [Checksums and verification](distribution/README.md)

The 1.79 MB kit brings together all 15 released specialist packages, eight runtime archives and seven offline viewers. It includes the original NANO pilot, Lab and EXG1 weights and the native motion planner. The Windows builds are unsigned. Check the archive digest before running them.

A CPU-first laboratory for a specific question. When does it pay to build a computation into a small model, and when does ordinary software do the same job better? The original synthetic pilot and the follow-up studies are independently runnable. They cover noisy instructions, handwritten digits, speech features, arithmetic and simulated deliveries.

[Sensor and memory results](research/RESULTS.md) · [A0–A11 report](SCIENTIFIC_REPORT.md) · [Reproduction guide](REPRODUCTION_GUIDE.md) · [Implementation status](docs/IMPLEMENTATION_STATUS.md) · [Research dependency graph](research/SOURCES.md) · [Model cards](MODEL_CARD.md) · [Central integration](docs/CENTRAL_INTEGRATION.md)

## Did the right order arrive?

[Download the interactive report](https://raw.githubusercontent.com/kai9987kai/SONAPSE-AXIOM/0d2fb47571a64c4240d8093c77201217109d9baa/exports/SONAPSE-AXIOM-deliveries.html) · [Download the Windows x64 and ARM64 bundle](https://raw.githubusercontent.com/kai9987kai/SONAPSE-AXIOM/64a0dd689f5dc961276d24058b19ce3343ad4e6e/exports/SONAPSE-AXIOM-motion-windows.zip) · [Start with a sensor packet](docs/NATIVE_MOTION.md) · [Read the full comparison](research/ROUTE_RESULTS.md)

Save the report as an HTML file and open it locally. It contains all 5,120 stream scores and three interactive replays. Start with **trip 18,142**, then **trip 15,598**. The packed counter bank and ordinary waiting returned equally often, yet waiting delivered one more correct order. The two trips explain why. Everything in this report runs offline.

On 81,920 simulated trips with the two deployed EXG1 models, the bank recovered **661 correct deliveries** over the original planner and lost none. Waiting recovered 662. The model misread 22,997 requests. No route correction can repair those recognition errors. This is a deployment replay of previously evaluated data at one seed. [Compare 20 model fits](research/EXCHANGE_RESULTS.md) for the separate memory study.

The Windows ZIP includes both 4,996-byte models, four unsigned C99 executables, sources, recorded examples and an offline route inspector. Both processor builds matched the reference on 917,504 routes and 59,432,016 actions each. [ZIP digest and sizes](exports/motion-release.json) · [Report digest and sources](exports/deliveries.json) · [Verification records](docs/verification/README.md)

Run `python -m scripts.check_navigation` from the checkout to check the records without invoking either binary. The [replay guide](REPRODUCTION_GUIDE.md#native-motion-and-paired-replay) covers the optional full experiments.

![The offline route viewer shows the recorded motion, partial map and eight policy comparisons](docs/images/native-motion.png)

## When is a repeated obstruction enough evidence to change course?

**[Contact lab](research/CONTACT_RESULTS.md)** tests five new memory rules against three controls on 32,768 additional simulated missions with random initial gate phases. The one-byte primary candidate **missed its target**. A 3–12 byte counter bank detected all 971 recurring failures in this sample and completed 32,763 missions. Simply waiting completed 32,765, but changed one original success into a miss. [Read the bounded proof](research/CONTACT_PROOF.md) · [Inspect every failure](reports/contact-results-v1/misses.csv)

Run `python -m axiom.contact_lab --port 8806` in the checkout for all seven local interfaces. Open [a rescue](http://127.0.0.1:8806/contacts?number=320&arm=first&base=six) and [a loss](http://127.0.0.1:8806/contacts?number=18&arm=first&base=six). Select a contact tick to inspect the byte transition, change the deadline or save all eight traces. The hidden phase is visible to the reviewer only. The [reproduction guide](REPRODUCTION_GUIDE.md#contact-lab) includes the offline checks.

## Can the courier tell when it is stuck?

**[Motion lab](research/LOOP_RESULTS.md)** compares a compiled movement monitor with the original planner, early intervention and always waiting for an obstructed step. On 32,768 new simulated missions, six alternating movements on a stable map identified 860 doomed routes in time to intervene. The courier rescued 856 of them. All 31,812 original successes kept exactly the same actions. Completion rose from 97.08% to 99.69%. Always waiting did better on average, and lost 182 original successes at the shortest deadline. [Read the proof and assumptions](research/LOOP_PROOF.md) · [Inspect all paired outcomes](reports/loop-results-v1/receipt.json)

Run `python -m axiom.loop_lab --port 8805` from this branch. Open [mission 14](http://127.0.0.1:8805/loops?source=fresh&number=14) and select **Jump to detection**. The local server also exposes all earlier workbenches. This optional study was added after the EXG1 source ZIP. It uses the same trained recognisers and preserves the original commands.

![Motion lab showing the two live trajectories from the first saved rescue](docs/images/loops.png)

## When should the agent trust its memory?

[Download the portable Python application](https://huggingface.co/Kai9987kai/SONAPSE-AXIOM-EXG1/resolve/4ee1d951bd3fcbbc0f7e03046b61f18f12f90899/releases/SONAPSE-AXIOM-gate-numpy.zip?download=true) · [Windows x64 and ARM64](https://huggingface.co/Kai9987kai/SONAPSE-AXIOM-EXG1/resolve/4ee1d951bd3fcbbc0f7e03046b61f18f12f90899/releases/SONAPSE-AXIOM-gate-windows.zip?download=true) · [EXG1 source and research archive](https://huggingface.co/Kai9987kai/SONAPSE-AXIOM-EXG1/resolve/4ee1d951bd3fcbbc0f7e03046b61f18f12f90899/source/SONAPSE-AXIOM-50807a114a11.zip?download=true) · [Checksums and public verification](docs/verification/README.md#exg1-publication)

**[Run both models from a 60,854-byte ZIP](exports/SONAPSE-AXIOM-gate-numpy.zip)** with Python and NumPy. The ZIP includes the inference code, two trained model packages and examples. Check the [digest](exports/gate-numpy.json), then run `python SONAPSE-AXIOM-gate-numpy.zip demo 0123` from its download directory. No extraction or data download is needed. [Commands and input format](docs/GATE_NUMPY.md)

**Try the new [EXG1 models](https://huggingface.co/Kai9987kai/SONAPSE-AXIOM-EXG1).** Each combines two trained sensors with a four-byte learned rule about when to use history. With format and checksums the two inference files total **4,996 bytes per alphabet**. The agent carries one additional byte per stream. The runtime and working memory are larger.

In a new test of 20 paired fits across 160 simulated streams per digit group, EXG1 gained **1.46 and 1.60 percentage points** over the original AXF1 when cameras were rewired independently on every trip. Under gradual drift it lost **0.94 and 1.38 points** to AXF1, while beating a fixed gate by **0.30 and 0.44 points**. The known environment matters. We retain the existing models and default commands.

```powershell
python -m axiom.gate serve --port 8804
```

Open [Memory lab](http://127.0.0.1:8804/gate) with Python and NumPy installed. Start at trip 18. **Mirror** exchanges the two unheard stops while the observed packet and decision stay fixed. Compare with **Memory off**, scrub through changes in confidence or export the exact packet for a C99 replay. The same server also provides all four earlier dashboard pages.

[Study, negative results and intervals](research/EXCHANGE_RESULTS.md) · [Installation and replay](docs/GATE.md) · [Windows bundle](exports/SONAPSE-AXIOM-gate-windows.zip) · [Archive digest](exports/gate-release.json) · [All paired comparisons](docs/verification/exchange-comparisons.csv)

![EXG1 memory lab with live sensor scores, decision history and measured controls](docs/images/gate.png)

**A limit on how long confidence can persist.** The probability bound under independent rewiring applies from reset. Starting from a previously trusted state, the released rule needs 13 fresh updates to restore that bound using the conservative comparison process. Of 2,373 qualifying rules, 19 approach it only asymptotically. [Read the proof](docs/verification/RECOVERY.md) or download the [offline interactive calculation](docs/verification/recovery-lab.html) and open it in a browser.

## New in the sensor and memory studies

The following section covers the preserved 0.2 experiments.

**One byte of memory can be more useful when it stores a set of plausible connections.** A courier hears two of four destinations. A second sensor sees all four in an unknown order. On 40 simulated streams with occasional rewiring, retaining a group of plausible connections improved deliveries by **3.91 and 4.26 percentage points** over storing the best wiring and its confidence in the same byte. Both used the same trained classifiers. A 192-byte probability filter did better, and prior experience could hurt when connections changed every trip.

| Delivery under 8% redraw | Digits 0–3 | Digits 6–9 | Wiring state |
|---|---:|---:|---:|
| No history | 56.69% | 53.85% | 0 B |
| Top wiring and confidence | 82.51% | 77.27% | 1 B |
| 251 groups | 86.41% | 81.53% | 1 B |
| Graph of allowed links | 87.18% | 82.54% | 2 B |
| Unrestricted uniform set | 87.38% | 82.63% | 3 B |
| Full Bayesian filter | 87.44% | 83.28% | 192 B |

There were 20 sensor pairs and 5,120 trips per alphabet, with shared missions across methods. State excludes the recognisers, generated tables, planner and temporary arrays. The table reports the floating study. The [released integer decision rule](docs/FACES.md) delivered **86.41% and 81.48%**, preserving the aggregate result within the prespecified half-point criterion on the same streams. Individual orders changed. [Design](research/FACES_PROTOCOL.md) · [Raw comparisons](reports/faces-v1a/receipt.json) · [Failures and uncertainty](NEGATIVE_RESULTS.md)

**Can a perfect forecast give the wrong route?** Under the specified four-slot observation model, exactly one direction in the distribution of wirings is invisible to all one-step forecasts. Two observations can resolve it. In an ideal binary example that missing information costs 3/64 of orders. The 251 deployed states avoid this ambiguity. [Proof and counterexample](research/OBSERVABILITY.md) · [What the data show](research/RESULTS.md#what-the-state-can-identify)

[Explore the price of a tie](docs/verification/ACTION_CODES.md). In a separate four-slot decision problem, give the controller the exact forecast for free. Choosing any best order needs seven more bits in the worst case. Always choosing the first best digit sequence needs eight. With soft readings the worst-case approximation error can decrease quadratically with the number of messages. Download the [offline explorer](docs/verification/decision-lab.html) and open it in a browser to inspect the two rules.

Three finite results motivate the implementation. A [single extra feedback bit](research/ONE_EXTRA_BIT.md) suffices for an idealised remapping problem. The [reply channel](research/REPLY_CHANNEL.md) has different optima per bit and per interaction. [Twenty bits](research/WIRING_THEOREM.md) suffice and are necessary for a specified exact four-slot history problem. Each result depends on a particular alphabet, task and observation model.

![The Courier lab with a real AXW1 prediction, editable wiring and a simulated path](docs/images/courier.png)

## Run the workbench

```powershell
python -m axiom audit exports/AXIOM-NANO
python -m axiom audit exports/AXIOM-COURIER-0123
python -m axiom audit exports/AXIOM-FACES-0123
python -m axiom serve --port 8788
```

Open [the local workbench](http://127.0.0.1:8788). It shows exact decisions and circuit activations, paired module interventions, a procedurally generated grid rollout, memory and routing estimates, checkpoints, precision settings and historical comparisons. Python and NumPy are the local inference prerequisites. The workbench can launch a bounded smoke experiment with PyTorch installed.

Run from the checkout. All pages work without network access or paid services.

* [Calibration lab](http://127.0.0.1:8788/lab) lets you inspect arithmetic feedback, label remapping and corruption.
* [Sensor studio](http://127.0.0.1:8788/studio) combines real UCI features in simulated programs. Swap images, test when the model can skip an input or teach it with final answers.
* [Courier](http://127.0.0.1:8788/courier) runs ten controllers, including the one-byte AXF1 and three-byte AXW1 decoders. Compare trip 4 against no history. Block a link, clear memory or inspect a strict winner that gave a wrong order. Export individual traces.

## Train and evaluate

Run `python -m docs.verification.suite` for the eight offline checks, or `python -m docs.verification.suite --full --retrain` for the portable campaigns and CPU retraining. [Reproduction guide](REPRODUCTION_GUIDE.md) · [Verification records](docs/verification/README.md)

On Windows 11 ARM64 with x64 compatibility, all [41 core checks](docs/verification/core-replay.json) passed from a clean archive, including retraining and native replay. A separate pass on the same machine completed the [five supplemental checks](docs/verification/supplement-checks.json).

The original index reports one missing Git snapshot. The last check resolves it against the [recovered source archive](docs/verification/historical-sources.zip). It checks all 589 source references, including earlier versions retained separately from the live code.

```powershell
python -m axiom benchmark --profile pilot --output reports/new-pilot --cc C:/msys64/ucrt64/bin/gcc.exe
```

Use any installed compatible compiler or omit that flag for Python-only evaluation. The documented CPU campaign includes smoke, pilot and full profiles. The [ten-seed receipt](reports/full/receipt.json) and [five-seed pilot](reports/pilot/receipt.json) contain individual runs, uncertainty, ablations, dataset hashes, operation proxies, latency, failures and package integrity. [Checkpoint index](checkpoints/README.md)

## Original synthetic pilot

Across ten seeds, the learned decoder and compiled graph reached **99.82%** on unseen two-step compositions. End-to-end MLP, GRU and Transformer variants at a 1,800-parameter ceiling achieved 25.33%, 43.96% and 36.56%. An ordinary software interpreter fed the same decoder tied **99.82%** and ran about **7.7× faster** at the median single-task latency. The conventional matched filter given the synthetic codebook achieved 100%.

Calibration and associative retrieval helped during sensor shift. The ten-seed adaptive software control still led the complete hybrid, **70.74% to 68.54%**. The additional prototype fallback hurt the hybrid on both campaigns. The grid controller's memory for local obstacles helped, and the conventional controller with the same map matched completion.

## Release artifacts

* [Portable NumPy application](exports/SONAPSE-AXIOM-gate-numpy.zip) with both EXG1 models, eight replay examples and an internal manifest. [Instructions](docs/GATE_NUMPY.md) · [Digest](exports/gate-numpy.json)
* [Windows EXG1 bundle](exports/SONAPSE-AXIOM-gate-windows.zip) with x64 and ARM64 commands, C99 source, both models and 64 example packets. [Instructions](docs/GATE.md) · [Digest](exports/gate-release.json)

The EXG1 addendum has its own [model repository](https://huggingface.co/Kai9987kai/SONAPSE-AXIOM-EXG1), [card for 0–3](exports/AXIOM-GATE-0123/README.md), [card for 6–9](exports/AXIOM-GATE-6789/README.md) and [additional integrity index](docs/verification/exchange-index.json).

### Preserved 0.2 release

**[Download the complete source and evidence archive](https://huggingface.co/Kai9987kai/SONAPSE-AXIOM-Lab/resolve/dde6470cd7c414b8c7ab50fe11a7597e14591a79/source/SONAPSE-AXIOM-882cb07606d9.zip)** (62.88 MB). [Checksums, clean-install results and public download checks](docs/verification/README.md#published-release-02) · [Pinned model files](https://huggingface.co/Kai9987kai/SONAPSE-AXIOM-Lab/tree/dde6470cd7c414b8c7ab50fe11a7597e14591a79/models)

- [Sensor and memory models on Hugging Face](https://huggingface.co/Kai9987kai/SONAPSE-AXIOM-Lab) with specialist cards, Windows downloads and a complete source and evidence snapshot. The twelve packages share trained sensor weights.
- [One-byte courier ZIP](exports/SONAPSE-AXIOM-faces-windows.zip) with two 4,976-byte AXF1 models, commands for Windows x64 and ARM64, C99 source, replay examples and a verifier. [Scoring and state](docs/FACES.md) · [Checksums](exports/faces-release.json)

- [Sensor lab ZIP](exports/SONAPSE-AXIOM-lab-windows.zip) with eight specialists, C99 source, x64 and ARM64 executables, sample inputs and an offline verifier. [Sensor commands](docs/SENSORS.md) · [Calibration commands](docs/NATIVE_LAB.md) · [Checksums](exports/lab-release.json)
- [Compact handwriting ZIP](docs/verification/SONAPSE-AXIOM-glyph-compact-windows.zip) with both AXG1 models and smaller Windows commands. The x64 executable is 22,016 bytes and the ARM64 one is 18,432. Both reproduced their original score streams. [Run and rebuild](docs/verification/GLYPH.md) · [Checksums](docs/verification/compact-glyph.json)
- [Ordinal courier ZIP](exports/SONAPSE-AXIOM-courier-windows.zip) with two 4,976-byte AXW1 models and both Windows runtimes. These models use the three-byte ordinal algorithm. [Stream format](docs/COURIER.md) · [Checksums](exports/courier-release.json)

- [Hugging Face model release](https://huggingface.co/Kai9987kai/SONAPSE-AXIOM) includes the reference AXIOM-NANO package and individually indexed pilot and full campaign seed exports.
- [AXIOM-NANO model directory](exports/AXIOM-NANO/) has a Hugging Face-ready card and 1,353 bytes of required inference assets.
- [Windows runtime archive](exports/SONAPSE-AXIOM-nano-windows-x64.zip) provides source, the local dashboard, verified x64 decoder and graph libraries, and a standalone ARM64 decoder.
- [Release manifest](exports/release-manifest.json) pins model and runtime hashes. [Resource accounting](RESOURCE_ACCOUNTING.md)

See [negative results](NEGATIVE_RESULTS.md), [ablation results](ABLATION_RESULTS.md), and [future research](FUTURE_RESEARCH.md) for the current coverage and open comparisons.

Source code is MIT licensed. Model-specific terms and the attribution for each CC BY 4.0 dataset are in the [individual cards](exports/) and [dataset card](DATASET_CARD.md). The results concern closed sets, synthetic pairing and procedural tasks. No general-purpose model, biological fidelity or broad efficiency advantage is established.
