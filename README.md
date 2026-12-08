# SONAPSE-AXIOM

**Algorithmically Compiled, Plastic, Adaptive and Verifiable Neural Intelligence**

Principal investigator · Kai William Piper (kai9987kai)

A CPU-first research test of whether learned perception, exact compiled computation, recurrent routing and continual adaptation can improve capability per byte and computation. The implemented system is a bounded specialist with reproducible controls, native decoder parity and a local research workbench.

[Scientific report](SCIENTIFIC_REPORT.md) · [Reproduction guide](REPRODUCTION_GUIDE.md) · [Implementation status](docs/IMPLEMENTATION_STATUS.md) · [Research dependency graph](research/SOURCES.md) · [Model card](MODEL_CARD.md) · [Central integration](docs/CENTRAL_INTEGRATION.md)

## Run the workbench

```powershell
python -m axiom audit exports/AXIOM-NANO
python -m axiom serve --port 8788
```

Open [the local workbench](http://127.0.0.1:8788). It shows exact decisions and circuit activations, paired module interventions, a procedurally generated grid rollout, memory and routing estimates, checkpoints, precision settings and historical comparisons. Python and NumPy are the local inference prerequisites. The workbench can launch a bounded smoke experiment with PyTorch installed.

## Train and evaluate

```powershell
python -m axiom benchmark --profile pilot --output reports/new-pilot --cc C:/msys64/ucrt64/bin/gcc.exe
```

Use any installed compatible compiler or omit that flag for Python-only evaluation. The documented CPU campaign includes smoke, pilot and full profiles. The [ten-seed receipt](reports/full/receipt.json) and [five-seed pilot](reports/pilot/receipt.json) contain individual runs, uncertainty, ablations, dataset hashes, operation proxies, latency, failures and package integrity. [Checkpoint index](checkpoints/README.md)

## Research finding

Across ten seeds, the learned decoder and compiled graph reached **99.82%** on unseen two-step compositions. End-to-end MLP, GRU and Transformer variants at a 1,800-parameter ceiling achieved 25.33%, 43.96% and 36.56%. An ordinary software interpreter fed the same decoder tied **99.82%** and ran about **7.7× faster** at the median single-task latency. The conventional matched filter given the synthetic codebook achieved 100%.

Calibration and associative retrieval helped during sensor shift. The ten-seed adaptive software control still led the complete hybrid, **70.74% to 68.54%**. The additional prototype fallback hurt the hybrid on both campaigns. The grid controller's memory for local obstacles helped, and the conventional controller with the same map matched completion.

## Release artifacts

- [Hugging Face model release](https://huggingface.co/Kai9987kai/SONAPSE-AXIOM) includes the reference AXIOM-NANO package and individually indexed pilot and full campaign seed exports.
- [AXIOM-NANO model directory](exports/AXIOM-NANO/) has a Hugging Face-ready card and 1,353 bytes of required inference assets.
- [Windows runtime archive](exports/SONAPSE-AXIOM-nano-windows-x64.zip) provides source, the local dashboard, verified x64 decoder and graph libraries, and a standalone ARM64 decoder.
- [Release manifest](exports/release-manifest.json) pins model and runtime hashes. [Resource accounting](RESOURCE_ACCOUNTING.md)

See [negative results](NEGATIVE_RESULTS.md), [ablation results](ABLATION_RESULTS.md), and [future research](FUTURE_RESEARCH.md) for the current coverage and open comparisons.
