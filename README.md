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

Use any installed compatible compiler or omit that flag for Python-only evaluation. The documented CPU campaign includes smoke, pilot and full profiles. The [pilot receipt](reports/pilot/receipt.json) contains individual runs, uncertainty, ablations, dataset hashes, operation proxies, latency, failures and package integrity. [Checkpoint index](checkpoints/README.md)

## Research finding

Over five seeds and frozen two-step compositions, the learned decoder and compiled graph reached **99.875%** while conventional end-to-end MLP, GRU and Transformer variants at a common 1,800-parameter ceiling achieved 24.25%, 29.50% and 32.875%. A software interpreter fed the same decoder also reached **99.875%** and was faster. A matched filter with explicit access to the sensor codebook and software execution achieved 100%.

Calibration and associative retrieval improved accuracy under a shifted sensor distribution. The additional prototype fallback hurt accuracy in that condition. The grid controller's memory for local obstacles helped; automatic planning and procedural layout familiarity remain important controls.

## Release artifacts

- [AXIOM-NANO model directory](exports/AXIOM-NANO/) has a Hugging Face-ready card and 1,353 bytes of required inference assets.
- [Windows runtime archive](exports/SONAPSE-AXIOM-nano-windows-x64.zip) provides source, the local dashboard, verified x64 decoder and graph libraries, and a standalone ARM64 decoder.
- [Release manifest](exports/release-manifest.json) pins model and runtime hashes. [Resource accounting](RESOURCE_ACCOUNTING.md)

See [negative results](NEGATIVE_RESULTS.md), [ablation results](ABLATION_RESULTS.md), and [future research](FUTURE_RESEARCH.md) for the current coverage and open comparisons.
