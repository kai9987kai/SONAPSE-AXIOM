---
license: mit
library_name: sonapse-axiom
tags:
- cpu
- quantization
- synthetic-data
- research
---

# AXIOM-NANO

A bounded four-symbol instruction specialist released as an experimental research artifact. Principal investigator · Kai William Piper (kai9987kai).

The model maps a 16-feature synthetic sensor reading to scores for ADD, XOR, MIN and MAX. The Python runtime can compose those operations on unsigned three-bit operands and exposes intermediate route and threshold activations. It also supports a separate synthetic grid policy that reuses the decoder and employs software planning. This artifact supports investigation of compact perception and fixed algorithm composition.

## Package and loader

`decoder.axm` has 256 parameters in a 16→12→4 model. Its weight matrices are packed as signed INT4 with FP32 per-row scales and FP32 biases. `contract.json` describes registered modules, topology, the compiler and sensor schema. `manifest.json` records SHA-256 and byte counts. The three inference assets total **1,353 bytes**. This package uses AXM1 v1 and the pilot's A11 configuration.

```powershell
python -m axiom audit exports/AXIOM-NANO
python -m axiom serve --port 8788
```

The release uses seed 11, the first prespecified pilot seed. It preserves the evaluated artifact exactly. The optional low-confidence matched-filter fallback hurt the pilot shift result and remains an experiment switch. For the adaptation comparison, use the paired A9 runtime mode.

Training used deterministic CPU PyTorch on synthetic instruction symbols with a 32-unit teacher. The companion SONAPSE-AXIOM checkout contains the dataset card, scientific report, and full pilot receipts. Native parity covers the decoder and integer primitives on finite fixtures. Router, plasticity and associative memory run in Python. Runtime libraries and deployment files are accounted for separately.

The model's sensor codebook is artificial. Expected behavior is limited to its input and output contracts. No general language, semantic, agent safety or biological validity claims follow from these evaluations.
