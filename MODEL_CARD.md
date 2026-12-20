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

This card's MIT metadata applies to the original AXIOM-NANO model. [Version 0.2 packages](https://huggingface.co/Kai9987kai/SONAPSE-AXIOM-Lab) are separately licensed. See the [specialist directory](#sensor-and-memory-specialists) below.

A bounded four-symbol instruction specialist released as an experimental research artifact. Principal investigator · Kai William Piper (kai9987kai).

The model maps a 16-feature synthetic sensor reading to scores for ADD, XOR, MIN and MAX. The Python runtime can compose those operations on unsigned three-bit operands and exposes intermediate route and threshold activations. It also supports a separate synthetic grid policy that reuses the decoder and employs software planning. This artifact supports investigation of compact perception and fixed algorithm composition.

## Package and loader

`decoder.axm` has 256 parameters in a 16→12→4 model. Its weight matrices are packed as signed INT4 with FP32 per-row scales and FP32 biases. `contract.json` describes registered modules, topology, the compiler and sensor schema. `manifest.json` records SHA-256 and byte counts. The three inference assets total **1,353 bytes**. This package uses AXM1 v1 and the pilot's A11 configuration.

```powershell
python -m axiom audit exports/AXIOM-NANO
python -m axiom serve --port 8788
```

The release uses seed 11, the first prespecified pilot seed. It preserves the evaluated artifact exactly. The optional low-confidence matched-filter fallback hurt the pilot shift result and remains an experiment switch. For the adaptation comparison, use the paired A9 runtime mode.

Training used deterministic CPU PyTorch on synthetic instruction symbols with a 32-unit teacher. See [dataset card](DATASET_CARD.md), [scientific report](SCIENTIFIC_REPORT.md), and [pilot receipts](reports/pilot/receipt.json). Native parity covers the decoder and integer primitives on finite fixtures. Router, plasticity and associative memory run in Python. Runtime libraries and deployment files are accounted for separately.

The model's sensor codebook is artificial. Expected behavior is limited to its input and output contracts. No general language, semantic, agent safety or biological validity claims follow from these evaluations.

## EXG1 specialists

The [optional Windows simulator](docs/NATIVE_MOTION.md) uses the same released files to follow predicted itineraries. [Windows parity and delivery results](research/ROUTE_RESULTS.md) cover the deployed seed only. A sensor error cannot be repaired by the motion policy. This simulator supplies no evidence for physical deployment.

The separately licensed [0–3](exports/AXIOM-GATE-0123/README.md) and [6–9](exports/AXIOM-GATE-6789/README.md) models use two unchanged AXF1 recognisers each and one learned threshold program shared across alphabets. Each folder has a separate binding digest. Use `python -m axiom.gate audit exports/AXIOM-GATE-0123`. The 4,996 bytes of required files exclude the runtime and one-byte stream state. Use 154 for new streams. Do not interchange state with AXF1. These models trade some drift performance for less harm under independent rewiring. See the [full report](research/EXCHANGE_RESULTS.md) and [CC BY 4.0 release](https://huggingface.co/Kai9987kai/SONAPSE-AXIOM-EXG1).

## Sensor and memory specialists

The following cards cover the additional **twelve deployment packages**. Columns select one of two disjoint four-class alphabets. All use the preselected deployment seed 211. A joint file contains the same speech and optical sections for that alphabet plus its own decision contract. AXF1 here denotes a family of matching sets in a graph. It does not process photographs of people.

| Accepted input and output | 0–3 | 6–9 |
|---|---|---|
| 64 optical block counts → digit probabilities | [AXG1](exports/AXIOM-GLYPH/README.md) | [AXG1](exports/AXIOM-GLYPH-6789/README.md) |
| Eight pen coordinate pairs → digit | [AXK1](exports/AXIOM-PEN-0123/README.md) | [AXK1](exports/AXIOM-PEN-6789/README.md) |
| 8 × 13 pooled MFCCs → digit probabilities | [AXS1](exports/AXIOM-VOICE-0123/README.md) | [AXS1](exports/AXIOM-VOICE-6789/README.md) |
| Arithmetic operands, speech and optional optical batch → final answer | [AXJ1](exports/AXIOM-SENSORS-0123/README.md) | [AXJ1](exports/AXIOM-SENSORS-6789/README.md) |
| Two speech slots and four images → order and three-byte ordinal state | [AXW1](exports/AXIOM-COURIER-0123/README.md) | [AXW1](exports/AXIOM-COURIER-6789/README.md) |
| Same inputs → order, one-byte state and search certificate | [AXF1](exports/AXIOM-FACES-0123/README.md) | [AXF1](exports/AXIOM-FACES-6789/README.md) |

The 0–3 optical AXIOM-GLYPH card designates MIT. The other eleven new model cards designate CC BY 4.0. All four underlying UCI datasets retain CC BY 4.0 attribution. See [dataset documentation](DATASET_CARD.md) and [size boundaries](RESOURCE_ACCOUNTING.md). Run `python -m axiom audit exports/AXIOM-FACES-0123` from a complete checkout. Each card includes a Python example.

For assessment, separate [single-checkpoint results](exports/) from [cross-seed estimates](research/RESULTS.md). These experimental packages expect precomputed features, not microphone audio, arbitrary photographs or raw pen sampling. The camera and speech examples are joined synthetically. Do not use them for safety-critical navigation, human identification or open-vocabulary decisions. A strict AXF1 winner can still be an incorrect interpretation.
