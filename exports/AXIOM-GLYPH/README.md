---
license: mit
language:
- en
tags:
- sonapse-axiom
- neurosymbolic
- image-classification
- cpu
- quantized
- experimental
---

# AXIOM-GLYPH · INT8 specialist

Kai William Piper (kai9987kai), SONAPSE-AXIOM. A 64 → 16 ReLU → 4 network trained on two-image programs using their final three-bit answers. It recognises only the digit classes **0, 1, 2 and 3**. It will still choose one for unrelated input. Use for research into ambiguous supervision and arithmetic calibration.

## Reproduce the model

Seed 211 and the 512-question credit condition were specified before training in Git revision `65201b1`, file `configs/outcomes.json`. Training used 100 full-batch CPU AdamW steps (learning rate 0.02, weight decay 0.01) with 1,024 training images. The loss is negative log probability mass on the operation pairs consistent with each reply. The simulator uses labels to generate replies. In this run the replies uniquely determine 524 of the 1,024 individual operations. This is a form of weak supervision.

The software and model are MIT licensed. E. Alpaydin and C. Kaynak (1998), [Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49), UCI Machine Learning Repository, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We select four classes, remove duplicate training bitmaps, divide block counts by 16 inside the decoder and generate synthetic arithmetic programs. UCI documents disjoint train and test writer groups. The processed files contain no writer identifiers. The authors and UCI do not endorse this work.

## Run

Use the matching SONAPSE-AXIOM source checkout with NumPy. Place the three files from this directory under `exports/AXIOM-GLYPH`. From the project root run `python -m axiom audit exports/AXIOM-GLYPH`. The following example reads two held-out images and marginalises the two operations.

```python
from pathlib import Path
from axiom.compiler.marginal import execute_distribution
from axiom.quantisation.glyph import inspect, decode
from datasets.handwriting import population

folder = Path("exports/AXIOM-GLYPH")
assert inspect(folder)["asset_bytes"] == 1852
model = decode((folder / "glyph.axg").read_bytes())
images, _, _ = population([0, 1, 2, 3], train=False)
p = model.probabilities(images[:2])
print(p, execute_distribution(p[None], [[3, 4, 1]]))
```

The C99 runtime can also run standalone. Input is 64 unsigned integer counts in row-major order per image, 0–16 inclusive. The default mapping in order is add modulo eight, bitwise XOR, minimum and maximum. Work left to right. The optional live calibration example (`python -m axiom glyph --count 2`) changes that mapping and stores a posterior over 24 alternatives outside the checkpoint.

## Evaluation of these exact bytes

The preselected model identifies **705 of 720** held-out digits (97.92%). Evaluation samples UCI test images with replacement for programs. Each row uses 1,024 problems at seed 810017. No image used for fitting appears in testing.

| Operations | All symbols correct | Greedy answer correct | Marginal answer correct |
|---:|---:|---:|---:|
| 2 | 978 | 982 | 982 |
| 4 | 927 | 951 | 950 |
| 8 | 847 | 934 | 934 |

Operations can erase an earlier mistake. Accuracy of the final answer alone overstates exact program recovery. On the separate 20-seed primary comparison at 128 replies the credit sampler lost to random sampling by 0.208 percentage points on average. The test images are reused for other research. This model has no validated open-set, real-camera, general arithmetic, safety-critical or broad language capability.

## Storage and compatibility

* 1,108 learned scalars. 1,256 bytes for `glyph.axg` including the header, per-row scales and FP32 biases, 339 for `contract.json`, 257 for `manifest.json`. The complete required model assets occupy **1,852 bytes**.
* Runtime, source, sample inputs, this card and optional calibration state are separate. The state uses 24 float64 values (192 payload bytes) per episode.
* SHA-256 of `glyph.axg` is `3539d60a8b6a40b77b3077d8a07a330d9ce49a4b690e5a3e69f4a7fde163c141`. AXG1 is a separate, versioned format. It cannot be loaded as an AXM1 decoder, a PICO container or a Transformers checkpoint.
* Standalone Windows x64 and ARM64 builds matched NumPy's answer choices on the same 3,072 problems in each mode. This is sampled agreement. No general numerical equivalence or speed advantage is claimed.
