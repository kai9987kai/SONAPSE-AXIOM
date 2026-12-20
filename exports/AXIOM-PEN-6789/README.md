---
license: cc-by-4.0
tags:
- sonapse-axiom
- quantized
- cpu
- pen-trajectories
---

# AXIOM-PEN-6789

Small four-way PenDigits classifier for integer trajectories of **6, 7, 8, 9**. This is a Gaussian kernel machine. A compiled query decoder obtained its training labels. Inference uses the selected support points, with no network service or external dataset.

## Input and inference

Provide 16 unsigned integers in 0..100, in the original PenDigits order x1,y1,…,x8,y8. The y axis points upward. These are already resampled and normalised coordinates. Arbitrary handwriting, other digits and input rasters are outside this model's contract. It always chooses one of the four possible digits. Its scores are uncalibrated.

```python
from pathlib import Path
from axiom.quantisation.pen import inspect, decode

folder = Path("exports/AXIOM-PEN-6789")
print(inspect(folder))
machine = decode((folder / "pen.axk").read_bytes())
print(machine.predict(machine.centers[:1]))  # format check on one support point
```

The packed file is 1924 bytes. The entire inference package with contract and integrity manifest is **2550 bytes**, including 1520 coordinate bytes, 380 signed coefficients, 16 bytes of column scales and an eight-byte header. Documentation and the shared executable are separate. The file encodes a first digit of 6. No PICO, AXM1 or AXG1 decoder can interpret AXK1 data.

## Evaluation boundary

The [frozen plan](https://github.com/kai9987kai/SONAPSE-AXIOM/blob/codex/outcome-learning/research/ANNOTATION_PROTOCOL.md) selected seed 211 and 64 truthful three-bit replies before training. The decoder obtained 95 exact labels from the source test writers. This package classified 2760/2936 (94.01%) of the selected source **training** rows correctly. This deliberately reversed writer split differs from the standard benchmark. The INT8 mean across 20 support shuffles was 93.730% and the float64 reference mean was 93.736%. Shared evaluation cases limit the scope of uncertainty estimates. The planned test for an advantage over one label per reply failed across the two alphabets. Full results and failures are available in the repository under `reports/annotation-v1`.

## Attribution

Contains a selected subset of the normalised coordinates from E. Alpaydin and F. Alimoglu, [Pen-Based Recognition of Handwritten Digits (1996)](https://doi.org/10.24432/C5MG6K), UCI Machine Learning Repository. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) applies to this package. The support ordering, coefficients, quantisation and file format are project modifications. No endorsement is implied. The software has its own MIT licence.
